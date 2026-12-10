"""Single GPU worker with a bounded FIFO queue, job tracking and idle unload.

One condition variable guards the pending queue and every job-state transition, so:
- dequeuing a job and marking it running is atomic (snapshots never show a queued job without a
  queue position);
- the idle-unload decision and the unload itself hold the lock, so a request submitted meanwhile
  waits for the unload to finish instead of racing it.
"""
import collections
import hashlib
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from local_tts.audio import FORMATS, encode
from local_tts.config import ServerConfig
from local_tts.engine import Cancelled, ModelManager, SynthesisRequest, synthesize
from local_tts.errors import TTSError
from local_tts.sfx import SoundEffectRequest, generate_effects
from local_tts.text import PAUSE_RE, estimate_seconds

log = logging.getLogger(__name__)

# Priors for wait estimates until this service has measured its own hardware: synthesis seconds per
# estimated second of speech, and seconds to load a model. Each finished job / load updates them.
DEFAULT_RTF = 0.75
DEFAULT_LOAD_SECONDS = 20.0
# Sound effects take about the same time per clip whatever its length (the model always denoises its
# full-length latent): ~14 s compiled, >= 36 s uncompiled on the first test machine. Loading includes
# the torch.compile warm-up. Measured per model like the speech figures.
DEFAULT_SFX_CLIP_SECONDS = 40.0
DEFAULT_SFX_LOAD_SECONDS = 120.0
EWMA_WEIGHT = 0.3  # weight of the newest measurement


@dataclass
class Job:
    request: Union[SynthesisRequest, SoundEffectRequest]
    key: Optional[str] = None  # client idempotency key: resubmitting with it returns this job
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    status: str = "queued"  # queued | running | succeeded | failed (a cancelled job fails with code "cancelled")
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    segments_done: int = 0
    segments_total: Optional[int] = None
    audio: Optional[bytes] = None
    clip_audio: Optional[dict[str, bytes]] = None  # a clips job: encoded audio of each succeeded clip
    meta: dict[str, Any] = field(default_factory=dict)
    # Stored as plain data (not the exception) so no traceback keeps GPU objects alive.
    error: Optional[dict[str, Any]] = None
    error_http_status: int = 500
    cancel_requested: bool = False
    est_seconds: float = 0.0  # estimated speech (pauses excluded) in the input, for wait estimates
    # For sound effects, segments_done / segments_total count clips.
    done: threading.Event = field(default_factory=threading.Event)


class Scheduler:
    def __init__(self, manager: ModelManager, cfg: ServerConfig):
        self.manager = manager
        self.cfg = cfg
        self.cond = threading.Condition()
        self.pending: collections.deque[Job] = collections.deque()
        self.jobs: dict[str, Job] = {}
        # (request kind, idempotency key) -> job: a speech and a sound-effect submission never share a key.
        self.keys: dict[tuple[str, str], Job] = {}
        self.running: Optional[Job] = None
        self.last_activity = time.monotonic()
        # Measured on this machine (per model): synthesis seconds per estimated speech second, load seconds.
        self.rtf: dict[str, float] = {}
        self.load_seconds: dict[str, float] = {}
        self.clip_seconds: dict[str, float] = {}  # sound effects: generation seconds per clip
        self.janitor_interval = 30.0
        self._stop = False
        self._thread = threading.Thread(target=self._worker, name="gpu-worker", daemon=True)
        # Expired jobs are purged here too, so audio is released even while a long job runs.
        self._janitor = threading.Thread(target=self._janitor_loop, name="job-janitor", daemon=True)

    def start(self) -> None:
        self._thread.start()
        self._janitor.start()

    def _janitor_loop(self) -> None:
        with self.cond:
            while not self._stop:
                self._purge()
                self.cond.wait(timeout=self.janitor_interval)

    def stop(self) -> None:
        with self.cond:
            self._stop = True
            self.cond.notify_all()
        self._thread.join(timeout=5)
        if self._thread.ident is not None and not self._thread.is_alive():
            # Stop a model worker subprocess cleanly (speech models just free memory before exit).
            try:
                self.manager.unload()
            except TTSError as e:
                log.error("unload at shutdown failed: %s", e.message)

    def submit(self, req: Union[SynthesisRequest, SoundEffectRequest], key: Optional[str] = None
               ) -> tuple[Job, bool]:
        """Queue a request; returns (job, created). A known `key` returns its existing job of the same
        kind, so a client that lost the response to a submission can retry it without generating twice."""
        # Speech only: [pause] markers become silence without any generation work.
        est = estimate_seconds(PAUSE_RE.sub(" ", req.text)) if req.kind == "tts" else 0.0
        job = Job(request=req, key=key, est_seconds=est)
        with self.cond:
            if key is not None and (req.kind, key) in self.keys:
                return self.keys[(req.kind, key)], False
            if len(self.pending) >= self.cfg.queue_max:
                raise TTSError("queue_full", f"Queue is full ({self.cfg.queue_max} waiting); retry later.", 503,
                               queue_length=len(self.pending))
            held = self._held_bytes()
            if held >= self.cfg.max_result_bytes:
                raise TTSError("results_full", f"Finished audio not yet expired uses {held} bytes (limit "
                               f"{self.cfg.max_result_bytes}); retry later.", 503, held_bytes=held)
            self.pending.append(job)
            self.jobs[job.id] = job
            if key is not None:
                self.keys[(req.kind, key)] = job
            self.cond.notify_all()
            queued = len(self.pending)
        if req.kind == "sfx":
            log.info("job %s queued (model=%s, %d effect(s), %.1fs, queue=%d)", job.id, req.model.id,
                     len(req.clips), req.total_seconds, queued)
        else:
            log.info("job %s queued (model=%s, %d chars, queue=%d)", job.id, req.model.id, len(req.text), queued)
        return job, True

    def get(self, job_id: str) -> Job:
        with self.cond:
            job = self.jobs.get(job_id)
        if job is None:
            raise TTSError("unknown_job", f"Unknown or expired job '{job_id}'.", 404)
        return job

    def cancel(self, job_id: str) -> tuple[dict[str, Any], bool]:
        """Cancel a job; returns (snapshot, stopped_now), the snapshot taken under the same lock so it
        shows the state the cancel acted on. A queued job fails at once; a running one stops before its
        next generation attempt (the segment being generated finishes first) and then fails with code
        "cancelled" however it ends (see _run). Repeating the call is harmless; a job that already
        finished otherwise cannot be cancelled."""
        with self.cond:  # an RLock: snapshot() takes it again
            job, stopped = self._cancel(job_id)
            return self.snapshot(job), stopped

    def _cancel(self, job_id: str) -> tuple[Job, bool]:
        """Caller holds the lock."""
        job = self.jobs.get(job_id)
        if job is None:
            raise TTSError("unknown_job", f"Unknown or expired job '{job_id}'.", 404)
        if job.status == "queued":
            self.pending.remove(job)
            err = TTSError("cancelled", "The job was cancelled before it started.", 409)
            job.error, job.error_http_status, job.status = err.to_dict(), err.http_status, "failed"
            job.finished = time.time()
            job.cancel_requested = True
            job.done.set()
            log.info("job %s cancelled while queued", job_id)
            return job, True
        if job.status == "running":
            if not job.cancel_requested:
                log.info("job %s: cancel requested while running", job_id)
            job.cancel_requested = True
            return job, False
        if job.error is not None and job.error.get("code") == "cancelled":  # already cancelled
            return job, True
        raise TTSError("job_finished", f"Job '{job_id}' already {job.status}; nothing to cancel.", 409,
                       job_status=job.status)

    def unload(self) -> Optional[str]:
        """Unload the model now (returns its id, or None if none was loaded). Only when idle: the
        worker uses the adapter outside the manager's lock, so unloading under a running job would pull
        the model out from under it. Holding the scheduler lock keeps a new job from starting meanwhile."""
        with self.cond:
            if self.running is not None or self.pending:
                last = self.pending[-1] if self.pending else self.running
                raise TTSError("model_busy", "A job is running or queued; the model stays loaded until the "
                               "service is idle (wait for the jobs, or cancel them first).", 409,
                               running_job=self.running.id if self.running else None,
                               queue_length=len(self.pending), estimated_idle_seconds=self._estimate(last))
            model = self.manager.unload()
        if model:
            log.info("unloaded %s on request", model)
        return model

    def voice_in_use(self, path) -> bool:
        """Does a queued or running job still need this reference audio file?"""
        with self.cond:
            jobs = list(self.pending) + ([self.running] if self.running else [])
            return any(j.request.voice is not None and j.request.voice.reference_audio == path for j in jobs)

    def list_jobs(self) -> list[dict[str, Any]]:
        """Short summaries of every job the service still knows, newest first (to find a lost job id)."""
        with self.cond:
            out = []
            for job in sorted(self.jobs.values(), key=lambda j: j.created, reverse=True):
                text = job.request.text
                d = {"id": job.id, "kind": job.request.kind, "status": job.status, "model": job.request.model.id,
                     "voice": job.request.voice.name if job.request.voice else None,
                     "format": job.request.response_format, "created": job.created, "finished": job.finished,
                     "chars": len(text), "text": text if len(text) <= 80 else text[:79] + "…",
                     "progress": {"segments_done": job.segments_done, "segments_total": job.segments_total}}
                if job.request.kind == "sfx":
                    d["seconds"] = round(job.request.total_seconds, 3)
                    d["progress"] = {"clips_done": job.segments_done, "clips_total": job.segments_total}
                    if not job.request.single:
                        d["clips"] = len(job.request.clips)
                elif job.request.clips is not None:
                    d["clips"] = len(job.request.clips)
                if job.error is not None:
                    d["error_code"] = job.error.get("code")
                out.append(d)
            return out

    def _model_loaded(self, model_id: str) -> bool:
        return self.manager.loaded_model == model_id

    def _load_estimate(self, model: str) -> float:
        prior = DEFAULT_SFX_LOAD_SECONDS if self.manager.adapter(model).kind == "sfx" else DEFAULT_LOAD_SECONDS
        return self.load_seconds.get(model, prior)

    def _remaining(self, job: Job, loaded_model: Optional[str]) -> float:
        """Estimated seconds of work left in one job (caller holds the lock)."""
        model = job.request.model.id
        if job.request.kind == "sfx":  # per clip, whatever its length
            left = len(job.request.clips) - (job.segments_done if job.status == "running" else 0)
            work = left * self.clip_seconds.get(model, DEFAULT_SFX_CLIP_SECONDS)
        else:
            work = job.est_seconds * self.rtf.get(model, DEFAULT_RTF)
            if job.status == "running" and job.segments_total:
                work *= 1 - job.segments_done / job.segments_total
        if job.status == "running" and loaded_model != model:  # still loading
            work += self._load_estimate(model)
        return work

    def _estimate(self, job: Job) -> Optional[float]:
        """Seconds until `job` finishes: the running job, the jobs ahead of it and its own work, plus a
        model load wherever the model changes (caller holds the lock)."""
        if job.status not in ("queued", "running"):
            return None
        loaded = self.manager.loaded_model
        total = 0.0
        if job.status == "queued":
            if self.running is not None:
                total += self._remaining(self.running, loaded)
                loaded = self.running.request.model.id
            for j in self.pending:
                if j.request.model.id != loaded:
                    total += self._load_estimate(j.request.model.id)
                    loaded = j.request.model.id
                total += self._remaining(j, loaded)
                if j is job:
                    break
        else:
            total = self._remaining(job, loaded)
        return round(total, 1)

    def estimates(self) -> dict[str, Any]:
        """Per model: speech models give seconds of synthesis per second of speech (rtf), sound-effect
        models seconds per clip; both give the load time (for sound effects, including compilation)."""
        with self.cond:
            out = {}
            for m, a in self.manager.adapters.items():
                load = {"load_seconds": round(self._load_estimate(m), 1), "load_measured": m in self.load_seconds}
                if a.kind == "sfx":
                    out[m] = {"kind": "sfx", "clip_seconds": round(self.clip_seconds.get(m, DEFAULT_SFX_CLIP_SECONDS), 1),
                              "clip_measured": m in self.clip_seconds, **load}
                else:
                    out[m] = {"rtf": round(self.rtf.get(m, DEFAULT_RTF), 3), "rtf_measured": m in self.rtf, **load}
            return out

    def snapshot(self, job: Job) -> dict[str, Any]:
        """Consistent view of a job (taken under the scheduler lock)."""
        with self.cond:
            req = job.request
            if req.kind == "sfx":
                d = {"id": job.id, "kind": "sfx", "status": job.status, "model": req.model.id,
                     "format": req.response_format, "created": job.created, "started": job.started,
                     "finished": job.finished,
                     "progress": {"clips_done": job.segments_done, "clips_total": job.segments_total},
                     "estimated_remaining_seconds": self._estimate(job)}
                if not req.single:
                    d["clips_total"] = len(req.clips)
            else:
                d = {
                    "id": job.id, "kind": "tts", "status": job.status, "model": req.model.id,
                    "voice": req.voice.name if req.voice else None,
                    "format": req.response_format,
                    "created": job.created, "started": job.started, "finished": job.finished,
                    "progress": {"segments_done": job.segments_done, "segments_total": job.segments_total},
                    "estimated_remaining_seconds": self._estimate(job),
                }
                if req.clips is not None:
                    d["clips_total"] = len(req.clips)
            if job.cancel_requested:
                d["cancel_requested"] = True
            if job.status == "queued":
                d["queue_position"] = next(i for i, j in enumerate(self.pending, 1) if j is job)
            if job.status == "succeeded":
                d["result"] = dict(job.meta)
            if job.error is not None:
                d["error"] = dict(job.error)
            return d

    def outcome(self, job: Job, clip: Optional[str] = None
                ) -> tuple[str, Optional[dict[str, Any]], int, Optional[bytes], dict[str, Any]]:
        """(status, error, error_http_status, audio, meta) read atomically; `clip` picks one clip's audio."""
        with self.cond:
            audio = job.audio if clip is None else (job.clip_audio or {}).get(clip)
            return job.status, job.error, job.error_http_status, audio, dict(job.meta)

    def stats(self) -> dict[str, Any]:
        with self.cond:
            return {"queue_length": len(self.pending),
                    "running_job": self.running.id if self.running else None}

    def _held_bytes(self) -> int:
        """RAM used by finished audio waiting to be fetched. Caller holds the lock."""
        return sum(len(j.audio or b"") + sum(map(len, (j.clip_audio or {}).values())) for j in self.jobs.values())

    def _purge(self) -> None:
        """Drop finished jobs (and their audio) older than the TTL. Caller holds the lock."""
        cutoff = time.time() - self.cfg.job_ttl_seconds
        for jid in [j.id for j in self.jobs.values() if j.finished and j.finished < cutoff]:
            job = self.jobs.pop(jid)
            if job.key is not None:
                self.keys.pop((job.request.kind, job.key), None)

    @staticmethod
    def _observe(table: dict[str, float], model: str, value: float) -> None:
        """Fold a measurement into a per-model moving average (caller holds the lock)."""
        old = table.get(model)
        table[model] = value if old is None else (1 - EWMA_WEIGHT) * old + EWMA_WEIGHT * value

    def _worker(self) -> None:
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.pending or self._stop, timeout=1.0)
                if self._stop:
                    return
                self._purge()
                if not self.pending:
                    # Nothing running (single worker) and the queue is empty; submit() is blocked on
                    # the lock while we decide and unload.
                    if (self.manager.current is not None
                            and time.monotonic() - self.last_activity >= self.cfg.idle_unload_seconds):
                        log.info("idle for %.0fs; unloading", time.monotonic() - self.last_activity)
                        try:
                            self.manager.unload()
                        except TTSError as e:  # retried after another idle period
                            log.error("idle unload failed: %s", e.message)
                            self.last_activity = time.monotonic()
                    continue
                job = self.pending.popleft()
                job.status, job.started = "running", time.time()
                self.running = job
            self._run(job)
            job = None  # drop the reference so TTL purging can free the audio
            self.last_activity = time.monotonic()
            with self.cond:
                idle = not self.pending
            if idle:  # a request arriving now waits only for this (milliseconds)
                try:  # maintenance only: whatever it raises must not end the GPU worker thread
                    self.manager.release_cache()
                except Exception:  # noqa: BLE001
                    log.exception("releasing cached GPU memory failed")

    def _run(self, job: Job) -> None:
        req = job.request
        meta: dict[str, Any] = {}
        audio: Optional[bytes] = None
        clip_audio: Optional[dict[str, bytes]] = None
        size = 0
        error: Optional[TTSError] = None
        try:
            adapter = self.manager.acquire(req.model.id)

            def progress(done: int, total: int) -> None:
                with self.cond:
                    job.segments_done, job.segments_total = done, total

            # The first job after a load runs a slow warm-up (seen: 25 s for a 5 s segment), so it
            # measures the load time but not the speed.
            warm = self.manager.last_load_seconds is None
            if not warm:
                with self.cond:
                    self._observe(self.load_seconds, req.model.id, self.manager.last_load_seconds)

            if req.kind == "sfx":
                audio, clip_audio, size, meta = self._effects(job, adapter, progress, warm)
            else:
                audio, clip_audio, size, meta = self._speech(job, adapter, progress, warm)
        except TTSError as e:
            error = TTSError(e.code, e.message, e.http_status, **e.details)
            log.warning("job %s failed: %s %s", job.id, e.code, e.message)
        except Exception as e:  # noqa: BLE001 - report any worker failure to the client
            log.exception("job %s crashed", job.id)
            seg, clip = getattr(e, "tts_segment", None), getattr(e, "tts_clip", None)
            where = ({} if seg is None else {"segment": seg}) | ({} if clip is None else {"clip": clip})
            at = (f" (clip '{clip}')" if clip is not None else "") if seg is None else (
                f" (segment {seg})" if clip is None else f" (clip '{clip}' segment {seg})")
            if type(e).__name__ == "OutOfMemoryError":
                error = TTSError("gpu_out_of_memory", f"GPU out of memory{at}: {e}", 500, **where)
            else:
                error = TTSError("internal_error", f"{type(e).__name__}{at}: {e}", 500, **where)
        if (error is not None and error.code == "gpu_out_of_memory"
                and getattr(self.manager.adapter(req.model.id), "uses_torch", False)):  # else: another process
            import torch
            torch.cuda.empty_cache()
        with self.cond:
            job.finished = time.time()
            # A cancel accepted while the job ran (DELETE answered 202) wins however the job ended: it
            # may have arrived after the last check in the pipeline (e.g. while the audio was encoded).
            # Decided under the lock cancel() takes, so no cancel can land between this and the status.
            if job.cancel_requested and (error is None or error.code != "cancelled"):
                if error is not None:
                    log.info("job %s: cancelled; dropping its error %s", job.id, error.code)
                error = Cancelled()
            if error is None and self._held_bytes() + size > self.cfg.max_result_bytes:
                error = TTSError("results_full", f"The result ({size} bytes) does not fit in max_result_bytes "
                                 f"({self.cfg.max_result_bytes}) next to unexpired results; retry later.", 503,
                                 held_bytes=self._held_bytes(), result_bytes=size)
            if error is None:
                job.audio, job.clip_audio, job.meta, job.status = audio, clip_audio, meta, "succeeded"
            else:
                job.error, job.error_http_status, job.status = error.to_dict(), error.http_status, "failed"
            self.running = None
        job.done.set()

    def _speech(self, job: Job, adapter, progress, warm: bool):
        req = job.request
        audio: Optional[bytes] = None
        clip_audio: Optional[dict[str, bytes]] = None
        t = time.perf_counter()
        res = synthesize(adapter, req, self.cfg.segmenting, progress, cancelled=lambda: job.cancel_requested)
        elapsed = time.perf_counter() - t
        if warm and job.est_seconds >= 1.0:
            with self.cond:
                self._observe(self.rtf, req.model.id, elapsed / job.est_seconds)
        if res.clips is not None:
            clip_audio, clips, duration = {}, [], 0.0
            for c in res.clips:
                info: dict[str, Any] = {"id": c.id, "segments": c.segments}
                if c.error is not None:
                    clips.append(info | {"status": "failed", "error": c.error})
                    continue
                data = encode(c.audio, res.sample_rate, req.response_format)
                clip_audio[c.id] = data
                seconds = c.audio.shape[1] / res.sample_rate
                duration += seconds
                clips.append(info | {"status": "succeeded", "duration": round(seconds, 3), "bytes": len(data),
                                     "sha256": hashlib.sha256(data).hexdigest(), "warnings": c.warnings,
                                     "timeline": c.timeline})
            size = sum(map(len, clip_audio.values()))
        else:
            audio = encode(res.audio, res.sample_rate, req.response_format)
            size, duration = len(audio), res.duration
        meta = {
            "duration": round(duration, 3), "sample_rate": res.sample_rate,
            "channels": int(res.audio.shape[0]), "format": req.response_format,
            "content_type": FORMATS[req.response_format], "bytes": size,
            "model": req.model.id, "voice": req.voice.name if req.voice else None,
            "language": req.language, "segments": res.segments, "retries": res.retries,
            "splits": res.splits, "batch_size": res.batch_size, "synthesis_seconds": round(elapsed, 2),
            "rtf": round(elapsed / duration, 3) if duration else None,
            "warnings": res.warnings,
        }
        if res.clips is not None:
            meta["clips"] = clips
        else:
            meta["timeline"] = res.timeline
        log.info("job %s done: %.1fs audio in %.1fs (%d segments, %d retries, %d splits)",
                 job.id, duration, elapsed, res.segments, res.retries, res.splits)
        return audio, clip_audio, size, meta

    def _effects(self, job: Job, adapter, progress, warm: bool):
        """A sound-effect job: one generation per clip; a clip error fails only that clip."""
        req = job.request
        measured = [warm]  # the first clip after a load may still compile or record graphs: not measured

        def clip_time(seconds: float) -> None:
            if measured[0]:
                with self.cond:
                    self._observe(self.clip_seconds, req.model.id, seconds)
            measured[0] = True

        t = time.perf_counter()
        res = generate_effects(adapter, req, progress, cancelled=lambda: job.cancel_requested, clip_time=clip_time)
        elapsed = time.perf_counter() - t
        audio: Optional[bytes] = None
        clip_audio: Optional[dict[str, bytes]] = None
        clips, duration, size = [], 0.0, 0
        for c in res.clips:
            info: dict[str, Any] = {"id": c.id, "seconds_requested": c.seconds, "seed": c.seed}
            if c.error is not None:
                clips.append(info | {"status": "failed", "error": c.error})
                continue
            data = encode(c.audio, res.sample_rate, req.response_format)
            seconds = c.audio.shape[1] / res.sample_rate
            duration += seconds
            size += len(data)
            if req.single:
                audio = data
            else:
                clip_audio = (clip_audio or {}) | {c.id: data}
            clips.append(info | {"status": "succeeded", "duration": round(seconds, 3), "bytes": len(data),
                                 "sha256": hashlib.sha256(data).hexdigest(),
                                 "generation_seconds": round(c.generation_seconds, 2)})
        meta = {
            "kind": "sfx", "duration": round(duration, 3), "sample_rate": res.sample_rate,
            "channels": res.channels, "format": req.response_format,
            "content_type": FORMATS[req.response_format], "bytes": size, "model": req.model.id,
            "synthesis_seconds": round(elapsed, 2), "warnings": res.warnings,
        }
        if req.single:
            meta |= {k: clips[0][k] for k in ("seconds_requested", "seed", "generation_seconds")}
        else:
            meta["clips"] = clips
        log.info("job %s done: %d/%d effect(s), %.1fs audio in %.1fs", job.id,
                 sum(c["status"] == "succeeded" for c in clips), len(clips), duration, elapsed)
        return audio, clip_audio, size, meta
