"""Model management and the long-text synthesis pipeline. Runs on the single GPU worker thread."""
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Optional

import numpy as np

from local_tts.adapters import adapter_class
from local_tts.adapters.base import Adapter, ModelAdapter, SegmentAudio, SoundEffectAdapter
from local_tts.audio import silence, trim_silence
from local_tts.config import ModelEntry, Registry, SegmentingConfig, VoiceEntry
from local_tts.errors import TTSError
from local_tts.text import Segment, estimate_seconds, split_finer, split_text

log = logging.getLogger(__name__)

# A segment shorter than this fraction of its estimate (minus slack) is treated as dropped speech.
MIN_DURATION_RATIO = 0.3
# Below this fraction a sentence was probably skipped (seen: 0.66x for a dropped English sentence;
# normal speech was >= 0.75x over 129 logged segments): retry, and if every attempt stays short keep
# the longest one with a warning instead of failing.
SUSPECT_DURATION_RATIO = 0.7
# A segment longer than this multiple of its estimate (plus slack) is treated as run-on output (the
# model "talking" past the end of the text). A defensive check: not observed so far. Calibrated on
# 68 real segments: normal speech is 1.0-1.1x (English) to ~1.5x (Chinese), at most 2.14x.
MAX_DURATION_RATIO = 2.2
MAX_DURATION_SLACK = 3.0
# A segment reused as the speaker reference for later segments must be at least this long.
MIN_REFERENCE_SECONDS = 3.0


class ModelManager:
    """Holds at most one loaded model (speech or sound effects); load/unload are serialized by a lock.
    A model that cannot be unloaded stays current, so no other model loads beside it."""

    def __init__(self, registry: Registry):
        self.registry = registry
        self.adapters: dict[str, ModelAdapter] = {
            m.id: adapter_class(m.adapter)(m) for m in registry.models.values()
        }
        override = getattr(registry, "batch_size_override", None)
        for a in self.adapters.values():
            kind = getattr(a.entry, "kind", "tts")
            if (kind == "sfx") != isinstance(a, SoundEffectAdapter):
                raise ValueError(f"model '{a.entry.id}': kind '{kind}' does not match adapter '{a.entry.adapter}'")
            batches = getattr(a, "supports_batch", False)
            if override is not None and kind == "tts" and batches:  # LOCAL_TTS_BATCH_SIZE
                a.entry.options["batch_size"] = override
            size = int(a.entry.options.get("batch_size", 1))
            if size > 1 and not batches:
                raise ValueError(f"model '{a.entry.id}': batch_size is {size}, but adapter '{a.entry.adapter}' "
                                 "cannot generate in batches; set batch_size: 1")
        self.current: Optional[ModelAdapter] = None
        self.lock = threading.Lock()
        # Wall-clock seconds of the most recent acquire() that actually loaded a model (else None).
        self.last_load_seconds: Optional[float] = None

    def adapter(self, model_id: str) -> ModelAdapter:
        return self.adapters[model_id]

    def _release_current(self, reason: str) -> None:
        """Unload the current model (caller holds the lock). If that fails it stays current, and the error
        says no other model will load until it is released."""
        cur = self.current
        model_id = cur.entry.id
        log.info("unloading %s%s", model_id, reason)
        error = None
        try:
            cur.unload()
        except Exception as e:  # noqa: BLE001 - reported as model_unload_failed
            log.exception("unloading %s failed", model_id)
            error = TTSError("model_unload_failed", f"Could not unload model '{model_id}': {type(e).__name__}: {e}. "
                             "No other model is loaded until it is released (the next job or "
                             "POST /v1/models/unload tries again).", 500, model=model_id)
        if error is not None:
            raise error
        self.current = None

    def acquire(self, model_id: str) -> ModelAdapter:
        with self.lock:
            target = self.adapters[model_id]
            self.last_load_seconds = None
            if self.current is target and target.loaded:
                return target
            if self.current is not None:
                # One GPU is not guaranteed to hold two models: unload before switching (or clean up
                # a model whose worker died before loading it again).
                self._release_current(f" before loading {model_id}")
            t = time.perf_counter()
            log.info("loading %s", model_id)
            error = None
            try:
                target.load()
            except TTSError as e:  # an adapter's own diagnosis (e.g. what to install) keeps its code
                log.warning("loading %s failed: %s %s", model_id, e.code, e.message)
                error = TTSError(e.code, f"Failed to load model '{model_id}': {e.message}", e.http_status, **e.details)
            except Exception as e:  # noqa: BLE001 - any load failure is reported as model_load_failed
                log.exception("loading %s failed", model_id)
                error = TTSError("model_load_failed", f"Failed to load model '{model_id}': "
                                 f"{type(e).__name__}: {e}", 500)
            if error is not None:
                # Raised outside the except block so no traceback (and no partially loaded GPU
                # tensor referenced from its frames) stays attached to the error.
                self.current = target
                try:
                    self._release_current(" after a failed load")
                except TTSError as e:
                    error.message += f" {e.message}"  # target stays current: nothing else loads beside it
                    error.details["unload_error"] = e.message
                raise error
            self.last_load_seconds = time.perf_counter() - t
            log.info("loaded %s in %.1fs", model_id, self.last_load_seconds)
            self.current = target
            return target

    def unload(self) -> Optional[str]:
        with self.lock:
            if self.current is None:
                return None
            model_id = self.current.entry.id
            self._release_current("")
            log.info("unloaded %s", model_id)
            return model_id

    def release_cache(self) -> None:
        """Return cached-but-unused GPU memory (the loaded model stays). Worker thread only."""
        with self.lock:
            if self.current is not None:
                self.current.release_cache()

    @property
    def loaded_model(self) -> Optional[str]:
        cur = self.current
        return cur.entry.id if cur is not None and cur.loaded else None


@dataclass
class SynthesisRequest:
    kind: ClassVar[str] = "tts"
    model: ModelEntry
    voice: Optional[VoiceEntry]
    text: str
    response_format: str = "wav"
    language: Optional[str] = None  # normalized code
    seed: Optional[int] = None
    # A clips job: (clip id, text) pairs, each synthesized to its own audio in one pass (segments of
    # different clips share batches and, without a voice, one reference). `text` then joins them.
    clips: Optional[list[tuple[str, str]]] = None


# Errors that fail one clip of a clips job; every other error fails the whole job.
CLIP_ERRORS = ("segment_failed", "segment_truncated")


@dataclass
class ClipResult:
    id: str
    audio: Optional[np.ndarray]  # None when the clip failed
    segments: int
    timeline: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: Optional[dict[str, Any]] = None


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    segments: int
    retries: int = 0
    splits: int = 0
    warnings: list[str] = field(default_factory=list)
    # The largest batch actually generated (1 = no batching, e.g. a single segment or out of memory at once).
    batch_size: int = 1
    # One entry per top-level segment: {"index", "paragraph", "start", "end", "text"} (seconds).
    timeline: list[dict[str, Any]] = field(default_factory=list)
    # A clips job: one result per clip (then `audio` is empty and `warnings` are job-level).
    clips: Optional[list[ClipResult]] = None

    @property
    def duration(self) -> float:
        return self.audio.shape[1] / self.sample_rate


class Cancelled(TTSError):
    def __init__(self):
        super().__init__("cancelled", "The job was cancelled.", 409)


class _Synthesis:
    """Slots are two-element lists [audio, segment index or None for silence], so an early piece can
    be replaced in place and the timeline can be computed from the final concatenation."""

    def __init__(self, adapter: Adapter, req: SynthesisRequest, cfg: SegmentingConfig,
                 progress: Optional[Callable[[int, int], None]], cancelled: Optional[Callable[[], bool]] = None):
        self.adapter, self.req, self.cfg, self.progress = adapter, req, cfg, progress
        self.cancelled = cancelled
        self.retries = 0
        self.splits = 0
        self.warnings: list[tuple[list, str]] = []  # (slot, warning): dropped if the slot is re-rendered
        self.sample_rate = 0
        self.channels = 2
        self.reference: Any = None
        # Without a voice, the first good piece (>= MIN_REFERENCE_SECONDS) becomes the reference.
        self.follow_first = False
        # Shorter pieces rendered before that (e.g. a title) are re-rendered with the reference once it
        # exists, so the whole result keeps one voice: (slot, text, seg_index, depth, seed).
        self.early: list[tuple[list, str, int, int, Optional[int]]] = []
        # Batching: the first attempts of up to `batch_size` upcoming top-level segments are generated in
        # one call once the reference voice is fixed; each result is then checked (and retried or split)
        # by _render exactly like a single generation. index -> first attempt.
        self.batch_size = max(1, int(adapter.entry.options.get("batch_size", 1)))
        self.prefetched: dict[int, SegmentAudio] = {}
        self.largest_batch = 1  # reported: the largest batch actually generated
        # Clips job: the clip being rendered, and the clip each accepted slot belongs to (by id(slot)).
        self.clip: Optional[int] = None
        self.slot_clip: dict[int, int] = {}

    def _label(self, seg_index: int) -> str:
        if self.clip is None:
            return f"segment {seg_index}"
        return f"clip '{self.req.clips[self.clip][0]}' segment {seg_index}"

    def _budget(self, text: str) -> int:
        est = estimate_seconds(text)
        frames = math.ceil((est * 2.5 + 10) * self.adapter.frames_per_second)
        # At least 10 s, but never above the configured hard cap.
        floor = math.ceil(10 * self.adapter.frames_per_second)
        return min(int(self.adapter.entry.options.get("max_new_tokens", 4096)), max(floor, frames))

    def _between(self, prev: Segment) -> float:
        """Silence after segment `prev` and before the next one (that one's lead silence excluded)."""
        if prev.pause_after:  # cut at a [pause] marker: exactly the pause
            return prev.trail_silence
        gap = self.cfg.paragraph_gap_seconds if prev.paragraph_end else self.cfg.segment_gap_seconds
        return prev.trail_silence + gap

    def _split(self, text: str) -> list[Segment]:
        return split_text(text, self.cfg.max_segment_seconds,
                          pause_boundaries=not getattr(self.adapter, "inline_pause", True))

    def _silence(self, seconds: float) -> np.ndarray:
        return silence(self.channels, self.sample_rate, seconds)

    def _check_cancel(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise Cancelled()

    def _prefetch(self, segments: list[Segment], i: int, seed: Optional[int]) -> None:
        """Generate the first attempts of segments i, i+1, ... (up to batch_size) in one call."""
        if self.batch_size < 2 or i in self.prefetched:
            return
        if self.follow_first and self.reference is None:
            return  # the reference voice is not known yet: these pieces must be rendered one by one
        idx = list(range(i, min(i + self.batch_size, len(segments))))
        if len(idx) < 2:
            return
        texts = [segments[j].text for j in idx]
        self._check_cancel()
        oom = False
        try:
            results = self.adapter.generate_batch(
                texts, language=self.req.language, reference=self.reference,
                max_frames=[self._budget(t) for t in texts], seed=None if seed is None else seed + 1000 * (i + 1))
        except Exception as e:
            if type(e).__name__ != "OutOfMemoryError":
                if not isinstance(e, TTSError) and not hasattr(e, "tts_segment"):
                    e.tts_segment = idx[0]
                raise
            oom = True
        if oom:  # handled outside the except block, so no traceback keeps the batch's tensors alive
            log.warning("a batch of %d segments ran out of GPU memory; generating one segment at a time "
                        "for the rest of this job", len(idx))
            self.batch_size = 1
            self.adapter.release_cache()
            return
        self._check_cancel()
        log.info("segments %d-%d: first attempts generated as one batch", idx[0], idx[-1])
        self.prefetched.update(zip(idx, results))
        self.largest_batch = max(self.largest_batch, len(idx))

    def _sequence(self, segments: list[Segment], seg_index: Optional[int], depth: int,
                  seed: Optional[int]) -> list[list[np.ndarray]]:
        """Render segments in order with gaps; edge [pause] silences are kept. `seg_index` is the
        top-level segment being re-split (None at the top level, where each segment is its own).
        Returns one-element slots (concatenated by run()), so an early piece can be replaced later."""
        out: list[list[np.ndarray]] = []
        if seg_index is None and self.progress:  # the total is known before the first (slow) generation
            self.progress(0, len(segments))
        for i, seg in enumerate(segments):
            index = i if seg_index is None else seg_index
            s = None if seed is None else seed + (1000 if seg_index is None else 100) * (i + 1)
            first = None
            if seg_index is None:
                self._prefetch(segments, i, seed)
                first = self.prefetched.pop(i, None)
            slots = self._render(seg.text, index, depth, s, first)
            gap = seg.lead_silence
            if i > 0:
                gap += self._between(segments[i - 1])
            if gap > 0:
                out.append([self._silence(gap), None])
            out.extend(slots)
            if seg_index is None and self.progress:
                self.progress(i + 1, len(segments))
        if segments[-1].trail_silence > 0:
            out.append([self._silence(segments[-1].trail_silence), None])
        return out

    def _render(self, text: str, seg_index: int, depth: int, seed: Optional[int],
                first: Optional[SegmentAudio] = None) -> list[list[np.ndarray]]:
        """Generate one piece of text; on truncation split it and render the halves. `first` is an
        attempt already generated in a batch, used as attempt 0."""
        est = estimate_seconds(text)
        last_problem = ""
        best = None  # (dur, audio, reference): the longest suspiciously short attempt
        for attempt in range(self.cfg.max_retries + 1):
            s = None if seed is None else seed + attempt
            if attempt == 0 and first is not None:
                self._check_cancel()  # a batch may hold results for segments after the cancel
                r = first
            else:
                self._check_cancel()
                try:
                    r = self.adapter.generate(text, language=self.req.language, reference=self.reference,
                                              max_frames=self._budget(text), seed=s)
                except Exception as e:
                    if not isinstance(e, TTSError) and not hasattr(e, "tts_segment"):
                        e.tts_segment = seg_index  # the scheduler reports which segment crashed (e.g. OOM)
                    raise
                self._check_cancel()  # do not spend more work (or report success) after a cancel
            self.sample_rate, self.channels = r.sample_rate, r.audio.shape[0] or 2
            if r.truncated:
                parts = split_finer(text)
                if depth >= self.cfg.max_split_depth or len(parts) < 2:
                    raise TTSError("segment_truncated",
                                   f"Segment {seg_index} still truncated after splitting {depth} time(s).",
                                   500, segment=seg_index, text=text)
                log.warning("segment %d truncated at %d frames; splitting into %d parts",
                            seg_index, r.frames, len(parts))
                self.splits += 1
                return self._sequence(parts, seg_index, depth + 1, seed)
            audio = trim_silence(r.audio, r.sample_rate)
            dur = audio.shape[1] / r.sample_rate
            log.info("segment %d attempt %d: %.1fs audio for ~%.1fs estimate (%d chars)",
                     seg_index, attempt, dur, est, len(text))
            if audio.shape[1] == 0 or (est > 2 and dur < MIN_DURATION_RATIO * est - 0.5):
                last_problem = f"got {dur:.1f}s audio for ~{est:.1f}s of text"
            elif dur > MAX_DURATION_RATIO * est + MAX_DURATION_SLACK:
                last_problem = f"got {dur:.1f}s audio for ~{est:.1f}s of text (run-on output)"
            elif est > 2 and dur < SUSPECT_DURATION_RATIO * est:
                last_problem = f"got {dur:.1f}s audio for ~{est:.1f}s of text (a sentence may be missing)"
                if best is None or dur > best[0]:
                    best = (dur, audio, r.reference)
            else:
                return self._accept(audio, dur, r.reference, text, seg_index, depth, seed)
            if attempt < self.cfg.max_retries:
                log.warning("segment %d attempt %d: %s; retrying", seg_index, attempt, last_problem)
                self.retries += 1
            else:
                log.warning("segment %d attempt %d: %s", seg_index, attempt, last_problem)
        if best is not None:
            dur, audio, reference = best
            warning = (f"{self._label(seg_index)}: {dur:.1f}s of audio for ~{est:.1f}s of text after "
                       f"{self.cfg.max_retries} retries; a sentence may be missing from: {text}")
            log.warning(warning)
            slots = self._accept(audio, dur, reference, text, seg_index, depth, seed)
            self.warnings.append((slots[0], warning))
            return slots
        raise TTSError("segment_failed", f"Segment {seg_index} failed after {self.cfg.max_retries} retries: "
                       f"{last_problem}.", 500, segment=seg_index, text=text)

    def _accept(self, audio: np.ndarray, dur: float, reference: Any, text: str, seg_index: int, depth: int,
                seed: Optional[int]) -> list[list[np.ndarray]]:
        slot = [audio, seg_index]
        if self.clip is not None:
            self.slot_clip[id(slot)] = self.clip
        if self.follow_first and self.reference is None and reference is not None:
            if dur >= MIN_REFERENCE_SECONDS:
                self.reference = reference
            else:
                self.early.append((slot, text, seg_index, depth, seed))
        return [slot]

    def _set_reference(self) -> None:
        if self.req.voice:
            self.reference = self.adapter.voice_reference(self.req.voice)
        else:
            self.follow_first = self.cfg.unvoiced_consistency == "first_segment"

    def _rerender_early(self, failed: Optional[dict[int, dict]] = None) -> None:
        """Re-render the short pieces made before the reference voice existed. In a clips job
        (`failed` given) a clip error only fails that clip."""
        if self.reference is None:
            return
        for slot, text, seg_index, depth, seed in self.early:
            if failed is not None:
                self.clip = self.slot_clip[id(slot)]
                if self.clip in failed:
                    continue
            log.info("%s: re-rendering a short early piece with the reference voice", self._label(seg_index))
            try:
                fresh = self._render(text, seg_index, depth, seed)
            except TTSError as e:
                if failed is None or e.code not in CLIP_ERRORS:
                    raise
                failed[self.clip] = self._clip_error(e)
                continue
            except Exception as e:
                if failed is not None and hasattr(e, "tts_segment"):
                    e.tts_clip = self.req.clips[self.clip][0]
                raise
            slot[0] = np.concatenate([x[0] for x in fresh], axis=1)
            # the old take's warning no longer applies; the new take's warnings move to this slot
            self.warnings = [(slot if any(s is x for x in fresh) else s, w) for s, w in self.warnings
                             if s is not slot]

    def _clip_error(self, e: TTSError) -> dict[str, Any]:
        cid = self.req.clips[self.clip][0]
        log.warning("clip '%s' failed: %s %s", cid, e.code, e.message)
        return {**e.to_dict(), "message": f"Clip '{cid}': {e.message}", "clip": cid}

    def run(self) -> SynthesisResult:
        if self.req.clips is not None:
            return self.run_clips()
        segments = self._split(self.req.text)
        if not segments:
            raise TTSError("empty_input", "Input contains no speakable text.", 400)
        self._set_reference()
        slots = self._sequence(segments, None, 0, self.req.seed)
        self._rerender_early()
        audio = np.concatenate([x[0] for x in slots], axis=1)
        return SynthesisResult(audio=audio, sample_rate=self.sample_rate, segments=len(segments),
                               retries=self.retries, splits=self.splits, warnings=[w for _, w in self.warnings],
                               batch_size=self.largest_batch, timeline=self._timeline(segments, slots))

    def run_clips(self) -> SynthesisResult:
        """Every clip's segments in one ordered list, so batches cross clip boundaries and, without a
        voice, one reference serves all clips. Each clip gets its own audio, timeline and warnings;
        a segment that fails for good (CLIP_ERRORS) fails only its clip."""
        clips = self.req.clips
        per_clip: list[list[Segment]] = []
        flat: list[Segment] = []
        owner: list[tuple[int, int]] = []  # flat index -> (clip, segment index within the clip)
        for k, (cid, text) in enumerate(clips):
            segs = self._split(text)
            if not segs:
                raise TTSError("empty_input", f"Clip '{cid}' contains no speakable text.", 400, clip=cid)
            per_clip.append(segs)
            flat.extend(segs)
            owner.extend((k, j) for j in range(len(segs)))
        self._set_reference()
        if self.progress:
            self.progress(0, len(flat))
        out: list[list[list]] = [[] for _ in clips]
        failed: dict[int, dict[str, Any]] = {}
        seed = self.req.seed
        for i, seg in enumerate(flat):
            k, j = owner[i]
            self.clip = k
            if k not in failed:
                try:
                    self._prefetch(flat, i, seed)
                except Exception as e:
                    seg = getattr(e, "tts_segment", None)
                    if not isinstance(e, TTSError) and seg is not None:  # a flat index: name its clip
                        e.tts_clip, e.tts_segment = clips[owner[seg][0]][0], owner[seg][1]
                    raise
                first = self.prefetched.pop(i, None)
                try:
                    slots = self._render(seg.text, j, 0, None if seed is None else seed + 1000 * (i + 1), first)
                except TTSError as e:
                    if e.code not in CLIP_ERRORS:
                        raise
                    failed[k] = self._clip_error(e)
                except Exception as e:
                    if hasattr(e, "tts_segment"):  # the scheduler reports where it crashed
                        e.tts_clip = clips[k][0]
                    raise
                else:
                    segs = per_clip[k]
                    gap = seg.lead_silence
                    if j > 0:
                        gap += self._between(segs[j - 1])
                    if gap > 0:
                        out[k].append([self._silence(gap), None])
                    out[k].extend(slots)
                    if j == len(segs) - 1 and seg.trail_silence > 0:
                        out[k].append([self._silence(seg.trail_silence), None])
            else:
                self.prefetched.pop(i, None)
            if self.progress:
                self.progress(i + 1, len(flat))
        self._rerender_early(failed)
        self.clip = None
        if len(failed) == len(clips):
            first = failed[0]
            raise TTSError(first["code"], f"All {len(clips)} clips failed; first: {first['message']}", 500,
                           clips=[failed[k] for k in sorted(failed)])
        results = []
        for k, (cid, _) in enumerate(clips):
            if k in failed:
                results.append(ClipResult(cid, None, len(per_clip[k]), error=failed[k]))
                continue
            results.append(ClipResult(
                cid, np.concatenate([x[0] for x in out[k]], axis=1), len(per_clip[k]),
                timeline=self._timeline(per_clip[k], out[k]),
                warnings=[w for slot, w in self.warnings if self.slot_clip.get(id(slot)) == k]))
        warnings = []
        if self.follow_first and self.reference is None and len(clips) > 1:
            warnings.append(f"No segment was at least {MIN_REFERENCE_SECONDS:.0f}s long, so the clips may not share "
                            "one voice; pass a voice to keep one narrator.")
        return SynthesisResult(audio=np.zeros((self.channels, 0), np.float32), sample_rate=self.sample_rate,
                               segments=len(flat), retries=self.retries, splits=self.splits, warnings=warnings,
                               batch_size=self.largest_batch, clips=results)

    def _timeline(self, segments: list[Segment], slots: list[list]) -> list[dict[str, Any]]:
        """Where each top-level segment's speech starts and ends in the final audio (gaps excluded)."""
        spans: dict[int, list[float]] = {}
        pos = 0
        for audio, index in slots:
            end = pos + audio.shape[1]
            if index is not None:
                span = spans.setdefault(index, [pos, end])
                span[1] = end
            pos = end
        out, paragraph = [], 0
        for i, seg in enumerate(segments):
            start, end = spans.get(i, (pos, pos))
            out.append({"index": i, "paragraph": paragraph, "start": round(start / self.sample_rate, 3),
                        "end": round(end / self.sample_rate, 3), "text": seg.text})
            if seg.paragraph_end:
                paragraph += 1
        return out


def synthesize(adapter: Adapter, req: SynthesisRequest, cfg: SegmentingConfig,
               progress: Optional[Callable[[int, int], None]] = None,
               cancelled: Optional[Callable[[], bool]] = None) -> SynthesisResult:
    """`cancelled` is checked before every generation attempt; when it returns True, Cancelled is raised."""
    return _Synthesis(adapter, req, cfg, progress, cancelled).run()
