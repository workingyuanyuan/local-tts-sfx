"""HTTP client for tts-server, shared by the `tts` CLI and the `tts-mcp` server.

The server only returns audio; this module writes it to the caller's path:
- paths must be absolute; Windows paths (C:\\..., \\\\wsl$\\...) are converted with `wslpath` (WSL only)
- an existing target is an error unless overwrite=True
- no path -> ~/.local/share/local-tts/output/<timestamp>.<format>
- the format follows the file extension (.wav/.flac/.mp3) unless given explicitly

The client is async: every request runs under asyncio.timeout(), which cancels it while waiting on
the network (connect, headers, body) and closes the connection. Cancellation is cooperative: CPU work
between awaits (decoding a gzip body a server sends despite `Accept-Encoding: identity`, the local
file write) is not interrupted; tts-server does not compress, so only the write remains (ms). Waiting is bounded by a Deadline shared
by all requests of one call, so a caller (e.g. an MCP tool call) gets an answer — with the job id —
before its own timeout.
"""
import asyncio
import hashlib
import math
import os
import re
import subprocess
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

import httpx

DEFAULT_URL = os.environ.get("LOCAL_TTS_URL", "http://127.0.0.1:8765")
OUTPUT_DIR = Path(os.environ.get("LOCAL_TTS_OUTPUT_DIR", Path.home() / ".local/share/local-tts/output")).expanduser()
FORMATS = ("wav", "flac", "mp3")
# mkstemp files are 0600; give written audio the normal permissions (0666 minus umask) instead.
_UMASK = os.umask(0)
os.umask(_UMASK)
WINDOWS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
# Per-request wall-clock limits: polls are short; the audio download happens once, after completion.
POLL_TIMEOUT = 10.0
DOWNLOAD_TIMEOUT = 30.0
# Grace after a call's deadline shared by its requests (see Deadline.request_timeout).
MIN_REQUEST_SECONDS = 0.5
# A submission whose response was lost is retried (same Idempotency-Key) this many times in all.
SUBMIT_ATTEMPTS = 3
# The server may hold one status request this long (long poll; its limit is 30 s): it answers as soon
# as the job finishes or its progress changes, so waiting needs no fixed polling interval.
LONG_POLL = 20.0
# Largest reference recording register_voice uploads (the server's limit).
MAX_VOICE_UPLOAD = 16 * 2**20
# Clip ids name the files of a clips job (<output_dir>/<id>.<format>); the server checks the same rule.
CLIP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

EXISTS_HINT = "set overwrite (MCP: overwrite=true, CLI: --overwrite) to replace it"

# The MCP tools that submit / fetch each kind of job: (kind, clips) -> (generate tool, get tool).
MCP_TOOLS = {("tts", False): ("generate_speech", "get_speech_job"),
             ("tts", True): ("generate_speech_clips", "get_speech_clips"),
             ("sfx", False): ("generate_sound_effect", "get_sound_effect_job"),
             ("sfx", True): ("generate_sound_effect_clips", "get_sound_effect_clips")}


def job_kind(job: dict) -> str:
    """"tts" (speech) or "sfx" (sound effects) for a job snapshot or result."""
    return job.get("kind") or (job.get("result") or {}).get("kind") or "tts"


class ClientError(Exception):
    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.details}


def as_client_error(e: Exception) -> ClientError:
    """Map expected local failures (I/O, bad text encoding) to structured errors."""
    if isinstance(e, ClientError):
        return e
    if isinstance(e, OSError):
        return ClientError("io_error", f"{type(e).__name__}: {e}", errno=e.errno, file=e.filename)
    if isinstance(e, UnicodeError):
        return ClientError("invalid_input", f"Text is not valid UTF-8 ({e}).")
    return ClientError("internal_error", f"{type(e).__name__}: {e}")


def resumable(err: ClientError) -> bool:
    """Can waiting on the job again help? Not for a failed job or one the service no longer knows."""
    return err.details.get("job_status") != "failed" and err.code != "unknown_job"


class Deadline:
    """Shared time budget for one call (None = unlimited)."""

    def __init__(self, seconds: Optional[float]):
        self.end = None if seconds is None else time.monotonic() + max(0.0, seconds)

    def remaining(self) -> Optional[float]:
        return None if self.end is None else max(0.0, self.end - time.monotonic())

    def expired(self) -> bool:
        return self.end is not None and time.monotonic() >= self.end

    def request_timeout(self, cap: float) -> float:
        """Timeout for the next request: capped, and ending by the deadline plus MIN_REQUEST_SECONDS
        of grace, so a request that must be made (the submission with wait_seconds=0) can still
        complete. All requests of a call share that grace: the call's network waits end at most
        MIN_REQUEST_SECONDS after its deadline (plus the audio download of a finished job)."""
        if self.end is None:
            return cap
        return max(0.01, min(cap, self.end + MIN_REQUEST_SECONDS - time.monotonic()))


def _from_windows(path: str) -> str:
    """A Windows path (C:\\..., \\\\wsl$\\...) as a Linux path, via wslpath (WSL only)."""
    try:
        proc = subprocess.run(["wslpath", "-u", path], capture_output=True, text=True)
    except FileNotFoundError:  # not WSL: there is no Windows filesystem to map to
        raise ClientError("invalid_path", f"Windows path '{path}' is only supported under WSL "
                          "(wslpath not found); give a Linux absolute path.") from None
    if proc.returncode != 0:
        raise ClientError("invalid_path", f"Cannot convert Windows path '{path}': {proc.stderr.strip()}")
    return proc.stdout.strip()


def resolve_input_path(path: str) -> Path:
    """An existing local file named by an absolute (or Windows) path."""
    if WINDOWS_PATH_RE.match(path):
        path = _from_windows(path)
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise ClientError("invalid_path", f"The path must be absolute, got '{path}'.")
    if not p.is_file():
        raise ClientError("invalid_path", f"'{p}' is not an existing file.", path=str(p))
    return p


def resolve_output_path(path: Optional[str], fmt: Optional[str]) -> tuple[Path, str]:
    """Return (absolute path, format). Raises ClientError for unusable paths."""
    if fmt is not None and fmt not in FORMATS:
        raise ClientError("unsupported_format", f"Unsupported format '{fmt}'.", available=list(FORMATS))
    if not path:
        if not OUTPUT_DIR.is_absolute():
            raise ClientError("invalid_path", f"LOCAL_TTS_OUTPUT_DIR must be absolute, got '{OUTPUT_DIR}'.")
        fmt = fmt or "wav"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        return OUTPUT_DIR / f"{stamp}.{fmt}", fmt
    if WINDOWS_PATH_RE.match(path):
        path = _from_windows(path)
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise ClientError("invalid_path", f"output_path must be absolute, got '{path}'.")
    if path.endswith(("/", "\\")) or p.name in ("", ".", ".."):
        raise ClientError("invalid_path", f"output_path must name a file, got '{path}'.")
    ext = p.suffix.lower().lstrip(".")
    if ext in FORMATS:
        if fmt is not None and fmt != ext:
            raise ClientError("format_mismatch", f"format '{fmt}' does not match extension '.{ext}'.")
        fmt = ext
    elif ext:
        raise ClientError("unsupported_format", f"Unsupported extension '.{ext}'; use .wav, .flac or .mp3.",
                          available=list(FORMATS))
    else:
        fmt = fmt or "wav"
        p = p.with_name(f"{p.name}.{fmt}")
    return p, fmt


def resolve_output_dir(path: Optional[str]) -> Path:
    """The directory a clips job writes into (absolute; default: a new folder in the output dir)."""
    if not path:
        if not OUTPUT_DIR.is_absolute():
            raise ClientError("invalid_path", f"LOCAL_TTS_OUTPUT_DIR must be absolute, got '{OUTPUT_DIR}'.")
        return OUTPUT_DIR / ("clips-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3])
    if WINDOWS_PATH_RE.match(path):
        path = _from_windows(path)
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise ClientError("invalid_path", f"output_dir must be absolute, got '{path}'.")
    if p.exists() and not p.is_dir():
        raise ClientError("invalid_path", f"output_dir '{p}' is a file, not a directory.")
    return p


def clip_paths(directory: Path, ids: list[str], fmt: str) -> dict[str, Path]:
    """<directory>/<id>.<fmt> for each clip id; ids must be valid file names and unique."""
    if fmt not in FORMATS:
        raise ClientError("unsupported_format", f"Unsupported format '{fmt}'.", available=list(FORMATS))
    bad = [i for i in ids if not CLIP_ID_RE.fullmatch(i)]
    if bad:
        raise ClientError("invalid_clip_id", "Clip ids are 1-64 characters: letters, digits, '_', '-' or '.', "
                          "starting with a letter or digit (they name the output files).", ids=bad)
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ClientError("invalid_clip_id", f"Duplicate clip id(s): {', '.join(dup)}.", ids=dup)
    return {i: directory / f"{i}.{fmt}" for i in ids}


def check_target(path: Path, overwrite: bool) -> None:
    if path.is_dir():
        raise ClientError("invalid_path", f"'{path}' is a directory.")
    if path.exists() and not overwrite:
        raise ClientError("output_exists", f"'{path}' already exists; {EXISTS_HINT}.", path=str(path))


def write_file(path: Path, data: bytes, overwrite: bool) -> None:
    """Write atomically; without overwrite, never replace a file that appeared meanwhile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o666 & ~_UMASK)
        if overwrite:
            os.replace(tmp, path)
        else:
            try:
                os.link(tmp, path)  # fails if the target exists
            except FileExistsError:
                raise ClientError("output_exists", f"'{path}' already exists; {EXISTS_HINT}.",
                                  path=str(path)) from None
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def raise_job_error(job: dict) -> None:
    """Raise a failed job's structured server error as a ClientError. job_status="failed" marks it
    terminal: waiting on the job again cannot help, a corrected request must be submitted."""
    if job["status"] == "failed":
        err = dict(job["error"])
        raise ClientError(err.pop("code"), err.pop("message"), job_id=job["id"], job_status="failed", **err)


def cancel_outcome(job: dict[str, Any]) -> dict[str, Any]:
    """What a cancel achieved, from the snapshot DELETE /v1/jobs/{id} returned: "cancelled" (failed with
    code "cancelled") or "cancelling" (still running; it fails with that code when it stops). A job that
    ended otherwise raises its own error (or job_finished), never passes for a cancelled one."""
    if job["status"] in ("queued", "running"):
        return {"status": "cancelling", "job_id": job["id"], "job_status": job["status"]}
    if job["status"] == "failed" and (job.get("error") or {}).get("code") == "cancelled":
        return {"status": "cancelled", "job_id": job["id"]}
    raise_job_error(job)
    raise ClientError("job_finished", f"Job '{job['id']}' already {job['status']}; nothing to cancel.",
                      job_id=job["id"], job_status=job["status"])


def pending(job: dict[str, Any]) -> dict[str, Any]:
    """A pending result. The estimate comes from the service, which measures this machine's speed."""
    return {"status": "pending", "job_id": job["id"], "job_status": job["status"],
            "queue_position": job.get("queue_position"), "progress": job.get("progress"),
            "estimated_remaining_seconds": job.get("estimated_remaining_seconds")}


class TTSClient:
    """Async client. `transport` is for tests (e.g. httpx.ASGITransport)."""

    def __init__(self, base_url: str = DEFAULT_URL, transport: Optional[httpx.AsyncBaseTransport] = None):
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self._http: Optional[httpx.AsyncClient] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _client(self) -> httpx.AsyncClient:
        # An AsyncClient belongs to one event loop; make a new one if the loop changed.
        loop = asyncio.get_running_loop()
        if self._http is None or self._loop is not loop:
            # identity: no Content-Encoding to decode (the server does not compress anyway).
            self._http = httpx.AsyncClient(base_url=self.base_url, transport=self._transport, timeout=None,
                                           headers={"Accept-Encoding": "identity"})
            self._loop = loop
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and self._loop is asyncio.get_running_loop():
            await self._http.aclose()
        self._http = None

    async def _request(self, method: str, path: str, timeout: float = POLL_TIMEOUT, **kw) -> httpx.Response:
        """One request, fully read, that ends (connection closed) within `timeout` seconds."""
        try:
            async with asyncio.timeout(timeout):
                r = await self._client().request(method, path, **kw)
        except TimeoutError:
            raise ClientError("server_timeout", f"tts-server at {self.base_url} did not answer {method} {path} "
                              f"within {timeout:.1f}s.") from None
        except httpx.TransportError as e:
            raise ClientError("server_unreachable", f"tts-server not reachable at {self.base_url} ({e}). "
                              "Start it with: systemctl --user start local-tts") from None
        if r.status_code >= 400:
            try:
                err = r.json()["error"]
            except Exception:  # noqa: BLE001 - non-JSON error body
                err = {"code": "http_error", "message": f"HTTP {r.status_code}: {r.text[:300]}"}
            raise ClientError(err.pop("code"), err.pop("message"), http_status=r.status_code, **err)
        return r

    async def health(self, timeout: float = POLL_TIMEOUT) -> dict:
        return (await self._request("GET", "/health", timeout=timeout)).json()

    async def models(self) -> list[dict]:
        return (await self._request("GET", "/v1/models")).json()["data"]

    async def voices(self, model: Optional[str] = None) -> list[dict]:
        return (await self._request("GET", "/v1/voices", params={"model": model} if model else None)).json()["data"]

    async def submit(self, text: Optional[str], *, model=None, voice=None, language=None, fmt="wav", seed=None,
                     deadline: Optional[Deadline] = None, clips: Optional[list[tuple[str, str]]] = None) -> dict:
        """Create a job (from `text`, or `clips` of (id, text)). The request carries an Idempotency-Key, so
        when the response is lost (the server may have accepted the job) retrying returns that same job
        instead of generating twice."""
        body = {"input": text, "model": model, "voice": voice, "language": language,
                "response_format": fmt, "seed": seed,
                "clips": None if clips is None else [{"id": i, "input": t} for i, t in clips]}
        return await self._post_job("/v1/jobs", body, deadline)

    async def submit_sfx(self, prompt: Optional[str], *, seconds: Optional[float] = None,
                         clips: Optional[list[dict[str, Any]]] = None, model=None, fmt="wav", seed=None,
                         num_inference_steps=None, cfg_scale=None, deadline: Optional[Deadline] = None) -> dict:
        """Create a sound-effect job: one `prompt` of `seconds`, or `clips` [{id, prompt, seconds?, seed?}]
        (a clip without seconds uses `seconds`). Same Idempotency-Key retry as submit()."""
        body = {"prompt": prompt, "seconds": seconds, "model": model, "response_format": fmt, "seed": seed,
                "num_inference_steps": num_inference_steps, "cfg_scale": cfg_scale,
                "clips": None if clips is None else [{k: v for k, v in c.items() if v is not None} for c in clips]}
        return await self._post_job("/v1/sfx/jobs", body, deadline)

    async def _post_job(self, path: str, body: dict, deadline: Optional[Deadline]) -> dict:
        _require_finite(body)  # NaN/Infinity cannot be sent as JSON: a clear error instead of a crash
        kw = {"json": {k: v for k, v in body.items() if v is not None},
              "headers": {"Idempotency-Key": uuid.uuid4().hex}}
        deadline = deadline or Deadline(None)
        for attempt in range(SUBMIT_ATTEMPTS):
            try:
                return (await self._request("POST", path, timeout=deadline.request_timeout(POLL_TIMEOUT),
                                            **kw)).json()
            except ClientError as e:
                left = deadline.remaining()
                if (e.code not in ("server_unreachable", "server_timeout") or attempt == SUBMIT_ATTEMPTS - 1
                        or (left is not None and left < 1.0)):  # retrying would overrun the caller's deadline
                    raise
            await asyncio.sleep(0.5)

    async def jobs(self) -> list[dict]:
        """Summaries of the jobs the service still knows, newest first."""
        return (await self._request("GET", "/v1/jobs")).json()["data"]

    async def unload(self) -> dict:
        """Unload the model now ({"unloaded": id or None, "gpu": ...}); model_busy while jobs run or wait."""
        return (await self._request("POST", "/v1/models/unload", timeout=60.0)).json()

    async def register_voice(self, name: str, reference: str, *, description: str = "", language=None,
                             models: Optional[list[str]] = None, replace: bool = False,
                             transcript: Optional[str] = None) -> dict:
        """Upload a reference recording (read here: the service never opens the caller's files)."""
        path = resolve_input_path(reference)
        if path.stat().st_size > MAX_VOICE_UPLOAD:
            raise ClientError("invalid_audio", f"'{path}' is larger than {MAX_VOICE_UPLOAD} bytes; give a 3-30 s "
                              "recording.", path=str(path))
        params: list[tuple[str, str]] = [("description", description)]
        if language:
            params.append(("language", language))
        params += [("models", m) for m in models or []]
        if replace:
            params.append(("replace", "true"))
        if transcript is not None:
            params.append(("transcript", transcript))
        r = await self._request("PUT", f"/v1/voices/{quote(name, safe='')}", timeout=DOWNLOAD_TIMEOUT,
                                params=params, content=path.read_bytes(),
                                headers={"Content-Type": "application/octet-stream"})
        return r.json()

    async def remove_voice(self, name: str) -> dict:
        return (await self._request("DELETE", f"/v1/voices/{quote(name, safe='')}")).json()

    async def cancel(self, job_id: str) -> dict:
        """Cancel a job; returns its snapshot (status "failed" once stopped, else still "running")."""
        return (await self._request("DELETE", f"/v1/jobs/{job_id}")).json()

    async def job(self, job_id: str, timeout: float = POLL_TIMEOUT, wait: float = 0.0) -> dict:
        """A job's snapshot; with `wait`, the server answers when the job finishes or its progress
        changes, or after `wait` seconds (long poll)."""
        params = {"wait": f"{wait:.2f}"} if wait > 0 else None
        return (await self._request("GET", f"/v1/jobs/{job_id}", timeout=timeout, params=params)).json()

    async def wait(self, job_id: str, deadline: Deadline, poll: float = 1.0, last: Optional[dict] = None,
                   on_progress: Optional[Callable[[dict], None]] = None) -> dict:
        """Wait (long polls) until the job finishes or the deadline passes; return the latest snapshot.
        A request cut off by the deadline returns `last` (the job is still pending); other failures raise."""
        while True:
            # A finished job, or no time left: report what we know instead of asking again.
            if last is not None and (last["status"] in ("succeeded", "failed") or deadline.expired()):
                return last
            r = deadline.remaining()
            # The server's answer must arrive before the deadline's grace runs out.
            hold = LONG_POLL if r is None else max(0.0, min(LONG_POLL, r - MIN_REQUEST_SECONDS / 2))
            sent = time.monotonic()
            try:
                j = await self.job(job_id, timeout=deadline.request_timeout(hold + POLL_TIMEOUT), wait=hold)
            except ClientError as e:
                if e.code == "server_timeout" and last is not None and deadline.remaining() is not None \
                        and deadline.remaining() < 1.0:
                    return last
                raise
            prev, last = last, j
            if on_progress:
                on_progress(j)
            if j["status"] in ("succeeded", "failed") or deadline.expired():
                return j
            # A server without long polling answers at once: then poll at the old pace, never spin.
            unchanged = prev is not None and (prev["status"], prev.get("progress")) == (j["status"], j.get("progress"))
            if unchanged and time.monotonic() - sent < min(hold, poll) / 2:
                r = deadline.remaining()
                await asyncio.sleep(poll if r is None else min(poll, r))

    async def save(self, job: dict, path: Path, overwrite: bool) -> dict:
        """Download a succeeded job's audio to `path`; return the result metadata (the per-segment
        "timeline" included; callers drop it unless asked, as it repeats the whole input text)."""
        raise_job_error(job)
        r = job["result"]
        kind = job_kind(job)
        if "clips" in r:
            raise ClientError("clips_job", f"Job {job['id']} is a clips job: fetch it with {MCP_TOOLS[kind, True][1]} "
                              "(CLI: tts job <id> -d <dir>).", job_id=job["id"], job_kind=kind)
        if path.suffix.lower().lstrip(".") != r["format"]:
            raise ClientError("format_mismatch", f"Job audio is {r['format']} but the output path is '{path}'.",
                              job_id=job["id"])
        data = (await self._request("GET", f"/v1/jobs/{job['id']}/audio", timeout=DOWNLOAD_TIMEOUT)).content
        # Written synchronously on purpose: a cancelled call can then never leave a write running in a
        # thread after the caller released its lock (writing a few MB locally takes milliseconds).
        write_file(path, data, overwrite)
        out = {"status": "completed", "path": str(path), "duration_seconds": r["duration"],
               "sample_rate": r["sample_rate"], "channels": r["channels"], "format": r["format"],
               "model": r["model"]}
        if kind == "sfx":
            out |= {"kind": "sfx", "seconds_requested": r["seconds_requested"], "seed": r["seed"]}
        else:
            out |= {"voice": r["voice"], "language": r["language"], "segments": r["segments"]}
        out["job_id"] = job["id"]
        if r.get("warnings"):  # e.g. a segment that stayed suspiciously short (a sentence may be missing)
            out["warnings"] = r["warnings"]
        if r.get("timeline") is not None:
            out["timeline"] = r["timeline"]
        return out


    async def save_clips(self, job: dict, directory: Path, overwrite: bool) -> dict:
        """Download and write each succeeded clip of a finished clips job to <directory>/<id>.<format>.
        A clip that cannot be written does not stop the others; its entry says why. A target that
        already holds exactly the clip's audio (same sha256,
        written by an earlier call or process) counts as written without downloading it again, so
        repeated calls only fetch what is missing. All downloads of one call share DOWNLOAD_TIMEOUT."""
        raise_job_error(job)
        r = job["result"]
        kind = job_kind(job)
        if "clips" not in r:
            raise ClientError("not_a_clips_job", f"Job {job['id']} has one audio: fetch it with "
                              f"{MCP_TOOLS[kind, False][1]} (CLI: tts job <id> -o <file>).", job_id=job["id"],
                              job_kind=kind)
        fmt = r["format"]
        budget = Deadline(DOWNLOAD_TIMEOUT)
        clips = []
        for c in r["clips"]:
            path = directory / f"{c['id']}.{fmt}"
            item: dict[str, Any] = {"id": c["id"], "path": str(path)}
            if c["status"] != "succeeded":
                clips.append(item | {"status": "failed", "stage": "synthesis", "error": c["error"]})
                continue
            try:
                if not _same_file(path, c.get("sha256")):
                    if budget.expired():
                        raise ClientError("download_incomplete", "Out of time for downloads in this call; call again.")
                    data = (await self._request("GET", f"/v1/jobs/{job['id']}/audio", params={"clip": c["id"]},
                                                timeout=budget.request_timeout(DOWNLOAD_TIMEOUT))).content
                    write_file(path, data, overwrite)
            except (ClientError, OSError) as e:
                clips.append(item | {"status": "failed", "stage": "delivery", "error": as_client_error(e).to_dict()})
                continue
            done = item | {"status": "completed", "duration_seconds": c["duration"]}
            if kind == "sfx":
                done |= {"seconds_requested": c["seconds_requested"], "seed": c["seed"]}
            else:
                done["segments"] = c["segments"]
            if c.get("warnings"):
                done["warnings"] = c["warnings"]
            if kind != "sfx":
                done["timeline"] = c.get("timeline", [])
            clips.append(done)
        out = {"status": "completed" if all(c["status"] == "completed" for c in clips) else "partial",
               "job_id": job["id"], "output_dir": str(directory), "format": fmt, "model": r["model"]}
        if kind == "sfx":
            out["kind"] = "sfx"
        else:
            out |= {"voice": r["voice"], "language": r["language"]}
        out |= {"sample_rate": r["sample_rate"], "channels": r["channels"], "clips": clips}
        if r.get("warnings"):
            out["warnings"] = r["warnings"]
        return out


def _require_finite(value: Any, where: str = "") -> None:
    """Raise invalid_request for a NaN or infinite number anywhere in a request body."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ClientError("invalid_request", f"{where or 'value'} must be a finite number, got {value}.",
                          parameter=where)
    if isinstance(value, dict):
        for k, v in value.items():
            _require_finite(v, f"{where}.{k}" if where else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _require_finite(v, f"{where}[{i}]")


def _same_file(path: Path, sha256: Optional[str]) -> bool:
    """Does `path` already hold exactly this audio?"""
    if not sha256 or not path.is_file():
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest() == sha256


def with_timeline(result: dict[str, Any], timeline: bool) -> dict[str, Any]:
    """A completed result with or without its per-segment timeline (per clip for a clips job)."""
    if timeline:
        return result
    out = {k: v for k, v in result.items() if k != "timeline"}
    if "clips" in out:
        out["clips"] = [{k: v for k, v in c.items() if k != "timeline"} for c in out["clips"]]
    return out
