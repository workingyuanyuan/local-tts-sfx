"""Adapter for Fish Audio Drama 3 (GGUF weights from Jmica/Drama-3-GGUF), run by audio.cpp's server.

The release of audio.cpp ships only `audiocpp_server`, so load() starts it as a child process (own
process group, killed with the service through PR_SET_PDEATHSIG) on a free loopback port, with a
private temporary config holding exactly one model, and waits until that model answers. Generation is
one HTTP request per segment with a deadline and a size cap on the reply. A child that dies, hangs or
answers nonsense is stopped and reaped, the job fails with an explicit error, and the next job starts
a new one. unload() stops and reaps the child, which is what releases its GPU memory. This module
imports neither torch nor anything of audio.cpp.

The server needs the CUDA 12 runtime libraries, which come from the uv-locked environment
workers/fish-drama3 (pip wheels, put on LD_LIBRARY_PATH); scripts/install_fish_drama3.sh installs both.
"""
import base64
import binascii
import io
import json
import logging
import os
import re
import secrets
import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf

from local_tts.adapters.base import Adapter, SegmentAudio
from local_tts.adapters.sfx_worker import ChildProcess, WorkerError
from local_tts.config import PROJECT_ROOT, VoiceEntry, physical_cores, user_cache_dir
from local_tts.errors import TTSError

log = logging.getLogger(__name__)

# Languages listed in the Drama 3 model card. The model detects the language itself and has no
# language parameter; this list only checks a registered voice's language.
LANGUAGES = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese", "az": "Azerbaijani",
    "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bo": "Tibetan", "br": "Breton", "bs": "Bosnian",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish", "de": "German", "el": "Greek",
    "en": "English", "es": "Spanish", "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish",
    "fo": "Faroese", "fr": "French", "gl": "Galician", "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi",
    "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian", "hy": "Armenian", "id": "Indonesian",
    "is": "Icelandic", "it": "Italian", "ja": "Japanese", "jw": "Javanese", "ka": "Georgian", "kk": "Kazakh",
    "km": "Khmer", "kn": "Kannada", "ko": "Korean", "la": "Latin", "lt": "Lithuanian", "lv": "Latvian",
    "mi": "Maori", "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "my": "Burmese",
    "ne": "Nepali", "nl": "Dutch", "nn": "Norwegian Nynorsk", "no": "Norwegian", "pa": "Punjabi",
    "pl": "Polish", "ps": "Pashto", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit",
    "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian", "sn": "Shona", "sq": "Albanian",
    "sr": "Serbian", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil", "te": "Telugu", "th": "Thai",
    "tl": "Tagalog", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "yi": "Yiddish",
    "yo": "Yoruba", "zh": "Chinese",
}

SAMPLE_RATE = 44100
SAMPLES_PER_FRAME = 2048  # 44100 / 2048 = 21.5 codec frames per second
CODEBOOKS = 10
SPECIAL_TOKEN_RE = re.compile(r"<\|.*?\|>", re.DOTALL)  # e.g. <|speaker:0|>
# Per-request chatter of the CUDA backend (tens of thousands of lines): logged at DEBUG, kept out of
# the error tail.
CHATTER_RE = re.compile(r"CUDA Graph id \d+ reused|graph warmup complete")
OOM_RE = re.compile(r"out of memory|cudaMalloc failed|failed to allocate|alloc_buffer.*fail", re.IGNORECASE)
NO_GPU_RE = re.compile(r"no CUDA-capable device|CUDA driver version is insufficient|cudaGetDeviceCount|"
                       r"no usable GPU|ggml_cuda_init: failed", re.IGNORECASE)
MISSING_LIB_RE = re.compile(r"error while loading shared libraries", re.IGNORECASE)
BIND_RE = re.compile(r"address already in use|could not bind|failed to bind|bind\(\) failed", re.IGNORECASE)
CPU_LAYERS_ENV = "LOCAL_TTS_DRAMA3_CPU_EXPERT_LAYERS"
MAX_CPU_LAYERS = 40  # the backbone has 40 MoE layers
PERF_MODE_ENV = "LOCAL_TTS_DRAMA3_PERF_MODE"
# audio.cpp's fish_drama3.perf_mode. cuda_perf (fused MoE, device sampling...) changes the sampled codes:
# measured ~1.2x faster with the experts on the GPU, little with them on the CPU (docs/speed-report.md).
PERF_MODES = ("off", "cuda_perf")
BIND_ATTEMPTS = 3
JIT_CACHE_BYTES = 4 << 30  # CUDA_CACHE_MAXSIZE: the driver's maximum
# The child keeps only what a CUDA program needs: no tokens or keys of the service's environment.
ENV_KEEP = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TZ")
ENV_KEEP_PREFIXES = ("CUDA_", "NVIDIA_", "GGML_")


class RuntimeProcess(ChildProcess):
    output_log_level = logging.DEBUG
    tail_ignore = CHATTER_RE


class RuntimeFailure(Exception):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason, self.message = reason, message  # "timeout" | "exited" | "http" | "reply"


def cpu_expert_layers(model_id: str, value: Any, source: str) -> int:
    if isinstance(value, bool) or not str(value).strip().lstrip("-").isdigit():
        raise ValueError(f"model '{model_id}': cpu_expert_layers from {source} must be an integer "
                         f"0-{MAX_CPU_LAYERS}, got {value!r}")
    n = int(str(value).strip())
    if not 0 <= n <= MAX_CPU_LAYERS:
        raise ValueError(f"model '{model_id}': cpu_expert_layers from {source} must be 0-{MAX_CPU_LAYERS}, got {n}")
    return n


def perf_mode(model_id: str, value: Any, source: str) -> str:
    if not isinstance(value, str) or value.strip() not in PERF_MODES:  # an unquoted YAML off is False
        raise ValueError(f"model '{model_id}': perf_mode from {source} must be one of "
                         f"{', '.join(PERF_MODES)} (a string), got {value!r}")
    return value.strip()


HEX_RE = re.compile(rb"[0-9A-Fa-f]{1,15}")
MAX_HEADER_BYTES = 65536


def _content_length(head: bytes) -> Optional[int]:
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            value = value.strip()
            if not value.isdigit() or len(value) > 15:
                raise RuntimeFailure("reply", f"invalid Content-Length {value[:40]!r}")
            return int(value)
    return None


def _parse_response(raw: bytes, path: str) -> tuple[int, bytes]:
    """(status, body) of a complete HTTP/1.1 response (Content-Length, chunked, or until close)."""
    header_end = raw.find(b"\r\n\r\n")
    if header_end < 0:
        raise RuntimeFailure("exited" if not raw else "reply", f"{path}: the connection closed before a "
                             "complete response")
    head, body = raw[:header_end], raw[header_end + 4:]
    status_line = head.split(b"\r\n", 1)[0].split()
    if len(status_line) < 2 or not status_line[0].startswith(b"HTTP/1.") or not status_line[1].isdigit():
        raise RuntimeFailure("reply", f"{path}: invalid status line {status_line[:3]!r}")
    length = _content_length(head)
    chunked = any(line.lower().startswith(b"transfer-encoding:") and b"chunked" in line.lower()
                  for line in head.split(b"\r\n")[1:])
    if length is not None:
        if len(body) < length:
            raise RuntimeFailure("exited", f"{path}: the connection closed after {len(body)} of {length} bytes")
        body = body[:length]
    elif chunked:
        out, pos = bytearray(), 0
        while True:  # every step moves `pos` forward or raises
            eol = body.find(b"\r\n", pos)
            if eol < 0:
                raise RuntimeFailure("exited", f"{path}: the connection closed inside a chunked body")
            size = body[pos:eol].split(b";")[0].strip()
            if not HEX_RE.fullmatch(size):
                raise RuntimeFailure("reply", f"{path}: invalid chunk size {size[:20]!r}")
            n = int(size, 16)
            if n == 0:
                break
            end = eol + 2 + n
            if end + 2 > len(body):
                raise RuntimeFailure("exited", f"{path}: the connection closed inside a chunk")
            if body[end:end + 2] != b"\r\n":
                raise RuntimeFailure("reply", f"{path}: a chunk does not end with CRLF")
            out += body[eol + 2:end]
            pos = end + 2
        body = bytes(out)
    return int(status_line[1]), body


class FishDrama3Adapter(Adapter):
    languages = LANGUAGES
    # pause_marker: [pause Xs] works (the engine cuts the text there and inserts exact silence).
    capabilities = {"clone": True, "pause_marker": True, "pinyin": False, "continuation": False,
                    "speaker_tags": False}
    frames_per_second = SAMPLE_RATE / SAMPLES_PER_FRAME
    sample_rate = SAMPLE_RATE
    supported_options = {"seed"}  # no language parameter: the model detects the language
    inline_pause = False  # a [pause 2s] inside the text came out as ~5 s

    def __init__(self, entry):
        super().__init__(entry)
        o = entry.options
        runtime = Path(o.get("runtime", "workers/fish-drama3"))
        self.runtime_dir = runtime if runtime.is_absolute() else PROJECT_ROOT / runtime
        self.server = self.runtime_dir / "runtime" / "audiocpp_server"
        self.command: Optional[list[str]] = None  # replaces [server] (tests run a fake server)
        self.env_dir = self.runtime_dir / ".venv"
        env = os.environ.get(CPU_LAYERS_ENV)
        self.cpu_layers = (cpu_expert_layers(entry.id, env, CPU_LAYERS_ENV) if env is not None
                           else cpu_expert_layers(entry.id, o.get("cpu_expert_layers", MAX_CPU_LAYERS), "models.yaml"))
        env = os.environ.get(PERF_MODE_ENV)
        self.perf_mode = (perf_mode(entry.id, env, PERF_MODE_ENV) if env is not None
                          else perf_mode(entry.id, o.get("perf_mode", "off"), "models.yaml"))
        self.context_length = int(o.get("context_length", 4096))
        threads = o.get("threads", "auto")
        self.threads = min(16, physical_cores()) if threads == "auto" else int(threads)
        self.max_new_tokens = int(o.get("max_new_tokens", 2048))
        self.sampling = dict(o.get("sampling", {}))
        self.text_chunk_size = max(20000, int(o.get("text_chunk_size", 20000)))
        self.load_timeout = float(o.get("load_timeout_seconds", 600))
        self.generate_timeout = float(o.get("generate_timeout_seconds", 600))
        self.stop_grace = 10.0
        self.proc: Optional[RuntimeProcess] = None
        self.port: Optional[int] = None
        self.model_id: Optional[str] = None  # the id inside the child (random, so the port is provably ours)
        self.tmpdir: Optional[str] = None
        self._ready = False
        self.load_seconds: Optional[float] = None

    # --- installation ------------------------------------------------------------------------------

    def install_command(self) -> str:
        return "scripts/install_fish_drama3.sh"

    def download_command(self) -> str:
        o = self.entry.options
        return f"uvx --from huggingface_hub hf download {o['repo']} {o['file']} --revision {o['revision']}"

    def lib_dirs(self) -> list[Path]:
        """The CUDA 12 libraries of the runtime environment (nvidia-*-cu12 wheels)."""
        return sorted(self.env_dir.glob("lib/python3*/site-packages/nvidia/*/lib"))

    def installed(self) -> bool:
        return os.access(self.server, os.X_OK) and bool(self.lib_dirs())

    def install_error(self) -> TTSError:
        missing = self.server if not os.access(self.server, os.X_OK) else self.env_dir
        cmd = self.install_command()
        return TTSError("model_not_installed", f"The runtime of model '{self.entry.id}' (audio.cpp and its CUDA 12 "
                        f"libraries) is not installed ({missing} is missing). Install it with `{cmd}` in "
                        f"{PROJECT_ROOT}.", 503, install_command=cmd)

    def weights_path(self) -> Optional[str]:
        """The pinned GGUF in the Hugging Face cache (offline lookup), else None."""
        o = self.entry.options
        if o.get("weights_path"):  # a local copy instead of the HF cache
            p = Path(o["weights_path"]).expanduser()
            p = p if p.is_absolute() else PROJECT_ROOT / p
            return str(p) if p.is_file() else None
        try:
            from huggingface_hub import try_to_load_from_cache
            found = try_to_load_from_cache(o["repo"], o["file"], revision=o["revision"])
        except Exception:  # noqa: BLE001 - treated as missing
            return None
        return found if isinstance(found, str) and os.path.isfile(found) else None

    # --- lifecycle -----------------------------------------------------------------------------------

    @property
    def loaded(self) -> bool:
        p = self.proc  # read once: /health reads this while the GPU thread may be stopping it
        return self._ready and p is not None and p.alive()

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k in ENV_KEEP or k.startswith(ENV_KEEP_PREFIXES)}
        libs = [str(d) for d in self.lib_dirs()]
        old = os.environ.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + ([old] if old else []))
        # The release carries machine code only up to sm_90; newer GPUs JIT-compile its PTX at every load
        # unless the result stays in the driver's cache. The shared default cache (~/.nv, 1 GiB) is often
        # full and evicted by other programs, so audio.cpp gets its own, at the driver's 4 GiB maximum.
        env.setdefault("CUDA_CACHE_PATH", str(user_cache_dir() / "cuda-jit"))
        env.setdefault("CUDA_CACHE_MAXSIZE", str(JIT_CACHE_BYTES))
        return env

    def _write_config(self, weights: str, port: int) -> str:
        cfg = {
            "host": "127.0.0.1", "port": port, "backend": "cuda", "threads": self.threads,
            "lazy_load": False, "max_loaded_models": 1, "ui": False,
            "models": [{
                "id": self.model_id, "family": "fish_drama3", "path": weights, "task": "tts", "mode": "offline",
                "session_options": {"moe_cpu_expert_layers": self.cpu_layers,
                                    "fish_drama3.context_length": self.context_length},
            }],
        }
        if self.perf_mode != "off":  # off is audio.cpp's default: leave it unsent
            cfg["models"][0]["session_options"]["fish_drama3.perf_mode"] = self.perf_mode
        path = os.path.join(self.tmpdir, "server.json")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(cfg, f)
        return path

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def load(self) -> None:
        if self.proc is not None:
            raise RuntimeError("the previous runtime was not stopped")  # the manager unloads first
        if not self.installed():
            raise self.install_error()
        weights = self.weights_path()
        if weights is None:
            cmd = self.download_command()
            raise TTSError("model_weights_missing", f"The weights of '{self.entry.id}' "
                           f"({self.entry.options['file']}) are not in the Hugging Face cache. Download them "
                           f"with `{cmd}` (about 25 GB).", 503, download_command=cmd)
        self._ready = False
        t = time.perf_counter()
        deadline = time.monotonic() + self.load_timeout
        for attempt in range(BIND_ATTEMPTS):
            self._start(weights)
            try:
                self._wait_ready(deadline)
            except RuntimeFailure as e:
                tail = " | ".join(self.proc.stderr_tail(20)) if self.proc is not None else ""
                stopped = self._stop_child()
                if e.reason == "exited" and BIND_RE.search(tail) and attempt + 1 < BIND_ATTEMPTS:
                    log.warning("%s: port %s was taken; retrying on another port", self.entry.id, self.port)
                    continue
                raise self._load_error(e, tail, stopped) from None
            break
        self._ready = True
        self.load_seconds = time.perf_counter() - t
        log.info("%s ready (pid %s, port %s, %d CPU expert layers) in %.1fs", self.entry.id, self.proc.pid,
                 self.port, self.cpu_layers, self.load_seconds)

    def _start(self, weights: str) -> None:
        self.model_id = f"drama3-{secrets.token_hex(8)}"
        self.port = self._free_port()
        self.tmpdir = tempfile.mkdtemp(prefix="local-tts-drama3-")  # 0700
        config = self._write_config(weights, self.port)
        self.proc = RuntimeProcess([*(self.command or [str(self.server)]), "--config", config], self._env(),
                                   name=f"audiocpp[{self.entry.id}]", cwd=self.tmpdir, die_with_parent=True)
        try:
            self.proc.start()
        except WorkerError as e:
            self.proc = None
            self._drop_tmpdir()
            raise TTSError("model_runtime_failed", f"Could not start audio.cpp: {e.message}. Reinstall it with "
                           f"`{self.install_command()}`.", 500, install_command=self.install_command()) from None

    def _wait_ready(self, deadline: float) -> None:
        """Until /health answers and /v1/models lists our model id (so the port is our child's)."""
        while True:
            status = self.proc.exit_status()
            if status is not None:
                self.proc.wait_output()
                raise RuntimeFailure("exited", f"audio.cpp exited while loading ({status})")
            if time.monotonic() >= deadline:
                raise RuntimeFailure("timeout", f"the model did not load within {self.load_timeout:.0f}s")
            try:
                code, body = self._http("GET", "/health", None, min(deadline, time.monotonic() + 5), 1 << 16)
            except RuntimeFailure:
                time.sleep(0.5)
                continue
            if code != 200:
                time.sleep(0.5)
                continue
            code, body = self._http("GET", "/v1/models", None, min(deadline, time.monotonic() + 10), 1 << 20)
            try:
                ids = [m.get("id") for m in json.loads(body).get("data", [])]
            except (ValueError, AttributeError, TypeError):
                ids = []
            if code == 200 and self.model_id in ids:
                return
            raise RuntimeFailure("reply", f"the server on port {self.port} does not serve our model "
                                 f"(HTTP {code}, models {ids}); another program may hold the port")

    def _load_error(self, e: RuntimeFailure, tail: str, stopped: str) -> TTSError:
        note = f": {tail[-1500:]}" if tail else ""
        if MISSING_LIB_RE.search(tail):
            cmd = self.install_command()
            return TTSError("model_not_installed", f"audio.cpp cannot find its libraries{note}. Reinstall the runtime "
                            f"with `{cmd}`.", 503, install_command=cmd)
        if NO_GPU_RE.search(tail):
            return TTSError("gpu_unavailable", f"Model '{self.entry.id}' needs an NVIDIA GPU with CUDA 12.8 "
                            f"support{note}", 503)
        if OOM_RE.search(tail):
            return self._oom_error(f"while loading{note}")
        code = "model_runtime_timeout" if e.reason == "timeout" else "model_runtime_failed"
        return TTSError(code, f"audio.cpp failed while loading: {e.message}{note}. {stopped}.", 500)

    def _oom_error(self, detail: str) -> TTSError:
        more = self.cpu_layers < MAX_CPU_LAYERS
        hint = (f"Keep more expert layers on the CPU (set {CPU_LAYERS_ENV} higher, at most {MAX_CPU_LAYERS}; "
                f"now {self.cpu_layers}) or free GPU memory used by other programs." if more else
                "Free GPU memory used by other programs (all expert layers already run on the CPU).")
        return TTSError("gpu_out_of_memory", f"GPU out of memory {detail}. {hint}", 500,
                        cpu_expert_layers=self.cpu_layers, override_env=CPU_LAYERS_ENV)

    def _stop_child(self) -> str:
        """Stop and reap the child (now, so its GPU memory is free). If it cannot be stopped it stays
        owned (the model stays current in the manager) and a later unload() tries again."""
        self._ready = False
        proc = self.proc
        if proc is None:
            return "It is stopped"
        try:
            proc.stop(self.stop_grace)
        except WorkerError as err:
            log.error("%s: could not stop audio.cpp: %s", self.entry.id, err.message)
            return (f"It could not be stopped ({err.message}); no other model loads until it is "
                    "(the next job or POST /v1/models/unload tries again)")
        self.proc = None
        self._drop_tmpdir()
        return "It is stopped"

    def _drop_tmpdir(self) -> None:
        if self.tmpdir:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
            self.tmpdir = None

    def unload(self) -> None:
        self._ready = False
        proc = self.proc
        if proc is None:
            self._drop_tmpdir()
            return
        try:
            proc.stop(self.stop_grace)
        except WorkerError as e:
            raise RuntimeError(e.message) from None  # self.proc stays set: the next unload tries again
        self.proc = None
        self._drop_tmpdir()

    # --- HTTP ----------------------------------------------------------------------------------------

    def _http(self, method: str, path: str, body: Optional[bytes], deadline: float,
              max_bytes: int) -> tuple[int, bytes]:
        """One HTTP/1.1 request to the child on a plain socket (no keep-alive): connect, send, wait and read
        all count against `deadline`, and a body above `max_bytes` is refused."""
        def left() -> float:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeFailure("timeout", f"no complete answer to {path} in time")
            return remaining

        head = f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nConnection: close\r\n"
        if body is not None:
            head += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=left()) as sock:
                view = memoryview(head.encode() + b"\r\n" + (body or b""))
                while view:
                    sock.settimeout(left())
                    view = view[sock.send(view):]
                buf, header_end, length = bytearray(), -1, None
                while True:
                    sock.settimeout(left())
                    chunk = sock.recv(1 << 20)
                    if not chunk:
                        break
                    buf += chunk
                    if header_end < 0:
                        header_end = buf.find(b"\r\n\r\n")
                        if header_end > MAX_HEADER_BYTES or (header_end < 0 and len(buf) > MAX_HEADER_BYTES):
                            raise RuntimeFailure("reply", f"{path}: response headers above {MAX_HEADER_BYTES} bytes")
                        if header_end >= 0:
                            length = _content_length(bytes(buf[:header_end]))
                            if length is not None and length > max_bytes:
                                raise RuntimeFailure("reply", f"{path} answered {length} bytes "
                                                     f"(at most {max_bytes} expected)")
                    if header_end >= 0 and len(buf) - header_end - 4 > max_bytes:
                        raise RuntimeFailure("reply", f"{path} answered more than {max_bytes} bytes")
                    if length is not None and len(buf) - header_end - 4 >= length:
                        break
        except socket.timeout:
            raise RuntimeFailure("timeout", f"no complete answer to {path} in time") from None
        except OSError as e:
            raise RuntimeFailure("exited", f"connection to audio.cpp failed ({type(e).__name__}: {e})") from None
        return _parse_response(bytes(buf), path)

    # --- generation ----------------------------------------------------------------------------------

    def check_text(self, text: str) -> None:
        m = SPECIAL_TOKEN_RE.search(text)
        if m:
            raise TTSError("unsupported_markup", f"Model '{self.entry.id}' does not accept control tokens such as "
                           f"{m.group(0)!r} (speaker tags are not supported yet); remove them. Event tags in "
                           "square brackets such as [laughs] are fine.", 400, token=m.group(0))

    def voice_reference(self, voice: VoiceEntry) -> dict[str, Any]:
        if not voice.transcript:
            raise TTSError("transcript_required", f"Voice '{voice.name}' has no transcript, which model "
                           f"'{self.entry.id}' needs to clone it.", 400, voice=voice.name)
        return {"voice_ref": str(voice.reference_audio), "reference_text": voice.transcript}

    def _failed(self, e: RuntimeFailure) -> TTSError:
        tail = " | ".join(self.proc.stderr_tail(20)) if self.proc is not None else ""
        status = self.proc.exit_status() if self.proc is not None else None
        stopped = self._stop_child()
        if OOM_RE.search(tail) or OOM_RE.search(e.message):
            return self._oom_error(f"while generating: {e.message}. {stopped}; the next job starts it again")
        code = "model_runtime_timeout" if e.reason == "timeout" else "model_runtime_failed"
        limit = f" (limit {self.generate_timeout:.0f}s)" if e.reason == "timeout" else ""
        exited = f" (audio.cpp {status})" if status else ""
        note = f"; last output: {tail[-1500:]}" if tail else ""
        return TTSError(code, f"audio.cpp failed while generating{limit}{exited}: {e.message}{note}. {stopped}; "
                        "the next job starts it again.", 500)

    def generate(self, text: str, *, language: Optional[str], reference: Any,
                 max_frames: int, seed: Optional[int]) -> SegmentAudio:
        if not self.loaded:
            if self.proc is not None:  # it exited since the last request: reap it now, with its reason
                raise self._failed(RuntimeFailure("exited", "audio.cpp is no longer running"))
            raise TTSError("model_runtime_failed", "audio.cpp is not running (it stopped after an error); the "
                           "next job starts it again.", 500)
        max_frames = max(1, min(int(max_frames), self.max_new_tokens))
        s = self.sampling
        # Only keys audio.cpp is known to read: it accepts unknown keys silently, so a mistyped or
        # unsupported one would be ignored instead of failing.
        options: dict[str, Any] = {
            "max_tokens": max_frames, "text_chunk_size": self.text_chunk_size,
            "temperature": float(s.get("temperature", 1.0)), "top_p": float(s.get("top_p", 0.9)),
            "top_k": int(s.get("top_k", 4097)),
        }
        request: dict[str, Any] = {
            # Always seeded, so a retry differs from the attempt before it.
            "text": text, "seed": (secrets.randbelow(2**31) if seed is None else int(seed) % 2**31),
            "options": options,
        }
        if isinstance(reference, dict) and "voice_ref" in reference:
            request["voice_ref"], request["reference_text"] = reference["voice_ref"], reference["reference_text"]
        elif isinstance(reference, dict) and "vq_codes" in reference:
            options["multi_reference_cond"] = json.dumps([reference], separators=(",", ":"))
        elif reference is not None:
            raise TypeError(f"unexpected reference {type(reference).__name__}")
        body = json.dumps({"model": self.model_id, "request": request}, ensure_ascii=False).encode()
        # base64 WAV (16-bit) plus the take's codes (base64 JSON), with room for headers and text.
        cap = max_frames * (SAMPLES_PER_FRAME * 2 * 4 // 3 + 200) + (1 << 20) + 4 * len(body)
        t = time.perf_counter()
        try:
            code, raw = self._http("POST", "/v1/tasks/run", body, time.monotonic() + self.generate_timeout, cap)
            if code >= 500:
                raise RuntimeFailure("http", f"HTTP {code}: {self._error_text(raw)}")
        except RuntimeFailure as e:
            raise self._failed(e) from None
        if code != 200:  # the model turned this request away; the server itself is fine
            raise TTSError("model_request_rejected", f"audio.cpp rejected the request (HTTP {code}): "
                           f"{self._error_text(raw)}", 500)
        try:
            out = self._parse(raw, max_frames)
        except RuntimeFailure as e:
            raise self._failed(e) from None
        audio, frames, reached, take = out
        log.info("%s: %.1fs audio, %d frames in %.1fs", self.entry.id, audio.shape[1] / SAMPLE_RATE, frames,
                 time.perf_counter() - t)
        return SegmentAudio(audio=audio, sample_rate=SAMPLE_RATE, frames=frames,
                            truncated=reached or frames >= max_frames,
                            reference=None if take is None or frames == 0 else take)

    @staticmethod
    def _error_text(raw: bytes) -> str:
        try:
            d = json.loads(raw)
            err = d.get("error", d) if isinstance(d, dict) else d
            msg = err.get("message") if isinstance(err, dict) else err
            return str(msg)[:1000]
        except (ValueError, AttributeError):
            return raw[:1000].decode("utf-8", "replace")

    def _parse(self, raw: bytes, max_frames: int) -> tuple[np.ndarray, int, bool, Optional[dict]]:
        try:
            d = json.loads(raw)
            data = d["custom_schema_output"]["data"]
            frames, reached = data["frames"], data.get("reached_limit", False)
            if type(frames) is not int or not 0 <= frames <= max_frames + 1 or type(reached) is not bool:
                raise ValueError(f"frames {frames!r}, reached_limit {reached!r}")
            if d.get("sample_rate") != SAMPLE_RATE or d.get("channels", 1) != 1:
                raise ValueError(f"{d.get('sample_rate')} Hz, {d.get('channels')} channel(s); expected 44100 Hz mono")
            wav = base64.b64decode(d["audio"], validate=True)
            # The header first: a small compressed file could decode to far more samples than allowed.
            info = sf.info(io.BytesIO(wav))
            if info.format != "WAV" or info.samplerate != SAMPLE_RATE or info.channels != 1:
                raise ValueError(f"the audio is {info.format} {info.samplerate} Hz with {info.channels} channel(s)")
            if abs(info.frames - frames * SAMPLES_PER_FRAME) > 2 * SAMPLES_PER_FRAME:
                raise ValueError(f"{info.frames} samples for {frames} frames")
            samples, _ = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True, frames=info.frames)
            if samples.shape[0] != info.frames:
                raise ValueError(f"{samples.shape[0]} samples decoded, the header says {info.frames}")
            if not np.isfinite(samples).all():
                raise ValueError("the audio holds non-finite samples")
            take = None
            for art in d.get("artifacts") or []:
                if isinstance(art, dict) and art.get("id") == "drama3_take":
                    payload = json.loads(base64.b64decode(art["payload"], validate=True))
                    codes = payload["vq_codes"]
                    if (not isinstance(codes, list) or len(codes) != CODEBOOKS
                            or any(not isinstance(row, list) or len(row) != frames for row in codes)
                            or any(type(c) is not int for row in codes for c in row)):
                        raise ValueError(f"vq_codes is not {CODEBOOKS} x {frames} integers")
                    take = {"text": payload.get("text") if isinstance(payload.get("text"), str) else "",
                            "vq_codes": codes}
            if take is None and frames:
                raise ValueError("no drama3_take artifact")
        except (ValueError, KeyError, TypeError, binascii.Error, RuntimeError, sf.LibsndfileError) as e:
            raise RuntimeFailure("reply", f"invalid reply from audio.cpp: {type(e).__name__}: {e}") from None
        return np.ascontiguousarray(samples.T), frames, reached, take

    # --- status ----------------------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        installed, proc = self.installed(), self.proc  # read once: the GPU thread may stop it meanwhile
        d: dict[str, Any] = {
            "runtime": "audio.cpp", "installed": installed, "weights_cached": self.weights_path() is not None,
            "pid": proc.pid if proc is not None else None,
            "cpu_expert_layers": self.cpu_layers, "cpu_expert_layers_env": CPU_LAYERS_ENV,
            "perf_mode": self.perf_mode, "perf_mode_env": PERF_MODE_ENV,
            "context_length": self.context_length, "sample_rate": SAMPLE_RATE, "channels": 1,
        }
        if not installed:
            d["install_command"] = self.install_command()
        if not d["weights_cached"]:
            d["download_command"] = self.download_command()
        if self.loaded and self.load_seconds is not None:
            d["load_seconds"] = round(self.load_seconds, 1)
        return d

