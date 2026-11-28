"""A stand-in for audio.cpp's `audiocpp_server --config CONFIG` serving one fish_drama3 model, run with the
service's own Python (no GPU). It answers GET /health, GET /v1/models and POST /v1/tasks/run like the real
server (base64 16-bit WAV, 44.1 kHz mono, 2048 samples per frame, custom_schema_output.data and a
drama3_take artifact, Connection: close), prints CUDA-graph chatter on stdout, and appends every run request to
FAKE_AC_LOG (one JSON line each) so tests can see what was sent.

Behaviour (environment): FAKE_AC_MODE = ok (default) | missing_lib | no_gpu | oom_load | bind_busy (exit as
if the port was taken while FAKE_AC_BIND_FAILS > 0, decremented in FAKE_AC_COUNTER) | wrong_id |
never_ready. FAKE_AC_LOAD_DELAY: seconds before listening. FAKE_AC_IGNORE_TERM=1 ignores SIGTERM.
Texts containing CRASH exit mid-request, HANG never answer, HUGE send an oversized body, BAD malformed
JSON, OOM report CUDA out of memory (HTTP 500), REJECT get HTTP 400, LIMIT hit the token limit, WRONGRATE
answer 24 kHz, BADCODES send vq_codes of the wrong shape, SILENT return no frames.
"""
import base64
import io
import json
import os
import re
import signal
import sys
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MODE = os.environ.get("FAKE_AC_MODE", "ok")
LOG = os.environ.get("FAKE_AC_LOG")
SR, SPF = 44100, 2048
CJK = re.compile(r"[一-鿿]")


def out(line: str) -> None:
    print(line, flush=True)


def frames_for(text: str) -> int:
    plain = re.sub(r"\[[^\]]*\]", " ", text)
    est = 0.2 * len(CJK.findall(plain)) + 0.34 * len(re.findall(r"[A-Za-z0-9]+", CJK.sub(" ", plain)))
    return max(1, round(est * SR / SPF))


def wav_b64(frames: int, rate: int = SR) -> str:
    t = np.arange(frames * SPF) / rate
    pcm = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1]))
    model = cfg["models"][0]
    if os.environ.get("FAKE_AC_IGNORE_TERM") == "1":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    out(f"config {json.dumps(model['session_options'])} threads={cfg['threads']}")
    if MODE == "missing_lib":
        out("audiocpp_server: error while loading shared libraries: libcublas.so.12: cannot open shared object file")
        sys.exit(127)
    if MODE == "no_gpu":
        out("ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected")
        sys.exit(1)
    if MODE == "oom_load":
        out("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on device 0: cudaMalloc failed: out of memory")
        sys.exit(1)
    if MODE == "bind_busy":
        counter = os.environ["FAKE_AC_COUNTER"]
        left = int(open(counter).read()) if os.path.exists(counter) else int(os.environ.get("FAKE_AC_BIND_FAILS", "1"))
        if left > 0:
            open(counter, "w").write(str(left - 1))
            out(f"error: could not bind 127.0.0.1:{cfg['port']}: Address already in use")
            sys.exit(1)
    if MODE == "never_ready":
        while True:
            time.sleep(1)
    time.sleep(float(os.environ.get("FAKE_AC_LOAD_DELAY", "0")))
    served_id = "someone-else" if MODE == "wrong_id" else model["id"]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")  # as audio.cpp does
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, json.dumps({"status": "ok", "backend": "cuda", "models": 1}).encode())
            elif self.path == "/v1/models":
                self.reply(200, json.dumps({"object": "list", "data": [{"id": served_id, "object": "model"}]}).encode())
            else:
                self.reply(404, b'{"error":{"message":"not found"}}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if LOG:
                with open(LOG, "a") as f:
                    f.write(json.dumps(body, ensure_ascii=False) + "\n")
            if body.get("model") != served_id:
                return self.reply(404, json.dumps({"error": {"message": f"unknown model {body.get('model')}"}}).encode())
            req = body["request"]
            text, opts = req["text"], req.get("options", {})
            for i in range(50):
                out(f"CUDA Graph id {i} reused")
            if "CRASH" in text:
                out("fatal: simulated crash")
                os._exit(3)
            if "HANG" in text:
                time.sleep(3600)
            if "OOM" in text:
                out("CUDA error: out of memory")
                return self.reply(500, b'{"error":{"message":"CUDA error: out of memory"}}')
            if "REJECT" in text:
                return self.reply(400, b'{"error":{"message":"text too long for the context"}}')
            if "BAD" in text:
                return self.reply(200, b'{"audio": not json')
            if "HUGE" in text:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"audio":"' + b"A" * (64 << 20))
                return
            limit = int(opts.get("max_tokens", 2048))
            n = 0 if "SILENT" in text else frames_for(text)
            reached = "LIMIT" in text or n >= limit
            n = min(n, limit)
            codes = [[(i * 7 + j) % 4096 for j in range(n)] for i in range(10)]
            if "BADCODES" in text:
                codes = codes[:9]
            take = base64.b64encode(json.dumps({"vq_codes": codes, "text": text}).encode()).decode()
            rate = 24000 if "WRONGRATE" in text else SR
            d = {"audio": wav_b64(n, rate) if n else wav_b64(0), "sample_rate": rate, "channels": 1,
                 "custom_schema_output": {"data": {"wall_ms": 1.0, "reached_limit": reached, "frames": n}},
                 "artifacts": [{"id": "drama3_take", "kind": "acoustic_tokens", "payload": take}]}
            self.reply(200, json.dumps(d).encode())

    server = ThreadingHTTPServer((cfg["host"], cfg["port"]), Handler)
    out("graph warmup complete")
    out(f"listening on {cfg['host']}:{cfg['port']}")
    server.serve_forever()


if __name__ == "__main__":
    main()
