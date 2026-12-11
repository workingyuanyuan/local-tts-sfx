"""Speed benchmark of Drama 3 runtime settings (audio.cpp binary, weights, session options).

Starts its own audiocpp_server (the service must not hold the model: unload it first), sends the same
requests with the same seeds for every setting, and writes per-request timings and the WAVs to
<out>/<label>/ for an ASR check. The requests follow the service's flow: a first segment without a
reference, then segments that reuse its codes as the reference (multi_reference_cond), and one with a
registered voice (voice_ref + reference_text).

usage: .venv/bin/python scripts/drama3_speed_bench.py OUT LABEL --server BIN --weights GGUF
         [--cpu-layers N] [--opt key=value ...] [--repeat N]
Prints one JSON summary line; also writes <out>/<label>/summary.json.
"""
import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXTS = [
    ("zh1", "各位觀眾大家好，歡迎收看本期的科技小講堂。今天我們要介紹的主題，是如何在自己的電腦上，架設一套本地的語音合成服務。"
            "過去，如果想讓電腦開口說話，多半要依賴雲端服務。"),
    ("zh2", "雲端服務雖然方便，但是每一次呼叫都要付費，而且文字內容必須上傳到別人的伺服器。對於重視隱私的團隊來說，"
            "這往往是一個難以接受的條件。隨著開源模型越來越成熟，情況已經完全不同了。"),
    ("zh3", "只要一張顯示卡，就能在本機產生自然流暢的旁白。我們這次使用的模型，可以處理很多種語言，"
            "還能根據一小段參考錄音，模仿特定的說話聲音。"),
    ("en1", "Every autumn, millions of monarch butterflies leave Canada and the northern United States and fly south "
            "to a few mountain forests in central Mexico, a journey of up to three thousand miles."),
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port: int, path: str, payload: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("label")
    ap.add_argument("--server", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cpu-layers", type=int, default=40)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--opt", action="append", default=[], help="session option key=value")
    ap.add_argument("--ropt", action="append", default=[], help="request option key=value")
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out) / a.label
    out.mkdir(parents=True, exist_ok=True)

    def parse(v: str):
        try:
            return json.loads(v)
        except ValueError:
            return v

    sess = {"moe_cpu_expert_layers": a.cpu_layers, "fish_drama3.context_length": 4096}
    sess.update({k: parse(v) for k, v in (o.split("=", 1) for o in a.opt)})
    ropts = {k: parse(v) for k, v in (o.split("=", 1) for o in a.ropt)}
    port = free_port()
    tmp = tempfile.mkdtemp(prefix="d3bench-")
    cfg = {"host": "127.0.0.1", "port": port, "backend": "cuda", "threads": a.threads, "lazy_load": False,
           "max_loaded_models": 1, "ui": False,
           "models": [{"id": "d3", "family": "fish_drama3", "path": a.weights, "task": "tts", "mode": "offline",
                       "session_options": sess}]}
    Path(tmp, "server.json").write_text(json.dumps(cfg))
    libs = sorted(str(p) for p in (ROOT / "workers/fish-drama3/.venv").glob("lib/python3*/site-packages/nvidia/*/lib"))
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "USER", "LANG") or k.startswith("CUDA_")}
    env["LD_LIBRARY_PATH"] = ":".join(libs)
    log = open(out / "server.log", "w")
    t0 = time.perf_counter()
    proc = subprocess.Popen([a.server, "--config", str(Path(tmp, "server.json"))], cwd=tmp, env=env,
                            stdout=log, stderr=subprocess.STDOUT)
    gpu_peak = 0
    try:
        while True:
            if proc.poll() is not None:
                sys.exit(f"server exited ({proc.returncode}); see {out / 'server.log'}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)
        load_s = time.perf_counter() - t0
        voice = {"voice_ref": str(ROOT / "assets/voices/demo_zh_female.wav"), "reference_text": "太陽系八大行星之一。"}
        rows = []
        for rep in range(a.repeat):
            ref = None
            for i, (name, text) in enumerate(TEXTS + [("zh_voice", TEXTS[2][1])]):
                opts = {"max_tokens": 1400, "text_chunk_size": 20000, "temperature": 1.0, "top_p": 0.9, "top_k": 4097}
                opts.update(ropts)
                req = {"text": text, "seed": 1000 + i, "options": opts}
                if name == "zh_voice":
                    req.update(voice)
                elif ref is not None:
                    opts["multi_reference_cond"] = json.dumps([ref], separators=(",", ":"))
                t = time.perf_counter()
                d = post(port, "/v1/tasks/run", {"model": "d3", "request": req})
                wall = time.perf_counter() - t
                wav = base64.b64decode(d["audio"])
                (out / f"r{rep}_{name}.wav").write_bytes(wav)
                data = d["custom_schema_output"]["data"]
                frames = data["frames"]
                audio_s = frames * 2048 / 44100
                if ref is None and name != "zh_voice":
                    for art in d.get("artifacts") or []:
                        if art.get("id") == "drama3_take":
                            ref = {"vq_codes": json.loads(base64.b64decode(art["payload"]))["vq_codes"], "text": text}
                try:
                    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                              capture_output=True, text=True).stdout.split()[0])
                    gpu_peak = max(gpu_peak, used)
                except (ValueError, IndexError):
                    pass
                rows.append({"rep": rep, "name": name, "wall": round(wall, 2), "audio": round(audio_s, 2),
                             "rtf": round(wall / audio_s, 3) if audio_s else None,
                             "reached_limit": data.get("reached_limit")})
                print(json.dumps(rows[-1]), flush=True)
        warm = [r for r in rows if not (r["rep"] == 0 and r["name"] == "zh1")]
        rtf = sum(r["wall"] for r in warm) / sum(r["audio"] for r in warm)
        rss = None
        try:
            for line in open(f"/proc/{proc.pid}/status"):
                if line.startswith("VmRSS"):
                    rss = round(int(line.split()[1]) / 2**20, 1)
        except OSError:
            pass
        summary = {"label": a.label, "load_s": round(load_s, 1), "first_wall": rows[0]["wall"],
                   "first_rtf": rows[0]["rtf"], "warm_rtf": round(rtf, 3), "gpu_used_mib": gpu_peak,
                   "rss_gib": rss, "session": sess, "request": ropts, "server": a.server, "weights": a.weights,
                   "rows": rows}
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False))
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
