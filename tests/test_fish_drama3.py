"""The fish-drama3 adapter against a fake audio.cpp server (tests/fake_audiocpp_server.py, the service's own
Python, no GPU): child lifecycle, request contents, reply checks, failures; plus the engine and server rules
that came with it (pause boundaries, transcripts, rejected options and markup)."""
import io
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from local_tts.adapters import ADAPTERS, fish_drama3
from local_tts.adapters.fish_drama3 import FishDrama3Adapter
from local_tts.config import ModelEntry, Registry, SegmentingConfig, VoiceEntry
from local_tts.engine import ModelManager, SynthesisRequest, synthesize
from local_tts.errors import TTSError
from local_tts.text import split_text
from tests.test_sfx_worker import gone
from tests import fakes

FAKE = Path(__file__).with_name("fake_audiocpp_server.py")
OPTIONS = {"repo": "Org/Drama", "revision": "abc", "file": "m.gguf", "voice_needs_transcript": True,
           "cpu_expert_layers": 40, "context_length": 4096, "threads": 2, "max_new_tokens": 2048,
           "sampling": {"temperature": 1.0, "top_p": 0.9, "top_k": 4097},
           "load_timeout_seconds": 20, "generate_timeout_seconds": 5}


@pytest.fixture
def make_adapter(monkeypatch, tmp_path):
    """A real adapter whose server is the fake script; FAKE_AC_* variables pick its behaviour."""
    monkeypatch.setattr(fish_drama3, "ENV_KEEP_PREFIXES", fish_drama3.ENV_KEEP_PREFIXES + ("FAKE_AC_",))
    monkeypatch.setenv("FAKE_AC_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setenv("FAKE_AC_COUNTER", str(tmp_path / "bind-counter"))
    monkeypatch.delenv(fish_drama3.CPU_LAYERS_ENV, raising=False)
    monkeypatch.delenv(fish_drama3.PERF_MODE_ENV, raising=False)
    runtime = tmp_path / "runtime"
    (runtime / ".venv/lib/python3.12/site-packages/nvidia/cublas/lib").mkdir(parents=True)
    weights = tmp_path / "m.gguf"
    weights.write_bytes(b"GGUF")
    made = []

    def make(model_id="fish-drama3", **options):
        a = FishDrama3Adapter(ModelEntry(model_id, "fish_drama3", "",
                                         OPTIONS | {"runtime": str(runtime)} | options))
        a.weights_path = lambda: str(weights)
        a.server, a.command, a.stop_grace = Path(sys.executable), [sys.executable, str(FAKE)], 1.0
        made.append(a)
        return a
    yield make
    for a in made:  # never leave a server behind
        if a.proc is not None and a.proc.proc is not None:
            a.proc._kill_group(signal.SIGKILL)
            a.proc.proc.wait()


def requests(tmp_path) -> list[dict]:
    path = tmp_path / "requests.jsonl"
    return [json.loads(line)["request"] for line in path.read_text().splitlines()] if path.exists() else []


def test_load_generate_and_unload(make_adapter, tmp_path):
    a = make_adapter()
    a.load()
    pid, cfg_dir = a.proc.pid, a.tmpdir
    assert a.loaded and a.model_id.startswith("drama3-") and a.status()["pid"] == pid
    cfg = Path(cfg_dir, "server.json")
    assert oct(cfg.stat().st_mode & 0o777) == "0o600" and oct(Path(cfg_dir).stat().st_mode & 0o777) == "0o700"
    sent = json.loads(cfg.read_text())
    assert sent["host"] == "127.0.0.1" and sent["models"][0]["session_options"] == {
        "moe_cpu_expert_layers": 40, "fish_drama3.context_length": 4096}
    r = a.generate("太陽系有八大行星。", language=None, reference=None, max_frames=300, seed=None)
    assert r.sample_rate == 44100 and r.audio.shape == (1, r.frames * 2048) and r.audio.dtype == np.float32
    assert not r.truncated and len(r.reference["vq_codes"]) == 10 and len(r.reference["vq_codes"][0]) == r.frames
    req = requests(tmp_path)[0]
    assert req["options"] == {"max_tokens": 300, "text_chunk_size": 20000, "temperature": 1.0, "top_p": 0.9,
                              "top_k": 4097}
    assert isinstance(req["seed"], int)  # always seeded, so retries differ
    # the chatter of the CUDA backend stays out of the tail used in error messages
    assert not any("CUDA Graph" in line for line in a.proc.stderr_tail(40))
    a.unload()
    assert not a.loaded and a.proc is None and gone(pid) and not Path(cfg_dir).exists()


def test_references_voice_and_take(make_adapter, tmp_path):
    a = make_adapter()
    a.load()
    voice = VoiceEntry("v", "", "zh", tmp_path / "v.wav", ["fish-drama3"], transcript="參考文字。")
    ref = a.voice_reference(voice)
    a.generate("你好。", language=None, reference=ref, max_frames=200, seed=5)
    take = a.generate("第一段。", language=None, reference=None, max_frames=200, seed=6).reference
    a.generate("第二段。", language=None, reference=take, max_frames=200, seed=7)
    r1, _, r3 = requests(tmp_path)
    assert r1["voice_ref"] == str(tmp_path / "v.wav") and r1["reference_text"] == "參考文字。" and r1["seed"] == 5
    assert "multi_reference_cond" not in r1["options"]
    cond = json.loads(r3["options"]["multi_reference_cond"])
    assert cond == [{"text": "第一段。", "vq_codes": take["vq_codes"]}] and "voice_ref" not in r3
    with pytest.raises(TTSError) as e:
        a.voice_reference(VoiceEntry("n", "", "zh", tmp_path / "n.wav", ["fish-drama3"]))
    assert e.value.code == "transcript_required"


def test_truncation_and_budget_cap(make_adapter, tmp_path):
    a = make_adapter(max_new_tokens=50)
    a.load()
    r = a.generate("LIMIT 短句。", language=None, reference=None, max_frames=40, seed=1)
    assert r.truncated
    r = a.generate("一" * 100, language=None, reference=None, max_frames=500, seed=1)
    assert requests(tmp_path)[-1]["options"]["max_tokens"] == 50 and r.frames == 50 and r.truncated


@pytest.mark.parametrize("text,code", [("CRASH", "model_runtime_failed"), ("HANG", "model_runtime_timeout"),
                                       ("BAD", "model_runtime_failed"), ("HUGE", "model_runtime_failed"),
                                       ("WRONGRATE", "model_runtime_failed"), ("BADCODES", "model_runtime_failed"),
                                       ("OOM", "gpu_out_of_memory")])
def test_failures_stop_the_server_and_the_next_load_works(make_adapter, text, code):
    a = make_adapter(generate_timeout_seconds=2)
    a.load()
    pid = a.proc.pid
    t = time.monotonic()
    with pytest.raises(TTSError) as e:
        a.generate(f"{text} 測試。", language=None, reference=None, max_frames=100, seed=1)
    assert e.value.code == code, e.value.message
    assert time.monotonic() - t < 15
    assert not a.loaded and a.proc is None and gone(pid)
    if code == "gpu_out_of_memory":
        assert e.value.details["override_env"] == fish_drama3.CPU_LAYERS_ENV
    if text == "CRASH":
        assert "simulated crash" in e.value.message
    a.load()  # what the manager does for the next job
    assert a.generate("好。", language=None, reference=None, max_frames=100, seed=1).frames > 0
    a.unload()


def test_rejected_request_keeps_the_server(make_adapter):
    a = make_adapter()
    a.load()
    with pytest.raises(TTSError) as e:
        a.generate("REJECT", language=None, reference=None, max_frames=100, seed=1)
    assert e.value.code == "model_request_rejected" and "context" in e.value.message and a.loaded


@pytest.mark.parametrize("mode,code", [("missing_lib", "model_not_installed"), ("no_gpu", "gpu_unavailable"),
                                       ("oom_load", "gpu_out_of_memory"), ("wrong_id", "model_runtime_failed"),
                                       ("never_ready", "model_runtime_timeout")])
def test_load_failures(make_adapter, monkeypatch, mode, code):
    monkeypatch.setenv("FAKE_AC_MODE", mode)
    a = make_adapter(load_timeout_seconds=3)
    with pytest.raises(TTSError) as e:
        a.load()
    assert e.value.code == code, e.value.message
    assert a.proc is None and a.tmpdir is None and not a.loaded


def test_port_taken_is_retried(make_adapter, monkeypatch):
    monkeypatch.setenv("FAKE_AC_MODE", "bind_busy")
    monkeypatch.setenv("FAKE_AC_BIND_FAILS", "2")
    a = make_adapter()
    a.load()
    assert a.loaded
    a.unload()


def test_missing_runtime_and_weights(make_adapter, tmp_path):
    a = make_adapter()
    a.env_dir = tmp_path / "nowhere"
    assert not a.installed()
    with pytest.raises(TTSError) as e:
        a.load()
    assert e.value.code == "model_not_installed" and e.value.details["install_command"] == "scripts/install_fish_drama3.sh"
    b = make_adapter()
    b.weights_path = lambda: None
    with pytest.raises(TTSError) as e:
        b.load()
    assert e.value.code == "model_weights_missing" and "hf download Org/Drama m.gguf" in e.value.details["download_command"]


def test_server_that_ignores_sigterm_is_killed_and_reaped(make_adapter, monkeypatch):
    monkeypatch.setenv("FAKE_AC_IGNORE_TERM", "1")
    a = make_adapter()
    a.load()
    proc = a.proc.proc
    a.unload()
    assert proc.returncode == -signal.SIGKILL and gone(proc.pid)


def test_server_dies_with_the_service(tmp_path):
    """PR_SET_PDEATHSIG: a service killed with SIGKILL (no cleanup) takes the server with it."""
    script = tmp_path / "service.py"
    script.write_text(textwrap.dedent("""
        import os, signal, sys
        from pathlib import Path
        from local_tts.adapters.sfx_worker import ChildProcess
        p = ChildProcess([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), "sleeper",
                         die_with_parent=True)
        p.start()
        print(p.pid, flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    """))
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30)
    pid = int(out.stdout.split()[0])
    end = time.monotonic() + 5
    while not gone(pid) and time.monotonic() < end:
        time.sleep(0.05)
    assert gone(pid)


def test_cpu_expert_layers_override(make_adapter, monkeypatch):
    monkeypatch.setenv(fish_drama3.CPU_LAYERS_ENV, "24")
    a = make_adapter()
    assert a.cpu_layers == 24
    for bad in ("41", "-1", "x", "2.5"):
        monkeypatch.setenv(fish_drama3.CPU_LAYERS_ENV, bad)
        with pytest.raises(ValueError, match="cpu_expert_layers"):
            make_adapter()


def test_perf_mode_option_and_override(make_adapter, monkeypatch):
    """off (the default) is not sent; cuda_perf is a session option. The machine's variable beats models.yaml,
    and a bad value (an unquoted YAML off arrives as False) is an error, not a silent default."""
    assert make_adapter().perf_mode == "off"
    a = make_adapter(perf_mode="cuda_perf")
    a.load()
    sent = json.loads(Path(a.tmpdir, "server.json").read_text())["models"][0]["session_options"]
    assert sent["fish_drama3.perf_mode"] == "cuda_perf" and a.status()["perf_mode"] == "cuda_perf"
    a.unload()
    monkeypatch.setenv(fish_drama3.PERF_MODE_ENV, "off")
    assert make_adapter(perf_mode="cuda_perf").perf_mode == "off"
    for bad in ("fast", "", "CUDA_PERF"):
        monkeypatch.setenv(fish_drama3.PERF_MODE_ENV, bad)
        with pytest.raises(ValueError, match="perf_mode"):
            make_adapter()
    monkeypatch.delenv(fish_drama3.PERF_MODE_ENV)
    with pytest.raises(ValueError, match="a string"):
        make_adapter(perf_mode=False)


def test_switching_models_stops_the_server(make_adapter, monkeypatch):
    monkeypatch.setitem(ADAPTERS, "gated", "tests.fakes:GatedAdapter")
    a = make_adapter()
    reg = Registry("fish-drama3", {"fish-drama3": a.entry, "other": ModelEntry("other", "gated", "", {})}, {})
    mgr = ModelManager(reg)
    mgr.adapters["fish-drama3"] = a
    mgr.acquire("fish-drama3")
    pid = a.proc.pid
    mgr.acquire("other")
    assert gone(pid) and a.proc is None and mgr.loaded_model == "other"


def test_engine_with_drama3(make_adapter, tmp_path):
    """No voice: the first take of >= 3 s conditions every later segment, and the short title before it is
    re-rendered with it; [pause] becomes exact silence at a segment cut and never reaches the model."""
    a = make_adapter()
    a.load()
    cfg = SegmentingConfig()
    text = "標題。\n\n第一段的文字比較長一點，大約有三秒多。[pause 1.5s]第二段。\n\n第三段在新的段落。"
    res = synthesize(a, SynthesisRequest(model=a.entry, voice=None, text=text, seed=3), cfg)
    sent = requests(tmp_path)
    assert [r["text"] for r in sent] == ["標題。", "第一段的文字比較長一點，大約有三秒多。", "第二段。", "第三段在新的段落。",
                                         "標題。"]
    assert ["multi_reference_cond" in r["options"] for r in sent] == [False, False, True, True, True]
    assert json.loads(sent[2]["options"]["multi_reference_cond"])[0]["text"] == sent[1]["text"]
    tl = res.timeline
    assert [t["text"] for t in tl] == ["標題。", "第一段的文字比較長一點，大約有三秒多。", "第二段。", "第三段在新的段落。"]
    assert tl[2]["start"] - tl[1]["end"] == pytest.approx(1.5, abs=0.01)  # the pause alone, no segment gap
    assert tl[3]["start"] - tl[2]["end"] == pytest.approx(cfg.paragraph_gap_seconds, abs=0.01)
    assert res.sample_rate == 44100 and res.audio.shape[0] == 1
    a.unload()


def test_split_text_pause_boundaries():
    segs = split_text("A one. [pause 1s] B two. [pause 2s] [pause 0.5s] C three.\n\nD. [pause 1s]\n\nE.", 30,
                      pause_boundaries=True)
    assert [(s.text, s.trail_silence, s.pause_after, s.paragraph_end) for s in segs] == [
        ("A one.", 1.0, True, False), ("B two.", 2.5, True, False), ("C three.", 0, False, True),
        ("D.", 1.0, False, True), ("E.", 0, False, True)]
    # models that honour inline pauses keep them inside the segment
    assert [s.text for s in split_text("A. [pause 1s] B.", 30)] == ["A. [pause 1s] B."]


def test_budget_floor_is_ten_seconds():
    from local_tts.engine import _Synthesis

    class A:
        frames_per_second = 21.5
        entry = ModelEntry("x", "x", "", {"max_new_tokens": 2048})
    s = _Synthesis.__new__(_Synthesis)
    s.adapter = A()
    assert s._budget("好。") >= 215  # at least 10 s at 21.5 frames/s


# --- server rules (fake adapters; see tests/fakes.py) --------------------------------------------------

def wav(seconds=4.0, sr=16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, (0.2 * np.sin(np.arange(int(seconds * sr)) / 7)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_language_and_markup_rejected_for_drama3(client):
    r = client.post("/v1/audio/speech", json={"model": "fish-drama3", "input": "你好。", "language": "zh"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_parameter"
    assert r.json()["error"]["supported"] == ["seed"]
    r = client.post("/v1/jobs", json={"model": "fish-drama3", "input": "<|speaker:0|>你好。"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_markup"
    r = client.post("/v1/jobs", json={"model": "fish-drama3", "clips": [{"id": "a", "input": "好"},
                                                                         {"id": "b", "input": "<|x|>"}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_markup"
    # MOSS takes the same text (its markup rules are its own)
    assert client.post("/v1/jobs", json={"input": "[laughs] 你好。", "language": "zh"}).status_code == 202
    info = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
    assert info["fish-drama3"]["options"] == ["seed"] and info["fish-drama3"]["voice_needs_transcript"] is True
    assert info["moss-tts-local-v1.5"]["voice_needs_transcript"] is False
    assert info["fish-drama3"]["sample_rate"] == 44100


def test_register_voice_transcript_rules(client, user_voices):
    put = lambda name, **q: client.put(f"/v1/voices/{name}", params=q, content=wav())  # noqa: E731
    r = put("plain", language="zh")
    assert r.status_code == 201 and r.json()["models"] == ["moss-tts-local-v1.5"]
    assert r.json()["skipped_models"] == [{"model": "fish-drama3",
                                           "reason": "needs a transcript of the recording (pass transcript)"}]
    r = put("both", language="zh", transcript="  這是參考錄音。 ")
    assert r.status_code == 201 and r.json()["models"] == ["moss-tts-local-v1.5", "fish-drama3"]
    assert r.json()["transcript"] == "這是參考錄音。" and r.json()["skipped_models"] == []
    r = put("explicit", models="fish-drama3")
    assert r.status_code == 400 and r.json()["error"]["code"] == "transcript_required"
    for bad in ("   ", "x" * 1001):
        r = put("bad", transcript=bad)
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_transcript"
    # a language one model lacks (the fake MOSS knows only zh): skipped by default, an error when named
    r = put("en_voice", language="en", transcript="Hello there.")
    assert r.status_code == 201 and r.json()["models"] == ["fish-drama3"] and r.json()["language"] == "en"
    assert r.json()["skipped_models"] == [{"model": "moss-tts-local-v1.5", "reason": "does not support language 'en'"}]
    r = put("en2", language="en", transcript="Hello there.", models="moss-tts-local-v1.5")
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_language"
    voices = {v["name"]: v for v in client.get("/v1/voices").json()["data"]}
    assert voices["both"]["transcript"] == "這是參考錄音。" and voices["plain"]["transcript"] is None
    assert "fish-drama3" in voices["demo_en"]["models"] and voices["demo_en"]["transcript"]
    r = client.post("/v1/jobs", json={"model": "fish-drama3", "input": "好。", "voice": "plain"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "incompatible_voice"
    assert "transcript" in r.json()["error"]["message"]  # says how to make the voice usable
    r = client.post("/v1/jobs", json={"model": "moss-tts-local-v1.5", "input": "好。", "voice": "en_voice"})
    assert r.status_code == 400 and "transcript" not in r.json()["error"]["message"]


def test_voices_file_needs_transcript_for_drama3(monkeypatch, tmp_path):
    from local_tts import config as config_module
    (tmp_path / "models.yaml").write_text(fakes.models_yaml())
    (tmp_path / "ref.wav").write_bytes(wav())
    (tmp_path / "voices.yaml").write_text(
        f"voices:\n  v:\n    reference_audio: {tmp_path / 'ref.wav'}\n    models: [fish-drama3]\n")
    monkeypatch.setattr(config_module, "CONFIG_DIR", tmp_path)
    with pytest.raises(ValueError, match="transcript"):
        config_module.load_registry()
    (tmp_path / "voices.yaml").write_text(
        f"voices:\n  v:\n    reference_audio: {tmp_path / 'ref.wav'}\n    transcript: 好。\n    models: [fish-drama3]\n")
    assert config_module.load_registry().voices["v"].transcript == "好。"


def test_runtime_not_installed_fails_before_queueing(client, monkeypatch):
    from tests.fakes import GatedDrama3Adapter
    monkeypatch.setattr(GatedDrama3Adapter, "installed", lambda self: False)
    r = client.post("/v1/jobs", json={"model": "fish-drama3", "input": "你好。"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_not_installed"


def test_malformed_http_replies_fail_fast():
    from local_tts.adapters.fish_drama3 import RuntimeFailure, _parse_response
    ok = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n"
    assert _parse_response(ok, "/x") == (200, b"abc")
    for raw in (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n-3\r\nabc",  # signed size
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcXY0\r\n\r\n",  # no CRLF
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab",  # cut short
                b"HTTP/1.1 200 OK\r\nContent-Length: " + b"9" * 5000 + b"\r\n\r\n{}",  # huge number
                b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n{}",  # closed early
                b"garbage\r\n\r\n"):
        t = time.monotonic()
        with pytest.raises(RuntimeFailure):
            _parse_response(raw, "/x")
        assert time.monotonic() - t < 1


def test_compressed_or_oversized_audio_is_rejected_before_decoding(make_adapter):
    import base64
    a = make_adapter()
    buf = io.BytesIO()
    sf.write(buf, np.zeros(2048 * 4, np.float32), 44100, format="FLAC")
    codes = [[0] * 4 for _ in range(10)]
    take = base64.b64encode(json.dumps({"vq_codes": codes, "text": "x"}).encode()).decode()
    reply = {"audio": base64.b64encode(buf.getvalue()).decode(), "sample_rate": 44100, "channels": 1,
             "custom_schema_output": {"data": {"frames": 4, "reached_limit": False}},
             "artifacts": [{"id": "drama3_take", "payload": take}]}
    from local_tts.adapters.fish_drama3 import RuntimeFailure
    with pytest.raises(RuntimeFailure, match="FLAC"):
        a._parse(json.dumps(reply).encode(), 10)
    buf = io.BytesIO()
    sf.write(buf, np.zeros(2048 * 400, np.float32), 44100, format="WAV", subtype="PCM_16")
    reply["audio"] = base64.b64encode(buf.getvalue()).decode()  # 400 frames of audio for 4 frames
    with pytest.raises(RuntimeFailure, match="samples for 4 frames"):
        a._parse(json.dumps(reply).encode(), 10)


def test_server_that_died_between_segments_is_reaped(make_adapter):
    a = make_adapter()
    a.load()
    a.generate("好。", language=None, reference=None, max_frames=100, seed=1)
    proc, tmp = a.proc.proc, a.tmpdir
    os.killpg(proc.pid, signal.SIGKILL)
    end = time.monotonic() + 5
    while a.loaded and time.monotonic() < end:
        time.sleep(0.05)
    with pytest.raises(TTSError) as e:
        a.generate("好。", language=None, reference=None, max_frames=100, seed=1)
    assert e.value.code == "model_runtime_failed" and "killed by signal 9" in e.value.message
    assert a.proc is None and proc.returncode is not None and not Path(tmp).exists()


def test_pause_markers_stay_on_one_line():
    from local_tts.text import pause_values
    assert pause_values("Hello [pause\n\n1s] World") == [] and pause_values("a [pause 1.5 s] b") == [1.5]
    assert [s.text for s in split_text("A. [pause 1s] B.", 30, pause_boundaries=True)] == ["A.", "B."]


def test_child_gets_a_private_persistent_jit_cache(make_adapter, monkeypatch, tmp_path):
    """The release has no machine code for GPUs newer than sm_90: without a cache that keeps the JIT
    result, every load recompiles its PTX (tens of seconds)."""
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)
    monkeypatch.delenv("CUDA_CACHE_MAXSIZE", raising=False)
    monkeypatch.setenv("LOCAL_TTS_CACHE_DIR", str(tmp_path / "cache"))
    env = make_adapter()._env()
    assert env["CUDA_CACHE_PATH"] == str(tmp_path / "cache" / "cuda-jit")
    assert env["CUDA_CACHE_MAXSIZE"] == str(4 << 30)
    monkeypatch.setenv("CUDA_CACHE_PATH", "/elsewhere")  # the machine's own choice wins
    monkeypatch.setenv("CUDA_CACHE_MAXSIZE", "123")
    env = make_adapter()._env()
    assert (env["CUDA_CACHE_PATH"], env["CUDA_CACHE_MAXSIZE"]) == ("/elsewhere", "123")
