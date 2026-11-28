"""Drive the real tts-mcp over stdio against the running service with model fish-drama3: Chinese and English
long text, each without and with a registered voice (pending jobs followed with get_speech_job), plus the
rejected `language` option.
Usage: drama3_mcp_stdio.py <out_dir> <zh_text_file> <en_text_file> <zh_voice> <en_voice>
Writes <out_dir>/mcp_stdio.json and mcp_*.wav; exits non-zero on failure."""
import asyncio
import json
import os
import sys
import time

import mcp
import mcp.client.stdio

OUT = os.path.abspath(sys.argv[1])
ZH, EN = (open(p, encoding="utf-8").read() for p in sys.argv[2:4])
ZH_VOICE, EN_VOICE = sys.argv[4:6]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The SDK starts the server with a minimal environment: pass LOCAL_TTS_URL so it talks to the same service.
SERVER = mcp.StdioServerParameters(command=os.path.join(ROOT, ".venv/bin/tts-mcp"),
                                   env={**mcp.client.stdio.get_default_environment(),
                                        **{k: v for k, v in os.environ.items() if k.startswith("LOCAL_TTS_")}})


async def main() -> int:
    log = []
    try:
        return await run(log)
    except BaseException as e:
        log.append({"failure": f"{type(e).__name__}: {e}"})
        raise
    finally:  # keep this run's record even when it fails
        json.dump(log, open(f"{OUT}/mcp_stdio.json", "w"), ensure_ascii=False, indent=2)


async def speak(c, log: list, name: str, text: str, voice) -> dict:
    args = {"text": text, "model": "fish-drama3", "output_path": f"{OUT}/{name}.wav", "overwrite": True,
            "timeline": True, "wait_seconds": 30, "seed": 11}
    if voice:
        args["voice"] = voice
    t0 = time.monotonic()
    r = await c.call_tool("generate_speech", args)
    assert not r.is_error, r.content
    res = r.structured_content
    while res["status"] == "pending":
        r = await c.call_tool("get_speech_job", res["next"]["arguments"] | {"wait_seconds": 45})
        assert not r.is_error, r.content
        res = r.structured_content
    log.append({"call": name, "elapsed": round(time.monotonic() - t0, 1), "result": res})
    assert res["status"] == "completed" and res["sample_rate"] == 44100 and res["channels"] == 1, res
    assert res["model"] == "fish-drama3" and res["voice"] == voice, res
    return res


async def run(log: list) -> int:
    async with mcp.Client(SERVER) as c:
        models = {m["id"]: m for m in (await c.call_tool("list_models", {})).structured_content["result"]}
        log.append({"list_models": models.get("fish-drama3")})
        assert models["fish-drama3"]["options"] == ["seed"] and models["fish-drama3"]["voice_needs_transcript"]
        r = await c.call_tool("generate_speech", {"text": "你好。", "model": "fish-drama3", "language": "zh",
                                                  "output_path": f"{OUT}/mcp_rejected.wav"})
        log.append({"call": "language rejected", "is_error": r.is_error, "content": r.content[0].text[:300]})
        assert r.is_error and "unsupported_parameter" in r.content[0].text
        # no model: the default speech model is fish-drama3
        r = await c.call_tool("generate_speech", {"text": "沒有指定模型。", "output_path": f"{OUT}/mcp_default.wav",
                                                  "overwrite": True})
        log.append({"call": "default model", "result": r.structured_content})
        assert not r.is_error and r.structured_content["model"] == "fish-drama3", r.content
        voices = {v["name"]: v for v in (await c.call_tool("list_voices", {"model": "fish-drama3"})).structured_content["result"]}
        assert ZH_VOICE in voices and EN_VOICE in voices and voices[ZH_VOICE]["transcript"], voices.keys()
        for name, text, voice in (("mcp_zh_long", ZH, None), ("mcp_zh_long_voice", ZH, ZH_VOICE),
                                  ("mcp_en_long", EN, None), ("mcp_en_long_voice", EN, EN_VOICE)):
            await speak(c, log, name, text, voice)
    for e in log:
        print(json.dumps(e, ensure_ascii=False)[:300])
    return 0


sys.exit(asyncio.run(main()))
