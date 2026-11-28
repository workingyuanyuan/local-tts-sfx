#!/bin/bash
# fish-drama3 (the default speech model) acceptance against the running service (needs the Drama 3 runtime and weights, and the GPU):
# tts CLI checks (rejected options and markup, voice transcripts), Chinese and English long text with and
# without a registered voice, the worst case for the context (a 28 s reference and a ~29 s segment), then
# tts-mcp over stdio (scripts/drama3_mcp_stdio.py). Each generation takes ~/.cache/gpu-test.lock for its
# own duration only (never for the whole script: `asr` and other GPU tools wait on it).
# Every check asserts its outcome; raw output goes to <out_dir>.
# Usage: scripts/drama3_run.sh <out_dir> [zh_voice] [en_voice]   (defaults: demo_zh_female, demo_en)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$(realpath -m "$1")
ZH_VOICE=${2:-demo_zh_female}
EN_VOICE=${3:-demo_en}
# Only a new directory or one this script made (it deletes the WAVs of its previous run there).
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ] && [ ! -e "$OUT/.drama3_run" ]; then
  echo "$OUT exists and was not made by this script; give a new directory" >&2; exit 2
fi
mkdir -p "$OUT" && touch "$OUT/.drama3_run"
cd "$ROOT"
TAG=$(date +%s)-$$
TMP_VOICE=drama3_accept_$TAG   # unique: an existing voice is never replaced or removed
CTX_VOICE=drama3_ctx_$TAG
TTS=.venv/bin/tts
LOCK=${GPU_LOCK:-$HOME/.cache/gpu-test.lock}
FAIL=0
gpu() { if command -v flock >/dev/null; then flock "$LOCK" "$@"; else "$@"; fi; }
check() {  # <name> <expected exit> <expected error code or -> -- command...
  local name=$1 want=$2 code=$3; shift 4
  "$@" > "$OUT/$name.out" 2> "$OUT/$name.err"
  local got=$?
  local ok=1
  [ "$got" = "$want" ] || ok=0
  if [ "$code" != - ]; then grep -q "\"code\": \"$code\"" "$OUT/$name.err" || ok=0; fi
  echo "$([ $ok = 1 ] && echo PASS || echo FAIL) $name (exit $got, want $want${code:+, $code})" | tee -a "$OUT/summary.txt"
  [ $ok = 1 ] || FAIL=1
}
assert() {  # <name> <python expression over d = JSON of <name>.out>
  if .venv/bin/python -I -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if ($2) else 1)" "$OUT/$1.out"; then
    echo "PASS $1: $2" | tee -a "$OUT/summary.txt"
  else
    echo "FAIL $1: $2" | tee -a "$OUT/summary.txt"; FAIL=1
  fi
}
: > "$OUT/summary.txt"
rm -f "$OUT"/*.wav

ZH=tests/data/long_zh.txt
EN=tests/data/long_en.txt
check health 0 - -- $TTS health --json
assert health 'd["runtimes"]["fish-drama3"]["installed"] and d["runtimes"]["fish-drama3"]["weights_cached"]'
check models 0 - -- $TTS models --json
assert models 'any(m["id"] == "fish-drama3" and m["options"] == ["seed"] and m["voice_needs_transcript"] and m["default"] for m in d)'
# the default speech model: no -m
check default_model 0 - -- gpu $TTS say "這一句沒有指定模型。" -o "$OUT/default_model.wav" --json
assert default_model 'd["model"] == "fish-drama3" and d["sample_rate"] == 44100 and d["channels"] == 1'
check default_language_rejected 1 unsupported_parameter -- $TTS say "你好。" -l zh -o "$OUT/x.wav"
check language_rejected 1 unsupported_parameter -- $TTS say "你好。" -m fish-drama3 -l zh -o "$OUT/x.wav"
check markup_rejected 1 unsupported_markup -- $TTS say "<|speaker:0|>你好。" -m fish-drama3 -o "$OUT/x.wav"
check voice_needs_transcript 1 transcript_required -- $TTS add-voice "$TMP_VOICE" "$ROOT/assets/voices/demo_en.wav" -m fish-drama3
check voice_skipped 0 - -- $TTS add-voice "$TMP_VOICE" "$ROOT/assets/voices/demo_en.wav" -l en --json
if [ -s "$OUT/voice_skipped.out" ]; then  # registered by this run: ours to remove
  assert voice_skipped '"fish-drama3" not in d["models"] and [s["model"] for s in d["skipped_models"]] == ["fish-drama3"]'
  check voice_not_for_drama 1 incompatible_voice -- $TTS say "Hello." -m fish-drama3 -v "$TMP_VOICE" -o "$OUT/x.wav"
  check remove_tmp 0 - -- $TTS remove-voice "$TMP_VOICE"
fi

for spec in "zh_long:$ZH:" "zh_long_voice:$ZH:$ZH_VOICE" "en_long:$EN:" "en_long_voice:$EN:$EN_VOICE"; do
  IFS=: read -r name file voice <<< "$spec"
  check "$name" 0 - -- gpu $TTS say -f "$file" -m fish-drama3 ${voice:+-v "$voice"} -o "$OUT/$name.wav" --seed 7 --timeline --json
  assert "$name" 'd["sample_rate"] == 44100 and d["channels"] == 1 and d["model"] == "fish-drama3" and not d.get("warnings")'
done

# Worst case for the 4096-token context: a 28 s reference (cut from en_long) and a segment estimated at ~29 s.
.venv/bin/python -I - "$OUT" <<'EOF'
import json, subprocess, sys
out = sys.argv[1]
# the longest segment a voice may use (registered references are at most 30 s)
seg = max((t for t in json.load(open(f"{out}/en_long.out"))["timeline"] if t["end"] - t["start"] <= 29.5),
          key=lambda t: t["end"] - t["start"])
subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(seg["start"]), "-to", str(seg["end"]), "-i",
                f"{out}/en_long.wav", f"{out}/ctx_ref.wav"], check=True)
open(f"{out}/ctx_ref.txt", "w").write(seg["text"])
print(f"context reference: {seg['end'] - seg['start']:.1f} s")
EOF
check ctx_voice 0 - -- $TTS add-voice "$CTX_VOICE" "$OUT/ctx_ref.wav" -l en -m fish-drama3 -t "$(cat "$OUT/ctx_ref.txt")" --json
cat > "$OUT/ctx_target.txt" <<'EOF'
Scientists who study animal migration often say that the monarch is a puzzle with many missing pieces, because the insects that fly south each autumn have never made the trip before, yet they reach the same mountain forests their great grandparents left months earlier, and researchers still argue about how much of that skill comes from the angle of the sun, the shape of the land below, and a tiny magnetic compass inside their bodies that nobody has yet managed to fully explain in any laboratory.
EOF
if [ -s "$OUT/ctx_voice.out" ]; then
  check ctx_long 0 - -- gpu $TTS say -f "$OUT/ctx_target.txt" -m fish-drama3 -v "$CTX_VOICE" -o "$OUT/ctx_long.wav" --seed 7 --timeline --json
  assert ctx_long 'd["segments"] == 1 and d["duration_seconds"] > 20 and not d.get("warnings")'
  check ctx_remove 0 - -- $TTS remove-voice "$CTX_VOICE"
fi

if gpu .venv/bin/python scripts/drama3_mcp_stdio.py "$OUT" "$ZH" "$EN" "$ZH_VOICE" "$EN_VOICE" > "$OUT/mcp.out" 2> "$OUT/mcp.err"; then
  echo "PASS mcp_stdio" | tee -a "$OUT/summary.txt"
else
  echo "FAIL mcp_stdio (see $OUT/mcp.err)" | tee -a "$OUT/summary.txt"; FAIL=1
fi
echo "$([ $FAIL = 0 ] && echo ALL PASS || echo SOME FAILED); summary in $OUT/summary.txt"
exit $FAIL
