#!/bin/bash
# Install the runtime of the speech model fish-drama3 (Fish Audio Drama 3) for this checkout:
#   1. the CUDA 12 libraries: uv sync --frozen --project workers/fish-drama3
#   2. audio.cpp's prebuilt server: the pinned release from config/models.yaml (URL + sha256), checked and
#      unpacked to workers/fish-drama3/runtime/ (not tracked)
#   3. the weights (~25 GB) in the Hugging Face cache: checked against the pinned sha256 when present;
#      downloaded only with --download-weights (otherwise the command is printed).
# Restart the service afterwards (systemctl --user restart local-tts). Needs: uv, curl, tar, sha256sum and
# the service environment (.venv, uv sync --frozen). Linux x86_64 with an NVIDIA driver for CUDA 12.8.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/.venv/bin/python
DOWNLOAD_WEIGHTS=0
SKIP_WEIGHT_CHECK=0
for arg in "$@"; do
  case $arg in
    --download-weights) DOWNLOAD_WEIGHTS=1 ;;
    --skip-weight-check) SKIP_WEIGHT_CHECK=1 ;;
    -h|--help) sed -n '2,10p' "$0"; echo "options: --download-weights, --skip-weight-check"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "audio.cpp's prebuilt server is for Linux x86_64 only" >&2; exit 1; }
for tool in uv curl tar sha256sum; do
  command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done
[ -x "$PY" ] || { echo "$ROOT/.venv is missing; run: uv sync --frozen" >&2; exit 1; }

# Pins from config/models.yaml (one source of truth): name=value lines.
eval "$("$PY" -I - "$ROOT/config/models.yaml" <<'EOF'
import shlex, sys, yaml
m = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["models"]["fish-drama3"]
a = m["audiocpp"]
for k, v in {"REPO": m["repo"], "REVISION": m["revision"], "FILE": m["file"], "WEIGHTS_SHA256": m["sha256"],
             "RUNTIME": m.get("runtime", "workers/fish-drama3"), "AC_VERSION": a["version"], "AC_URL": a["url"],
             "AC_SHA256": a["sha256"], "AC_SERVER_SHA256": a["server_sha256"]}.items():
    print(f"{k}={shlex.quote(str(v))}")
EOF
)"
case $RUNTIME in /*) RT=$RUNTIME ;; *) RT=$ROOT/$RUNTIME ;; esac

echo "== CUDA 12 libraries (uv sync --frozen --project $RUNTIME)"
uv sync --frozen --project "$RT"

echo "== audio.cpp $AC_VERSION"
DEST=$RT/runtime
if [ -x "$DEST/audiocpp_server" ] && echo "$AC_SERVER_SHA256  $DEST/audiocpp_server" | sha256sum -c --status; then
  echo "already installed: $DEST/audiocpp_server"
else
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  curl -fL --progress-bar --retry 3 -o "$TMP/release.tar.gz" "$AC_URL"
  echo "$AC_SHA256  $TMP/release.tar.gz" | sha256sum -c --quiet \
    || { echo "the downloaded release does not match the pinned sha256" >&2; exit 1; }
  mkdir "$TMP/x"
  tar -xzf "$TMP/release.tar.gz" -C "$TMP/x" --no-same-owner ./audiocpp_server ./LICENSE ./SHA256SUMS
  echo "$AC_SERVER_SHA256  $TMP/x/audiocpp_server" | sha256sum -c --quiet \
    || { echo "audiocpp_server does not match the pinned sha256" >&2; exit 1; }
  mkdir -p "$DEST"
  install -m 0755 "$TMP/x/audiocpp_server" "$DEST/.audiocpp_server.new"
  install -m 0644 "$TMP/x/LICENSE" "$DEST/LICENSE"
  install -m 0644 "$TMP/x/SHA256SUMS" "$DEST/SHA256SUMS"
  mv "$DEST/.audiocpp_server.new" "$DEST/audiocpp_server"
  echo "installed $DEST/audiocpp_server"
fi
# The server must find every library (a missing one shows here, not only when the model loads).
LIBS=$(printf '%s:' "$RT"/.venv/lib/python3*/site-packages/nvidia/*/lib)
if LD_LIBRARY_PATH="${LIBS%:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$DEST/audiocpp_server" | grep -F "not found"; then
  echo "audiocpp_server is missing the libraries above" >&2; exit 1
fi

echo "== weights $REPO/$FILE @ $REVISION"
DL=(uvx --from huggingface_hub hf download "$REPO" "$FILE" --revision "$REVISION")
find_weights() {
  "$PY" -I -c 'import sys; from huggingface_hub import try_to_load_from_cache as f
p = f(sys.argv[1], sys.argv[2], revision=sys.argv[3]); print(p if isinstance(p, str) else "")' "$REPO" "$FILE" "$REVISION"
}
WEIGHTS=$(find_weights)
if [ -z "$WEIGHTS" ] && [ $DOWNLOAD_WEIGHTS = 1 ]; then
  "${DL[@]}"
  WEIGHTS=$(find_weights)
fi
if [ -z "$WEIGHTS" ]; then
  echo "not in the Hugging Face cache. Download (~25 GB) with:"
  printf '  %q' "${DL[@]}"; echo
  echo "or rerun this script with --download-weights"
  exit 0
fi
if [ $SKIP_WEIGHT_CHECK = 1 ]; then
  echo "found $WEIGHTS (sha256 not checked)"
else
  echo "checking the sha256 of $WEIGHTS (about a minute)"
  echo "$WEIGHTS_SHA256  $WEIGHTS" | sha256sum -c --quiet \
    || { echo "the cached weights do not match the pinned sha256; delete them and download again" >&2; exit 1; }
  echo "weights ok"
fi
echo "done; restart the service: systemctl --user restart local-tts"
