#!/data/data/com.termux/files/usr/bin/bash
#
# install.sh - bootstrap the llama.cpp-legacy-gpu fork (PrismML-merged) on Termux.
#
# Installs build dependencies, clones + builds the fork for the phone CPU
# (NEON dotprod), pulls the tuned GGUF models, and installs the `llama-start`
# launcher. Optionally installs opencode2 (native Android build) as an agent
# front-end. Designed for a fresh / unburdened Termux instance and re-runnable.
#
# Usage:
#   bash install.sh [options]
#     --dir DIR        install dir            (default: $HOME/llama.cpp-legacy-gpu)
#     --branch BR      git branch             (default: main)
#     --models LIST    comma list or "all"    (default: qwen3.5-4b-q4_0,gemma-270m-q8_0)
#     --jobs N         build parallelism      (default: nproc)
#     --march FLAGS    CPU arch flags         (default: armv8.2-a+dotprod+fp16)
#     --vulkan         attempt a Vulkan build (default: off; see note below)
#     --opencode       install opencode2 + provider config
#     --no-models      skip model downloads
#
# Model catalog keys: bonsai-27b-ptq1, qwen3.5-9b-q4_0, qwen3.5-4b-q4_0, gemma-270m-q8_0
#
# Vulkan note: the upstream gated_delta_net_cm.comp shader needs
# GL_EXT_cooperative_matrix_maintenance1, which Termux glslang does not support
# yet, so the default build is CPU-only. --vulkan naturalizes the system
# libvulkan and tries anyway; it will currently fail on the GDN coopmat shader.
#
set -euo pipefail

PREFIX="${PREFIX:-/data/data/com.termux/files/usr}"
HOME="${HOME:-/data/data/com.termux/files/home}"
REPO_URL="https://github.com/h3rb3rn/llama.cpp-legacy-gpu.git"

DIR="$HOME/llama.cpp-legacy-gpu"
BRANCH="main"
MODELS="qwen3.5-4b-q4_0,gemma-270m-q8_0"
JOBS="$(nproc 2>/dev/null || echo 4)"
MARCH="armv8.2-a+dotprod+fp16"
VULKAN=0
OPENCODE=0
NO_MODELS=0

log() { printf '\033[1;32m[install]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dir) DIR="$2"; shift 2;;
    --branch) BRANCH="$2"; shift 2;;
    --models) MODELS="$2"; shift 2;;
    --jobs) JOBS="$2"; shift 2;;
    --march) MARCH="$2"; shift 2;;
    --vulkan) VULKAN=1; shift;;
    --opencode) OPENCODE=1; shift;;
    --no-models) NO_MODELS=1; shift;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) die "unknown option: $1";;
  esac
done

# Termux /tmp is often not writable; keep scratch under $HOME.
export TMPDIR="$HOME/tmp"; mkdir -p "$TMPDIR"
MODELS_DIR="$HOME/models"; mkdir -p "$MODELS_DIR"

# --- 1. dependencies ---------------------------------------------------------
log "installing Termux build dependencies"
pkg update -y >/dev/null 2>&1 || warn "pkg update failed (continuing)"
pkg install -y clang cmake ninja git wget patchelf libandroid-spawn ripgrep python shaderc >/dev/null
# shaderc provides the real glslc (Termux otherwise symlinks glslc -> glslangValidator).

if [ "$VULKAN" -eq 1 ]; then
  pkg install -y libvulkan >/dev/null 2>&1 || true
fi

# --- 2. clone the fork -------------------------------------------------------
if [ -d "$DIR/.git" ]; then
  log "updating existing checkout in $DIR"
  git -C "$DIR" fetch --depth 1 origin "$BRANCH"
  git -C "$DIR" checkout -q "$BRANCH" 2>/dev/null || git -C "$DIR" checkout -q -b "$BRANCH" "origin/$BRANCH"
  git -C "$DIR" reset --hard -q "origin/$BRANCH"
else
  log "cloning $REPO_URL ($BRANCH) -> $DIR"
  git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$DIR"
fi

# --- 3. build ----------------------------------------------------------------
BUILD="$DIR/build"
mkdir -p "$BUILD"
VULKAN_FLAG="OFF"
if [ "$VULKAN" -eq 1 ]; then
  # Naturalize the system Vulkan loader for Termux (bionic vs glibc linkage).
  if [ -f /system/lib64/libvulkan.so ]; then
    log "naturalizing system libvulkan"
    cp -f /system/lib64/libvulkan.so "$PREFIX/lib/libvulkan_android.so"
    patchelf --set-rpath "$PREFIX/lib" "$PREFIX/lib/libvulkan_android.so" || true
    patchelf --replace-needed libz.so libz_system.so "$PREFIX/lib/libvulkan_android.so" 2>/dev/null || true
    VULKAN_FLAG="ON"
  else
    warn "no /system/lib64/libvulkan.so; staying CPU-only"
  fi
fi

log "configuring cmake (CPU march=$MARCH, Vulkan=$VULKAN_FLAG)"
cmake -S "$DIR" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DGGML_VULKAN="$VULKAN_FLAG" \
  -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_SYCL=OFF -DGGML_OPENVINO=OFF -DGGML_HEXAGON=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF \
  -DCMAKE_C_FLAGS="-O3 -march=$MARCH" \
  -DCMAKE_CXX_FLAGS="-O3 -march=$MARCH" \
  ${VULKAN_FLAG:+-DVulkan_LIBRARY="$PREFIX/lib/libvulkan_android.so"} >/dev/null

log "building llama-server / llama-cli / llama-bench (-j$JOBS)"
cmake --build "$BUILD" --target llama-server llama-cli llama-bench -j"$JOBS"

# --- 4. models ---------------------------------------------------------------
# key|url|approx-size
CATALOG="bonsai-27b-ptq1|https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf|5.99GB
qwen3.5-9b-q4_0|https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_0.gguf|5.38GB
qwen3.5-4b-q4_0|https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_0.gguf|2.58GB
gemma-270m-q8_0|https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q8_0.gguf|292MB"

pull_model() {
  local key="$1" line url fname
  line="$(printf '%s\n' "$CATALOG" | grep "^$key|" || true)"
  [ -n "$line" ] || { warn "unknown model key: $key (skipped)"; return 0; }
  url="$(printf '%s' "$line" | cut -d'|' -f2)"
  fname="$(basename "$url")"
  if [ -s "$MODELS_DIR/$fname" ]; then
    log "model present: $fname"
  else
    log "pulling $key -> $MODELS_DIR/$fname"
    wget -q -c -O "$MODELS_DIR/$fname" "$url" || { warn "download failed: $key"; return 0; }
  fi
}

if [ "$NO_MODELS" -eq 0 ]; then
  if [ "$MODELS" = "all" ]; then
    while IFS='|' read -r key url size; do pull_model "$key"; done <<< "$CATALOG"
  else
    IFS=',' read -ra KEYS <<< "$MODELS"
    for key in "${KEYS[@]}"; do pull_model "$(printf '%s' "$key" | xargs)"; done
  fi
fi

# --- 5. launcher -------------------------------------------------------------
log "installing launcher -> $PREFIX/bin/llama-start"
cp -f "$DIR/scripts/termux/start.sh" "$PREFIX/bin/llama-start"
chmod +x "$PREFIX/bin/llama-start"
# Persist the install/model dirs for the launcher.
cat > "$HOME/.llama-edge.env" <<EOF
LLAMA_EDGE_DIR="$DIR"
LLAMA_EDGE_MODELS="$MODELS_DIR"
EOF

# --- 6. opencode2 (optional) -------------------------------------------------
if [ "$OPENCODE" -eq 1 ]; then
  log "installing opencode2 (native Android build, works on Play Termux)"
  OC_ZIP="$TMPDIR/opencode2.zip"
  wget -q -O "$OC_ZIP" "https://github.com/guysoft/opencode-termux/releases/download/v1.0.3-rc3/opencode2-1.0.3rc3-android-aarch64.zip" \
    || warn "opencode2 download failed"
  if [ -s "$OC_ZIP" ]; then
    OC_EX="$TMPDIR/opencode2-extract"; mkdir -p "$OC_EX"
    unzip -oq "$OC_ZIP" -d "$OC_EX"
    mkdir -p "$PREFIX/libexec/opencode2"
    mv -f "$OC_EX/opencode2" "$PREFIX/bin/opencode2"; chmod +x "$PREFIX/bin/opencode2"
    mv -f "$OC_EX/opencode2.bin" "$OC_EX/libopentui.so" "$PREFIX/libexec/opencode2/"
    chmod +x "$PREFIX/libexec/opencode2/opencode2.bin"
    mkdir -p "$HOME/.config/opencode"
    cat > "$HOME/.config/opencode/opencode.json" <<'JSON'
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "llamacpp": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "llama.cpp (edge)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "qwen3.5-4b-q4_0": { "name": "Qwen3.5 4B Q4_0", "limit": { "context": 65536, "output": 8192 } },
        "gemma-270m-q8_0": { "name": "Gemma-3 270M Q8_0", "limit": { "context": 32768, "output": 8192 } }
      }
    }
  },
  "model": "llamacpp/qwen3.5-4b-q4_0"
}
JSON
    log "opencode2 installed; run: llama-start qwen3.5-4b-q4_0 --daemon  then  opencode2"
  fi
fi

log "done. binaries: $BUILD/bin"
log "start a model:  llama-start qwen3.5-4b-q4_0 --daemon"
log "model catalog:  bonsai-27b-ptq1 qwen3.5-9b-q4_0 qwen3.5-4b-q4_0 gemma-270m-q8_0"