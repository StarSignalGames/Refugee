#!/usr/bin/env bash
# Release build of the engine and the three apps on Linux (Fedora).
# Needs: sudo dnf install ffmpeg-free-devel clang
# .cargo/config.toml points at the Windows FFmpeg/libclang; these variables override it.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# FFmpeg in the layout the bindings expect (include/, lib/), linking to the system copy.
mkdir -p ThirdParty/ffmpeg-linux/bin
ln -sfn /usr/include/ffmpeg ThirdParty/ffmpeg-linux/include
ln -sfn /usr/lib64 ThirdParty/ffmpeg-linux/lib

export FFMPEG_DIR="$PWD/ThirdParty/ffmpeg-linux"
export LIBCLANG_PATH=/usr/lib64
cargo build --release --workspace "$@"
