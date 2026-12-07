#!/usr/bin/env bash
# Release build of the engine and the three apps on Linux (Fedora).
# Needs: sudo dnf install ffmpeg-free-devel clang
# .cargo/config.toml points at the Windows FFmpeg/libclang; these variables override it.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# FFmpeg in the layout the bindings expect (include/, lib/), linking to the system copy.
mkdir -p ThirdParty/ffmpeg-linux/bin
ln -sfn /usr/include/ffmpeg ThirdParty/ffmpeg-linux/include
if [ -e /usr/lib64/libavcodec.so ]; then
    ln -sfn /usr/lib64 ThirdParty/ffmpeg-linux/lib
else
    # Only the runtime libraries are installed (no ffmpeg-devel): give the linker their unversioned names. The game itself
    # calls no FFmpeg function (they are dropped at link time), so the version does not matter here.
    [ -L ThirdParty/ffmpeg-linux/lib ] && rm ThirdParty/ffmpeg-linux/lib
    mkdir -p ThirdParty/ffmpeg-linux/lib
    for name in avcodec avformat avutil swresample swscale avdevice avfilter; do
        so=$(ls /usr/lib64/lib$name.so.[0-9]* 2>/dev/null | head -1)
        [ -n "$so" ] && ln -sfn "$so" ThirdParty/ffmpeg-linux/lib/lib$name.so
    done
fi

export FFMPEG_DIR="$PWD/ThirdParty/ffmpeg-linux"
export LIBCLANG_PATH=/usr/lib64
cargo build --release --workspace "$@"
