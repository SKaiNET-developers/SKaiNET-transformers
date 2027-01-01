#!/usr/bin/env bash
# Builds the five JNI libraries for the given Android ABIs (default: both) and puts them
# where the Android build packages them from: ../src/main/jniLibs/<abi>/.
#
#   native/build-all.sh                 # arm64-v8a and armeabi-v7a
#   native/build-all.sh arm64-v8a       # one ABI
#   native/build-all.sh --verify        # only check the libraries in jniLibs against jniLibs.sha256
#
# The libraries are not in git. A release builds them with this script (workflow
# "IREE Android Native") and refuses to publish unless they match jniLibs.sha256.
# After a change to a C source, run this script and then
#   native/build-all.sh --update-checksums
# and commit jniLibs.sha256 with the source change.
#
# Needs Docker and the image skainet/iree-android:3.11.0 (SKaiNET-IREE-tools, `make android`).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LIBS="$HERE/../src/main/jniLibs"
SUMS="$HERE/jniLibs.sha256"
NAMES=(iree-kv iree-module iree-redecode moonshine-stream whisper-session)

sha() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

case "${1:-}" in
  --verify)
    cd "$LIBS" && sha -c "$SUMS"
    exit 0 ;;
  --update-checksums)
    cd "$LIBS" && sha */*.so > "$SUMS" && cat "$SUMS"
    exit 0 ;;
esac

ABIS=("$@"); [ ${#ABIS[@]} -gt 0 ] || ABIS=(arm64-v8a armeabi-v7a)
for abi in "${ABIS[@]}"; do
  mkdir -p "$LIBS/$abi"
  for name in "${NAMES[@]}"; do
    lib="libskainet_${name//-/_}.so"
    start=$(date +%s)
    "$HERE/build-$name.sh" "$abi" --vulkan
    cp "$HERE/out/$lib" "$LIBS/$abi/$lib"
    echo "== $abi/$lib built in $(( $(date +%s) - start )) s"
  done
done
