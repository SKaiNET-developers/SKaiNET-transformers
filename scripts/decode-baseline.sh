#!/usr/bin/env bash
# Decode speed and peak memory of a GGUF model through skainet-decode, one run after another.
#
# Usage: scripts/decode-baseline.sh <model.gguf> [steps] [runs] [heap]
#
# heap is the JVM limit, 4g unless given. The weights are mapped and do not count towards it.
#
# Linux only. Do not pin this to fewer than 4 CPUs to measure "one core": the native packed kernels
# always use 4 busy-waiting threads (SKAINET_MATMUL_THREADS, fixed when the engine is built), and
# on fewer CPUs they wait for each other. On one CPU that is about 25 times slower.
set -euo pipefail

MODEL="$(realpath "$1")"; STEPS="${2:-64}"; RUNS="${3:-3}"; HEAP="${4:-4g}"
cd "$(dirname "$0")/.."
LIB="llm-apps/skainet-decode/build/install/skainet-decode/lib"
[[ -d "$LIB" ]] || ./gradlew -q --no-configuration-cache :llm-apps:skainet-decode:installDist

echo "$(basename "$MODEL"), $STEPS steps, heap $HEAP"
for ((run = 1; run <= RUNS; run++)); do
  out="$(mktemp)"
  java --enable-preview --add-modules jdk.incubator.vector -Xmx"$HEAP" -cp "$LIB/*" \
    sk.ainet.apps.decode.MainKt -m "$MODEL" -p "The first ten prime numbers are" -s "$STEPS" >"$out" 2>&1 &
  pid=$!
  # RssAnon is heap and native memory; RssFile is mostly the mapped model. VmHWM is the peak of both.
  peak=0; anon=0; file=0
  while kill -0 "$pid" 2>/dev/null; do
    while read -r key value _; do
      case "$key" in
        VmHWM:) if ((value > peak)); then peak=$value; fi ;;
        RssAnon:) if ((value > anon)); then anon=$value; fi ;;
        RssFile:) if ((value > file)); then file=$value; fi ;;
      esac
    done < <(cat "/proc/$pid/status" 2>/dev/null)
    sleep 0.2
  done
  if ! wait "$pid"; then cat "$out"; rm -f "$out"; exit 1; fi
  awk -v run="$run" -v p="$peak" -v a="$anon" -v f="$file" '
    /^  prefill/ {prefill=$(NF-1)} /^  decode/ {decode=$(NF-1)} /^  ttft/ {ttft=$2}
    END {gsub(/\(/,"",prefill); gsub(/\(/,"",decode)
         printf "run %d: decode %s tok/s, prefill %s tok/s, ttft %s ms, peak RSS %d MiB (anon %d, file %d)\n",
                run, decode, prefill, ttft, p/1024, a/1024, f/1024}' "$out"
  rm -f "$out"
done
