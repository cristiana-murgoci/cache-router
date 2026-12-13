#!/usr/bin/env bash
# Repeat the cache-shipping cold-start comparison on one GPU machine.
#
#   ./coldstart_repeats.sh [rounds] [deadline_epoch]
#
# Expects in the home directory: coldstart.py, bundle.tgz (the compile caches
# packed on another machine with `tar czf - -C ~ .triton .cache/flashinfer
# .cache/vllm`), a vLLM venv at ~/vllm-env and the model already downloaded.
# Writes one JSON per start to ~/repeats/.
#
# Conditions:
#   diskcold  caches present, first start after a reboot (model not in memory)
#   nocache   compile caches deleted
#   fixed     caches deleted, bundle restored, package source dates set older
#             than the bundle so FlashInfer's build tool accepts it
#   shipped   caches deleted, bundle restored, source dates left newer
#             (the build tool rebuilds)
set -uo pipefail
cd ~
export PATH=~/vllm-env/bin:$PATH
ROUNDS=${1:-3}
DEADLINE=${2:-0}
SP=~/vllm-env/lib/python3.12/site-packages
MODEL=Qwen/Qwen3.5-9B

late() { [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -gt "$DEADLINE" ]; }
run() {
    python coldstart.py --model "$MODEL" --out "repeats/$1.json" -- --max-model-len 32768 \
        | grep -E "ready after" | sed "s/^ */$1: /"
}
wipe() { rm -rf ~/.triton ~/.cache/flashinfer ~/.cache/vllm; }
restore() { tar xzf ~/bundle.tgz -C ~; }
dates_now() { find "$SP/flashinfer" "$SP/tvm_ffi" -exec touch -h {} +; }
dates_old() { find "$SP/flashinfer" "$SP/tvm_ffi" -exec touch -h -d "2026-01-01" {} +; }

mkdir -p repeats
run diskcold_1
for i in $(seq 1 "$ROUNDS"); do
    late && { echo "deadline reached before round $i"; break; }
    wipe; dates_now; run "nocache_$i"
    wipe; restore; dates_old; run "fixed_$i"
done
late || { wipe; restore; dates_now; run shipped_1; }
# Leave the machine with working caches.
wipe; restore; dates_old
echo "done $(date +%H:%M:%S)"
