#!/usr/bin/env bash
# Steps of the cold-start comparison on a brand-new GPU machine.
#
#   ./coldstart_fresh.sh setup            install vLLM 0.34.0 and download the model
#   ./coldstart_fresh.sh nocache NAME     delete the compile caches, time a start
#   ./coldstart_fresh.sh pack             write this machine's compile caches to stdout (tar.gz)
#   ./coldstart_fresh.sh shipped NAME     delete the caches, restore ~/bundle_in.tgz (packed on
#                                         ANOTHER machine), mark the package sources as just
#                                         installed (as on a replica installed after the bundle
#                                         was built), time a start
#   ./coldstart_fresh.sh fixed NAME       same, but set the package source dates older than the
#                                         bundle, time a start
#
# MAXLEN (default 32768) is passed to --max-model-len; use a smaller value on 24 GB GPUs.
# Results go to ~/out/NAME.json. Expects coldstart.py in the home directory.
set -uo pipefail
cd ~
export PATH=~/vllm-env/bin:$PATH
SP=~/vllm-env/lib/python3.12/site-packages
MODEL=Qwen/Qwen3.5-9B
MAXLEN=${MAXLEN:-32768}
mkdir -p out

wipe() { rm -rf ~/.triton ~/.cache/flashinfer ~/.cache/vllm; }
timed() {
    python coldstart.py --model "$MODEL" --out "out/$1.json" -- --max-model-len "$MAXLEN" \
        | grep -E "ready after" | sed "s/^ */$1: /"
}

case "${1:-}" in
setup)
    PY=/opt/pytorch/bin/python
    $PY -m pip install -q uv \
        && $PY -m uv venv -q --python 3.12 ~/vllm-env \
        && $PY -m uv pip install -q --python ~/vllm-env/bin/python vllm==0.34.0 \
        && ~/vllm-env/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" >/dev/null 2>&1 \
        && $PY -m uv pip freeze --python ~/vllm-env/bin/python > out/freeze.txt \
        && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > out/gpu.txt \
        && echo "setup ok: vllm $(~/vllm-env/bin/vllm --version 2>/dev/null | tail -1), model $(du -sh ~/.cache/huggingface | cut -f1)"
    ;;
nocache) wipe; timed "$2" ;;
pack) tar czf - -C ~ .triton .cache/flashinfer .cache/vllm ;;
shipped)
    wipe
    tar xzf ~/bundle_in.tgz -C ~
    find "$SP/flashinfer" "$SP/tvm_ffi" -exec touch -h {} +
    timed "$2"
    ;;
fixed)
    wipe
    tar xzf ~/bundle_in.tgz -C ~
    find "$SP/flashinfer" "$SP/tvm_ffi" -exec touch -h -d "2026-01-01" {} +
    timed "$2"
    ;;
*) echo "usage: $0 setup | nocache NAME | pack | shipped NAME | fixed NAME" >&2; exit 2 ;;
esac
