#!/usr/bin/env bash
# Where a new replica's start-up time goes when the model is already on local
# disk. Runs on one GPU machine. Every start is timed stage by stage with
# coldstart.py and saved, with its full log, to ~/breakdown/NAME.json.
#
#   ./coldstart_breakdown.sh native         a stock start with nothing cached, then pack
#                                           this machine's own compile caches
#   ./coldstart_breakdown.sh rest [ROUNDS]  every other condition, ROUNDS times (default 2),
#                                           using ~/bundle_in.tgz: the compile caches packed
#                                           on ANOTHER machine
#   ./coldstart_breakdown.sh prep stock|shipped   set the compile caches before the machine
#                                           is stopped (for "boot", below)
#   ./coldstart_breakdown.sh boot NAME WHERE [ARGS]   one start right after a real boot;
#                                           WHERE is ebs (model on the network disk), ebs_ahead
#                                           (the same, read ahead as start_best.sh does), nvme_dl
#                                           (vLLM downloads it to the empty local NVMe disk)
#                                           or nvme_dl_prefetch (a helper downloads it from the
#                                           moment of launch); honours PYPREFETCH=1
#   ./coldstart_breakdown.sh filelist       which files a start reads (for PYPREFETCH)
#   ./coldstart_breakdown.sh helpers [disk|download]  start the read-ahead helpers and return:
#                                           model from this machine's disk (default), or
#                                           downloaded to the local NVMe disk
#   ./coldstart_breakdown.sh models [ROUNDS]  other models (MODELS="id:maxlen ..."), model on NVMe
#   ./coldstart_breakdown.sh cpufix [ROUNDS]  text-only starts and reading the Python files
#                                           ahead, each from a dropped page cache
#
# MODEL (default Qwen/Qwen3.5-9B), MAXLEN (default 32768) and OUT_DIR (default
# ~/breakdown) can be set from the environment.
#
# "cold": the page cache is dropped first, so weights and libraries are read
# from disk, as on a machine that has just booted. "warm": they are already
# in memory, as on a machine that has served this model before.
#
#   stock_cold      no compile caches (stock vLLM on a newly booted machine)
#   stock_warm      no compile caches, files in memory
#   native_warm     this machine's own caches, files in memory (a plain restart)
#   shipped_cold    the other machine's caches, package dates set older than them
#   shipped_warm    same, files in memory
#   shipped_warm_eager   same with --enforce-eager: no torch.compile, no CUDA graphs
#   plan_save, plan_apply   same with vLLM's saved startup plan (the KV-cache half of Medusa)
#   shipped_cold_prefetch   shipped_cold, plus reading the weights into memory in the
#                           background from the moment of launch (overlapping stages)
#   shipped_cold_nvme, shipped_cold_nvme_prefetch   the same two with the model on the
#                           machine's local NVMe disk
#
# A run that has a result file is never repeated, so the script can be restarted.
set -uo pipefail
cd ~ || exit 1
# Same environment as every other vLLM start (see vllm_env.sh).
# shellcheck source=/dev/null
. "$HOME/vllm_env.sh" || { echo "vllm_env.sh is missing from the home directory"; exit 1; }
vllm_env_check || { echo "FlashInfer cannot build its kernels on this machine"; exit 1; }
SP=~/vllm-env/lib/python3.12/site-packages
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
MODEL_DIR="models--${MODEL//\//--}"
MAXLEN=${MAXLEN:-32768}
HUB=~/.cache/huggingface/hub
OUT=${OUT_DIR:-$HOME/breakdown}
mkdir -p "$OUT"

wipe() { rm -rf ~/.triton ~/.cache/flashinfer ~/.cache/vllm; }
restore() { tar xzf ~/bundle_in.tgz -C ~; }
shipped() { wipe; restore; dates_old; }
dates_now() { find "$SP/flashinfer" "$SP/tvm_ffi" -exec touch -h {} +; }
dates_old() { find "$SP/flashinfer" "$SP/tvm_ffi" -exec touch -h -d "2026-01-01" {} +; }
drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; }

readweights() {  # read every weight file under hub directory $1 with 4 threads; print JSON
    python3 - "$1" "$MODEL_DIR" <<'PY'
import glob
import sys
import time
from concurrent.futures import ThreadPoolExecutor

files = sorted(glob.glob(f"{sys.argv[1]}/{sys.argv[2]}/snapshots/*/*.safetensors"))


def read(path):
    n = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            chunk = f.read(16 << 20)
            if not chunk:
                return n
            n += len(chunk)


t0 = time.time()
with ThreadPoolExecutor(4) as pool:
    total = sum(pool.map(read, files))
print(f'{{"seconds": {time.time() - t0:.2f}, "bytes": {total}, "files": {len(files)}}}')
PY
}

dlweights() {  # download the model into hub directory $1 with 16 parallel streams; print JSON
    HF_XET_HIGH_PERFORMANCE=1 "$VENV/bin/python" - "$1" "$MODEL" <<'PY'
import os
import sys
import time

from huggingface_hub import snapshot_download

t0 = time.time()
path = snapshot_download(sys.argv[2], cache_dir=sys.argv[1], max_workers=16)
n = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
print(f'{{"seconds": {time.time() - t0:.2f}, "bytes": {n}, "started_epoch": {t0:.3f}}}')
PY
}

readfiles() {  # read every file listed in $1 into the page cache with 8 threads; print JSON
    python3 - "$1" <<'PY'
import sys
import time
from concurrent.futures import ThreadPoolExecutor

files = [line.rstrip("\n") for line in open(sys.argv[1]) if line.strip()]


def read(path):
    try:
        with open(path, "rb", buffering=0) as f:
            n = 0
            while chunk := f.read(4 << 20):
                n += len(chunk)
            return n
    except OSError:
        return 0


t0 = time.time()
with ThreadPoolExecutor(8) as pool:
    total = sum(pool.map(read, files))
print(f'{{"seconds": {time.time() - t0:.2f}, "bytes": {total}, "files": {len(files)}}}')
PY
}

prewarm() {  # weights and Python libraries into the page cache
    readweights "$HUB" > /dev/null
    python -c "import vllm" > /dev/null 2>&1
}

gpu_free() {  # wait until the previous server has released the GPU
    local used
    for _ in $(seq 1 60); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "${used:-0}" -lt 2000 ] && return 0
        sleep 1
    done
}

run() {  # run NAME [vllm serve arguments]; honours PREFETCH=1, DLPREFETCH=1, PYPREFETCH=1, HUBDIR=<hub>
    local name=$1; shift
    local hub=${HUBDIR:-$HUB}
    if [ -s "$OUT/$name.json" ]; then echo "$name: already done"; return 0; fi
    pkill -f "[v]llm serve" 2> /dev/null
    gpu_free
    if [ "${PREFETCH:-0}" = 1 ]; then readweights "$hub" > "$OUT/$name.prefetch.json" & fi
    if [ "${DLPREFETCH:-0}" = 1 ]; then dlweights "$hub" > "$OUT/$name.download.json" & fi
    if [ "${PYPREFETCH:-0}" = 1 ]; then readfiles ~/startup_files.txt > "$OUT/$name.pyprefetch.json" & fi
    HF_HUB_CACHE="$hub" python coldstart.py --model "$MODEL" --out "$OUT/$name.json" \
        --timeout "${CS_TIMEOUT:-1800}" -- --max-model-len "$MAXLEN" "$@" | grep -E "ready after" | sed "s/^ */$name: /"
    wait
}

nvme_base() {  # print the local NVMe disk's mount point; waits up to 2 minutes after a boot
    local base="" dev
    for _ in $(seq 1 120); do mountpoint -q /opt/dlami/nvme && break; sleep 1; done
    if mountpoint -q /opt/dlami/nvme; then
        base=/opt/dlami/nvme
    else
        dev=$(lsblk -dno NAME,MODEL | awk '/Instance Storage/{print "/dev/"$1; exit}')
        [ -n "$dev" ] || return 1
        base=$(lsblk -no MOUNTPOINT "$dev" | grep -m1 /)
        if [ -z "$base" ]; then
            # Format only a bare, unused disk: no partitions or volumes on it.
            [ "$(lsblk -no NAME "$dev" | wc -l)" = 1 ] || return 1
            sudo mkfs.ext4 -q -F "$dev" && sudo mkdir -p /mnt/nvme \
                && sudo mount "$dev" /mnt/nvme || return 1
            base=/mnt/nvme
        fi
    fi
    echo "$base"
}

nvme_hub() {  # print a hub directory on the local NVMe disk that holds a copy of the model
    local base
    base=$(nvme_base) || return 1
    sudo mkdir -p "$base/hub" && sudo chown "$(id -un)" "$base/hub" || return 1
    # Copy the snapshot as real files (the hub stores them as links into blobs/),
    # and only call the copy complete once the weight files are there.
    if [ ! -f "$base/hub/$MODEL_DIR/.complete" ]; then
        rm -rf "$base/hub/$MODEL_DIR" && mkdir -p "$base/hub/$MODEL_DIR" \
            && cp -a "$HUB/$MODEL_DIR/refs" "$base/hub/$MODEL_DIR/" \
            && cp -aL "$HUB/$MODEL_DIR/snapshots" "$base/hub/$MODEL_DIR/" || return 1
        [ "$(find "$base/hub/$MODEL_DIR/snapshots" -type f -name '*.safetensors' -size +100M | wc -l)" -ge 1 ] \
            || return 1
        touch "$base/hub/$MODEL_DIR/.complete"
    fi
    echo "$base/hub"
}

case "${1:-}" in
native)
    if [ -f "$OUT/native.done" ] && [ -s ~/bundle_native.tgz ]; then echo "native: already done"; exit 0; fi
    rm -f "$OUT/stock_cold_1.json" "$OUT/native_warm_1.json"
    {
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
        vllm --version 2> /dev/null | tail -1
        lsblk -o NAME,MODEL,SIZE,TYPE,MOUNTPOINT
        free -g | head -2
    } > "$OUT/machine.txt" 2>&1
    wipe; dates_now; drop; run stock_cold_1
    run native_warm_1
    tar czf ~/bundle_native.tgz -C ~ .triton .cache/flashinfer .cache/vllm && touch "$OUT/native.done"
    ;;
rest)
    [ -s ~/bundle_in.tgz ] || { echo "missing ~/bundle_in.tgz (the other machine's caches)" >&2; exit 2; }
    ROUNDS=${2:-2}
    NV=$(nvme_hub) || NV=""
    echo "local NVMe hub: ${NV:-none}"
    if [ ! -s "$OUT/disk_read.jsonl" ]; then  # raw time to read the weights from each disk
        drop; echo "{\"disk\": \"ebs\", \"read\": $(readweights "$HUB")}" >> "$OUT/disk_read.jsonl"
        if [ -n "$NV" ]; then
            drop; echo "{\"disk\": \"nvme\", \"read\": $(readweights "$NV")}" >> "$OUT/disk_read.jsonl"
        fi
    fi
    for i in $(seq 1 "$ROUNDS"); do
        shipped; drop;    run "shipped_cold_$i"
        shipped; prewarm; run "shipped_warm_$i"
        shipped; prewarm; run "shipped_warm_eager_$i" --enforce-eager
        if [ ! -s "$OUT/plan_apply_$i.json" ]; then  # the pair only makes sense together
            rm -f "$OUT/plan_save_$i.json"
            shipped; prewarm; VLLM_ENABLE_STARTUP_PLAN=1 run "plan_save_$i"
            prewarm;          VLLM_ENABLE_STARTUP_PLAN=1 run "plan_apply_$i"
        fi
        shipped; drop; PREFETCH=1 run "shipped_cold_prefetch_$i"
        if [ -n "$NV" ]; then
            shipped; drop; HUBDIR=$NV run "shipped_cold_nvme_$i"
            shipped; drop; HUBDIR=$NV PREFETCH=1 run "shipped_cold_nvme_prefetch_$i"
        fi
        wipe; dates_now; prewarm; run "stock_warm_$i"
        if [ "$i" -gt 1 ]; then wipe; dates_now; drop; run "stock_cold_$i"; fi
    done
    shipped  # leave the machine with working caches
    touch "$OUT/rest.done"
    ;;
prep)
    # hf_xet's chunk cache lives on this disk and survives a stop: clear it, so a
    # "download" after the next boot really comes from the network
    rm -rf ~/.cache/huggingface/xet
    case "${2:-}" in
    stock) wipe; dates_now ;;
    shipped) [ -s ~/bundle_in.tgz ] || { echo "missing ~/bundle_in.tgz" >&2; exit 2; }; shipped ;;
    *) echo "usage: $0 prep stock|shipped" >&2; exit 2 ;;
    esac
    sync
    ;;
boot)
    name=${2:?name}; where=${3:?where}; shift 3
    {
        echo "uptime_s $(cut -d' ' -f1 /proc/uptime)"
        echo "called_epoch $(date +%s.%N)"
        systemd-analyze time 2>&1 | head -1
        vllm_env_check
    } > "$OUT/$name.boot.txt"
    case "$where" in
    ebs) run "$name" "$@" ;;
    ebs_ahead)  # as start_best.sh: the Python files, then the weights, read ahead from this disk
        "$0" helpers disk || exit 3
        run "$name" "$@"
        cp ~/helpers_pyprefetch.json "$OUT/$name.pyprefetch.json" 2> /dev/null
        cp ~/helpers_weights.json "$OUT/$name.prefetch.json" 2> /dev/null
        ;;
    nvme_dl | nvme_dl_prefetch)
        t=$(date +%s.%N)
        base=$(nvme_base) || { echo "no NVMe disk" >&2; exit 3; }
        echo "nvme_ready_s $(awk -v a="$(date +%s.%N)" -v b="$t" 'BEGIN { printf "%.2f", a - b }')" >> "$OUT/$name.boot.txt"
        hub=$base/hub_dl; rm -rf "$hub"; mkdir -p "$hub"
        export HF_XET_CACHE=$base/xet_cache  # on the NVMe disk, which is empty after every boot
        if [ "$where" = nvme_dl_prefetch ]; then DLPREFETCH=1 HUBDIR=$hub run "$name" "$@"
        else HUBDIR=$hub run "$name" "$@"; fi
        ;;
    *) echo "WHERE must be ebs, ebs_ahead, nvme_dl or nvme_dl_prefetch" >&2; exit 2 ;;
    esac
    ;;
helpers)
    # For a real scale-out right after a boot: start reading ahead in the
    # background, write the hub directory the server should use to
    # ~/hub_dl.path, and return at once.
    #   disk (default): the model already on this machine's own disk. The Python
    #       files are read into memory first, then the weights, so that the
    #       server's imports do not wait behind the weights for the disk.
    #   download: a helper downloads the model to the empty local NVMe disk
    #       while the Python files are read (used before 13 Dec 2026).
    rm -f ~/helpers_*.json
    case "${2:-disk}" in
    disk)
        echo "$HUB" > ~/hub_dl.path
        nohup bash -c "$(declare -f readfiles readweights)
            [ -s ~/startup_files.txt ] && readfiles ~/startup_files.txt > ~/helpers_pyprefetch.json
            MODEL_DIR=$MODEL_DIR readweights $HUB > ~/helpers_weights.json" > /dev/null 2>&1 < /dev/null &
        ;;
    download)
        base=$(nvme_base) || { echo "no NVMe disk" >&2; exit 3; }
        hub=$base/hub_dl; rm -rf "$hub"; mkdir -p "$hub"; echo "$hub" > ~/hub_dl.path
        nohup bash -c "$(declare -f dlweights); VENV=$VENV MODEL=$MODEL dlweights $hub" > ~/helpers_download.json 2>&1 < /dev/null &
        [ -s ~/startup_files.txt ] && { nohup bash -c "$(declare -f readfiles); readfiles ~/startup_files.txt" > ~/helpers_pyprefetch.json 2>&1 < /dev/null & }
        ;;
    *) echo "usage: $0 helpers [disk|download]" >&2; exit 2 ;;
    esac
    exit 0
    ;;
filelist)
    # Drop the page cache, start once (model on NVMe, text-only, shipped caches),
    # then ask the kernel which files the start left in the page cache.
    [ -s ~/bundle_in.tgz ] || { echo "missing ~/bundle_in.tgz" >&2; exit 2; }
    NV=$(nvme_hub) || { echo "no NVMe disk" >&2; exit 3; }
    rm -f "$OUT/filelist_probe.json"
    shipped; drop; HUBDIR=$NV run filelist_probe --language-model-only
    pydir=$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")
    find "$VENV" "$pydir/lib" "$HOME/.triton" "$HOME/.cache/flashinfer" "$HOME/.cache/vllm" \
        -type f ! -name '*.safetensors' -print0 2> /dev/null \
        | xargs -0 fincore --bytes --noheadings --raw --output RES,FILE 2> /dev/null \
        | awk '$1 > 0 { $1 = ""; sub(/^ /, ""); print }' > ~/startup_files.txt
    echo "startup files: $(wc -l < ~/startup_files.txt), $(tr '\n' '\0' < ~/startup_files.txt | du -ch --files0-from=- | tail -1 | cut -f1)"
    ;;
models)
    # Other models: the same stages, model on the local NVMe disk. MODELS lists
    # id:max-model-len pairs; each is downloaded once, then started with no
    # compile caches and a dropped page cache (stock), again with its own caches
    # and a dropped page cache, and again with its files in memory.
    ROUNDS=${2:-2}
    base=$(nvme_base) || { echo "no NVMe disk" >&2; exit 3; }
    mhub=$base/hub_models; mkdir -p "$mhub"
    failed=0
    for spec in ${MODELS:-Qwen/Qwen3-8B:32768 Qwen/Qwen3.5-27B-FP8:16384 Qwen/Qwen3.5-35B-A3B-FP8:8192}; do
        MODEL=${spec%:*}; MAXLEN=${spec##*:}; MODEL_DIR="models--${MODEL//\//--}"
        tag=$(echo "${MODEL#*/}" | tr 'A-Z.' 'a-z_')
        if [ ! -f "$mhub/$MODEL_DIR/.complete" ]; then
            dlweights "$mhub" > "$OUT/${tag}.download.json" && touch "$mhub/$MODEL_DIR/.complete" \
                || { echo "$MODEL: download failed"; failed=1; continue; }
        fi
        for i in $(seq 1 "$ROUNDS"); do
            wipe; dates_now; drop; HUBDIR=$mhub run "${tag}_stock_cold_$i"
            drop;                  HUBDIR=$mhub run "${tag}_native_cold_$i"
            readweights "$mhub" > /dev/null; python -c "import vllm" > /dev/null 2>&1
            HUBDIR=$mhub run "${tag}_native_warm_$i"
        done
    done
    MODEL=Qwen/Qwen3.5-9B; MODEL_DIR=models--Qwen--Qwen3.5-9B
    [ -s ~/bundle_in.tgz ] && shipped  # leave the machine as the other modes expect it
    if [ $failed = 0 ]; then touch "$OUT/models.done"; else echo "some downloads failed; models.done not written"; fi
    ;;
cpufix)
    [ -s ~/bundle_in.tgz ] || { echo "missing ~/bundle_in.tgz" >&2; exit 2; }
    ROUNDS=${2:-3}
    NV=$(nvme_hub) || { echo "no NVMe disk" >&2; exit 3; }
    [ -s ~/startup_files.txt ] || "$0" filelist
    for i in $(seq 1 "$ROUNDS"); do
        shipped; drop; HUBDIR=$NV PREFETCH=1 run "best_$i"
        shipped; drop; HUBDIR=$NV PREFETCH=1 run "best_textonly_$i" --language-model-only
        shipped; drop; HUBDIR=$NV PREFETCH=1 PYPREFETCH=1 run "best_textonly_pyprefetch_$i" --language-model-only
        shipped; drop; run "shipped_cold_textonly_$i" --language-model-only
    done
    shipped
    touch "$OUT/cpufix.done"
    ;;
*) echo "usage: $0 native | rest [ROUNDS] | prep stock|shipped | boot NAME WHERE | filelist | cpufix [ROUNDS]" >&2; exit 2 ;;
esac
echo "done $(date +%H:%M:%S)"
