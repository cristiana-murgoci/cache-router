#!/usr/bin/env bash
# Start vLLM with every start-up measure: the shipped compile caches already on
# disk, the model downloaded to the local NVMe disk by a helper from this
# moment on, and the Python files read ahead (coldstart_breakdown.sh helpers).
# Arguments go to start_vllm.sh.
cd ~ || exit 1
./coldstart_breakdown.sh helpers > ~/helpers.log 2>&1 || exit 1
EXTRA_ENV="HF_HUB_CACHE=$(cat ~/hub_dl.path)" exec ~/start_vllm.sh "$@"
