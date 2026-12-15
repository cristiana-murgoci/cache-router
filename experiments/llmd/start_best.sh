#!/usr/bin/env bash
# Start vLLM with every start-up measure: the shipped compile caches already on
# disk, and, from this moment on, the Python files and then the model's weights
# read into memory from the machine's own disk while vLLM initialises
# (coldstart_breakdown.sh helpers disk). The model is loaded from the disk it is
# kept on; nothing is downloaded. Until 13 Dec 2026 this used "helpers download"
# instead, which fetches the model to the empty local NVMe disk from Hugging Face.
# Arguments go to start_vllm.sh.
cd ~ || exit 1
./coldstart_breakdown.sh helpers disk > ~/helpers.log 2>&1 || exit 1
EXTRA_ENV="HF_HUB_CACHE=$(cat ~/hub_dl.path)" exec ~/start_vllm.sh "$@"
