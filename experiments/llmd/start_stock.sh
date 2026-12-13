#!/usr/bin/env bash
# Start vLLM as a machine without shipped compile caches would: delete the
# caches first, so every start compiles again (even when the controller starts
# this machine a second time). Arguments go to start_vllm.sh.
rm -rf ~/.triton ~/.cache/flashinfer ~/.cache/vllm
exec ~/start_vllm.sh "$@"
