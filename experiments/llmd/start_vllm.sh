#!/usr/bin/env bash
# Restart vLLM on this machine in a tmux session named "vllm", once the previous
# server has released the GPU. Arguments are passed on to `vllm serve`.
#   ./start_vllm.sh [--enable-prompt-tokens-details ...]
# EXTRA_ENV, if set, is put in front of the server's command (e.g. "PYTHONPATH=$HOME").
# This is a script, not an inline SSH command, on purpose: `pkill -f` matches
# whole command lines, and an SSH command line that also contained the server's
# start command would match and kill itself.
tmux kill-session -t vllm 2>/dev/null
pkill -f "[v]llm serve" 2>/dev/null
for _ in $(seq 40); do
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && break
  sleep 1
done
tmux new -d -s vllm "${EXTRA_ENV:+env $EXTRA_ENV }$HOME/vllm-env/bin/vllm serve Qwen/Qwen3.5-9B --host 0.0.0.0 --port 8000 --max-model-len 32768 $* > $HOME/vllm.log 2>&1"
