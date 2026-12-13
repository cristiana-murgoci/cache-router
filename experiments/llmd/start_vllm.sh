#!/usr/bin/env bash
# Restart vLLM on this machine in a tmux session named "vllm", once the previous
# server has released the GPU. Arguments are passed on to `vllm serve`.
#   ./start_vllm.sh [--enable-prompt-tokens-details ...]
# EXTRA_ENV, if set, is put in front of the server's command (e.g. "PYTHONPATH=$HOME").
# MODEL (default Qwen/Qwen3.5-9B) and MAXLEN (default 32768) choose the model.
#
# The environment comes from ~/vllm_env.sh, the same file the cold-start script
# uses. The script refuses to start (exit 8, reason in ~/vllm.log) if FlashInfer
# could not build its kernels, instead of letting vLLM run without them. The
# first line of ~/vllm.log records that check.
#
# This is a script, not an inline SSH command, on purpose: `pkill -f` matches
# whole command lines, and an SSH command line that also contained the server's
# start command would match and kill itself.
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
MAXLEN=${MAXLEN:-32768}
if ! . "$HOME/vllm_env.sh"; then
  echo "start_vllm: ~/vllm_env.sh is missing; not starting" > "$HOME/vllm.log"
  exit 8
fi
if ! envline=$(vllm_env_check); then
  { echo "$envline"; echo "start_vllm: FlashInfer cannot build its kernels here (needs ninja and nvcc); not starting"; } > "$HOME/vllm.log"
  exit 8
fi
tmux kill-session -t vllm 2>/dev/null
pkill -f "[v]llm serve" 2>/dev/null
for _ in $(seq 40); do
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && break
  sleep 1
done
echo "$envline" > "$HOME/vllm.log"
# The environment is passed explicitly: a tmux server that is already running
# gives new sessions its own environment, not this shell's.
tmux new -d -s vllm "env PATH='$PATH' ${CUDA_HOME:+CUDA_HOME='$CUDA_HOME' }${EXTRA_ENV:+$EXTRA_ENV }$VENV/bin/vllm serve $MODEL --host 0.0.0.0 --port 8000 --max-model-len $MAXLEN $* >> $HOME/vllm.log 2>&1"
