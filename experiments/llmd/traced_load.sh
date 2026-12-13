#!/usr/bin/env bash
# Two one-replica load runs with vLLM's scheduler logging every step
# (sched_trace.py), for experiments/analyze_trace.py. The load generator runs on
# machine 0 and sends straight to vLLM on machine 1, with the same workload as the
# one-replica validation runs (routing_run.sh), at 4 and 5 requests/s.
#   ./traced_load.sh MACHINE0_PUBLIC_IP MACHINE1_PUBLIC_IP MACHINE1_PRIVATE_IP
# Run from the repository root, with both machines up and set up as in GPU_RUN.md.
# Writes results/engine_trace/traced_r{4,5}.{jsonl.gz,csv,metrics,start}.
set -u
G0=ubuntu@${1:?machine 0 public address}
G1=ubuntu@${2:?machine 1 public address}
TARGET=${3:?machine 1 private address}
O="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=results/gpu_night/known_hosts -o ConnectTimeout=15 -o ServerAliveInterval=30 -i $HOME/.ssh/cs2430-sim"
mkdir -p results/engine_trace
scp -q $O experiments/llmd/sched_trace.py experiments/llmd/start_vllm.sh $G1: || exit 1
for rate in 4 5; do
  # A fresh server for each run, so its cache starts empty; one small request to warm
  # it up, then an empty log.
  ssh $O $G1 'rm -f ~/sched_trace.jsonl; chmod +x start_vllm.sh
    EXTRA_ENV="PYTHONPATH=$HOME" ./start_vllm.sh --enable-prompt-tokens-details --scheduler-cls sched_trace.TracingScheduler
    for i in $(seq 110); do sleep 2; [ "$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health)" = 200 ] && break; done
    curl -s http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" -d "{\"model\":\"Qwen/Qwen3.5-9B\",\"prompt\":\"hello\",\"max_tokens\":4}" > /dev/null
    sleep 2; : > ~/sched_trace.jsonl' || exit 1
  ssh $O $G0 "date +%s.%N > ~/traced_r${rate}.start; ~/vllm-env/bin/python ~/loadgen.py --url http://$TARGET:8000 --model Qwen/Qwen3.5-9B --n $((rate * 120)) --rate $rate --sharing 0.5 --prompt-words 3000 --max-tokens 64 --seed 1 --out ~/traced_r${rate}.csv 2>/dev/null | tail -1" || exit 1
  ssh $O $G1 "sleep 3; curl -s http://127.0.0.1:8000/metrics > ~/traced_r${rate}.metrics; cp ~/sched_trace.jsonl ~/traced_r${rate}.jsonl; gzip -f ~/traced_r${rate}.jsonl"
  scp -q $O $G0:traced_r${rate}.csv $G0:traced_r${rate}.start results/engine_trace/
  scp -q $O $G1:traced_r${rate}.jsonl.gz $G1:traced_r${rate}.metrics results/engine_trace/
done
ls -la results/engine_trace
