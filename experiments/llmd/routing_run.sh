#!/usr/bin/env bash
# One run of the routing experiment, on replica 0 from ~/llmd, after the vLLM
# replicas it uses have been restarted (empty prefix caches, zeroed counters).
#   [RUN_DIR=routing] ./routing_run.sh llmd|loadonly RATE SEED [REPLICAS]
# Starts the router with the chosen profile over REPLICAS replicas (1 or 2,
# default 2), replays RATE*120 requests at RATE req/s while sampling every
# replica's queue once a second (queue_<run>.tsv: time, replica, requests waiting,
# requests running), saves each replica's full /metrics page, then
# prints one JSON line: the client-side summary and vLLM's own prefix-cache
# counters.
set -uo pipefail
cd ~/llmd
ARM=$1; RATE=$2; SEED=$3; N=${4:-2}
ALL="172.31.82.116 172.31.90.179"
REPLICAS=$(echo $ALL | cut -d' ' -f1-"$N")
tag=${ARM}_r${RATE}_s${SEED}_n${N}
OUT=~/${RUN_DIR:-routing}; mkdir -p $OUT  # RUN_DIR keeps reruns apart from earlier runs
for _ in $(seq 1 240); do  # up to 8 minutes: a replica with no compile caches needs over 6
  ok=0; for ip in $REPLICAS; do [ "$(curl -s -o /dev/null -w '%{http_code}' http://$ip:8000/health)" = 200 ] && ok=$((ok+1)); done
  [ $ok = "$N" ] && break; sleep 2
done
[ $ok = "$N" ] || { echo "{\"tag\":\"$tag\",\"error\":\"replicas not healthy\"}"; exit 1; }
cfg=config.yaml; [ "$ARM" = loadonly ] && cfg=config_loadonly.yaml
ends=endpoints.yaml; [ "$N" = 1 ] && ends=endpoints_one.yaml
CONFIG=$cfg ENDPOINTS=$ends ./start_router.sh > $OUT/router_$tag.log 2>&1
sleep 5
# Queue length on every replica, once a second, while the load runs. The metric names
# are matched whole (the name, then "{" or a space): vLLM 0.34 also has
# vllm:num_requests_waiting_by_reason, whose two series add up to the total, and a
# match on the start of the name counted every waiting request twice.
# The first line of the file says that its counts are exact. Files without it are from
# before this was fixed and hold doubled counts; the analysis halves those on read
# (experiments/polls.py) and must be able to tell the two apart without guessing.
echo '# waiting: exact' > $OUT/queue_$tag.tsv
( while :; do
    for ip in $REPLICAS; do
      curl -s --max-time 2 http://$ip:8000/metrics | awk -v ip=$ip -v t="$(date +%s.%N)" '
        /^vllm:num_requests_waiting[{ ]/{w+=$2} /^vllm:num_requests_running[{ ]/{r+=$2}
        END{printf "%s\t%s\t%d\t%d\n", t, ip, w, r}'
    done; sleep 1
  done >> $OUT/queue_$tag.tsv ) &
sampler=$!
t_load=$(date +%s.%N)
summary=$(~/vllm-env/bin/python ~/loadgen.py --url http://127.0.0.1:8081 --model Qwen/Qwen3.5-9B \
          --n $((RATE * 120)) --rate $RATE --sharing 0.5 --prompt-words 3000 --max-tokens 64 \
          --seed $SEED --out $OUT/$tag.csv 2>/dev/null | tail -1)
kill $sampler 2>/dev/null
counters=$(for ip in $REPLICAS; do
  curl -s http://$ip:8000/metrics > $OUT/metrics_${tag}_$ip.txt
  awk -v ip=$ip '
    /^vllm:prefix_cache_queries_total/{q=$2} /^vllm:prefix_cache_hits_total/{h=$2}
    /^vllm:request_success_total.*finished_reason="length"/{n+=$2} /^vllm:request_success_total.*finished_reason="stop"/{n+=$2}
    END{printf "{\"ip\":\"%s\",\"queries\":%d,\"hits\":%d,\"requests\":%d}\n", ip, q, h, n}' $OUT/metrics_${tag}_$ip.txt
done | paste -sd, -)
echo "{\"tag\":\"$tag\",\"arm\":\"$ARM\",\"rate\":$RATE,\"seed\":$SEED,\"replicas_n\":$N,\"t_load\":$t_load,\"client\":${summary:-null},\"replicas\":[$counters]}"
