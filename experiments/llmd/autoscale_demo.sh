#!/usr/bin/env bash
# Real autoscaling demo on the two-GPU llm-d testbed, driven from the laptop.
#
#   ./autoscale_demo.sh IP0 IP1 stock|shipped RUN_ID OUTDIR
#
# The fleet starts with replica 0 only behind llm-d. Load runs at RATE1 req/s
# (default 1.5) for SWITCH seconds (60), then steps to RATE2 req/s (5) until
# NREQ requests (2200) have been sent. A threshold autoscaler polls replica 0's
# queue (vLLM's num_requests_waiting) every 2 s; when it exceeds QHI (2) twice
# in a row, it starts vLLM on replica 1 and, as soon as replica 1 answers
# /health, adds it to llm-d's endpoints file (llm-d reloads it live).
#
# QHI is 2 so that the rule fires for the same queue as in the published runs.
# Those ran with QHI=4, but an earlier version of this script matched the start of
# the metric's name, and vLLM 0.34 also has vllm:num_requests_waiting_by_reason,
# whose two series add up to the total: every waiting request was counted twice,
# so the rule fired when more than two requests were waiting at two polls in a
# row. The name is now matched whole and the limit is in real requests. The
# timeline's first line and "waiting": "exact" in the events file say that this
# run's counts and limit are exact; files without them are from before, and the
# analysis halves their counts and limit on read (experiments/polls.py).
# (With SIGNAL=inflight the earlier version compared QHI with twice the waiting
# requests plus the running ones; no published run used it.)
#
#   stock    replica 1 has no compile caches (stock vLLM, model on disk)
#   shipped  replica 1 gets replica 0's compile caches, with the package source
#            dates set earlier so FlashInfer's build tool accepts them
#   best     shipped, plus: from the moment of launch the Python files and then
#            the model's weights are read ahead from the machine's own disk, and
#            vLLM runs text-only (--language-model-only). Needs BOOT=1.
#
# Without BOOT, replica 1's machine is already running and "start" means
# starting the vLLM process, so EC2 boot time is not included. With BOOT=1
# (and G1, the instance id, in the environment) replica 1's machine is stopped
# before the run and the autoscaler starts it: the start then includes the EC2
# start, the boot, and a page cache that is really empty.
set -uo pipefail
IP0=$1; IP1=$2; COND=$3; RUN=$4; OUT=$5
# Load step and scale-out rule; override from the environment.
RATE1=${RATE1:-1.5}; RATE2=${RATE2:-5}; SWITCH=${SWITCH:-60}; NREQ=${NREQ:-2200}
SIGNAL=${SIGNAL:-waiting}  # waiting = vLLM's queue; inflight = queue + running requests
QHI=${QHI:-2}  # more than this many waiting (SIGNAL=waiting) at two polls in a row: scale out
export RATE1 RATE2 SWITCH NREQ SIGNAL QHI
KEY=~/.ssh/cs2430-sim
KNOWN=${KNOWN_HOSTS:-$HOME/.ssh/known_hosts}
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KNOWN -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%C -o ControlPersist=300 -i $KEY"
ssh_retry() {  # ssh; if the connection itself fails and ALLOW_IP=1, re-allow this address and try once more
  local rc
  ssh $SSH_OPTS "$@"; rc=$?
  if [ $rc = 255 ] && [ "${ALLOW_IP:-0}" = 1 ]; then
    "$(dirname "${BASH_SOURCE[0]}")/allow_my_ip.sh" > /dev/null; ssh $SSH_OPTS "$@"; rc=$?
  fi
  return $rc
}
SSH=ssh_retry
R1=172.31.90.179
SP=/home/ubuntu/vllm-env/lib/python3.12/site-packages
BOOT=${BOOT:-0}; REGION=${REGION:-us-east-1}
export BOOT DISK_MBPS=${DISK_MBPS:-}  # recorded in the events file
[ "$COND" = best ] && [ "$BOOT" != 1 ] && { echo '{"error":"COND=best needs BOOT=1"}'; exit 1; }
# Restart vLLM on a machine (start_vllm.sh is in both machines' home directory).
VLLM="./start_vllm.sh ${VLLM_EXTRA:-}"
reachable() { ssh $SSH_OPTS ubuntu@$1 true 2> /dev/null || ssh_retry ubuntu@$1 true 2> /dev/null; }
stop_here() { echo "{\"tag\":\"${COND}_${RUN}\",\"error\":\"$1\"}"; exit 1; }
now() { python3 -c 'import time; print(f"{time.time():.3f}")'; }
mkdir -p "$OUT"
tag="${COND}_${RUN}"

reachable $IP0 && reachable $IP1 || stop_here "cannot reach the machines"
# boot_replica1: start the machine, wait for SSH, start vLLM (with the helpers for
# "best"); writes the EC2 times to $OUT/boot_$tag.json. Runs in the background.
# Every wait has one deadline (BOOT_LIMIT_S, default 900 s), so a bad answer from AWS
# cannot hang the run, and the machine arms its own power-off (POWEROFF_MIN) first thing,
# so a laptop that dies mid-run cannot leave it running.
boot_replica1() {
  local t_call t_run="" t_ssh ip="" t_end n=0 off
  t_call=$(now); t_end=$(( $(date +%s) + ${BOOT_LIMIT_S:-900} ))
  boot_failed() { printf '{"start_call": %s, "running": %s, "error": "%s"}\n' "$t_call" "${t_run:-null}" "$1" > "$OUT/boot_$tag.json"; }
  until aws ec2 start-instances --region $REGION --instance-ids $G1 > /dev/null 2>&1; do
    [ "$(date +%s)" -lt "$t_end" ] || { boot_failed "EC2 did not accept the start"; return 1; }
    sleep 10
  done
  until [ "$(aws ec2 describe-instances --region $REGION --instance-ids $G1 --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null)" = running ]; do
    [ "$(date +%s)" -lt "$t_end" ] || { boot_failed "replica 1 did not reach running"; return 1; }
    sleep 1
  done
  t_run=$(now)
  # EC2 can report no address for a moment after "running": read it until it is one.
  # ConnectTimeout before SSH_OPTS: ssh keeps the first value it sees.
  until [[ $ip =~ ^[0-9.]+$ ]] && ssh -o ConnectTimeout=2 $SSH_OPTS ubuntu@$ip true 2> /dev/null; do
    [ "$(date +%s)" -lt "$t_end" ] || { boot_failed "no SSH to replica 1 ($ip)"; return 1; }
    [[ $ip =~ ^[0-9.]+$ ]] || ip=$(aws ec2 describe-instances --region $REGION --instance-ids $G1 \
      --query 'Reservations[0].Instances[0].PublicIpAddress' --output text 2> /dev/null)
    n=$((n + 1))
    if [ $((n % 30)) = 0 ] && [ "${ALLOW_IP:-0}" = 1 ]; then "$(dirname "${BASH_SOURCE[0]}")/allow_my_ip.sh" > /dev/null; fi
    sleep 1
  done
  t_ssh=$(now)
  off="sudo shutdown -h +${POWEROFF_MIN:-60} > /dev/null 2>&1;"
  if [ "$COND" = best ]; then
    ssh $SSH_OPTS ubuntu@$ip "$off ./coldstart_breakdown.sh helpers disk > helpers.log 2>&1; EXTRA_ENV=\"HF_HUB_CACHE=\$(cat hub_dl.path)\" $VLLM --language-model-only"
  else
    ssh $SSH_OPTS ubuntu@$ip "$off $VLLM"
  fi
  printf '{"start_call": %s, "running": %s, "ssh": %s, "vllm_started": %s, "ip": "%s"}\n' "$t_call" "$t_run" "$t_ssh" "$(now)" "$ip" > "$OUT/boot_$tag.json"
}
# A run that stops early must not leave the booter behind (it would start gpu1 later),
# nor the aws or ssh command it is running.
trap '[ -n "${booter:-}" ] && { pkill -P "$booter" 2> /dev/null; kill "$booter" 2> /dev/null; }; true' EXIT
rm -f "$OUT/boot_$tag.json"  # from an earlier attempt of this run: its address is no longer gpu1's
# 1. Replica 1: stop vLLM, set up its caches for the condition. The weight
#    files are read once so that both conditions start with them in memory.
$SSH ubuntu@$IP1 "tmux kill-session -t vllm 2>/dev/null; pkill -f '[v]llm serve' 2>/dev/null; sleep 3; rm -rf ~/.triton ~/.cache/flashinfer ~/.cache/vllm"
if [ "$COND" = shipped ] || [ "$COND" = best ]; then
  $SSH ubuntu@$IP0 'tar czf - -C ~ .triton .cache/flashinfer .cache/vllm' | $SSH ubuntu@$IP1 'tar xzf - -C ~' \
    || stop_here "could not copy the compile caches"
  # a partial copy would make a shipped start compile like a stock one, under the wrong label
  count='find .triton .cache/flashinfer .cache/vllm -type f 2> /dev/null | wc -l'
  c0=$($SSH ubuntu@$IP0 "$count" | tr -d ' '); c1=$($SSH ubuntu@$IP1 "$count" | tr -d ' ')
  { [ -n "$c0" ] && [ "$c0" -gt 0 ] && [ "$c0" = "$c1" ]; } 2> /dev/null || stop_here "compile caches differ after the copy ($c0 vs $c1 files)"
  $SSH ubuntu@$IP1 "find $SP/flashinfer $SP/tvm_ffi -exec touch -h -d 2026-01-01 {} +"
else
  $SSH ubuntu@$IP1 "find $SP/flashinfer $SP/tvm_ffi -exec touch -h {} +"
fi
if [ "$BOOT" = 1 ]; then  # stop replica 1's machine; the autoscaler will start it
  [ -n "${G1:-}" ] || stop_here "BOOT=1 needs G1"
  # A power-off that takes effect at boot, before anyone can reach the machine: from the
  # autoscaler's start until vLLM's start (which arms it again) nothing else would stop it.
  # gpu_night.sh removes this file when the session ends.
  $SSH ubuntu@$IP1 "echo '@reboot root /sbin/shutdown -h +${POWEROFF_MIN:-60}' | sudo tee /etc/cron.d/cs2430-poweroff > /dev/null" \
    || stop_here "could not set replica 1's boot-time power-off"
  $SSH ubuntu@$IP1 'sync'
  aws ec2 stop-instances --region $REGION --instance-ids $G1 > /dev/null || stop_here "could not stop replica 1"
  aws ec2 wait instance-stopped --region $REGION --instance-ids $G1 || stop_here "replica 1 did not stop"
else
  $SSH ubuntu@$IP1 'cat ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/*/* > /dev/null'
fi

# 2. Replica 0: fresh vLLM; router with replica 0 only. A load left from a run that
#    stopped early would add its requests to this one.
$SSH ubuntu@$IP0 "pkill -f '[l]oadgen.py' 2> /dev/null; true"
$SSH ubuntu@$IP0 "$VLLM"
up=0
for _ in $(seq 1 180); do [ "$($SSH ubuntu@$IP0 'curl -s -o /dev/null -w %{http_code} localhost:8000/health')" = 200 ] && { up=1; break; }; sleep 2; done
[ $up = 1 ] || stop_here "replica 0 did not become healthy"
$SSH ubuntu@$IP0 "cd llmd && ENDPOINTS=endpoints_one.yaml ./start_router.sh" > "$OUT/router_$tag.log" 2>&1 \
  || stop_here "the router did not start"
sleep 5

# 3. Load: 1.5 req/s for 60 s, then 5 req/s; about 480 s in all.
LOAD="nohup ~/vllm-env/bin/python ~/loadgen.py --url http://127.0.0.1:8081 --model Qwen/Qwen3.5-9B --n $NREQ --rate $RATE1 --rate2 $RATE2 --switch-at $SWITCH --sharing 0.5 --prompt-words 3000 --max-tokens 64 --seed 7 --out ~/demo_$tag.csv > ~/demo_$tag.summary 2>&1 < /dev/null &"
t_launch=$(now); $SSH ubuntu@$IP0 "$LOAD"; t_load=$(python3 -c "print($t_launch + 0.6)")

# 4. Autoscaler.
high=0; lost=0; t_trigger=""; t_ready=""; t_added=""
# The first line tells the analysis that the waiting counts below are exact (see the top).
timeline="$OUT/timeline_$tag.tsv"; printf "# waiting: exact\nt\twaiting_r0\trunning_r0\tevent\n" > "$timeline"
loading() { $SSH ubuntu@$IP0 "pgrep -f '[d]emo_$tag.csv' >/dev/null"; [ $? -ne 1 ]; }
give_up=$(( $(date +%s) + 1800 ))
while loading && [ "$(date +%s)" -lt "$give_up" ]; do
  wr=$($SSH ubuntu@$IP0 "curl -s localhost:8000/metrics | awk '/^vllm:num_requests_waiting[{ ]/{w+=\$2} /^vllm:num_requests_running[{ ]/{r+=\$2} END{print w+0, r+0}'")
  if [ -z "$wr" ]; then  # no answer: stop if the machine is gone, otherwise try again
    lost=$((lost+1)); [ $lost -ge 5 ] && ! reachable $IP0 && stop_here "lost replica 0 during the run"
    sleep 2; continue
  fi
  lost=0
  w=${wr% *}; w=${w:-0}; r=${wr#* }; r=${r:-0}
  q=$w; [ "$SIGNAL" = inflight ] && q=$(python3 -c "print($w + $r)")
  t=$(now); rel=$(python3 -c "print(round($t - $t_load, 1))")
  ev=""
  if [ -z "$t_trigger" ]; then
    if python3 -c "import sys; sys.exit(0 if float('$q') > $QHI else 1)"; then high=$((high+1)); else high=0; fi
    if [ $high -ge 2 ]; then
      t_trigger=$t
      if [ "$BOOT" = 1 ]; then ev="scale-out: starting replica 1's machine"; boot_replica1 & booter=$!
      else ev="scale-out: starting vLLM on replica 1"; $SSH ubuntu@$IP1 "$VLLM"; fi
    fi
  elif [ -z "$t_ready" ]; then
    # time-limited: right after the decision replica 1 may still be stopped or booting
    if [ "$($SSH ubuntu@$IP0 "curl -s --connect-timeout 1 --max-time 3 -o /dev/null -w %{http_code} http://$R1:8000/health")" = 200 ]; then
      t_ready=$(now)
      $SSH ubuntu@$IP0 "sudo cp ~/llmd/endpoints.yaml /etc/epp/endpoints.yaml.tmp && sudo mv /etc/epp/endpoints.yaml.tmp /etc/epp/endpoints.yaml"
      t_added=$(now); ev="replica 1 ready and added to llm-d"
    fi
  fi
  printf "%s\t%s\t%s\t%s\n" "$rel" "$w" "$r" "$ev" >> "$timeline"
  [ -n "$t_ready" ] && sleep 5 || sleep 2
done

# 5. Results.
[ -n "${booter:-}" ] && wait "$booter"
# A slow start can outlast the load: then the time it became healthy is still recorded
# (ready_after_load), but it never served during the load.
ready_after_load=0
if [ -n "$t_trigger" ] && [ -z "$t_ready" ] && ! grep -q '"error"' "$OUT/boot_$tag.json" 2> /dev/null; then
  late_end=$(( $(date +%s) + 900 ))
  while [ "$(date +%s)" -lt "$late_end" ]; do
    if [ "$($SSH ubuntu@$IP0 "curl -s --connect-timeout 1 --max-time 3 -o /dev/null -w %{http_code} http://$R1:8000/health")" = 200 ]; then
      t_ready=$(now); ready_after_load=1; break
    fi
    sleep 2
  done
fi
export READY_AFTER_LOAD=$ready_after_load
if [ -s "$OUT/boot_$tag.json" ]; then  # replica 1's new address, unless its boot failed
  ip1=$(python3 -c "import json; print(json.load(open('$OUT/boot_$tag.json')).get('ip', ''))" 2> /dev/null)
  [[ $ip1 =~ ^[0-9.]+$ ]] && IP1=$ip1
fi
served() { $SSH ubuntu@$1 "curl -s localhost:8000/metrics | awk '/^vllm:request_success_total/{s+=\$2} END{print s+0}'"; }
n0=$(served $IP0); n1=$(served $IP1)
$SSH ubuntu@$IP0 "curl -s localhost:8000/metrics" > "$OUT/metrics_${tag}_r0.txt"
$SSH ubuntu@$IP1 "curl -s localhost:8000/metrics" > "$OUT/metrics_${tag}_r1.txt"
scp -q -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KNOWN -i $KEY ubuntu@$IP0:demo_$tag.csv ubuntu@$IP0:demo_$tag.summary "$OUT/"
python3 - "$OUT" "$tag" "$t_load" "${t_trigger:-0}" "${t_ready:-0}" "${t_added:-0}" "${n0:-0}" "${n1:-0}" <<'PY'
import json, os, sys
out, tag, t_load, t_trig, t_ready, t_add, n0, n1 = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:])
rel = lambda t: round(t - t_load, 1) if t else None
# "waiting": "exact": QHI in the rule below was compared with the real number of waiting requests
json.dump({"tag": tag, "waiting": "exact",
           "trigger_s": rel(t_trig), "ready_s": rel(t_ready), "added_s": rel(t_add),
           "startup_s": round(t_ready - t_trig, 1) if t_trig and t_ready else None,
           "served_r0": int(n0), "served_r1": int(n1),
           "ready_after_load": os.environ.get("READY_AFTER_LOAD") == "1",
           "boot": os.environ.get("BOOT") == "1", "disk_mbps": os.environ.get("DISK_MBPS") or None,
           "rule": {k: os.environ.get(k) for k in ("RATE1", "RATE2", "SWITCH", "NREQ", "SIGNAL", "QHI")}},
          open(f"{out}/events_{tag}.json", "w"))
print(json.dumps(json.load(open(f"{out}/events_{tag}.json"))))
PY
# Scale back in for the next run.
$SSH ubuntu@$IP1 "tmux kill-session -t vllm 2>/dev/null" || true
