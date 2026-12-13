#!/usr/bin/env bash
# Laptop-side driver for one unattended session on the two-GPU testbed.
#
#   experiments/llmd/gpu_night.sh                      # every phase
#   PHASES="routing demo" experiments/llmd/gpu_night.sh
#
# 1. Starts the two stopped L40S machines, retrying while AWS has no capacity
#    (for CAP_HOURS, default 14). If only one of them starts, it is stopped
#    again rather than left running alone.
# 2. Runs the phases. Each can be repeated: finished runs are skipped.
#      coldstart   experiments/coldstart_breakdown.sh on both machines at once,
#                  each using the compile caches packed on the other
#      validation  one replica behind llm-d at 1 to 6 requests/s (data to check
#                  the simulator against)
#      routing     two replicas, llm-d default against load-only routing, at 4
#                  and 7 requests/s, 3 seeds
#      demo        a real scale-out from one replica to two, stock against
#                  shipped caches (settings in results/gpu_night/demo.env, if any)
# 3. Stops both machines, whatever happened. Each machine also powers itself
#    off MAX_MIN minutes (default 330) after this script first reaches it, so
#    a laptop that sleeps or loses its network cannot leave them running.
#
# ALLOW_IP=1 lets the script add this laptop's current address to the SSH rule
# of the machines' security group, and remove it again at the end.
#
# Progress is in results/gpu_night/driver.log. A marker file appears in
# results/gpu_night/ when the machines are up ("up") and after each phase.
# While results/gpu_night/hold exists, the machines are kept running after
# the last phase (for at most HOLD_MIN minutes, default 60).
set -uo pipefail
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate > /dev/null; then
  exec env CAFFEINATED=1 caffeinate -is "$0" "$@"  # keep the laptop awake while this runs
fi

R=us-east-1
G0=i-04a015651cf83e15b; G1=i-00ec1466bdb66e095
P0=172.31.82.116; P1=172.31.90.179  # private addresses, as written in endpoints.yaml
SG=sg-055ce5bba10e4c0c6
KEY=~/.ssh/cs2430-sim
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RES=$REPO/results
STATE=$RES/gpu_night; mkdir -p "$STATE"
PHASES=${PHASES:-"coldstart validation routing demo"}
CAP_DEADLINE=$(( $(date +%s) + ${CAP_HOURS:-14} * 3600 ))
MAX_MIN=${MAX_MIN:-330}
export KNOWN_HOSTS=$STATE/known_hosts
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KNOWN_HOSTS -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%C -o ControlPersist=300 -i $KEY"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ssh_retry() {  # ssh; if the connection itself fails, re-check the allowed address and try once more
  local rc
  ssh $SSH_OPTS "$@"; rc=$?
  if [ $rc = 255 ]; then allow_my_ip; ssh $SSH_OPTS "$@"; rc=$?; fi
  return $rc
}
SSH=ssh_retry
SCP="scp -q -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KNOWN_HOSTS -i $KEY"
# Restart vLLM on a machine: start_vllm.sh is copied to both machines' home.
# VLLM_EXTRA (set below, once the machines are up) holds optional server flags.
VLLM_EXTRA=""
vllm_cmd() { echo "./start_vllm.sh $VLLM_EXTRA"; }
STARTED=""; IP0=""; IP1=""

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$STATE/driver.log"; }

cleanup() {
  [ -n "$STARTED" ] || return 0
  log "stopping $STARTED"
  if ! aws ec2 stop-instances --region $R --instance-ids $STARTED > /dev/null 2>&1; then
    log "AWS refused the stop; powering the machines off over SSH instead"
    for ip in $IP0 $IP1; do $SSH ubuntu@$ip 'sudo shutdown -h now' 2> /dev/null; done
  fi
  if [ -s "$STATE/added_ips.txt" ]; then
    for cidr in $(sort -u "$STATE/added_ips.txt"); do
      aws ec2 revoke-security-group-ingress --region $R --group-id $SG --protocol tcp --port 22 \
        --cidr "$cidr" > /dev/null 2>&1 && log "removed SSH access for $cidr"
    done
    rm -f "$STATE/added_ips.txt"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

start_one() {
  aws ec2 start-instances --region $R --instance-ids "$1" \
    --query 'StartingInstances[0].CurrentState.Name' --output text 2>&1 | tr -s '\n' | tail -1
}
classify() {
  case "$1" in
    pending | running) echo ok ;;
    *InsufficientInstanceCapacity*) echo nocap ;;
    *expired* | *reauthenticate* | *ExpiredToken* | *AuthFailure* | *"locate credentials"*) echo auth ;;
    *) echo other ;;
  esac
}
address() {  # address INSTANCE PublicIpAddress|PrivateIpAddress
  aws ec2 describe-instances --region $R --instance-ids "$1" \
    --query "Reservations[0].Instances[0].$2" --output text
}

allow_my_ip() {
  [ "${ALLOW_IP:-0}" = 1 ] || return 0
  local out
  out=$("$HERE/allow_my_ip.sh") && [ -n "$out" ] && log "$out"
  return 0
}

wait_both() {  # wait_both REMOTE_TEST MINUTES: 0 once the test holds on both machines
  local t_end=$(( $(date +%s) + $2 * 60 )) a b
  while [ "$(date +%s)" -lt "$t_end" ]; do
    a=0; b=0
    $SSH ubuntu@$IP0 "$1" 2> /dev/null && a=1
    $SSH ubuntu@$IP1 "$1" 2> /dev/null && b=1
    [ $a = 1 ] && [ $b = 1 ] && return 0
    sleep 30
  done
  return 1
}

# ---------------------------------------------------------------- start
rm -f "$STATE"/up "$STATE"/*.done "$STATE"/*.failed "$KNOWN_HOSTS"
log "waiting for capacity (phases: $PHASES)"
while :; do
  o=$(start_one $G0); c=$(classify "$o")
  if [ "$c" = ok ]; then
    STARTED="$G0"; got=0; t_end=$(( $(date +%s) + 600 ))
    while [ "$(date +%s)" -lt "$t_end" ]; do
      o=$(start_one $G1); c=$(classify "$o")
      [ "$c" = ok ] && { got=1; break; }
      [ "$c" = auth ] && { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      sleep 30
    done
    if [ $got = 1 ]; then STARTED="$G0 $G1"; break; fi
    log "gpu0 started but gpu1 found no capacity in 10 minutes; stopping gpu0 and waiting again"
    aws ec2 stop-instances --region $R --instance-ids $G0 > /dev/null 2>&1
    aws ec2 wait instance-stopped --region $R --instance-ids $G0; STARTED=""
  elif [ "$c" = auth ]; then
    log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4
  elif [ "$c" = other ]; then
    log "start gpu0: ${o:0:200}"
  fi
  [ "$(date +%s)" -gt "$CAP_DEADLINE" ] && { log "NO CAPACITY before the deadline"; exit 3; }
  sleep 45
done
aws ec2 wait instance-running --region $R --instance-ids $G0 $G1
IP0=$(address $G0 PublicIpAddress); IP1=$(address $G1 PublicIpAddress)
log "machines running: gpu0 $IP0, gpu1 $IP1"
if [ "$(address $G0 PrivateIpAddress)" != $P0 ] || [ "$(address $G1 PrivateIpAddress)" != $P1 ]; then
  log "private addresses differ from endpoints.yaml; stopping"; exit 6
fi
allow_my_ip
for ip in $IP0 $IP1; do
  ok=0
  for _ in $(seq 1 40); do $SSH ubuntu@$ip true 2> /dev/null && { ok=1; break; }; sleep 5; done
  [ $ok = 1 ] || { log "cannot SSH to $ip (is this network allowed in the security group?)"; exit 5; }
done
behaviour=$(aws ec2 describe-instance-attribute --region $R --instance-id $G0 \
  --attribute instanceInitiatedShutdownBehavior --query 'InstanceInitiatedShutdownBehavior.Value' --output text)
if [ "$behaviour" = stop ]; then
  for ip in $IP0 $IP1; do $SSH ubuntu@$ip "sudo shutdown -h +$MAX_MIN" > /dev/null 2>&1; done
  log "each machine will power itself off in $MAX_MIN minutes at the latest"
else
  log "no self power-off set (shutdown behaviour is '$behaviour', not 'stop')"
fi
push() {  # push IP REMOTE_DIR FILE...: copy files, retrying; 0 only if every file arrived intact
  local ip=$1 dir=$2 f want got try; shift 2
  for try in 1 2 3 4 5; do
    $SSH ubuntu@$ip "mkdir -p $dir" && $SCP "$@" ubuntu@$ip:$dir/ && break
    allow_my_ip; sleep 10
  done
  for f in "$@"; do
    want=$(wc -c < "$f" | tr -d ' ')
    got=$($SSH ubuntu@$ip "wc -c < $dir/$(basename "$f")" 2> /dev/null | tr -d ' ')
    [ "$want" = "$got" ] || { log "copy to $ip failed: $dir/$(basename "$f")"; return 1; }
  done
}
push $IP0 llmd "$REPO"/experiments/llmd/*.yaml "$REPO"/experiments/llmd/*.sh || exit 7
push $IP0 . "$REPO"/experiments/loadgen.py || exit 7
for ip in $IP0 $IP1; do
  push $ip . "$REPO"/experiments/coldstart.py "$REPO"/experiments/coldstart_breakdown.sh \
    "$REPO"/experiments/llmd/start_vllm.sh || exit 7
  $SSH ubuntu@$ip 'chmod +x coldstart_breakdown.sh start_vllm.sh llmd/*.sh 2>/dev/null; true'
done
# Ask vLLM to report per-request cached-token counts, if this version has the flag.
if $SSH ubuntu@$IP0 '(~/vllm-env/bin/vllm serve --help=all; ~/vllm-env/bin/vllm serve --help) 2>&1 | grep -q -- --enable-prompt-tokens-details'; then
  VLLM_EXTRA="--enable-prompt-tokens-details"
fi
export VLLM_EXTRA
log "files copied; extra vLLM flags: ${VLLM_EXTRA:-none}"
touch "$STATE/up"

# ---------------------------------------------------------------- phases
collect_coldstart() {
  local d=$RES/coldstart2 n ip
  for n in 0 1; do
    ip=IP$n; mkdir -p "$d/gpu$n"
    $SSH ubuntu@${!ip} 'tar czf - breakdown breakdown_*.log 2>/dev/null' | tar xzf - -C "$d/gpu$n" 2> /dev/null
  done
  aws ec2 describe-volumes --region $R --filters "Name=attachment.instance-id,Values=$G0,$G1" --output text \
    --query 'Volumes[].[Attachments[0].InstanceId,VolumeId,VolumeType,Size,Iops,Throughput]' > "$d/volumes.txt" 2>&1
}

send_bundle() {  # send_bundle FROM_IP FROM_PRIVATE TO_IP: over the private network, else via the laptop
  local size
  size=$($SSH ubuntu@$1 'wc -c < bundle_native.tgz')
  $SSH ubuntu@$1 "mkdir -p share && ln -f bundle_native.tgz share/ && cd share && (timeout 180 python3 -m http.server 8009 --bind $2 > /dev/null 2>&1 &) ; sleep 2"
  $SSH ubuntu@$3 "curl -sf --max-time 120 -o bundle_in.tgz http://$2:8009/bundle_native.tgz"
  [ "$($SSH ubuntu@$3 'wc -c < bundle_in.tgz')" = "$size" ] && return 0
  $SSH ubuntu@$1 'cat bundle_native.tgz' | $SSH ubuntu@$3 'cat > bundle_in.tgz'
  [ "$($SSH ubuntu@$3 'wc -c < bundle_in.tgz')" = "$size" ]
}

phase_coldstart() {
  local ip
  for ip in $IP0 $IP1; do
    $SSH ubuntu@$ip 'tmux kill-session -t vllm 2>/dev/null; docker rm -f epp envoy >/dev/null 2>&1; tmux kill-session -t cs 2>/dev/null; tmux new -d -s cs "./coldstart_breakdown.sh native > ~/breakdown_native.log 2>&1"'
  done
  wait_both 'test -f breakdown/native.done || ! tmux has-session -t cs 2>/dev/null' 30
  wait_both 'test -f breakdown/native.done' 1 || { log "coldstart: the first (stock) start did not finish"; collect_coldstart; return 1; }
  send_bundle $IP0 $P0 $IP1 && send_bundle $IP1 $P1 $IP0 || { log "coldstart: could not exchange the cache bundles"; collect_coldstart; return 1; }
  for ip in $IP0 $IP1; do
    $SSH ubuntu@$ip 'tmux kill-session -t cs 2>/dev/null; tmux new -d -s cs "./coldstart_breakdown.sh rest 2 > ~/breakdown_rest.log 2>&1"'
  done
  wait_both 'test -f breakdown/rest.done || ! tmux has-session -t cs 2>/dev/null' 90
  collect_coldstart
  wait_both 'test -f breakdown/rest.done' 1 || { log "coldstart: not every condition finished"; return 1; }
}

one_run() {  # one_run ARM RATE SEED REPLICAS
  local d=$RES/routing_gpu tag=$1_r$2_s$3_n$4 line
  mkdir -p "$d"
  if grep -q "\"tag\":\"$tag\".*\"client\":{" "$d/results.jsonl" 2> /dev/null; then log "$tag: already done"; return 0; fi
  $SSH ubuntu@$IP0 "$(vllm_cmd)"
  [ "$4" = 2 ] && $SSH ubuntu@$IP1 "$(vllm_cmd)"
  line=$($SSH ubuntu@$IP0 "cd llmd && ./routing_run.sh $1 $2 $3 $4" 2>&1 | tail -1)
  log "$tag: ${line:0:300}"
  case "$line" in
    *'"client":{'*) echo "$line" >> "$d/results.jsonl"; FAILS=0 ;;
    *) echo "$tag: $line" >> "$d/errors.log"; FAILS=$((FAILS+1)); return 1 ;;
  esac
}
FAILS=0  # runs that failed in a row
collect_routing() {
  local d=$RES/routing_gpu
  mkdir -p "$d"
  $SSH ubuntu@$IP0 'tar czf - routing 2>/dev/null' | tar xzf - -C "$d" --strip-components 1 2> /dev/null
  $SSH ubuntu@$IP0 'docker inspect --format "{{.Config.Image}} {{.Image}}" epp envoy' > "$d/images.txt" 2> /dev/null
  return 0
}

phase_validation() {
  local rate bad=0
  FAILS=0
  for rate in 1 2 3 4 5 6; do
    one_run llmd $rate 1 1 || bad=1
    [ $FAILS -ge 3 ] && { log "three runs failed in a row; giving up on this phase"; break; }
  done
  collect_routing
  return $bad
}

phase_routing() {
  local seed rate arm bad=0
  FAILS=0
  for seed in 1 2 3; do for rate in ${ROUTING_RATES:-4 7}; do for arm in llmd loadonly; do
    [ $FAILS -ge 3 ] && continue
    one_run $arm $rate $seed 2 || bad=1
  done; done; done
  [ $FAILS -ge 3 ] && log "three runs failed in a row; gave up on this phase"
  collect_routing
  return $bad
}

phase_demo() {
  local d=$RES/autoscale_gpu run cond
  if [ -f "$STATE/demo.env" ]; then
    set -a; . "$STATE/demo.env"; set +a
    log "demo settings: $(tr '\n' ' ' < "$STATE/demo.env")"
  fi
  local bad=0
  for run in 1 2; do for cond in stock shipped; do
    if [ -s "$d/events_${cond}_$run.json" ]; then log "demo $cond $run: already done"; continue; fi
    log "demo $cond run $run"
    "$REPO"/experiments/llmd/autoscale_demo.sh $IP0 $IP1 $cond $run "$d" 2>&1 | tail -1 | sed 's/^/  /' | tee -a "$STATE/driver.log"
    [ -s "$d/events_${cond}_$run.json" ] || bad=1
  done; done
  return $bad
}

for phase in $PHASES; do
  allow_my_ip
  log "phase $phase: start"
  if "phase_$phase"; then touch "$STATE/$phase.done"; log "phase $phase: done"
  else touch "$STATE/$phase.failed"; log "phase $phase: FAILED"; fi
done

t_end=$(( $(date +%s) + ${HOLD_MIN:-60} * 60 ))
while [ -e "$STATE/hold" ] && [ "$(date +%s)" -lt "$t_end" ]; do sleep 20; done
log "all phases finished"
