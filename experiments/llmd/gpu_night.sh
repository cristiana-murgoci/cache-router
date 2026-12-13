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
#      fresh       real boots: gpu1 is stopped and started again for every start
#                  it times (BOOT_CONDS, BOOT_ROUNDS), from the EC2 start request to
#                  the first token, while gpu0 runs the CPU-side fixes and then
#                  other models (coldstart_breakdown.sh cpufix, models). Results in results/boot_gpu and
#                  results/coldstart3.
#      ami         brand-new machines: an image of gpu1 (shipped caches, model on its
#                  disk) is made once; both test machines are stopped (GPU quota) and
#                  new g6e.xlarge machines are launched from it and timed to the first
#                  token: default lazy loading, a provisioned volume initialization
#                  rate, and Fast Snapshot Restore (enabled only for these runs). Then
#                  the same image on other GPUs (PORT_TYPES) checks whether the L40S
#                  compile caches are reused there. Every launched machine is
#                  terminated after its run, and on exit.
#      scale       real autoscaling (experiments/controller.py, run from this
#                  laptop): replica 0 is always on, the controller starts and
#                  stops gpu1, and the load follows real arrival times from the
#                  Azure LLM inference trace 2024 (experiments/traces.py), not
#                  compressed in time. SCALE_RUNS lists RULE:START pairs, RULE in
#                  static1 static2 threshold predictive, START in stock (no
#                  compile caches, model on EBS) or best (start_best.sh).
#                  SCALE_HOURS (default 3), SCALE_PEAK (requests/s in the busiest
#                  5 minutes, default 6), SCALE_DIR (default autoscale_real).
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
ROUTING_DIR=${ROUTING_DIR:-routing_gpu}  # under results/; also the run directory on replica 0
VALIDATION_SEEDS=${VALIDATION_SEEDS:-1}; ROUTING_SEEDS=${ROUTING_SEEDS:-1 2 3}
CAP_DEADLINE=$(( $(date +%s) + ${CAP_HOURS:-14} * 3600 ))
DRIVER_T0=$(date +%s)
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
LAUNCHED=""; FSR_SNAP=""  # test machines launched from an image, and a snapshot with Fast Snapshot Restore on
SUBNET=subnet-0cd44cad4fdc790c9; KEYNAME=cs2430-sim

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$STATE/driver.log"; }

cleanup() {
  if [ -n "${LAUNCHED// /}" ]; then
    log "terminating launched test machines:$LAUNCHED"
    aws ec2 terminate-instances --region $R --instance-ids $LAUNCHED > /dev/null 2>&1
  fi
  if [ -n "$FSR_SNAP" ]; then
    aws ec2 disable-fast-snapshot-restores --region $R --availability-zones us-east-1b \
      --source-snapshot-ids "$FSR_SNAP" > /dev/null 2>&1 && log "Fast Snapshot Restore disabled for $FSR_SNAP"
  fi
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
    "$REPO"/experiments/llmd/start_vllm.sh "$REPO"/experiments/vllm_env.sh \
    "$REPO"/experiments/llmd/start_stock.sh "$REPO"/experiments/llmd/start_best.sh \
    "$REPO"/experiments/traces.py || exit 7
  $SSH ubuntu@$ip 'chmod +x coldstart_breakdown.sh start_*.sh llmd/*.sh 2>/dev/null; true'
done
# Ask vLLM to report per-request cached-token counts, if this version has the flag.
if $SSH ubuntu@$IP0 '(~/vllm-env/bin/vllm serve --help=all; ~/vllm-env/bin/vllm serve --help) 2>&1 | grep -q -- --enable-prompt-tokens-details'; then
  VLLM_EXTRA="--enable-prompt-tokens-details"
fi
export VLLM_EXTRA
log "files copied; extra vLLM flags: ${VLLM_EXTRA:-none}"
for n in 0 1; do  # same environment on both machines, or stop here
  ip=IP$n
  envline=$($SSH ubuntu@${!ip} '. ~/vllm_env.sh && vllm_env_check && vllm_env_versions' 2>&1)
  rc=$?
  log "gpu$n: $(echo "$envline" | tr '\n' ' ')"
  [ $rc = 0 ] || { log "gpu$n cannot build FlashInfer kernels; stopping"; exit 8; }
done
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

flashinfer_ok() {  # flashinfer_ok DIR TAG REPLICAS: keep each replica's vLLM log; 1 if any ran without FlashInfer
  local i ip bad=0
  for i in $(seq 0 $(($3 - 1))); do
    ip=IP$i
    $SSH ubuntu@${!ip} 'head -c 2000000 ~/vllm.log' > "$1/vllm_$2_$i.log" 2> /dev/null
    grep -q -e "FlashInfer kernels are disabled" -e "not starting" "$1/vllm_$2_$i.log" && bad=1
  done
  return $bad
}

one_run() {  # one_run ARM RATE SEED REPLICAS
  local d=$RES/$ROUTING_DIR tag=$1_r$2_s$3_n$4 line
  mkdir -p "$d"
  if grep -q "\"tag\":\"$tag\".*\"client\":{" "$d/results.jsonl" 2> /dev/null; then log "$tag: already done"; return 0; fi
  $SSH ubuntu@$IP0 "$(vllm_cmd)"
  [ "$4" = 2 ] && $SSH ubuntu@$IP1 "$(vllm_cmd)"
  line=$($SSH ubuntu@$IP0 "cd llmd && RUN_DIR=$ROUTING_DIR ./routing_run.sh $1 $2 $3 $4" 2>&1 | tail -1)
  log "$tag: ${line:0:300}"
  if ! flashinfer_ok "$d" "$tag" "$4"; then
    log "$tag: a replica ran without FlashInfer; result not kept"
    echo "$tag: FlashInfer disabled" >> "$d/errors.log"; FAILS=$((FAILS+1)); return 1
  fi
  case "$line" in
    *'"client":{'*) echo "$line" >> "$d/results.jsonl"; FAILS=0 ;;
    *) echo "$tag: $line" >> "$d/errors.log"; FAILS=$((FAILS+1)); return 1 ;;
  esac
}
FAILS=0  # runs that failed in a row
collect_routing() {
  local d=$RES/$ROUTING_DIR
  mkdir -p "$d"
  $SSH ubuntu@$IP0 "tar czf - $ROUTING_DIR 2>/dev/null" | tar xzf - -C "$d" --strip-components 1 2> /dev/null
  $SSH ubuntu@$IP0 'docker inspect --format "{{.Config.Image}} {{.Image}}" epp envoy' > "$d/images.txt" 2> /dev/null
  return 0
}

phase_validation() {
  local rate bad=0
  FAILS=0
  for seed in $VALIDATION_SEEDS; do for rate in 1 2 3 4 5 6; do
    [ $FAILS -ge 3 ] && continue
    one_run llmd $rate $seed 1 || bad=1
  done; done
  [ $FAILS -ge 3 ] && log "three runs failed in a row; gave up on this phase"
  collect_routing
  return $bad
}

phase_routing() {
  local seed rate arm bad=0
  FAILS=0
  for seed in $ROUTING_SEEDS; do for rate in ${ROUTING_RATES:-4 7}; do for arm in llmd loadonly; do
    [ $FAILS -ge 3 ] && continue
    one_run $arm $rate $seed 2 || bad=1
  done; done; done
  [ $FAILS -ge 3 ] && log "three runs failed in a row; gave up on this phase"
  collect_routing
  return $bad
}

ensure_gpu1() {  # make sure gpu1 is running and reachable; refresh its address
  if [ "$(ec2_state $G1)" != running ]; then
    aws ec2 wait instance-stopped --region $R --instance-ids $G1 2> /dev/null
    start_one $G1 > /dev/null; aws ec2 wait instance-running --region $R --instance-ids $G1
  fi
  IP1=$(address $G1 PublicIpAddress)
  for _ in $(seq 1 60); do $SSH ubuntu@$IP1 true 2> /dev/null && return 0; sleep 5; done
  return 1
}

phase_demo() {
  local d=$RES/${DEMO_DIR:-autoscale_gpu} run cond
  if [ -f "$STATE/demo.env" ]; then
    set -a; . "$STATE/demo.env"; set +a
    log "demo settings: $(tr '\n' ' ' < "$STATE/demo.env")"
  fi
  local bad=0
  for run in $(seq 1 "${DEMO_RUNS:-2}"); do for cond in ${DEMO_CONDS:-stock shipped}; do
    if [ -s "$d/events_${cond}_$run.json" ]; then log "demo $cond $run: already done"; continue; fi
    ensure_gpu1 || { log "demo: gpu1 is not reachable"; bad=1; break 2; }
    log "demo $cond run $run"
    G1=$G1 REGION=$R BOOT=${DEMO_BOOT:-0} \
      "$REPO"/experiments/llmd/autoscale_demo.sh $IP0 $IP1 $cond $run "$d" 2>&1 | tail -1 | sed 's/^/  /' | tee -a "$STATE/driver.log"
    [ -s "$d/events_${cond}_$run.json" ] || bad=1
    ensure_gpu1 > /dev/null
    flashinfer_ok "$d" "demo_${cond}_$run" 2 || { log "demo $cond $run: a replica ran without FlashInfer"; bad=1; }
  done; done
  ensure_gpu1 > /dev/null
  return $bad
}

# ------------------------------------------------ fresh: real boots of gpu1
now() { python3 -c 'import time; print(f"{time.time():.3f}")'; }
ec2_state() {
  aws ec2 describe-instances --region $R --instance-ids "$1" \
    --query 'Reservations[0].Instances[0].State.Name' --output text 2> /dev/null
}

boot_one() {  # boot_one NAME PREP WHERE [extra]: prepare gpu1, stop it, start it, time one start
  local name=$1 prep=$2 where=$3 extra=${4:-} d=$RES/boot_gpu t_call t_ok t_run t_ssh tries=0 o c left
  mkdir -p "$d"
  if [ -s "$d/$name.json" ]; then log "$name: already done"; return 0; fi
  $SSH ubuntu@$IP1 "tmux kill-session -t vllm 2>/dev/null; pkill -f '[v]llm serve'; ./coldstart_breakdown.sh prep $prep" \
    || { log "$name: prep failed"; return 1; }
  aws ec2 stop-instances --region $R --instance-ids $G1 > /dev/null || return 1
  aws ec2 wait instance-stopped --region $R --instance-ids $G1 || return 1
  t_call=$(now)
  while :; do
    tries=$((tries + 1)); o=$(start_one $G1); c=$(classify "$o")
    [ "$c" = ok ] && break
    [ "$c" = auth ] && { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
    [ $tries -ge 40 ] && { log "$name: gpu1 found no capacity in 20 minutes"; return 2; }
    sleep 30
  done
  t_ok=$(now)
  while [ "$(ec2_state $G1)" != running ]; do sleep 1; done
  t_run=$(now)
  IP1=$(address $G1 PublicIpAddress)
  until ssh $SSH_OPTS -o ConnectTimeout=2 ubuntu@$IP1 true 2> /dev/null; do sleep 1; done
  t_ssh=$(now)
  left=$(( MAX_MIN - ($(date +%s) - DRIVER_T0) / 60 ))
  [ $left -lt 20 ] && left=20
  $SSH ubuntu@$IP1 "tmux new -d -s cs '$extra OUT_DIR=\$HOME/boot ./coldstart_breakdown.sh boot $name $where ${BOOT_ARGS[$name]:-} > \$HOME/boot_$name.log 2>&1'; sudo shutdown -h +$left > /dev/null 2>&1"
  printf '{"name": "%s", "start_call_epoch": %s, "start_ok_epoch": %s, "start_tries": %d, "running_epoch": %s, "ssh_epoch": %s}\n' \
    "$name" "$t_call" "$t_ok" "$tries" "$t_run" "$t_ssh" > "$d/$name.ec2.json"
  for _ in $(seq 1 120); do  # up to 20 minutes
    $SSH ubuntu@$IP1 "test -s boot/$name.json" 2> /dev/null && break
    sleep 10
  done
  $SSH ubuntu@$IP1 "cd boot && tar czf - $name.* 2>/dev/null" | tar xzf - -C "$d" 2> /dev/null
  $SSH ubuntu@$IP1 "cat boot_$name.log" > "$d/$name.log" 2> /dev/null
  if [ -s "$d/$name.json" ]; then
    log "$name: $(python3 -c "import json,sys; e=json.load(open('$d/$name.ec2.json')); r=json.load(open('$d/$name.json')); print(f\"EC2 running {e['running_epoch']-e['start_call_epoch']:.0f} s, SSH {e['ssh_epoch']-e['start_call_epoch']:.0f} s, healthy {r['launched_epoch']+(r['ready_s'] or 0)-e['start_call_epoch']:.0f} s after the start request\")" 2>&1)"
  else
    log "$name: no result"; return 1
  fi
}

declare -A BOOT_ARGS=()

# ------------------------------------------------ ami: brand-new machines
image_state() {
  aws ec2 describe-images --region $R --image-ids "$1" --query 'Images[0].State' --output text 2> /dev/null
}

make_image() {  # print the id of an image of gpu1 (shipped caches, model on disk), made once
  local id
  id=$(cat "$STATE/ami_id" 2> /dev/null)
  if [ -n "$id" ] && [ "$(image_state "$id")" = available ]; then echo "$id"; return 0; fi
  $SSH ubuntu@$IP1 "tmux kill-session -t vllm 2>/dev/null; pkill -f '[v]llm serve'; ./coldstart_breakdown.sh prep shipped && rm -rf ~/boot ~/test ~/test_* && sync" \
    || return 1
  aws ec2 stop-instances --region $R --instance-ids $G1 > /dev/null || return 1
  aws ec2 wait instance-stopped --region $R --instance-ids $G1 || return 1
  id=$(aws ec2 create-image --region $R --instance-id $G1 --name "cs2430-vllm034-shipped-$(date +%Y%m%d-%H%M)" \
    --description "cs2430: vLLM 0.34, Qwen3.5-9B on disk, shipped compile caches" \
    --tag-specifications 'ResourceType=image,Tags=[{Key=project,Value=cs2430}]' 'ResourceType=snapshot,Tags=[{Key=project,Value=cs2430}]' \
    --query ImageId --output text) || return 1
  echo "$id" > "$STATE/ami_id"
  for _ in $(seq 1 120); do [ "$(image_state "$id")" = available ] && break; sleep 30; done
  [ "$(image_state "$id")" = available ] || return 1
  echo "$id"
}

launch_one() {  # launch_one NAME TYPE IMAGE [run-instances args]: time a brand-new machine to its first token
  local name=$1 type=$2 ami=$3 d=$RES/boot_gpu id="" ip o c t_call t_ok t_run t_ssh tries=0
  shift 3
  mkdir -p "$d"
  if [ -s "$d/$name.json" ]; then log "$name: already done"; return 0; fi
  t_call=$(now)
  while :; do
    tries=$((tries + 1))
    o=$(aws ec2 run-instances --region $R --image-id "$ami" --instance-type "$type" --key-name $KEYNAME \
      --subnet-id $SUBNET --security-group-ids $SG --instance-initiated-shutdown-behavior terminate \
      --metadata-options HttpTokens=required \
      --tag-specifications "ResourceType=instance,Tags=[{Key=project,Value=cs2430},{Key=Name,Value=cs2430-$name}]" \
      "$@" --query 'Instances[0].InstanceId' --output text 2>&1)
    case "$o" in i-*) id=$o; break ;; esac
    c=$(classify "$o")
    [ "$c" = auth ] && { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
    log "$name: launch refused: ${o:0:200}"
    [ $tries -ge 40 ] && return 2
    sleep 30
  done
  LAUNCHED="$LAUNCHED $id"
  t_ok=$(now)
  while [ "$(ec2_state "$id")" != running ]; do sleep 1; done
  t_run=$(now)
  ip=$(address "$id" PublicIpAddress)
  until ssh $SSH_OPTS -o ConnectTimeout=2 ubuntu@$ip true 2> /dev/null; do sleep 1; done
  t_ssh=$(now)
  printf '{"name": "%s", "instance_type": "%s", "image": "%s", "instance": "%s", "start_call_epoch": %s, "start_ok_epoch": %s, "start_tries": %d, "running_epoch": %s, "ssh_epoch": %s}\n' \
    "$name" "$type" "$ami" "$id" "$t_call" "$t_ok" "$tries" "$t_run" "$t_ssh" > "$d/$name.ec2.json"
  $SSH ubuntu@$ip "tmux new -d -s cs '${LAUNCH_ENV:-} OUT_DIR=\$HOME/boot ./coldstart_breakdown.sh boot $name ebs ${LAUNCH_ARGS:-} > \$HOME/boot_$name.log 2>&1; ${LAUNCH_AFTER:-true} >> \$HOME/boot_$name.log 2>&1; touch \$HOME/boot/$name.alldone'; sudo shutdown -h +100 > /dev/null 2>&1"
  for _ in $(seq 1 270); do  # up to 90 minutes: a lazily loaded disk can be very slow
    $SSH ubuntu@$ip "test -f boot/$name.alldone" 2> /dev/null && break
    sleep 20
  done
  $SSH ubuntu@$ip "cd boot && tar czf - . 2>/dev/null" | tar xzf - -C "$d" 2> /dev/null
  $SSH ubuntu@$ip "cat boot_$name.log" > "$d/$name.log" 2> /dev/null
  aws ec2 terminate-instances --region $R --instance-ids "$id" > /dev/null
  aws ec2 wait instance-terminated --region $R --instance-ids "$id"
  LAUNCHED=${LAUNCHED/ $id/}
  if [ -s "$d/$name.json" ]; then
    log "$name: $(python3 -c "import json; e=json.load(open('$d/$name.ec2.json')); r=json.load(open('$d/$name.json')); print(f\"running {e['running_epoch']-e['start_call_epoch']:.0f} s, SSH {e['ssh_epoch']-e['start_call_epoch']:.0f} s, healthy {r['launched_epoch']+(r['ready_s'] or 0)-e['start_call_epoch']:.0f} s after the launch request\")" 2>&1)"
  else
    log "$name: no result"; return 1
  fi
}

fsr_state() {
  aws ec2 describe-fast-snapshot-restores --region $R --filters "Name=snapshot-id,Values=$1" \
    --query 'FastSnapshotRestores[0].State' --output text 2> /dev/null
}

phase_ami() {
  local ami snap i t bad=0
  ami=$(make_image) || { log "ami: could not make the image"; return 1; }
  snap=$(aws ec2 describe-images --region $R --image-ids "$ami" \
    --query 'Images[0].BlockDeviceMappings[0].Ebs.SnapshotId' --output text)
  log "ami: image $ami, snapshot $snap; stopping both test machines (GPU quota)"
  aws ec2 stop-instances --region $R --instance-ids $G0 $G1 > /dev/null
  aws ec2 wait instance-stopped --region $R --instance-ids $G0 $G1
  for i in $(seq 1 "${AMI_ROUNDS:-2}"); do
    launch_one "ami_lazy_$i" g6e.xlarge "$ami" || bad=1
    launch_one "ami_initrate_$i" g6e.xlarge "$ami" \
      --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeInitializationRate":300,"DeleteOnTermination":true}}]' || bad=1
  done
  if [ "${AMI_FSR:-1}" = 1 ]; then
    aws ec2 enable-fast-snapshot-restores --region $R --availability-zones us-east-1b \
      --source-snapshot-ids "$snap" > /dev/null && FSR_SNAP=$snap
    for _ in $(seq 1 90); do [ "$(fsr_state "$snap")" = enabled ] && break; sleep 30; done
    if [ "$(fsr_state "$snap")" = enabled ]; then
      for i in $(seq 1 "${AMI_ROUNDS:-2}"); do launch_one "ami_fsr_$i" g6e.xlarge "$ami" || bad=1; done
    else
      log "ami: Fast Snapshot Restore did not become enabled in 45 minutes"; bad=1
    fi
    aws ec2 disable-fast-snapshot-restores --region $R --availability-zones us-east-1b \
      --source-snapshot-ids "$snap" > /dev/null && FSR_SNAP=""
  fi
  # Other GPUs: is the L40S compile cache reused, rebuilt, or wrongly used?
  for t in ${PORT_TYPES:-g6.xlarge g5.xlarge}; do
    LAUNCH_ENV="MAXLEN=${PORT_MAXLEN:-4096}" LAUNCH_ARGS="--gpu-memory-utilization 0.95" \
    LAUNCH_AFTER="find ~/.triton ~/.cache/flashinfer ~/.cache/vllm -type f -newer ~/boot/port_${t%%.*}.boot.txt > ~/boot/port_${t%%.*}.rebuilt.txt; ./coldstart_breakdown.sh prep stock; sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; MAXLEN=${PORT_MAXLEN:-4096} OUT_DIR=~/boot ./coldstart_breakdown.sh boot port_${t%%.*}_stock ebs --gpu-memory-utilization 0.95" \
      launch_one "port_${t%%.*}" "$t" "$ami" || bad=1
  done
  return $bad
}
phase_fresh() {
  local i cond bad=0 base
  # gpu0: CPU-side fixes, in the background on its own machine
  $SSH ubuntu@$IP0 'tmux kill-session -t vllm 2>/dev/null; docker rm -f epp envoy >/dev/null 2>&1; tmux kill-session -t cs 2>/dev/null; tmux new -d -s cs "OUT_DIR=\$HOME/breakdown3 ./coldstart_breakdown.sh cpufix '"${CPUFIX_ROUNDS:-3}"' > \$HOME/cpufix.log 2>&1; OUT_DIR=\$HOME/breakdown3 ./coldstart_breakdown.sh models '"${MODEL_ROUNDS:-2}"' > \$HOME/models.log 2>&1"'
  # gpu1: the file list for reading the Python environment ahead, then real boots
  $SSH ubuntu@$IP1 'tmux kill-session -t vllm 2>/dev/null; docker rm -f epp envoy >/dev/null 2>&1; test -s startup_files.txt || OUT_DIR=$HOME/boot ./coldstart_breakdown.sh filelist > filelist.log 2>&1; tail -1 filelist.log'
  for i in $(seq 1 "${BOOT_ROUNDS:-3}"); do
    for cond in ${BOOT_CONDS:-stock_ebs shipped_ebs shipped_nvmedl shipped_nvmedl_prefetch best_fresh}; do
      case $cond in
        stock_ebs) boot_one "${cond}_$i" stock ebs ;;
        shipped_ebs) boot_one "${cond}_$i" shipped ebs ;;
        shipped_nvmedl) boot_one "${cond}_$i" shipped nvme_dl ;;
        shipped_nvmedl_prefetch) boot_one "${cond}_$i" shipped nvme_dl_prefetch ;;
        best_fresh) BOOT_ARGS["${cond}_$i"]=--language-model-only
                    boot_one "${cond}_$i" shipped nvme_dl_prefetch PYPREFETCH=1 ;;
        *) log "unknown boot condition $cond"; bad=1; continue ;;
      esac
      case $? in 0) ;; 2) bad=1; break 2 ;; *) bad=1 ;; esac
    done
  done
  # collect gpu0's CPU-side runs once they finish
  wait_both '! tmux has-session -t cs 2>/dev/null' 180
  base=$RES/coldstart3/gpu0; mkdir -p "$base"
  $SSH ubuntu@$IP0 'tar czf - breakdown3 cpufix.log models.log startup_files.txt 2>/dev/null' | tar xzf - -C "$base" 2> /dev/null
  [ -f "$base/breakdown3/models.done" ] || { log "fresh: gpu0's other-model runs did not all finish"; bad=1; }
  $SSH ubuntu@$IP1 'tar czf - startup_files.txt filelist.log boot/filelist_probe.json 2>/dev/null' | tar xzf - -C "$RES/boot_gpu" 2> /dev/null
  [ -f "$base/breakdown3/cpufix.done" ] || { log "fresh: gpu0's CPU-side runs did not all finish"; bad=1; }
  return $bad
}

# ------------------------------------------------ scale: real autoscaling
AZURE_URL=https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv
healthy0() {  # wait up to $1 seconds for replica 0's /health
  local i
  for i in $(seq 1 "$(( $1 / 5 ))"); do
    [ "$($SSH ubuntu@$IP0 'curl -s -o /dev/null -w %{http_code} localhost:8000/health')" = 200 ] && return 0
    sleep 5
  done
  return 1
}

phase_scale() {
  local d=$RES/${SCALE_DIR:-autoscale_real} hours=${SCALE_HOURS:-3} spec rule cond name args launcher prep ctl rc bad=0 i
  mkdir -p "$d"
  # Arrival times: made once, on gpu0, from the Azure trace; every run uses the same ones.
  if [ ! -s "$d/arrivals.txt" ]; then
    $SSH ubuntu@$IP0 "test -s azure_code_1week.csv || curl -sfL -o azure_code_1week.csv $AZURE_URL" \
      || { log "scale: could not download the Azure trace"; return 1; }
    log "scale: $($SSH ubuntu@$IP0 "~/vllm-env/bin/python traces.py azure azure_code_1week.csv --hours $hours --peak ${SCALE_PEAK:-6} --seed 1 --out arrivals.txt --meta arrivals.json" 2>&1 | tail -1)"
    $SCP ubuntu@$IP0:arrivals.txt ubuntu@$IP0:arrivals.json "$d/" || return 1
  else
    push $IP0 . "$d/arrivals.txt" || return 1
  fi
  for spec in ${SCALE_RUNS:-threshold:stock threshold:best static2:best static1:stock predictive:stock predictive:best}; do
    rule=${spec%%:*}; cond=${spec##*:}; name=${rule}_${cond}_${SCALE_REP:-1}
    if [ -f "$d/$name.done" ]; then log "$name: already done"; continue; fi
    case $cond in stock) prep=stock; launcher="./start_stock.sh $VLLM_EXTRA --language-model-only" ;;
                  best) prep=shipped; launcher="./start_best.sh $VLLM_EXTRA --language-model-only" ;;
                  *) log "$name: START must be stock or best"; bad=1; continue ;; esac
    case $rule in
      static1) args="--rule static --static 1" ;;
      static2) args="--rule static --static 2 --initial 2" ;;
      threshold) args="--rule threshold" ;;
      predictive) args="--rule predictive --per-replica-rps ${SCALE_RPS:-3.5} --startup-s $([ "$cond" = stock ] && echo 450 || echo 150)" ;;
      *) log "$name: unknown rule"; bad=1; continue ;;
    esac
    log "$name: preparing"
    ensure_gpu1 || { log "$name: gpu1 is not reachable"; bad=1; break; }
    # gpu1: compile caches for the condition, then stopped; the controller starts it.
    $SSH ubuntu@$IP1 "tmux kill-session -t vllm 2>/dev/null; pkill -f '[v]llm serve'; ./coldstart_breakdown.sh prep $prep; sync" \
      || { log "$name: prep failed"; bad=1; continue; }
    aws ec2 stop-instances --region $R --instance-ids $G1 > /dev/null
    aws ec2 wait instance-stopped --region $R --instance-ids $G1
    # gpu0: a fresh replica 0 and the router over replica 0 only; it powers itself
    # off if this laptop disappears for longer than the run.
    $SSH ubuntu@$IP0 "sudo shutdown -h +$(( ${hours%.*} * 60 + 120 )) > /dev/null 2>&1; docker rm -f epp envoy > /dev/null 2>&1; $(vllm_cmd) --language-model-only"
    healthy0 600 || { log "$name: replica 0 did not become healthy"; bad=1; continue; }
    $SSH ubuntu@$IP0 "cd llmd && ENDPOINTS=endpoints_one.yaml ./start_router.sh" > "$d/router_$name.log" 2>&1 \
      || { log "$name: the router did not start"; bad=1; continue; }
    rm -f "$d/$name.ready"
    # shellcheck disable=SC2086
    (cd "$REPO" && python3 -m experiments.controller $args --fixed "vllm-0=$P0@$IP0" \
        --instance "$G1=vllm-1" --allow "$G1" --max-instances 1 --router-host "$IP0" \
        --launcher "$launcher" --known-hosts "$KNOWN_HOSTS" --key "$KEY" --region $R \
        --log "$d/$name.jsonl" --boot-dir "$d/boot_$name" --ready-file "$d/$name.ready" \
        --duration "$(python3 -c "print(int($hours * 3600 + 300))")" --quiet) > "$d/$name.controller.out" 2>&1 &
    ctl=$!
    for i in $(seq 1 180); do [ -f "$d/$name.ready" ] && break; kill -0 $ctl 2> /dev/null || break; sleep 5; done
    if [ ! -f "$d/$name.ready" ]; then
      log "$name: the initial fleet did not start; see $name.controller.out"; kill $ctl 2> /dev/null; wait $ctl; bad=1; continue
    fi
    log "$name: load starts ($(wc -l < "$d/arrivals.txt" | tr -d ' ') requests over $hours h)"
    $SSH ubuntu@$IP0 "nohup ~/vllm-env/bin/python ~/loadgen.py --url http://127.0.0.1:8081 --model Qwen/Qwen3.5-9B --arrivals ~/arrivals.txt --sharing 0.5 --prompt-words 3000 --max-tokens 64 --seed 7 --out ~/scale_$name.csv > ~/scale_$name.summary 2>&1 < /dev/null &"
    wait $ctl; rc=$?
    for i in $(seq 1 120); do $SSH ubuntu@$IP0 "pgrep -f '[s]cale_$name.csv' > /dev/null" || break; sleep 15; done
    $SCP ubuntu@$IP0:scale_$name.csv ubuntu@$IP0:scale_$name.summary "$d/" 2> /dev/null
    flashinfer_ok "$d" "$name" 1 || log "$name: replica 0 ran without FlashInfer"
    (cd "$REPO" && python3 -m experiments.controller summary "$d/$name.jsonl") > "$d/$name.summary.json" 2>&1
    log "$name: controller exit $rc; $(tail -c 300 "$d/scale_$name.summary" 2> /dev/null)"
    [ $rc = 0 ] && [ -s "$d/scale_$name.csv" ] && touch "$d/$name.done" || bad=1
  done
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
