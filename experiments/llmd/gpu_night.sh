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
#      fastdisk    gpu1's disk is raised from 125 to FAST_MBPS MiB/s (default 750;
#                  a g6e.xlarge itself bursts to 625 MB/s for 30 minutes a day), then
#                  real boots as in fresh (FAST_CONDS, BOOT_ROUNDS) with the model
#                  read from that disk. Run it after fresh and demo, which need the
#                  default 125: AWS allows the next change to a disk only 6 hours later.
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
#                  threshold, predictive or staticK (a fixed fleet of K replicas,
#                  K from 1 to the pool's size plus 1), START in stock (no
#                  compile caches, model on EBS) or best (start_best.sh: shipped
#                  compile caches, text-only, the Python files and weights read
#                  ahead from EBS). RULE:START:REPEAT names a repeat (default
#                  SCALE_REP, or 1). RULE-VARIANT runs a rule with other settings:
#                  one or more joined by '+', each a letter and a number, as in
#                  predictive-h1.0:best:2 or threshold-q2+d120:stock (the table
#                  is at variant_args). The run's files are then named
#                  RULE-VARIANT_START_REPEAT. The predictive rule looks ahead by
#                  SCALE_LEAD_STOCK or SCALE_LEAD_BEST seconds if set, else by the
#                  mean time from decision to serving in that START's finished
#                  threshold runs (any variant), else by 450 and 150 s: set them,
#                  or run threshold first. The log says which was used.
#                  SCALE_HOURS (default 3), SCALE_PEAK (requests/s in the busiest
#                  5 minutes, default 6), SCALE_DIR (default autoscale_real).
#                  SCALE_UNTIL (seconds since 1970) skips every run that would
#                  end after that moment, such as the end of the AWS sign-in.
#                  A folder's arrivals are made once: with another SCALE_HOURS,
#                  peak or SCALE_START the phase stops and says so (use another
#                  SCALE_DIR). A pool machine that finds no capacity is waited
#                  for: its run is prepared again, POOL_ROUNDS times in all
#                  (default 4, about an hour), before the run is skipped. A run
#                  whose request file could not be copied from gpu0 at its end is
#                  not repeated: the next session copies the file first.
#      pool_setup  the autoscaler's other machines: new g6e.xlarge machines gpu2 and
#                  gpu3 (POOL_NEW, default "2 3") from the saved image, set up as gpu1 is
#                  (files, FlashInfer check), then stopped. They are kept, and listed in
#                  results/gpu_night/pool.txt (NAME ID PRIVATE PUBLIC; the public address
#                  changes at every start). A machine listed there that still exists is skipped.
#      fleet       scale with a pool of machines: gpu1 and those in pool.txt. Same
#                  settings as scale, but FLEET_RUNS (fixed fleets up to static4 with
#                  three pool machines), FLEET_PEAK (default 11) and SCALE_DIR
#                  (default autoscale_fleet). Every pool machine is prepared for the
#                  run's start, in parallel, and stopped; the controller may start
#                  all of them. For a curve of cost against late requests, run each
#                  rule at several settings and with both starts, for example
#                    FLEET_RUNS="static2:best static3:best static4:best threshold:stock
#                      threshold:best threshold-q2:stock threshold-q2:best
#                      predictive-h1.0:stock predictive-h1.0:best predictive-h1.4:stock
#                      predictive-h1.4:best"
#                  and experiments/analyze_autoscale_real.py draws it. Such a list takes
#                  longer than an `aws login` sign-in lasts: use a key that lasts
#                  (AWS_PROFILE), or SCALE_UNTIL. If the sign-in ends during a run, the
#                  session ends there and says so.
#      size        bigger machines (SIZE_TYPES, default g6e.2xlarge g6e.4xlarge), one
#                  at a time from the saved image, disk filled at 300 MiB/s: the timed
#                  start after the launch, then the cold-start breakdown (native, then
#                  rest SIZE_ROUNDS, default 3) once the disk is filled. Results in
#                  results/size/TYPE/ (an unfinished earlier run is moved to
#                  results/size_failed/); each machine is terminated after its run, or
#                  after SIZE_BUDGET_MIN minutes (default 240) at the latest. Every
#                  other machine is stopped first (a g6e.4xlarge needs the whole GPU
#                  quota), so run it last.
#    ami, pool_setup and size need neither gpu0 nor gpu1 once the image exists: a
#    session with only these phases leaves both stopped.
# 3. Stops both machines and every pool machine it may have started, whatever
#    happened. If AWS refuses (an expired sign-in), each is told over SSH to power
#    off instead, the pool machines at the addresses in the last controller's log,
#    or where a run's preparation started them (results/gpu_night/addr_gpuN). One
#    whose start AWS accepted just before the sign-in ended has no known address:
#    it cannot be told, and has no power-off of its own yet. Each machine also powers itself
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
{ # Bash reads the whole block before running it, so editing this file during a
  # session cannot break the session.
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
# The autoscaler's pool: machine N is GN (instance), PN (private address), IPN (public).
# Pool machine 1 is gpu1; the others come from pool.txt (load_pool).
POOL=$STATE/pool.txt; POOL_N=1
POOL_TOUCHED=""  # pool machines besides gpu1 that this session may have started: stopped on exit
CTL_PID=""  # the controller while it runs
CTL_LOG=""  # the log of the last controller started: where its pool machines last ran (cleanup)
PREP_PIDS=""  # pool machines being prepared in the background (fleet and scale runs)
SUBNET=subnet-0cd44cad4fdc790c9; KEYNAME=cs2430-sim
CR=cr-04b9199668c20a4c4  # gpu1's capacity reservation: one g6e.xlarge in us-east-1b, until 15 Dec 23:00 UTC

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$STATE/driver.log"; }

end_tree() {  # end_tree PID: end a background job and everything it runs (an aws or ssh call, a $(...)).
  local c       # Each process is paused before its children are listed, so it cannot start a new one.
  kill -STOP "$1" 2> /dev/null || return 0
  for c in $(pgrep -P "$1"); do end_tree "$c"; done
  kill -TERM "$1" 2> /dev/null; kill -CONT "$1" 2> /dev/null
}

stop_controller() {  # stop_controller PID: SIGTERM, then wait until it has stopped its machines
  local n           # (up to 7 minutes), else kill -9
  kill "$1" 2> /dev/null
  # On SIGTERM it stops the machines it started, writes the endpoints file (up to 90 s) and
  # watches the machines stop (up to 5 minutes).
  for n in $(seq 1 84); do kill -0 "$1" 2> /dev/null || break; sleep 5; done
  if kill -0 "$1" 2> /dev/null; then
    log "the controller (pid $1) was still running 7 minutes after SIGTERM; killed it (kill -9)"
    kill -9 "$1" 2> /dev/null
  fi
  wait "$1" 2> /dev/null
  return 0
}

stop_each() {  # stop_each ID...: stop each machine with its own call; 1 if AWS refused (sign-in),
  local id o left n  # or if one is still pending or running 15 minutes later
  # One call for all of them fails as a whole if one cannot be stopped. A machine whose start was
  # just accepted is 'pending' and cannot be stopped yet, and a start still in flight can undo a
  # stop (as experiments/controller.py's _stop_machine finds): any machine still pending or
  # running 10 s later is stopped again, for up to 15 minutes (as long as the controller tries).
  for id in "$@"; do
    o=$(aws ec2 stop-instances --region $R --instance-ids "$id" 2>&1 > /dev/null) \
      || [ "$(classify "$o")" != auth ] || return 1
  done
  left="$*"
  for n in $(seq 1 90); do
    sleep 10
    set -- $left; left=""
    for id; do
      case "$(ec2_state "$id")" in
        stopping | stopped | shutting-down | terminated) ;;
        *) aws ec2 stop-instances --region $R --instance-ids "$id" > /dev/null 2>&1; left="$left $id" ;;
      esac
    done
    [ -n "$left" ] || return 0
  done
  log "MAY STILL BE RUNNING after 15 minutes of stop requests:$left. Stop them by hand in the EC2 console."
  return 1
}

cleanup() {
  trap '' INT TERM HUP  # a second Ctrl-C must not cut the clean-up short
  local left_ids cidr out keep="" id ip up="" ids p
  # From here on allow_my_ip and ensure_pool do nothing: a job still running in the background
  # must not open SSH again after the rule is removed below, or start a machine.
  touch "$STATE/closing"
  log "cleaning up (a second Ctrl-C is ignored)"
  # Pool machines still being prepared in the background: end those jobs first, with the
  # aws or ssh call each is waiting on.
  if [ -n "${PREP_PIDS// /}" ]; then
    log "ending the pool preparations still running"
    for p in $PREP_PIDS; do
      # A finished job's pid can be reused by another program: end only our own children.
      [ "$(ps -o ppid= -p "$p" 2> /dev/null | tr -d ' ')" = "$$" ] && end_tree "$p"
    done
    for p in $PREP_PIDS; do wait "$p" 2> /dev/null; done
    PREP_PIDS=""
  fi
  # A controller still running could start machines again: stop it next. On SIGTERM it
  # stops the machines it started and watches them stop.
  if [ -n "$CTL_PID" ] && kill -0 "$CTL_PID" 2> /dev/null; then
    log "stopping the controller (pid $CTL_PID)"; stop_controller "$CTL_PID"
  fi
  CTL_PID=""
  # Every machine this session may have started: the pool machines, gpu0 and gpu1.
  ids="$POOL_TOUCHED $STARTED"
  if [ -n "${ids// /}" ]; then
    for id in $POOL_TOUCHED; do
      [ "$(ec2_state "$id")" = running ] || continue
      ip=$(address "$id" PublicIpAddress); [[ $ip =~ ^[0-9.]+$ ]] || continue
      up="$up $ip"
      # a scale-out run's boot-time power-off must not outlive this session
      $SSH ubuntu@$ip 'sudo rm -f /etc/cron.d/cs2430-poweroff' > /dev/null 2>&1
    done
    # the scale-out runs' boot-time power-off on gpu1 must not outlive this session either
    [ -n "$STARTED" ] && [ -n "$IP1" ] && $SSH ubuntu@$IP1 'sudo rm -f /etc/cron.d/cs2430-poweroff' > /dev/null 2>&1
    log "stopping$ids"
    if ! stop_each $ids; then
      # When AWS refuses (an expired sign-in), it does not say where the pool machines are
      # either. The controller started them at new addresses: its log has those. One still
      # being prepared for a run (a background job) is at the address in its addr_gpuN file.
      up=$(printf '%s\n' $up $(last_addresses "$CTL_LOG") $(cat "$STATE"/addr_gpu* 2> /dev/null) $IP0 $IP1 \
        | awk 'NF && !seen[$0]++' | tr '\n' ' ')  # each address once
      log "AWS refused or did not finish the stop; powering the running machines off over SSH as well: ${up% } (a pool machine started a moment before is not among them: check the EC2 console)"
      for ip in $up; do $SSH ubuntu@$ip 'sudo shutdown -h now' 2> /dev/null; done
    fi
  fi
  if [ -n "${LAUNCHED// /}" ]; then
    log "terminating launched test machines:$LAUNCHED"
    aws ec2 terminate-instances --region $R --instance-ids $LAUNCHED > /dev/null 2>&1 \
      || log "COULD NOT TERMINATE$LAUNCHED: terminate them by hand (each also powers itself off and terminates)"
  fi
  if [ "${AMI_STARTED:-0}" = 1 ]; then  # also any test machine this script lost track of
    left_ids=$(aws ec2 describe-instances --region $R \
      --filters "Name=tag:Name,Values=cs2430-ami_*,cs2430-port_*,cs2430-size_*" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
      --query 'Reservations[].Instances[].InstanceId' --output text 2> /dev/null)
    if [ -n "${left_ids// /}" ]; then
      log "terminating leftover test machines: $left_ids"
      aws ec2 terminate-instances --region $R --instance-ids $left_ids > /dev/null 2>&1
    fi
  fi
  if [ -n "$FSR_SNAP" ]; then
    if aws ec2 disable-fast-snapshot-restores --region $R --availability-zones us-east-1b \
      --source-snapshot-ids "$FSR_SNAP" > /dev/null 2>&1; then log "Fast Snapshot Restore disabled for $FSR_SNAP"
    else log "COULD NOT DISABLE Fast Snapshot Restore for $FSR_SNAP (it bills by the hour): disable it by hand"; fi
  fi
  if [ -n "${RAISED_AT:-}" ]; then
    log "REMINDER: gpu1's disk is at ${FAST_MBPS:-750} MiB/s; set it back to 125 after $(date -r $((RAISED_AT + 6 * 3600)) +'%a %H:%M') (AWS allows the next change 6 hours after the last)"
  fi
  # The SSH rule is removed even when gpu0 and gpu1 were never started (an ami-only session).
  if [ -s "$STATE/added_ips.txt" ]; then
    for cidr in $(sort -u "$STATE/added_ips.txt"); do
      out=$(aws ec2 revoke-security-group-ingress --region $R --group-id $SG --protocol tcp --port 22 \
        --cidr "$cidr" 2>&1 > /dev/null) && { log "removed SSH access for $cidr"; continue; }
      case "$out" in *InvalidPermission.NotFound*) continue ;; esac  # already gone
      log "could not remove SSH access for $cidr; it stays listed in added_ips.txt"; keep="$keep $cidr"
    done
    if [ -n "$keep" ]; then printf '%s\n' $keep > "$STATE/added_ips.txt"; else rm -f "$STATE/added_ips.txt"; fi
  fi
  [ "${LOCKED:-0}" = 1 ] && rm -rf "$STATE/lock"
  return 0
}
take_lock() {  # one session at a time: a second one would terminate the first one's test machines on exit
  local other
  if ! mkdir "$STATE/lock" 2> /dev/null; then
    other=$(cat "$STATE/lock/pid" 2> /dev/null)
    if [ -n "$other" ] && [ "$other" != $$ ] && kill -0 "$other" 2> /dev/null; then
      log "another gpu_night.sh session is running (pid $other); not starting a second one"; return 1
    fi
    log "taking over the lock of a session that is gone (pid ${other:-unknown})"
  fi
  echo $$ > "$STATE/lock/pid"
}
# Before the trap, so that a refused second session exits without running cleanup.
take_lock || exit 10
LOCKED=1
rm -f "$STATE/closing"  # left by the last session's cleanup (see cleanup)
trap cleanup EXIT
trap 'exit 130' INT TERM
trap 'exit 129' HUP  # a closed terminal: clean up as for Ctrl-C

start_one() {
  aws ec2 start-instances --region $R --instance-ids "$1" \
    --query 'StartingInstances[0].CurrentState.Name' --output text 2>&1 | tr -s '\n' | tail -1
}
classify() {
  case "$1" in
    pending | running) echo ok ;;
    *InsufficientInstanceCapacity*) echo nocap ;;
    # before the sign-in patterns: AWS can call a reservation that has ended "expired"
    *CapacityReservation* | *ReservationCapacityExceeded* | *"Capacity Reservation"* | *"capacity reservation"* | *"Reservation cr-"*) echo reservation ;;
    # before the sign-in patterns too: a captive portal's certificate "has expired", the sign-in has not
    *"SSL validation failed"* | *"certificate verify failed"*) echo net ;;
    *expired* | *reauthenticate* | *ExpiredToken* | *AuthFailure* | *"locate credentials"*) echo auth ;;
    # the network or AWS itself, for a moment: worth another try
    *RequestLimitExceeded* | *InternalError* | *Unavailable* | *"Could not connect"* | *"timed out"* | *"Read timeout"* | *"Connect timeout"*) echo net ;;
    # a wifi drop halfway through a call, as the AWS CLI words it
    *"Connection was closed"* | *"Connection reset"* | *"SSL validation failed"* | *EndpointConnection*) echo net ;;
    *) echo other ;;
  esac
}
address() {  # address INSTANCE PublicIpAddress|PrivateIpAddress
  aws ec2 describe-instances --region $R --instance-ids "$1" \
    --query "Reservations[0].Instances[0].$2" --output text
}
ec2_state() {
  aws ec2 describe-instances --region $R --instance-ids "$1" \
    --query 'Reservations[0].Instances[0].State.Name' --output text 2> /dev/null
}
signed_in() {  # 1 if AWS refuses this sign-in (expired, most likely); 0 if it answers, or fails otherwise
  local o n    # Asked twice, 5 s apart: the session ends on a 1.
  for n in 1 2; do
    o=$(aws ec2 describe-instances --region $R --instance-ids $G0 \
      --query 'Reservations[0].Instances[0].State.Name' --output text 2>&1) && return 0
    [ "$(classify "$o")" = auth ] || return 0
    [ $n = 1 ] && sleep 5
  done
  return 1
}
last_addresses() {  # last_addresses LOG: the public address of each pool machine that a controller's
  [ -s "$1" ] || return 0  # log (experiments/controller.py) last saw pending or running
  python3 - "$1" <<'PY'
import json
import sys

state, address = {}, {}
for line in open(sys.argv[1]):
    try:
        e = json.loads(line)
    except ValueError:
        continue
    i = e.get("instance")
    if not i:
        continue
    if e.get("event") == "ec2_state":
        state[i] = e.get("to")
        if e.get("to") in ("pending", "stopped"):
            address.pop(i, None)  # the address changes at every start
    if e.get("event") in ("ec2_state", "boot") and e.get("public_ip"):
        address[i] = e["public_ip"]
print(" ".join(a for i, a in sorted(address.items()) if state.get(i) in ("pending", "running")))
PY
}
poweroff_left() {  # minutes left before the session's power-off deadline (MAX_MIN after DRIVER_T0), at least 20
  local left=$(( MAX_MIN - ($(date +%s) - DRIVER_T0) / 60 ))
  [ $left -lt 20 ] && left=20
  echo $left
}

allow_my_ip() {
  [ -e "$STATE/closing" ] && return 1  # the session is ending: its SSH rule is being removed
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

saved_image_state() {  # the state of the image in $STATE/ami_id (available, pending, None if gone...),
  local id st="" n       # "none" without an id, empty if AWS did not answer three times
  id=$(cat "$STATE/ami_id" 2> /dev/null)
  [[ $id == ami-* ]] || { echo none; return 0; }
  for n in 1 2 3; do
    st=$(aws ec2 describe-images --region $R --image-ids "$id" --query 'Images[0].State' --output text 2> /dev/null)
    [ -n "$st" ] && break
    [ $n -lt 3 ] && sleep 10
  done
  echo "$st"
}
ami_only_start() {  # ami_only_start: 0 to skip starting gpu0 and gpu1, 1 to start them; exits if it cannot tell
  local st p                     # (they are skipped when every phase works from the saved image)
  [ -n "${PHASES// /}" ] || return 1
  for p in $PHASES; do case $p in ami | pool_setup | size) ;; *) return 1 ;; esac; done
  st=$(saved_image_state)
  case "$st" in
    available) return 0 ;;
    "") log "could not read the state of image $(cat "$STATE/ami_id") (AWS sign-in or network?); stopping"; exit 9 ;;
  esac
  case " $PHASES " in
    *" ami "*) log "image $(cat "$STATE/ami_id" 2> /dev/null || echo '(none yet)') is '$st': starting gpu0 and gpu1 to make one"; return 1 ;;
  esac
  log "image $(cat "$STATE/ami_id" 2> /dev/null || echo '(none yet)') is '$st', and phases $PHASES need it: run phase ami first"
  exit 11
}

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
fetch() {  # fetch IP DIR FILE...: copy files from a machine's home, retrying; 0 only if scp copied them all
  local ip=$1 dir=$2 f try src=""; shift 2
  for f in "$@"; do src="$src ubuntu@$ip:$f"; done
  for try in 1 2 3 4 5; do
    $SCP -o ConnectTimeout=10 -o ServerAliveInterval=30 $src "$dir/" 2> /dev/null && return 0
    [ $try = 5 ] || { allow_my_ip; sleep 10; }
  done
  return 1
}
replica_files() {  # replica_files IP: the files every replica machine runs (the start, pool_setup and
                   # each scale or fleet run copy the same list, so every machine runs the same versions)
  push "$1" . "$REPO"/experiments/coldstart.py "$REPO"/experiments/coldstart_breakdown.sh \
    "$REPO"/experiments/llmd/start_vllm.sh "$REPO"/experiments/vllm_env.sh \
    "$REPO"/experiments/llmd/start_stock.sh "$REPO"/experiments/llmd/start_best.sh \
    "$REPO"/experiments/traces.py || return 1
  $SSH ubuntu@$1 'chmod +x coldstart_breakdown.sh start_*.sh llmd/*.sh 2>/dev/null; true'
}
reservation_state() {  # reservation_state CR: active, expired, cancelled..., "gone" if AWS no longer
  local o n             # knows it, empty if AWS did not answer three times
  for n in 1 2 3; do
    o=$(aws ec2 describe-capacity-reservations --region $R --capacity-reservation-ids "$1" \
      --query 'CapacityReservations[0].State' --output text 2>&1)
    case "$o" in
      *NotFound*) echo gone; return 0 ;;
      [a-z]*) [[ $o =~ ^[a-z-]+$ ]] && { echo "$o"; return 0; } ;;
    esac
    [ $n -lt 3 ] && sleep 10
  done
  echo ""
}

# ---------------------------------------------------------------- start
rm -f "$STATE"/up "$STATE"/*.done "$STATE"/*.failed "$STATE"/addr_gpu* "$KNOWN_HOSTS"
if ami_only_start; then
  # New machines come from the saved image, so gpu0 and gpu1 stay stopped: no wait for their
  # capacity, and gpu1's capacity reservation stays free for the new g6e machines.
  log "phases $PHASES need only image $(cat "$STATE/ami_id"), which is available: gpu0 and gpu1 stay stopped"
  allow_my_ip
  touch "$STATE/up"
else  # the normal start, not indented
# A machine set to a capacity reservation that has ended cannot start at all, and every try
# below would start gpu0 for 10 minutes for nothing: check gpu1's setting before starting anything.
cr=$(aws ec2 describe-instances --region $R --instance-ids $G1 \
  --query 'Reservations[0].Instances[0].CapacityReservationSpecification.CapacityReservationTarget.CapacityReservationId' \
  --output text 2> /dev/null)
if [[ $cr == cr-* ]]; then
  st=$(reservation_state "$cr")
  case "$st" in
    active) ;;
    "") log "could not read the state of gpu1's reserved slot $cr (AWS sign-in or network?); stopping"; exit 9 ;;
    *) log "gpu1 still points at reserved slot $cr, which has ended ('$st'): set gpu1's capacity reservation to Open in the EC2 console (Actions, Instance settings, Modify Capacity Reservation settings); nothing started"
       exit 12 ;;
  esac
fi
for id in $G0 $G1; do  # one still stopping (a session that just ended) cannot be started yet
  [ "$(ec2_state $id)" = stopping ] && aws ec2 wait instance-stopped --region $R --instance-ids $id 2> /dev/null
done
log "waiting for capacity (phases: $PHASES)"
while :; do
  o=$(start_one $G0); c=$(classify "$o")
  if [ "$c" = ok ]; then
    STARTED="$G0"; got=0; t_end=$(( $(date +%s) + 600 )); last=""
    while [ "$(date +%s)" -lt "$t_end" ]; do
      o=$(start_one $G1); c=$(classify "$o")
      [ "$c" = ok ] && { got=1; break; }
      [ "$c" = auth ] && { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      [ "$o" = "$last" ] || log "start gpu1: ${o:0:200}"  # each new answer once
      last=$o
      case $c in
        nocap | net) ;;
        reservation) log "gpu1 cannot start in its reserved slot: set its capacity reservation to Open in the EC2 console; stopping"; exit 12 ;;
        *) log "gpu1 cannot start, and waiting will not change that; stopping"; exit 12 ;;
      esac
      sleep 30
    done
    if [ $got = 1 ]; then STARTED="$G0 $G1"; break; fi
    log "gpu0 started but gpu1 found no capacity in 10 minutes; stopping gpu0 and waiting again"
    aws ec2 stop-instances --region $R --instance-ids $G0 > /dev/null 2>&1
    aws ec2 wait instance-stopped --region $R --instance-ids $G0; STARTED=""
  elif [ "$c" = auth ]; then
    log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4
  elif [ "$c" = reservation ]; then
    log "start gpu0: ${o:0:200}"
    log "gpu0 cannot start in its reserved slot: set its capacity reservation to Open in the EC2 console; stopping"; exit 12
  elif [ "$c" != nocap ]; then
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
for _ in 1 2 3; do  # one failed call must not leave gpu0 without its power-off
  behaviour=$(aws ec2 describe-instance-attribute --region $R --instance-id $G0 \
    --attribute instanceInitiatedShutdownBehavior --query 'InstanceInitiatedShutdownBehavior.Value' --output text 2> /dev/null)
  [ -n "$behaviour" ] && break
  sleep 5
done
DRIVER_T0=$(date +%s)  # the power-off below counts from here; later re-arms use the same deadline
[ -z "$behaviour" ] && log "could not read gpu0's shutdown behaviour; both machines are set to 'stop', so the power-off is armed anyway"
if [ "$behaviour" = stop ] || [ -z "$behaviour" ]; then
  for ip in $IP0 $IP1; do $SSH ubuntu@$ip "sudo shutdown -h +$MAX_MIN" > /dev/null 2>&1; done
  log "each machine will power itself off in $MAX_MIN minutes at the latest"
else
  log "no self power-off set (shutdown behaviour is '$behaviour', not 'stop')"
fi
push $IP0 llmd "$REPO"/experiments/llmd/*.yaml "$REPO"/experiments/llmd/*.sh || exit 7
push $IP0 . "$REPO"/experiments/loadgen.py || exit 7
for ip in $IP0 $IP1; do replica_files $ip || exit 7; done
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
fi  # the normal start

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
    # A log that could not be read, or that start_vllm.sh did not write, was not checked.
    grep -q "^vllm_env:" "$1/vllm_$2_$i.log" 2> /dev/null || bad=1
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

pool_touch() {  # pool_touch ID: remember a pool machine this session may start (cleanup stops it)
  case " $STARTED $POOL_TOUCHED " in *" $1 "*) ;; *) POOL_TOUCHED="$POOL_TOUCHED $1" ;; esac
}

ensure_pool() {  # ensure_pool N: make sure pool machine N (1 = gpu1) is running and reachable; refresh IPN
  local g=G$1 ip=IP$1 st o c tries=0 t_ok t_end last=""
  [ -e "$STATE/closing" ] && return 1  # the session is ending: start nothing more
  pool_touch "${!g}"
  st=$(ec2_state ${!g})
  while [ "$st" != running ]; do
    [ -e "$STATE/closing" ] && return 1
    case "$st" in
      shutting-down | terminated) log "gpu$1: ${!g} is '$st'"; return 1 ;;
      stopping) aws ec2 wait instance-stopped --region $R --instance-ids ${!g} 2> /dev/null ;;
    esac
    if [ "$st" != pending ]; then  # as boot_one: try again while AWS has no capacity, for 10 minutes
      tries=$((tries + 1))
      o=$(start_one ${!g}); c=$(classify "$o")
      case $c in
        ok) ;;
        auth) log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4 ;;
        nocap | net)
          [ "$o" = "$last" ] || log "gpu$1: start refused: ${o:0:200}"  # each new answer once
          last=$o
          [ $tries -ge 20 ] && { log "gpu$1: no capacity after $tries tries"; return 1; }
          sleep 30; st=$(ec2_state ${!g}); continue ;;
        *) log "gpu$1: could not start ${!g}: ${o:0:200}"; return 1 ;;
      esac
    fi
    # Running within 10 minutes. EC2's reads can lag its writes, so "stopped" counts as still
    # starting for the first 20 seconds after an accepted start; after that AWS undid the start.
    t_ok=$(date +%s); t_end=$((t_ok + 600))
    while [ "$(date +%s)" -lt "$t_end" ]; do
      st=$(ec2_state ${!g})
      [ "$st" = running ] && break
      [ "$st" = stopped ] && [ $(( $(date +%s) - t_ok )) -gt 20 ] && break
      # no answer: if the sign-in has ended, ten minutes of waiting would change nothing
      [ -n "$st" ] || signed_in || { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      sleep 5
    done
    case "$st" in
      running) ;;
      stopped)
        log "gpu$1: AWS undid the start (no capacity?)"
        [ $tries -ge 20 ] && { log "gpu$1: no capacity after $tries tries"; return 1; }
        sleep 30 ;;
      *) log "gpu$1: ${!g} is '${st:-unknown}', not running, 10 minutes after the start"; return 1 ;;
    esac
  done
  # never SSH to "None": EC2 can report no address for a moment after "running"
  pool_ip $1 || { log "gpu$1: no public address for ${!g}"; return 1; }
  for _ in $(seq 1 60); do
    if $SSH ubuntu@${!ip} true 2> /dev/null; then
      # A stop clears the earlier power-off: arm it again (same deadline as at the start).
      # Always, not only when this function started the machine: a scale-out run with BOOT=1
      # starts gpu1 itself (autoscale_demo.sh) and leaves it running with no power-off set.
      $SSH ubuntu@${!ip} "sudo shutdown -h +$(poweroff_left)" > /dev/null 2>&1
      return 0
    fi
    sleep 5
  done
  log "gpu$1: no SSH to ${!ip} within 5 minutes"
  return 1
}
ensure_gpu1() { ensure_pool 1; }

pool_ip() {  # pool_ip N: refresh IPN; EC2 can report no address for a moment after "running"
  local g=G$1 ip=IP$1
  for _ in $(seq 1 30); do
    printf -v "IP$1" '%s' "$(address ${!g} PublicIpAddress)"
    # noted in a file: a background job (pool_prep) cannot hand the address to the session,
    # whose cleanup needs it if AWS will no longer say where the machine is
    [[ ${!ip} =~ ^[0-9.]+$ ]] && { echo "${!ip}" > "$STATE/addr_gpu$1"; return 0; }
    sleep 2
  done
  return 1
}
public_ip1() { pool_ip 1; }

load_pool() {  # the pool: gpu1, then the machines in pool.txt (sets POOL_N and GN, PN, IPN)
  local name id priv pub n
  POOL_N=1
  [ -s "$POOL" ] || return 0
  while read -r name id priv pub; do
    [[ $name =~ ^gpu[2-9]$ ]] && [[ $id == i-* ]] || continue
    n=${name#gpu}
    printf -v "G$n" '%s' "$id"; printf -v "P$n" '%s' "$priv"; printf -v "IP$n" '%s' "$pub"
    POOL_N="$POOL_N $n"
  done < "$POOL"
}

pool_prep() {  # pool_prep N stock|shipped: pool machine N's compile caches for a run, then stopped;
  local g=G$1 ip=IP$1 rc=0  # 1 if the prep failed, 2 if the machine could not be started or reached,
  rm -f "$STATE/addr_gpu$1"  # 4 if the AWS sign-in has ended. The address of an earlier start is void.
  if ! ensure_pool $1; then
    [ -e "$STATE/closing" ] && return 2  # cleanup stops it
    log "gpu$1 (${!g}) could not be started or reached"; rc=2
  # the same files as gpu1 and the other pool machines, then the prep; a failed prep counts
  elif ! replica_files ${!ip}; then
    log "gpu$1: could not copy the files"; rc=1
  elif ! $SSH ubuntu@${!ip} "tmux kill-session -t vllm 2>/dev/null; pkill -f '[v]llm serve'; ./coldstart_breakdown.sh prep $2 && sync"; then
    log "gpu$1: prep $2 failed"; rc=1
  fi
  # stopped whatever happened: the controller starts it, and refuses to begin if it is running
  if ! stop_each ${!g}; then
    # AWS refused the stop (an expired sign-in) or did not finish it. This job knows where the
    # machine is, if this prep's start got that far: it is told itself to power off.
    if [ -s "$STATE/addr_gpu$1" ]; then
      log "gpu$1: AWS did not stop it; powering it off over SSH at $(cat "$STATE/addr_gpu$1")"
      $SSH ubuntu@"$(cat "$STATE/addr_gpu$1")" 'sudo shutdown -h now' 2> /dev/null
    fi
    signed_in || return 4
    log "gpu$1 did not stop"; [ $rc = 0 ] && rc=1
    return $rc
  fi
  if aws ec2 wait instance-stopped --region $R --instance-ids ${!g} 2> /dev/null; then
    rm -f "$STATE/addr_gpu$1"  # stopped: no machine is at that address any more
  else
    log "gpu$1 did not stop"; [ $rc = 0 ] && rc=1
  fi
  return $rc
}

result_ok() {  # result_ok FILE: 0 if coldstart.py's result says the server became healthy
  python3 -c "import json,sys; sys.exit(json.load(open(sys.argv[1])).get('ready_s') is None)" "$1" 2> /dev/null
}

demo_valid() {  # demo_valid EVENTS: 0 if the run scaled out and replica 1 became healthy
  [ -s "$1" ] && python3 -c "import json, sys; e = json.load(open(sys.argv[1])); sys.exit(0 if e.get('trigger_s') is not None and e.get('startup_s') is not None else 1)" "$1" 2> /dev/null
}
demo_set_aside() {  # demo_set_aside DIR TAG: move a failed run's files to DIR/failed/, so analyses
  local f stamp          # (which read DIR/events_*.json) leave it out and a rerun repeats it
  stamp=$(date +%Y%m%d-%H%M%S); mkdir -p "$1/failed"
  for f in events_$2.json demo_$2.csv demo_$2.summary timeline_$2.tsv boot_$2.json metrics_$2_r0.txt \
    metrics_$2_r1.txt router_$2.log vllm_demo_$2_0.log vllm_demo_$2_1.log; do
    [ -e "$1/$f" ] && mv "$1/$f" "$1/failed/$f.$stamp"
  done
  return 0
}
mod_state() {  # mod_state VOLUME: the state of its last modification (completed, optimizing...), or None
  aws ec2 describe-volumes-modifications --region $R --volume-ids "$1" \
    --query 'VolumesModifications[0].ModificationState' --output text 2> /dev/null
}
phase_demo() {
  local d=$RES/${DEMO_DIR:-autoscale_gpu} run cond
  if [ -f "$STATE/demo.env" ]; then
    set -a; . "$STATE/demo.env"; set +a
    log "demo settings: $(tr '\n' ' ' < "$STATE/demo.env")"
  fi
  local bad=0 ok left mbps ev tag ms
  for run in $(seq 1 "${DEMO_RUNS:-2}"); do for cond in ${DEMO_CONDS:-stock shipped}; do
    tag=${cond}_$run; ev=$d/events_$tag.json
    if demo_valid "$ev"; then log "demo $cond $run: already done"; continue; fi
    [ -e "$ev" ] && demo_set_aside "$d" "$tag"  # left by a session that stopped before checking it
    ensure_gpu1 || { log "demo: gpu1 is not reachable"; bad=1; break 2; }
    # With BOOT=1 replica 1 reads the model from its disk after a real boot: only at the default
    # speed, and not while a change of speed is still being applied.
    mbps=$(disk_mbps $G1); ms=$(mod_state "$(root_volume $G1)")
    if [ "${DEMO_BOOT:-0}" = 1 ]; then
      if [ -z "$mbps" ] || [ -z "$ms" ]; then
        log "demo $cond $run: could not read gpu1's disk speed; skipping this run"; bad=1; continue
      fi
      if [ "$mbps" != 125 ] || { [ "$ms" != completed ] && [ "$ms" != None ]; }; then
        log "demo: gpu1's disk is at '$mbps' MiB/s ($ms), not a settled 125; no more demo runs"; bad=1; break 2
      fi
    fi
    # replica 1 is stopped and started inside the run: it arms its own power-off for the time left
    left=$(( MAX_MIN - ($(date +%s) - DRIVER_T0) / 60 )); [ $left -lt 20 ] && left=20
    log "demo $cond run $run"
    G1=$G1 REGION=$R BOOT=${DEMO_BOOT:-0} POWEROFF_MIN=$left DISK_MBPS=$mbps \
      "$REPO"/experiments/llmd/autoscale_demo.sh $IP0 $IP1 $cond $run "$d" 2>&1 | tail -1 | sed 's/^/  /' | tee -a "$STATE/driver.log"
    ok=1
    # a run counts only if the autoscaler fired and replica 1 became healthy
    if ! demo_valid "$ev"; then
      log "demo $cond $run: no result, no scale-out, or replica 1 never became healthy"; ok=0
      demo_set_aside "$d" "$tag"  # at once, so a session that dies now cannot leave it counted
    fi
    ensure_gpu1 > /dev/null
    flashinfer_ok "$d" "demo_$tag" 2 || { log "demo $cond $run: a replica ran without FlashInfer, or its log could not be read"; ok=0; }
    if [ $ok = 0 ]; then
      bad=1; demo_set_aside "$d" "$tag"; log "demo $cond $run: set aside in $(basename "$d")/failed/; a rerun repeats it"
    fi
  done; done
  ensure_gpu1 > /dev/null
  # the boot-time power-off that autoscale_demo.sh installs on gpu1 (BOOT=1) is for this session only
  $SSH ubuntu@$IP1 'sudo rm -f /etc/cron.d/cs2430-poweroff' 2> /dev/null
  return $bad
}

# ------------------------------------------------ fresh: real boots of gpu1
now() { python3 -c 'import time; print(f"{time.time():.3f}")'; }
root_volume() {  # root_volume INSTANCE: the id of its root disk
  aws ec2 describe-instances --region $R --instance-ids "$1" \
    --query "Reservations[0].Instances[0].BlockDeviceMappings[?DeviceName=='/dev/sda1'].Ebs.VolumeId | [0]" --output text 2> /dev/null
}
disk_mbps() {  # disk_mbps INSTANCE: the provisioned throughput of its root disk in MiB/s, or nothing
  local v try
  for try in 1 2 3; do
    v=$(aws ec2 describe-volumes --region $R --volume-ids "$(root_volume "$1")" \
      --query 'Volumes[0].Throughput' --output text 2> /dev/null)
    [[ $v =~ ^[0-9]+$ ]] && { echo "$v"; return 0; }
    sleep 5
  done
  return 1
}

wait_ssh() {  # wait_ssh IP SECONDS: 0 once SSH answers; re-checks the allowed address now and then
  local t_end=$(( $(date +%s) + $2 )) n=0
  [[ $1 =~ ^[0-9.]+$ ]] || return 1
  while [ "$(date +%s)" -lt "$t_end" ]; do
    # ssh keeps the first value of an option, so this ConnectTimeout goes before SSH_OPTS
    ssh -o ConnectTimeout=2 $SSH_OPTS ubuntu@$1 true 2> /dev/null && return 0
    n=$((n + 1)); [ $((n % 30)) = 0 ] && allow_my_ip
    sleep 1
  done
  return 1
}

boot_one() {  # boot_one NAME PREP WHERE [EXTRA_ENV] [SERVER_ARGS]: prepare gpu1, stop it, start it, time one start
  local name=$1 prep=$2 where=$3 extra=${4:-} args=${5:-} d=$RES/boot_gpu t_call t_ok t_run t_ssh tries=0 o c left mbps st t_end
  mkdir -p "$d"
  if [ -s "$d/$name.json" ]; then log "$name: already done"; return 0; fi
  ensure_gpu1 || { log "$name: gpu1 is not reachable"; return 1; }
  mbps=$(disk_mbps $G1)
  $SSH ubuntu@$IP1 "tmux kill-session -t vllm 2>/dev/null; pkill -f '[v]llm serve'; rm -f boot/$name.*; ./coldstart_breakdown.sh prep $prep" \
    || { log "$name: prep failed"; return 1; }
  aws ec2 stop-instances --region $R --instance-ids $G1 > /dev/null || return 1
  aws ec2 wait instance-stopped --region $R --instance-ids $G1 || return 1
  t_call=$(now)
  while :; do  # AWS can accept a start and then put the machine back to stopped: try again
    while :; do
      tries=$((tries + 1)); o=$(start_one $G1); c=$(classify "$o")
      [ "$c" = ok ] && break
      [ "$c" = auth ] && { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      [ $tries -ge 40 ] && { log "$name: gpu1 found no capacity in 20 minutes"; return 2; }
      sleep 30
    done
    t_ok=$(now)
    # Running within 10 minutes. EC2's reads can lag its writes, so "stopped" counts
    # as still starting for the first 20 seconds after an accepted start.
    t_end=$(( $(date +%s) + 600 )); st=""
    while [ "$(date +%s)" -lt "$t_end" ]; do
      st=$(ec2_state $G1)
      [ "$st" = running ] && break
      [ "$st" = stopped ] && [ $(( $(date +%s) - ${t_ok%.*} )) -gt 20 ] && break
      sleep 1
    done
    [ "$st" = running ] && break
    if [ "$st" = stopped ] && [ $tries -lt 40 ]; then
      log "$name: AWS undid the start (no capacity?); trying again"; sleep 30; continue
    fi
    log "$name: gpu1 is '$st', not running, 10 minutes after the start"; return 1
  done
  t_run=$(now)
  public_ip1
  wait_ssh "$IP1" 600 || { log "$name: no SSH to gpu1 ($IP1) within 10 minutes"; return 1; }
  t_ssh=$(now)
  left=$(( MAX_MIN - ($(date +%s) - DRIVER_T0) / 60 ))
  [ $left -lt 20 ] && left=20
  $SSH ubuntu@$IP1 "sudo shutdown -h +$left > /dev/null 2>&1; tmux new -d -s cs '$extra OUT_DIR=\$HOME/boot ./coldstart_breakdown.sh boot $name $where $args > \$HOME/boot_$name.log 2>&1'" \
    || { log "$name: could not start the timed run on gpu1"; return 1; }
  printf '{"name": "%s", "start_call_epoch": %s, "start_ok_epoch": %s, "start_tries": %d, "running_epoch": %s, "ssh_epoch": %s, "disk_mbps": %s}\n' \
    "$name" "$t_call" "$t_ok" "$tries" "$t_run" "$t_ssh" "${mbps:-null}" > "$d/$name.ec2.json"
  for _ in $(seq 1 120); do  # up to 20 minutes
    $SSH ubuntu@$IP1 "test -s boot/$name.json" 2> /dev/null && break
    sleep 10
  done
  $SSH ubuntu@$IP1 "cd boot && tar czf - $name.* 2>/dev/null" | tar xzf - -C "$d" 2> /dev/null
  $SSH ubuntu@$IP1 "cat boot_$name.log" > "$d/$name.log" 2> /dev/null
  if [ -s "$d/$name.json" ] && ! result_ok "$d/$name.json"; then
    mv "$d/$name.json" "$d/$name.failed.json"; log "$name: vLLM never became healthy (kept as $name.failed.json)"; return 1
  fi
  if [ -s "$d/$name.json" ]; then
    log "$name: $(python3 -c "import json,sys; e=json.load(open('$d/$name.ec2.json')); r=json.load(open('$d/$name.json')); print(f\"EC2 running {e['running_epoch']-e['start_call_epoch']:.0f} s, SSH {e['ssh_epoch']-e['start_call_epoch']:.0f} s, healthy {r['launched_epoch']+(r['ready_s'] or 0)-e['start_call_epoch']:.0f} s after the start request\")" 2>&1)"
  else
    log "$name: no result"; return 1
  fi
}

# ------------------------------------------------ ami: brand-new machines
image_state() {
  aws ec2 describe-images --region $R --image-ids "$1" --query 'Images[0].State' --output text 2> /dev/null
}

make_image() {  # print the id of an image of gpu1 (shipped caches, model on disk), made once
  local id st=""
  id=$(cat "$STATE/ami_id" 2> /dev/null)
  [ -n "$id" ] && st=$(image_state "$id")
  if [ "$st" != available ] && [ "$st" != pending ]; then
    ensure_gpu1 >&2 || return 1
    # Only the image id may go to stdout: the caller captures it.
    $SSH ubuntu@$IP1 "tmux kill-session -t vllm 2>/dev/null; pkill -f '[v]llm serve'; ./coldstart_breakdown.sh prep shipped && rm -rf ~/boot ~/test ~/test_* && sync" >&2 \
      || return 1
    aws ec2 stop-instances --region $R --instance-ids $G1 > /dev/null || return 1
    aws ec2 wait instance-stopped --region $R --instance-ids $G1 || return 1
    id=$(aws ec2 create-image --region $R --instance-id $G1 --name "cs2430-vllm034-shipped-$(date +%Y%m%d-%H%M)" \
      --description "cs2430: vLLM 0.34, Qwen3.5-9B on disk, shipped compile caches" \
      --tag-specifications 'ResourceType=image,Tags=[{Key=project,Value=cs2430}]' 'ResourceType=snapshot,Tags=[{Key=project,Value=cs2430}]' \
      --query ImageId --output text) || return 1
    [[ $id == ami-* ]] || return 1
    echo "$id" > "$STATE/ami_id"
  fi
  for _ in $(seq 1 180); do  # up to 90 minutes
    st=$(image_state "$id")
    [ "$st" = available ] || [ "$st" = failed ] && break
    if [ -n "${UNTIL:-}" ] && [ $(( $(date +%s) + 30 * 60 )) -gt "$UNTIL" ]; then break; fi
    sleep 30
  done
  [ "$(image_state "$id")" = available ] || { echo "image $id is '$(image_state "$id")'" >&2; return 1; }
  echo "$id"
}

terminate_one() {  # terminate_one ID: terminate a launched test machine, wait, and forget it
  local try st
  for try in 1 2 3 4 5; do
    aws ec2 terminate-instances --region $R --instance-ids "$1" > /dev/null 2>&1
    aws ec2 wait instance-terminated --region $R --instance-ids "$1" 2> /dev/null
    st=$(ec2_state "$1")
    if [ "$st" = terminated ]; then LAUNCHED=${LAUNCHED/ $1/}; return 0; fi
    sleep 20
  done
  log "COULD NOT TERMINATE $1 (it is '$st'): terminate it by hand"
  return 1
}

cr_args() {  # cr_args TYPE: run-instances arguments that put a new g6e.xlarge in gpu1's reservation while it is active and free
  local s a
  [ "$1" = g6e.xlarge ] || return 0
  read -r s a <<< "$(aws ec2 describe-capacity-reservations --region $R --capacity-reservation-ids $CR \
    --query 'CapacityReservations[0].[State,AvailableInstanceCount]' --output text 2> /dev/null)"
  [ "$s" = active ] && [ "${a:-0}" -ge 1 ] 2> /dev/null || return 0
  echo "--capacity-reservation-specification CapacityReservationTarget={CapacityReservationId=$CR}"
}

# a new machine's disk, filled from its snapshot at 300 MiB/s (a provisioned initialization rate)
INITRATE_DISK='[{"DeviceName":"/dev/sda1","Ebs":{"VolumeType":"gp3","VolumeInitializationRate":300,"Throughput":125,"Iops":3000,"DeleteOnTermination":true}}]'

launch_one() {  # launch_one NAME TYPE IMAGE [run-instances args]: time a brand-new machine to its first token
  local name=$1 type=$2 ami=$3 d=${LAUNCH_DIR:-$RES/boot_gpu} id="" ip o c t_call t_ok t_run t_ssh tries=0 st t_end budget
  shift 3
  mkdir -p "$d"
  if [ -s "$d/$name.json" ]; then log "$name: already done"; return 0; fi
  # The budget in minutes, with the result copied back. All follow from it: the machine powers
  # itself off (and terminates) budget + 10 minutes after its boot and budget minutes after it
  # answers SSH, and its results are collected until budget - 5 minutes after that.
  case $name in port_*) budget=120 ;; size_*) budget=${SIZE_BUDGET_MIN:-240} ;; *) budget=75 ;; esac
  if [ -n "${UNTIL:-}" ] && [ $(( $(date +%s) + (budget + 15) * 60 )) -gt "$UNTIL" ]; then
    log "$name: skipped, it might not end before UNTIL (the end of the AWS sign-in)"; return 3
  fi
  t_call=$(now)
  while :; do
    tries=$((tries + 1))
    # a call that failed on this side may still have launched a machine: use it
    o=$(aws ec2 describe-instances --region $R --filters "Name=tag:Name,Values=cs2430-$name" \
      "Name=instance-state-name,Values=pending,running" --query 'Reservations[].Instances[].InstanceId' --output text 2> /dev/null)
    case "$o" in i-*) id=${o%%[[:space:]]*}; log "$name: found $id already launched; using it"; break ;; esac
    o=$(aws ec2 run-instances --region $R --image-id "$ami" --instance-type "$type" --key-name $KEYNAME \
      --subnet-id $SUBNET --security-group-ids $SG --instance-initiated-shutdown-behavior terminate \
      --metadata-options HttpTokens=required --user-data "$(printf '#!/bin/sh\nshutdown -h +%d\n' $((budget + 10)))" \
      --tag-specifications "ResourceType=instance,Tags=[{Key=project,Value=cs2430},{Key=Name,Value=cs2430-$name}]" \
      $(cr_args "$type") "$@" --query 'Instances[0].InstanceId' --output text 2>&1)
    case "$o" in i-*) id=$o; break ;; esac
    c=$(classify "$o")
    [ "$c" = auth ] && { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
    log "$name: launch refused: ${o:0:200}"
    case "$o" in
      *InsufficientInstanceCapacity* | *VcpuLimitExceeded* | *RequestLimitExceeded*)
        [ $tries -ge 20 ] && { log "$name: gave up after $tries refusals (no capacity or quota)"; return 2; } ;;
      *) [ $tries -ge 3 ] && { log "$name: gave up after $tries refusals"; return 2; } ;;  # will not fix itself
    esac
    sleep 30
  done
  LAUNCHED="$LAUNCHED $id"
  t_ok=$(now)
  t_end=$(( $(date +%s) + 600 )); st=""
  while [ "$(date +%s)" -lt "$t_end" ]; do
    st=$(ec2_state "$id")
    case "$st" in running | shutting-down | terminated) break ;; esac
    sleep 1
  done
  if [ "$st" != running ]; then log "$name: $id is '$st', not running"; terminate_one "$id"; return 1; fi
  t_run=$(now)
  for _ in $(seq 1 30); do ip=$(address "$id" PublicIpAddress); [[ $ip =~ ^[0-9.]+$ ]] && break; sleep 2; done
  wait_ssh "$ip" 900 || { log "$name: no SSH to $id ($ip) within 15 minutes"; terminate_one "$id"; return 1; }
  t_ssh=$(now)
  printf '{"name": "%s", "instance_type": "%s", "image": "%s", "instance": "%s", "start_call_epoch": %s, "start_ok_epoch": %s, "start_tries": %d, "running_epoch": %s, "ssh_epoch": %s}\n' \
    "$name" "$type" "$ami" "$id" "$t_call" "$t_ok" "$tries" "$t_run" "$t_ssh" > "$d/$name.ec2.json"
  # The machine terminates itself after its budget whatever happens here.
  $SSH ubuntu@$ip "sudo shutdown -h +$budget > /dev/null 2>&1; tmux new -d -s cs 'CS_TIMEOUT=4800 ${LAUNCH_ENV:-} OUT_DIR=\$HOME/boot ./coldstart_breakdown.sh boot $name ebs ${LAUNCH_ARGS:-} > \$HOME/boot_$name.log 2>&1; ${LAUNCH_AFTER:-true} >> \$HOME/boot_$name.log 2>&1; touch \$HOME/boot/$name.alldone'" \
    || { log "$name: could not start the timed run on $id"; terminate_one "$id"; return 1; }
  t_end=$(( $(date +%s) + (budget - 5) * 60 ))  # a lazily loaded disk can be very slow
  if [ -n "${UNTIL:-}" ] && [ $(( UNTIL - 15 * 60 )) -lt $t_end ]; then t_end=$(( UNTIL - 15 * 60 )); fi
  while [ "$(date +%s)" -lt "$t_end" ]; do
    $SSH ubuntu@$ip "test -f boot/$name.alldone" 2> /dev/null && break
    sleep 20
  done
  $SSH ubuntu@$ip "cd boot && tar czf - . 2>/dev/null" | tar xzf - -C "$d" 2> /dev/null
  $SSH ubuntu@$ip "cat boot_$name.log" > "$d/$name.log" 2> /dev/null
  terminate_one "$id"
  if [ -s "$d/$name.json" ] && ! result_ok "$d/$name.json"; then
    mv "$d/$name.json" "$d/$name.failed.json"; log "$name: vLLM never became healthy (kept as $name.failed.json)"; return 1
  fi
  if [ -s "$d/$name.json" ]; then
    log "$name: $(python3 -c "import json; e=json.load(open('$d/$name.ec2.json')); r=json.load(open('$d/$name.json')); print(f\"running {e['running_epoch']-e['start_call_epoch']:.0f} s, SSH {e['ssh_epoch']-e['start_call_epoch']:.0f} s, healthy {r['launched_epoch']+(r['ready_s'] or 0)-e['start_call_epoch']:.0f} s after the launch request ({e['start_ok_epoch']-e['start_call_epoch']:.0f} s of it waiting for AWS to accept the launch)\")" 2>&1)"
  else
    log "$name: no result"; return 1
  fi
}

fsr_state() {
  aws ec2 describe-fast-snapshot-restores --region $R --filters "Name=snapshot-id,Values=$1" \
    --query 'FastSnapshotRestores[0].State' --output text 2> /dev/null
}

ami_launch() {  # ami_launch NAME TYPE IMAGE [run-instances args]: launch_one; a failure marks the phase failed
  launch_one "$@" || AMI_BAD=1
}

phase_ami() {
  local ami snap i t pargs
  # every new machine gets the default disk speed, whatever gpu1's disk was set to (fastdisk)
  local disk='[{"DeviceName":"/dev/sda1","Ebs":{"VolumeType":"gp3","Throughput":125,"Iops":3000,"DeleteOnTermination":true}}]'
  local initrate=$INITRATE_DISK
  AMI_BAD=0; AMI_STARTED=1
  if [ -n "${UNTIL:-}" ] && [ $(( $(date +%s) + 90 * 60 )) -gt "$UNTIL" ]; then
    log "ami: skipped, not enough time before UNTIL (the end of the AWS sign-in)"; return 1
  fi
  ami=$(make_image) || { log "ami: could not make the image"; return 1; }
  [[ $ami == ami-* ]] || { log "ami: no image id (got '${ami:0:100}')"; return 1; }
  snap=$(aws ec2 describe-images --region $R --image-ids "$ami" \
    --query "Images[0].BlockDeviceMappings[?DeviceName=='/dev/sda1'].Ebs.SnapshotId | [0]" --output text)
  log "ami: image $ami, snapshot $snap; stopping both test machines (GPU quota)"
  aws ec2 stop-instances --region $R --instance-ids $G0 $G1 > /dev/null
  aws ec2 wait instance-stopped --region $R --instance-ids $G0 $G1 || { log "ami: the test machines did not stop"; return 1; }
  # Fast Snapshot Restore left on by an earlier session would make every run below an FSR run.
  case "$(fsr_state "$snap")" in
    disabled | None | "") ;;
    *) log "ami: Fast Snapshot Restore is '$(fsr_state "$snap")' from an earlier session; disabling it first"
       FSR_SNAP=$snap
       aws ec2 disable-fast-snapshot-restores --region $R --availability-zones us-east-1b \
         --source-snapshot-ids "$snap" > /dev/null 2>&1
       for _ in $(seq 1 20); do
         case "$(fsr_state "$snap")" in disabled | None | "") FSR_SNAP=""; log "ami: Fast Snapshot Restore disabled"; break ;; esac
         sleep 30
       done
       [ -n "$FSR_SNAP" ] && { log "ami: Fast Snapshot Restore is still on; no runs (cleanup will try again)"; return 1; } ;;
  esac
  # Most useful first: a default new machine, the other GPUs, the faster-disk options, then repeats.
  ami_launch "ami_lazy_1" g6e.xlarge "$ami" --block-device-mappings "$disk"
  ami_launch "ami_initrate_1" g6e.xlarge "$ami" --block-device-mappings "$initrate"
  # Other GPUs: is the L40S compile cache reused, rebuilt, or wrongly used?
  # These 24 GB GPUs keep only about 1.3 GiB for the KV cache next to the 17.6 GiB model, which
  # holds 72 sequences on an A10G; vLLM's default of 256 stops it at start-up (14 Dec), hence
  # --max-num-seqs. The disk is filled at the provisioned rate: the question here is the
  # compile cache, not the disk, and a lazily filled disk took 42 minutes to read the model.
  pargs="--gpu-memory-utilization 0.95 --max-num-seqs ${PORT_MAX_SEQS:-16}"
  for t in ${PORT_TYPES-g6.xlarge g5.xlarge}; do  # PORT_TYPES="" runs none
    LAUNCH_ENV="MAXLEN=${PORT_MAXLEN:-4096}" LAUNCH_ARGS="$pargs" \
    LAUNCH_AFTER="find ~/.triton ~/.cache/flashinfer ~/.cache/vllm -type f -newer ~/boot/port_${t%%.*}.boot.txt > ~/boot/port_${t%%.*}.rebuilt.txt; ./coldstart_breakdown.sh prep stock; sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; MAXLEN=${PORT_MAXLEN:-4096} OUT_DIR=~/boot ./coldstart_breakdown.sh boot port_${t%%.*}_stock ebs $pargs" \
      ami_launch "port_${t%%.*}" "$t" "$ami" --block-device-mappings "$initrate"
  done
  if [ "${AMI_FSR:-1}" = 1 ]; then
    if [ -n "${UNTIL:-}" ] && [ $(( $(date +%s) + 120 * 60 )) -gt "$UNTIL" ]; then
      log "ami: Fast Snapshot Restore skipped, not enough time before UNTIL"; AMI_BAD=1
    elif [[ $snap == snap-* ]] && [ "$(aws ec2 enable-fast-snapshot-restores --region $R --availability-zones us-east-1b \
        --source-snapshot-ids "$snap" --query 'length(Unsuccessful)' --output text 2> /dev/null)" = 0 ]; then
      FSR_SNAP=$snap
      for _ in $(seq 1 80); do [ "$(fsr_state "$snap")" = enabled ] && break; sleep 30; done  # up to 40 minutes
      if [ "$(fsr_state "$snap")" = enabled ]; then
        i=1
        while [ "$i" -le "${AMI_ROUNDS:-2}" ]; do  # not seq (see the repeats below)
          ami_launch "ami_fsr_$i" g6e.xlarge "$ami" --block-device-mappings "$disk"; i=$((i + 1))
        done
      else
        log "ami: Fast Snapshot Restore did not become enabled in 40 minutes"; AMI_BAD=1
      fi
      aws ec2 disable-fast-snapshot-restores --region $R --availability-zones us-east-1b \
        --source-snapshot-ids "$snap" > /dev/null 2>&1
      for _ in $(seq 1 20); do
        case "$(fsr_state "$snap")" in disabled | None | "") FSR_SNAP=""; log "ami: Fast Snapshot Restore disabled again"; break ;; esac
        sleep 30
      done
      [ -n "$FSR_SNAP" ] && log "ami: Fast Snapshot Restore is still '$(fsr_state "$snap")'; cleanup will try again"
    else
      log "ami: Fast Snapshot Restore could not be enabled for '$snap'"; AMI_BAD=1
    fi
  fi
  # A counted loop, not seq: macOS's "seq 2 1" counts down, so AMI_ROUNDS=1 would still repeat.
  i=2
  while [ "$i" -le "${AMI_ROUNDS:-2}" ]; do
    [ -n "$FSR_SNAP" ] && break  # repeats without FSR only once it is really off
    ami_launch "ami_lazy_$i" g6e.xlarge "$ami" --block-device-mappings "$disk"
    ami_launch "ami_initrate_$i" g6e.xlarge "$ami" --block-device-mappings "$initrate"
    i=$((i + 1))
  done
  log "ami: image $ami and snapshot $snap are kept for reruns (they cost a few dollars a month); delete them when done"
  log "ami: gpu1's capacity reservation $CR bills about \$1.86 an hour, used or not, until it ends"
  return $AMI_BAD
}
fresh_boots() {  # fresh_boots CONDITIONS: BOOT_ROUNDS real boots of gpu1 for each; 0 if all ran
  local i cond bad=0 mbps need fails=0
  mbps=$(disk_mbps $G1)
  for i in $(seq 1 "${BOOT_ROUNDS:-3}"); do
    for cond in $1; do
      [ -s "$RES/boot_gpu/${cond}_$i.json" ] && continue  # done before
      if [ -n "${UNTIL:-}" ] && [ $(( $(date +%s) + 25 * 60 )) -gt "$UNTIL" ]; then
        log "${cond}_$i: skipped, it might not end before UNTIL"; bad=1; continue
      fi
      # *_ebsfast needs gpu1's disk raised (phase fastdisk); every other one the default 125
      case $cond in *_ebsfast) need=fast ;; *) need=default ;; esac
      if { [ $need = fast ] && [ "${mbps:-0}" -lt 600 ]; } || { [ $need = default ] && [ "${mbps:-0}" != 125 ]; }; then
        log "${cond}_$i: gpu1's disk is at ${mbps:-an unknown speed} MiB/s, not the $need speed; skipped"; bad=1; continue
      fi
      case $cond in
        stock_ebs | stock_ebsfast) boot_one "${cond}_$i" stock ebs ;;
        shipped_ebs) boot_one "${cond}_$i" shipped ebs ;;
        shipped_nvmedl) boot_one "${cond}_$i" shipped nvme_dl ;;
        shipped_nvmedl_prefetch) boot_one "${cond}_$i" shipped nvme_dl_prefetch ;;
        best_fresh) boot_one "${cond}_$i" shipped nvme_dl_prefetch PYPREFETCH=1 --language-model-only ;;
        best_ebs | best_ebsfast)  # as start_best.sh in the autoscaling runs
                    boot_one "${cond}_$i" shipped ebs_ahead "" --language-model-only ;;
        *) log "unknown boot condition $cond"; bad=1; continue ;;
      esac
      case $? in 0) fails=0 ;; 2) bad=1; break 2 ;; *) bad=1; fails=$((fails + 1)) ;; esac
      [ $fails -ge 3 ] && { log "three boots failed in a row; gave up on these boots"; break 2; }
    done
  done
  return $bad
}

phase_fastdisk() {  # gpu1's disk raised to FAST_MBPS MiB/s, then real boots from it
  local vol mbps state="" target="" i want=${FAST_MBPS:-750} d=$RES/boot_gpu
  mkdir -p "$d"
  # gpu1 can stay as it is: reading and changing its disk work while it is stopped,
  # and boot_one starts it (and arms its power-off) when a boot needs it.
  case " $PHASES " in *" fastdisk ami "* | *" fastdisk ") # gpu0 is not needed again
    aws ec2 stop-instances --region $R --instance-ids $G0 > /dev/null 2>&1 && log "fastdisk: gpu0 stopped (not needed by fastdisk or ami)" ;;
  esac
  vol=$(root_volume $G1); mbps=$(disk_mbps $G1)
  [[ $vol == vol-* ]] && [ -n "$mbps" ] || { log "fastdisk: cannot read gpu1's disk"; return 1; }
  [ -s "$STATE/fastdisk_raised_at" ] && RAISED_AT=$(cat "$STATE/fastdisk_raised_at")
  if [ "$mbps" -lt "$want" ]; then
    if [ -n "${UNTIL:-}" ] && [ $(( $(date +%s) + 120 * 60 )) -gt "$UNTIL" ]; then
      log "fastdisk: skipped, not enough time before UNTIL"; return 1
    fi
    aws ec2 modify-volume --region $R --volume-id "$vol" --throughput "$want" > /dev/null \
      || { log "fastdisk: AWS refused to change $vol"; return 1; }
    RAISED_AT=$(date +%s); echo "$RAISED_AT" > "$STATE/fastdisk_raised_at"
    log "fastdisk: $vol raised from $mbps to $want MiB/s; set it back to 125 after $(date -r $((RAISED_AT + 6 * 3600)) +'%a %H:%M')"
  fi
  for i in $(seq 1 240); do  # up to 2 hours; boots are timed only once the change is complete
    read -r state target <<< "$(aws ec2 describe-volumes-modifications --region $R --volume-ids "$vol" \
      --query 'VolumesModifications[0].[ModificationState,TargetThroughput]' --output text 2> /dev/null)"
    [ "$state" = completed ] && [ "$target" = "$want" ] && break
    [ "$state" = failed ] && { log "fastdisk: AWS could not change $vol"; return 1; }
    sleep 30
  done
  [ "$state" = completed ] && [ "$target" = "$want" ] || { log "fastdisk: the change to $vol is still '$state'"; return 1; }
  # only the disk settings: the full record also holds the AWS account number, and results/ is public
  aws ec2 describe-volumes --region $R --volume-ids "$vol" --output json \
    --query "Volumes[0].{VolumeId:VolumeId,VolumeType:VolumeType,Size:Size,Iops:Iops,Throughput:Throughput,AvailabilityZone:AvailabilityZone}" > "$d/fastdisk_volume.json"
  log "fastdisk: $vol is at $(disk_mbps $G1) MiB/s"
  fresh_boots "${FAST_CONDS:-stock_ebsfast best_ebsfast}"
}

phase_fresh() {
  local bad=0 base=$RES/coldstart3/gpu0 i g0=1
  # gpu0: CPU-side fixes, in the background on its own machine (not again once collected)
  if [ -f "$base/breakdown3/cpufix.done" ] && [ -f "$base/breakdown3/models.done" ]; then
    g0=0; log "fresh: gpu0's CPU-side and other-model runs are already collected; not run again"
  else
    $SSH ubuntu@$IP0 'tmux kill-session -t vllm 2>/dev/null; docker rm -f epp envoy >/dev/null 2>&1; tmux kill-session -t cs 2>/dev/null; tmux new -d -s cs "OUT_DIR=\$HOME/breakdown3 ./coldstart_breakdown.sh cpufix '"${CPUFIX_ROUNDS:-3}"' > \$HOME/cpufix.log 2>&1; OUT_DIR=\$HOME/breakdown3 ./coldstart_breakdown.sh models '"${MODEL_ROUNDS:-2}"' > \$HOME/models.log 2>&1"'
  fi
  # gpu1: the file list for reading the Python environment ahead, then real boots
  $SSH ubuntu@$IP1 'tmux kill-session -t vllm 2>/dev/null; docker rm -f epp envoy >/dev/null 2>&1; test -s startup_files.txt || OUT_DIR=$HOME/boot ./coldstart_breakdown.sh filelist > filelist.log 2>&1; tail -1 filelist.log'
  fresh_boots "${BOOT_CONDS:-stock_ebs shipped_ebs best_ebs shipped_nvmedl shipped_nvmedl_prefetch best_fresh}" || bad=1
  # gpu0's runs: wait for them (at most 2 more hours), then collect them
  if [ $g0 = 1 ]; then
    for i in $(seq 1 240); do $SSH ubuntu@$IP0 '! tmux has-session -t cs 2>/dev/null' 2> /dev/null && break; sleep 30; done
    if ! $SSH ubuntu@$IP0 '! tmux has-session -t cs 2>/dev/null' 2> /dev/null; then
      log "fresh: gpu0's runs were still going after 2 more hours; stopped them"; bad=1
      $SSH ubuntu@$IP0 "tmux kill-session -t cs 2>/dev/null; pkill -f '[v]llm serve'; ./coldstart_breakdown.sh prep shipped > /dev/null 2>&1; true"
    fi
    mkdir -p "$base"
    $SSH ubuntu@$IP0 'tar czf - breakdown3 cpufix.log models.log startup_files.txt 2>/dev/null' | tar xzf - -C "$base" 2> /dev/null
  fi
  [ -f "$base/breakdown3/models.done" ] || { log "fresh: gpu0's other-model runs did not all finish"; bad=1; }
  $SSH ubuntu@$IP1 'tar czf - startup_files.txt filelist.log boot/filelist_probe.json 2>/dev/null' | tar xzf - -C "$RES/boot_gpu" 2> /dev/null
  [ -f "$base/breakdown3/cpufix.done" ] || { log "fresh: gpu0's CPU-side runs did not all finish"; bad=1; }
  return $bad
}

# ------------------------------------------------ scale: real autoscaling
AZURE_URL=https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv
gpu0_armed() {  # gpu0_armed MINUTES: gpu0 answers, and its power-off is set that far ahead; 1 if it
  local n       # does not answer in five tries a minute apart
  for n in 1 2 3 4 5; do
    $SSH ubuntu@$IP0 "sudo shutdown -h +$1 > /dev/null 2>&1; true" 2> /dev/null && return 0
    [ $n = 5 ] || sleep 60
  done
  return 1
}
healthy0() {  # wait up to $1 seconds for replica 0's /health
  local i
  for i in $(seq 1 "$(( $1 / 5 ))"); do
    [ "$($SSH ubuntu@$IP0 'curl -s -o /dev/null -w %{http_code} localhost:8000/health')" = 200 ] && return 0
    sleep 5
  done
  return 1
}

lead_s() {  # lead_s DIR START: the predictive rule's look-ahead in seconds (see the top), then
  local v var number='^[0-9]+(\.[0-9]+)?$'  # where it comes from; 1 and the reason if it has none
  # SCALE_LEAD_STOCK and SCALE_LEAD_BEST come first, so that the order of the runs does not matter.
  case $2 in stock) var=SCALE_LEAD_STOCK ;; best) var=SCALE_LEAD_BEST ;; *) echo "START must be stock or best"; return 1 ;; esac
  v=${!var:-}
  if [ -n "$v" ]; then
    [[ $v =~ $number ]] || { echo "$var must be a number of seconds, not '$v'"; return 1; }
    echo "$v $var"; return 0
  fi
  python3 - "$1" "$2" <<'PY'
import json
import os
import re
import sys

d, start = sys.argv[1:]
# Finished threshold runs with this start, at any settings (threshold-q2_best_1 too).
run = re.compile(rf"^threshold(-[a-z0-9.+]+)?_{start}_\d+$")
after, used = [], []
for f in sorted(os.listdir(d)):
    name, ext = os.path.splitext(f)
    if ext == ".jsonl" and run.match(name) and os.path.exists(os.path.join(d, name + ".done")):
        got = [e["after_s"] for e in map(json.loads, open(os.path.join(d, f)))
               if e.get("event") == "added"]
        after += got
        used += [name] if got else []
if after:
    print(round(sum(after) / len(after)),
          f"the mean of {len(after)} start(s) in {', '.join(used)}")
else:
    print({"stock": 450, "best": 150}[start],
          f"the default (no finished threshold run with the {start} start added a replica)")
PY
}

# A run's rule can carry a variant, RULE-VARIANT: other settings for the rule, one or more
# joined by '+', each a letter and a number (predictive-h1.0, threshold-q2+d120).
#   letter  rule        controller flag    what it sets (the default)
#   h       predictive  --headroom         capacity kept above the forecast load (1.2)
#   r       predictive  --per-replica-rps  requests/s one replica is counted for (SCALE_RPS, or 3.5)
#   q       threshold   --queue-hi         waiting requests per replica that start a replica (5)
#   c       threshold   --cooldown-out     seconds between two scale-outs (60)
#   d       threshold   --stable-in        seconds a lower target must hold before a replica
#           predictive  --scale-in-delay   is removed (300)
# h, r and q take a number (1, 1.25); c and d take whole seconds.
variant_args() {  # variant_args RULE VARIANT: the controller's flags; 1 and the reason if it is not valid
  local rule=$1 left=$2 s code val flag seen="" out="" number='^[0-9]+(\.[0-9]+)?$'
  [ -n "$left" ] || { echo "there is nothing after the '-'"; return 1; }
  while [ -n "$left" ]; do
    s=${left%%+*}
    case $left in
      *+) echo "there is nothing after the last '+'"; return 1 ;;
      *+*) left=${left#*+} ;;
      *) left="" ;;
    esac
    code=${s:0:1}; val=${s:1}
    case "$rule:$code" in
      predictive:h) flag=--headroom ;;
      predictive:r) flag=--per-replica-rps ;;
      threshold:q) flag=--queue-hi ;;
      threshold:c) flag=--cooldown-out ;;
      threshold:d) flag=--stable-in ;;
      predictive:d) flag=--scale-in-delay ;;
      *:[hrqcd]) echo "setting '$s' does not apply to the rule $rule"; return 1 ;;
      *) echo "unknown setting '$s' (h, r, q, c or d, then a number)"; return 1 ;;
    esac
    case $code in
      c | d) [[ $val =~ ^[0-9]+$ ]] || { echo "setting '$s' needs whole seconds, as in ${code}120"; return 1; } ;;
      *) [[ $val =~ $number ]] || { echo "setting '$s' needs a number, as in ${code}1.5"; return 1; } ;;
    esac
    # the predictive rule divides by r, and h 0 would ask for no replica at all
    case $code in h | r) [[ $val =~ [1-9] ]] || { echo "setting '$s' must be above 0"; return 1; } ;; esac
    case $seen in *$code*) echo "setting '$code' is given twice"; return 1 ;; esac
    seen=$seen$code; out="$out${out:+ }$flag $val"
  done
  echo "$out"
}

arrivals_match() {  # arrivals_match FILE HOURS PEAK: 1 and the reason if the folder's arrivals were made
  [ -s "$1" ] || return 0  # with other settings than this session's (FILE is their arrivals.json)
  python3 - "$1" "$2" "$3" "${SCALE_START:-}" <<'PY'
import json
import sys

path, hours, peak, start = sys.argv[1:]
try:
    made = json.load(open(path))
    other = []
    if "hours" in made and abs(float(made["hours"]) - float(hours)) > 1e-9:
        other.append(f"{made['hours']:g} hours, not SCALE_HOURS {hours}")
    if "target_peak_rps_5min" in made and abs(float(made["target_peak_rps_5min"]) - float(peak)) > 1e-9:
        other.append(f"a peak of {made['target_peak_rps_5min']:g} requests/s, not {peak}")
    if start and "window_start_utc" in made and made["window_start_utc"] != start:
        other.append(f"a window from '{made['window_start_utc']}', not SCALE_START '{start}'")
except (ValueError, TypeError):
    sys.exit(0)  # not readable: nothing to compare
if other:
    print("its arrivals were made for " + ", ".join(other))
    sys.exit(1)
PY
}

autoscale_runs() {  # autoscale_runs DIR PEAK RUNS POOL: real autoscaling runs over pool machines POOL (indices)
  local d=$1 peak=$2 runs=$3 pool=$4 hours=${SCALE_HOURS:-3} tag spec rule cond rep name args launcher prep ctl rc bad=0 i lead="" mbps f
  local n g slow npool=0 inst="" allow="" p prc unreach auth vargs k from pat run_min gone
  local why unread round rounds=${POOL_ROUNDS:-4} prep_min=45 copied at made
  # How long to wait for the controller's initial fleet. Its own budget for a machine is up to 10
  # minutes for one still stopping, then 40 start tries 30 s apart while AWS has no capacity (20
  # minutes), 10 minutes to "running", 10 minutes for SSH and 30 minutes for vLLM: 80 minutes
  # (experiments/controller.py and boot_timer.py; only the 30 s has a flag, --start-retry). Waiting
  # longer than that is simpler than adding flags: the controller itself then decides that the
  # fleet did not start, and stops what it started.
  local ready_min=90
  tag=$(basename "$d")
  if [ -n "${SCALE_UNTIL:-}" ] && ! [[ $SCALE_UNTIL =~ ^[0-9]+$ ]]; then
    log "$tag: SCALE_UNTIL must be seconds since 1970 (as date +%s prints), not '$SCALE_UNTIL'; no runs"; return 1
  fi
  for n in $pool; do
    g=G$n; npool=$((npool + 1)); inst="$inst --instance ${!g}=vllm-$n"; allow="$allow${allow:+,}${!g}"
  done
  mkdir -p "$d"
  # Arrival times: made once, on gpu0, from the Azure trace; every run uses the same ones.
  if [ ! -s "$d/arrivals.txt" ]; then
    $SSH ubuntu@$IP0 "test -s azure_code_1week.csv || curl -sfL -o azure_code_1week.csv $AZURE_URL" \
      || { log "$tag: could not download the Azure trace"; return 1; }
    log "$tag: $($SSH ubuntu@$IP0 "~/vllm-env/bin/python traces.py azure azure_code_1week.csv --hours $hours ${SCALE_START:+--start '$SCALE_START'} --peak $peak --seed 1 --out arrivals.txt --meta arrivals.json" 2>&1 | tail -1)"
    $SCP ubuntu@$IP0:arrivals.txt ubuntu@$IP0:arrivals.json "$d/" || return 1
  else
    # The same arrivals for every run of a folder: with another SCALE_HOURS, peak or SCALE_START
    # the old ones would be replayed in silence, and the controller would run for the new length.
    why=$(arrivals_match "$d/arrivals.json" "$hours" "$peak") \
      || { log "$tag: $why. Use another SCALE_DIR, or those settings; no runs"; return 1; }
    push $IP0 . "$d/arrivals.txt" || return 1
  fi
  # The longest a run can last, in minutes: replica 0's start (10), the wait for the initial
  # fleet, the run and its 5 minutes more, the controller's shutdown (7), up to 30 minutes for
  # the load generator, and 8 to spare.
  run_min=$(python3 -c "import math; print(math.ceil($hours * 60) + $ready_min + 60)")
  for spec in $runs; do
    # rule:cond, or rule:cond:repeat (default SCALE_REP, or 1); rule may be rule-variant
    IFS=: read -r rule cond rep <<< "$spec"; name=${rule}_${cond}_${rep:-${SCALE_REP:-1}}
    lead=""; vargs=""
    if [ -f "$d/$name.done" ]; then log "$name: already done"; continue; fi
    if [ -e "$d/$name.uncollected" ]; then
      # An earlier session ran it to its end but could not copy its request file from gpu0,
      # where it stays until a run of this name starts again: copy it now instead. Every
      # folder's run of this name writes that same file, so it is this run's only if it was
      # last written (the load generator's end) before the marker was, whose time the marker
      # holds. A file that is gone, newer or not read is not copied: the run is made again.
      at=$(cat "$d/$name.uncollected"); rm -f "$d/$name.uncollected"
      made=$($SSH ubuntu@$IP0 "stat -c %Y ~/scale_$name.csv" 2> /dev/null | tail -1)
      if ! [[ $at =~ ^[0-9]+$ && $made =~ ^[0-9]+$ ]] || [ "$made" -gt "$at" ]; then
        log "$name: the request file on gpu0 is not the one this run left there (it is gone, or another folder's run of this name has started since); running it again"
      elif fetch $IP0 "$d" scale_$name.csv scale_$name.summary && [ -s "$d/scale_$name.csv" ]; then
        touch "$d/$name.done"; log "$name: its request file was still on gpu0 and is copied now; done"; continue
      else
        log "$name: its request file could not be copied from gpu0; running it again"
      fi
    fi
    # SCALE_UNTIL (seconds since 1970): start no run that could end after it, for example
    # when the AWS sign-in ends. The pool's preparation (prep_min) comes before the run.
    if [ -n "${SCALE_UNTIL:-}" ] && [ $(( $(date +%s) + (prep_min + run_min) * 60 )) -gt "$SCALE_UNTIL" ]; then
      log "$name: skipped, it would end after SCALE_UNTIL"; bad=1; continue
    fi
    case $cond in stock) prep=stock; launcher="./start_stock.sh $VLLM_EXTRA --language-model-only" ;;
                  best) prep=shipped; launcher="./start_best.sh $VLLM_EXTRA --language-model-only" ;;
                  *) log "$name: START must be stock or best"; bad=1; continue ;; esac
    case $rule in *-*)  # rule-variant: the variant's settings as controller flags (variant_args)
      vargs=$(variant_args "${rule%%-*}" "${rule#*-}") || { log "$name: skipped, $vargs"; bad=1; continue; }
      rule=${rule%%-*} ;;
    esac
    case $rule in
      static[1-9] | static[1-9][0-9])  # a fixed fleet of K replicas: replica 0 and K-1 pool machines
        k=${rule#static}
        [ $((k - 1)) -le $npool ] || { log "$name: needs $((k - 1)) pool machines, the pool has $npool; skipped"; bad=1; continue; }
        args="--rule static --static $k"; [ "$k" = 1 ] || args="$args --initial $k" ;;
      threshold) args="--rule threshold" ;;
      predictive)
        lead=$(lead_s "$d" "$cond") || { log "$name: no look-ahead${lead:+ ($lead)}"; bad=1; continue; }
        from=${lead#* }; lead=${lead%% *}
        case " $vargs " in
          *" --per-replica-rps "*) args="--rule predictive --startup-s $lead" ;;  # the variant's r, not SCALE_RPS
          *) args="--rule predictive --per-replica-rps ${SCALE_RPS:-3.5} --startup-s $lead" ;;
        esac ;;
      *) log "$name: unknown rule"; bad=1; continue ;;
    esac
    args="$args${vargs:+ $vargs}"
    # Each pool machine powers itself off 330 minutes after the controller starts it (its
    # --poweroff-min): a longer run needs a later power-off, or it would lose its machines.
    [ "$run_min" -le 330 ] || args="$args --poweroff-min $run_min"
    # No answer about a disk is not a slow disk. It is what an expired sign-in looks like
    # here (say so, and stop), or the network for a moment: wait and ask again, 30 times.
    for i in $(seq 1 30); do
      slow=""; unread=""
      for n in $pool; do
        g=G$n; mbps=$(disk_mbps ${!g})
        if [ -z "$mbps" ]; then unread="$unread gpu$n"; elif [ "$mbps" != 125 ]; then slow="$slow gpu$n at $mbps"; fi
      done
      [ -n "$unread" ] || break
      signed_in || { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      [ $i = 1 ] && log "$name: AWS did not answer about the disk of$unread; asking again, for up to half an hour"
      [ $i = 30 ] || sleep 60
    done
    if [ -n "$unread" ]; then log "$name: AWS did not answer about the disk of$unread; skipped"; bad=1; continue; fi
    if [ -n "$slow" ]; then log "$name: a pool disk is not at 125 MiB/s:$slow; skipped"; bad=1; continue; fi
    for f in "$d/$name.jsonl" "$d/boot_$name" "$d/scale_$name.csv" "$d/scale_$name.summary"; do
      [ -e "$f" ] && mv "$f" "$f.attempt_$(date +%H%M%S)"
    done
    log "$name: preparing${lead:+ (look-ahead $lead s: $from)}"
    round=1
    while :; do
      # gpu0 first. If it is gone (its own power-off, after runs that were skipped), every
      # run would prepare the pool and then wait for replica 0 in vain: no more runs then.
      # Its power-off also moves on here, so that waiting for the pool cannot run it out.
      gpu0_armed "$((prep_min + run_min))" || { log "$tag: gpu0 does not answer; no more runs in this phase"; return 1; }
      # Every pool machine, in parallel: compile caches for the condition, then stopped; the
      # controller starts them. Each is remembered first, so that cleanup stops it, and so is
      # each job, so that cleanup can end it.
      PREP_PIDS=""
      for n in $pool; do g=G$n; pool_touch "${!g}"; pool_prep $n $prep & PREP_PIDS="$PREP_PIDS $!"; done
      unreach=0; prc=0; auth=0
      for p in $PREP_PIDS; do wait $p; case $? in 0) ;; 2) unreach=1 ;; 4) auth=1 ;; *) prc=1 ;; esac; done
      PREP_PIDS=""
      # the preps stopped every pool machine: what the last controller's log says of them is void
      CTL_LOG=""
      [ $auth = 0 ] || { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      [ $unreach = 1 ] || break
      # A machine that found no capacity (20 tries) or could not be reached. The same would
      # happen to the next run, which needs the same machines: wait, and prepare this one
      # again, POOL_ROUNDS times in all (default 4), while SCALE_UNTIL allows.
      signed_in || { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      [ $round -lt "$rounds" ] || break
      if [ -n "${SCALE_UNTIL:-}" ] && [ $(( $(date +%s) + (prep_min + run_min) * 60 + 300 )) -gt "$SCALE_UNTIL" ]; then break; fi
      round=$((round + 1))
      log "$name: a pool machine could not be started or reached; preparing again in 5 minutes (try $round of $rounds)"
      sleep 300
    done
    # only this run is skipped: the machine may start again for the next one
    if [ $unreach = 1 ] || [ $prc = 1 ]; then
      # a sign-in that ended during the prep looks the same: say so, and stop
      signed_in || { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      [ $unreach = 0 ] || { log "$name: skipped, a pool machine could not be started or reached"; bad=1; continue; }
      log "$name: skipped, the prep failed on a pool machine"; bad=1; continue
    fi
    # gpu0: a fresh replica 0 and the router over replica 0 only. It powers itself off if this
    # laptop disappears for longer than the run can last (run_min, above). A load generator
    # left by an earlier run (its controller died) is ended: this run must carry its own load only.
    $SSH ubuntu@$IP0 "sudo shutdown -h +$run_min > /dev/null 2>&1; tmux kill-session -t cs 2>/dev/null; pkill -f '[l]oadgen.py'; rm -f ~/scale_$name.csv ~/scale_$name.summary; docker rm -f epp envoy > /dev/null 2>&1; $(vllm_cmd) --language-model-only"
    if ! healthy0 600; then
      log "$name: replica 0 did not become healthy"; bad=1
      gpu0_armed "$run_min" || { log "$tag: gpu0 does not answer; no more runs in this phase"; return 1; }
      continue
    fi
    $SSH ubuntu@$IP0 "cd llmd && ENDPOINTS=endpoints_one.yaml ./start_router.sh" > "$d/router_$name.log" 2>&1 \
      || { log "$name: the router did not start"; bad=1; continue; }
    rm -f "$d/$name.ready"
    # exec: $! is then python itself, not a subshell that would die on SIGTERM and leave python
    # running, so that the SIGTERM below (and cleanup's) reaches the controller's stop handler.
    # shellcheck disable=SC2086
    (cd "$REPO" && exec python3 -m experiments.controller $args --fixed "vllm-0=$P0@$IP0" \
        $inst --allow "$allow" --max-instances $npool --router-host "$IP0" \
        --launcher "$launcher" --known-hosts "$KNOWN_HOSTS" --key "$KEY" --region $R \
        --log "$d/$name.jsonl" --boot-dir "$d/boot_$name" --ready-file "$d/$name.ready" \
        --duration "$(python3 -c "print(int($hours * 3600 + 300))")" --quiet) > "$d/$name.controller.out" 2>&1 &
    ctl=$!; CTL_PID=$ctl; CTL_LOG=$d/$name.jsonl
    for i in $(seq 1 $((ready_min * 12))); do [ -f "$d/$name.ready" ] && break; kill -0 $ctl 2> /dev/null || break; sleep 5; done
    if [ ! -f "$d/$name.ready" ]; then
      log "$name: the initial fleet did not start; see $name.controller.out"
      # it stops what it started before the next run prepares the same machines
      stop_controller $ctl; CTL_PID=""; bad=1; continue
    fi
    log "$name: load starts ($(wc -l < "$d/arrivals.txt" | tr -d ' ') requests over $hours h)"
    $SSH ubuntu@$IP0 "nohup ~/vllm-env/bin/python ~/loadgen.py --url http://127.0.0.1:8081 --model Qwen/Qwen3.5-9B --arrivals ~/arrivals.txt --sharing 0.5 --prompt-words 3000 --max-tokens 64 --seed 7 --out ~/scale_$name.csv > ~/scale_$name.summary 2>&1 < /dev/null &"
    wait $ctl; rc=$?; CTL_PID=""
    # A controller that failed because the AWS sign-in ended could not stop its machines, and
    # no later run can start any: end the session here. cleanup powers the machines off over
    # SSH, at the addresses in the controller's log.
    if [ $rc != 0 ] && ! signed_in; then
      log "$name: controller exit $rc"; log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4
    fi
    # pgrep reads a regular expression: a variant's '.' and '+' are meant as themselves
    pat=$(printf '%s' "$name" | sed 's/[.+]/\\&/g')
    gone=0
    if [ $rc != 0 ]; then
      # The run is void, and a load generator whose controller ended early has arrivals left
      # for hours: no later run may carry them, and nothing is gained by waiting for it.
      log "$name: the controller failed (exit $rc); ending its load generator, if it still runs"
      $SSH ubuntu@$IP0 "pkill -f '[s]cale_$pat.csv'"
    else
      for i in $(seq 1 120); do
        $SSH ubuntu@$IP0 "pgrep -f '[s]cale_$pat.csv' > /dev/null"
        # 255: no connection, which says nothing about the load generator
        case $? in 0 | 255) ;; *) gone=1; break ;; esac
        sleep 15
      done
      if [ $gone = 0 ]; then
        log "$name: the load generator was still running 30 minutes after the controller ended; ended it"
        $SSH ubuntu@$IP0 "pkill -f '[s]cale_$pat.csv'"
      fi
    fi
    copied=1
    fetch $IP0 "$d" scale_$name.csv scale_$name.summary || copied=0
    flashinfer_ok "$d" "$name" 1 || log "$name: replica 0 ran without FlashInfer"
    (cd "$REPO" && python3 -m experiments.controller summary "$d/$name.jsonl") > "$d/$name.summary.json" 2>&1
    log "$name: controller exit $rc; $(tail -c 300 "$d/scale_$name.summary" 2> /dev/null)"
    if [ $rc = 0 ] && [ $copied = 1 ] && [ -s "$d/scale_$name.csv" ]; then
      touch "$d/$name.done"
    else
      bad=1
      if [ $rc = 0 ] && [ $gone = 1 ] && [ $copied = 0 ]; then
        # The run ended well and its request file may still be on gpu0, where the next start
        # of this run would delete it: the next session copies it first (the check above).
        # The marker holds the time now, which is after the file was written.
        log "$name: scale_$name.csv could not be copied from gpu0; it is left there, and the next session tries again before it repeats the run"
        date +%s > "$d/$name.uncollected"
      fi
    fi
  done
  return $bad
}

phase_scale() {  # the pool is gpu1 alone
  autoscale_runs "$RES/${SCALE_DIR:-autoscale_real}" "${SCALE_PEAK:-6}" \
    "${SCALE_RUNS:-threshold:stock threshold:best static2:best static1:stock predictive:stock predictive:best}" 1
}

# The fleet phase's settings. Try it first with a short smoke run:
#   PHASES=fleet FLEET_RUNS="static4:best threshold:best" SCALE_HOURS=0.5 SCALE_DIR=autoscale_fleet_smoke \
#     experiments/llmd/gpu_night.sh
# static4 starts all three pool machines; threshold at a small peak may start none. The 10
# default runs take about 32-33 hours; a session that stops can be run again, and it skips
# every run that has its .done file.
phase_fleet() {  # the pool is gpu1 and the machines in pool.txt
  local n g st list=""
  load_pool
  [ "$POOL_N" != 1 ] || { log "fleet: no machine in $(basename "$POOL") (run phase pool_setup first)"; return 1; }
  for n in $POOL_N; do
    g=G$n; st=$(ec2_state ${!g}); list="$list gpu$n=${!g}"
    case "$st" in pending | running | stopping | stopped) ;;
      *) log "fleet: gpu$n (${!g}) is '${st:-unknown}'; no runs"; return 1 ;; esac
  done
  log "fleet: pool$list"
  # Most useful first: each rule with each start, a fixed fleet of 4, the repeats, a fixed fleet of 2.
  autoscale_runs "$RES/${SCALE_DIR:-autoscale_fleet}" "${FLEET_PEAK:-11}" \
    "${FLEET_RUNS:-threshold:stock threshold:best predictive:stock predictive:best static4:best threshold:stock:2 threshold:best:2 predictive:stock:2 predictive:best:2 static2:best}" "$POOL_N"
}

# ------------------------------------------------ pool_setup: the autoscaler's other machines
pool_state() {  # pool_state ID: its state, "gone" if AWS no longer knows it, empty if AWS did not answer
  local o
  o=$(aws ec2 describe-instances --region $R --instance-ids "$1" \
    --query 'Reservations[0].Instances[0].State.Name' --output text 2>&1)
  case "$o" in
    *InvalidInstanceID*) echo gone ;;
    pending | running | stopping | stopped | shutting-down | terminated) echo "$o" ;;
    *) echo "" ;;
  esac
}

pool_stop() {  # pool_stop ID: stop a pool machine and wait until it is stopped
  aws ec2 stop-instances --region $R --instance-ids "$1" > /dev/null 2>&1
  aws ec2 wait instance-stopped --region $R --instance-ids "$1" 2> /dev/null
}

pool_setup_one() {  # pool_setup_one N IMAGE: gpuN from the image, set up as gpu1 is, stopped, listed in pool.txt
  local n=$1 ami=$2 name=cs2430-gpu-$1 id="" o c tries=0 ip=IP$1 envline rc priv left
  while [ -z "$id" ]; do
    tries=$((tries + 1))
    # one left by an earlier attempt (or a launch that failed on this side) is used, not doubled
    o=$(aws ec2 describe-instances --region $R --filters "Name=tag:Name,Values=$name" "Name=tag:project,Values=cs2430" \
      "Name=instance-state-name,Values=pending,running,stopping,stopped" --query 'Reservations[].Instances[].InstanceId' --output text 2> /dev/null)
    case "$o" in i-*) id=${o%%[[:space:]]*}; log "gpu$n: found $id ($name) from an earlier attempt; setting it up"; break ;; esac
    # As launch_one, but the machine is kept (stopped, not terminated, when it powers off), its
    # disk is filled at the provisioned rate, and it is not put in gpu1's capacity reservation:
    # that ends on 15 Dec, and a machine that targets an ended reservation cannot start again.
    # It powers itself off 90 minutes after its first boot in case this laptop goes away.
    o=$(aws ec2 run-instances --region $R --image-id "$ami" --instance-type g6e.xlarge --key-name $KEYNAME \
      --subnet-id $SUBNET --security-group-ids $SG --instance-initiated-shutdown-behavior stop \
      --metadata-options HttpTokens=required --user-data "$(printf '#!/bin/sh\nshutdown -h +90\n')" \
      --tag-specifications "ResourceType=instance,Tags=[{Key=project,Value=cs2430},{Key=Name,Value=$name}]" \
      --block-device-mappings "$INITRATE_DISK" --query 'Instances[0].InstanceId' --output text 2>&1)
    case "$o" in i-*) id=$o; log "gpu$n: launched $id"; break ;; esac
    c=$(classify "$o")
    [ "$c" = auth ] && { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
    log "gpu$n: launch refused: ${o:0:200}"
    case "$o" in
      *InsufficientInstanceCapacity* | *VcpuLimitExceeded* | *RequestLimitExceeded*)
        [ $tries -ge 20 ] && { log "gpu$n: gave up after $tries refusals (no capacity or quota)"; return 2; } ;;
      *) [ $tries -ge 3 ] && { log "gpu$n: gave up after $tries refusals"; return 2; } ;;
    esac
    sleep 30
  done
  pool_touch "$id"; printf -v "G$n" '%s' "$id"
  case "$(ec2_state "$id")" in stopped | stopping)
    aws ec2 wait instance-stopped --region $R --instance-ids "$id" 2> /dev/null
    for tries in $(seq 1 20); do  # while AWS has no capacity, for 10 minutes
      o=$(start_one "$id"); c=$(classify "$o")
      [ "$c" = ok ] && break
      [ "$c" = auth ] && { log "AWS SIGN-IN EXPIRED: run 'aws login'"; exit 4; }
      [ "$c" = nocap ] || break
      sleep 30
    done
    [ "$c" = ok ] || { log "gpu$n: could not start $id: ${o:0:200}"; return 1; } ;;
  esac
  aws ec2 wait instance-running --region $R --instance-ids "$id" 2> /dev/null \
    || { log "gpu$n: $id is '$(ec2_state "$id")', not running"; pool_stop "$id"; return 1; }
  pool_ip "$n"
  # the first boot reads its disk from the snapshot: SSH can take a while
  wait_ssh "${!ip}" 900 || { log "gpu$n: no SSH to $id (${!ip}) within 15 minutes"; pool_stop "$id"; return 1; }
  ensure_pool "$n" || { log "gpu$n: $id is not reachable"; pool_stop "$id"; return 1; }
  # ensure_pool arms the session's power-off, up to MAX_MIN minutes away; it replaces the
  # 90 minutes of the first boot. A machine being set up gets at most 90 again, so that a
  # laptop lost during the setup costs little.
  left=$(poweroff_left); [ $left -gt 90 ] && left=90
  $SSH ubuntu@${!ip} "sudo shutdown -h +$left" > /dev/null 2>&1
  # the same files the start section copies to gpu1
  replica_files ${!ip} || { pool_stop "$id"; return 1; }
  # start_best.sh reads ahead the files listed in startup_files.txt; the image has gpu1's list
  if ! $SSH ubuntu@${!ip} 'test -s startup_files.txt' 2> /dev/null; then
    if [ -s "$RES/boot_gpu/startup_files.txt" ]; then
      push ${!ip} . "$RES/boot_gpu/startup_files.txt" || { pool_stop "$id"; return 1; }
      log "gpu$n: startup_files.txt was missing; copied gpu1's list"
    else
      log "gpu$n: no startup_files.txt; start_best.sh will not read the Python files ahead there"
    fi
  fi
  envline=$($SSH ubuntu@${!ip} '. ~/vllm_env.sh && vllm_env_check && vllm_env_versions' 2>&1)
  rc=$?
  log "gpu$n: $(echo "$envline" | tr '\n' ' ')"
  [ $rc = 0 ] || { log "gpu$n cannot build FlashInfer kernels; stopped, not listed"; pool_stop "$id"; return 1; }
  priv=$(address "$id" PrivateIpAddress)
  [[ $priv =~ ^[0-9.]+$ ]] || { log "gpu$n: no private address for $id"; pool_stop "$id"; return 1; }
  pool_stop "$id" || { log "gpu$n: $id did not stop"; return 1; }
  { grep -v "^gpu$n " "$POOL" 2> /dev/null; echo "gpu$n $id $priv ${!ip}"; } | sort > "$POOL.tmp" && mv "$POOL.tmp" "$POOL"
  log "gpu$n: $id set up and stopped (private $priv)"
}

phase_pool_setup() {
  local ami n id st bad=0
  ami=$(cat "$STATE/ami_id" 2> /dev/null)
  [ "$(saved_image_state)" = available ] || { log "pool_setup: no available image in ami_id (run phase ami first)"; return 1; }
  for n in ${POOL_NEW:-2 3}; do
    id=$(awk -v k="gpu$n" '$1 == k { print $2 }' "$POOL" 2> /dev/null)
    if [[ $id == i-* ]]; then
      st=$(pool_state "$id")
      case "$st" in
        pending | running | stopping | stopped) log "gpu$n: $id is already set up ($st); skipped"; continue ;;
        shutting-down | terminated | gone) log "gpu$n: $id in $(basename "$POOL") is $st; setting up a new one" ;;
        *) log "gpu$n: could not read the state of $id; not launching another"; bad=1; continue ;;
      esac
    fi
    pool_setup_one "$n" "$ami" || bad=1
  done
  return $bad
}

# ------------------------------------------------ size: CPU-side start-up on bigger machines
phase_size() {
  local ami t d name gib wait_s n g ids bad=0
  ami=$(cat "$STATE/ami_id" 2> /dev/null)
  [ "$(saved_image_state)" = available ] || { log "size: no available image in ami_id (run phase ami first)"; return 1; }
  AMI_STARTED=1  # cleanup also terminates a size_* machine this session lost track of
  # a g6e.4xlarge needs the whole GPU quota: every other machine is stopped first
  load_pool
  ids=$G0; for n in $POOL_N; do g=G$n; ids="$ids ${!g}"; done
  log "size: stopping gpu0 and the pool (GPU quota)"
  aws ec2 stop-instances --region $R --instance-ids $ids > /dev/null
  aws ec2 wait instance-stopped --region $R --instance-ids $ids || { log "size: the other machines did not stop"; return 1; }
  # The breakdown waits until the disk is filled from the snapshot (its size at 300 MiB/s,
  # counted from the boot), so that its reads are those of a settled disk, as on gpu0 and gpu1.
  gib=$(aws ec2 describe-images --region $R --image-ids "$ami" \
    --query "Images[0].BlockDeviceMappings[?DeviceName=='/dev/sda1'].Ebs.VolumeSize | [0]" --output text 2> /dev/null)
  [[ $gib =~ ^[0-9]+$ ]] || gib=500
  wait_s=$(( gib * 1024 / 300 + 120 ))
  log "size: each breakdown starts $wait_s s after its machine boots (a disk of $gib GiB filled at 300 MiB/s)"
  for t in ${SIZE_TYPES-g6e.2xlarge g6e.4xlarge}; do
    d=$RES/size/$t; name=size_${t//./_}
    if [ -f "$d/breakdown/rest.done" ]; then log "$name: already done"; continue; fi
    # An unfinished run: set aside, so that the rerun starts clean, and outside results/size,
    # which then holds only machine types.
    if [ -n "$(ls -A "$d" 2> /dev/null)" ]; then
      mkdir -p "$RES/size_failed"; mv "$d" "$RES/size_failed/$t.$(date +%Y%m%d-%H%M%S)"
      log "$name: an unfinished earlier run is set aside in size_failed/"
    fi
    # After the timed start: the same breakdown as on g6e.xlarge (coldstart2), stock and its
    # restart (native), then shipped caches and the model on local NVMe read ahead (rest).
    LAUNCH_DIR=$d LAUNCH_AFTER="{ lscpu > ~/boot/lscpu.txt 2>&1; while [ \$(cut -d. -f1 /proc/uptime) -lt $wait_s ]; do sleep 10; done; OUT_DIR=~/boot/breakdown ./coldstart_breakdown.sh native; OUT_DIR=~/boot/breakdown ./coldstart_breakdown.sh rest ${SIZE_ROUNDS:-3}; }" \
      launch_one "$name" "$t" "$ami" --block-device-mappings "$INITRATE_DISK"
    [ $? = 3 ] && { bad=1; continue; }  # skipped: not enough time before UNTIL
    [ -f "$d/breakdown/rest.done" ] || { log "$name: the breakdown did not finish (see $name.log)"; bad=1; }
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
exit 0
}
