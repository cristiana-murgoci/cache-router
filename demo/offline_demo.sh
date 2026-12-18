#!/bin/bash
# The code-review demo: about a minute of running time, no GPU and no AWS.
#
#   ./demo/offline_demo.sh          press Enter between steps
#   ./demo/offline_demo.sh --all    run every step without pausing (a rehearsal)
#
# Stored steps print real GPU results from results/; live steps run the real code against
# fake machines and mock vLLM servers on this laptop. Anything a step writes goes to a fresh
# temporary folder, removed at the end (the type checker keeps its cache in one folder next
# to it, so a second run is faster); nothing in the repository changes.
# Press Ctrl-C only at a pause: in the middle of a step it works but prints a traceback.

set -euo pipefail
cd "$(dirname "$0")/.."

PAUSE=1
[ "${1:-}" = "--all" ] && PAUSE=0

python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
  echo "needs Python 3.11 or newer; python3 here is $(python3 --version 2>&1)"; exit 1; }

BASE=${TMPDIR:-/tmp}
BASE=${BASE%/}
TMP=$(mktemp -d "$BASE/cache-router-demo.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
MYPY_CACHE="$BASE/cache-router-demo-mypy"
export PYTHONDONTWRITEBYTECODE=1
export HYPOTHESIS_STORAGE_DIRECTORY="$TMP/hypothesis"
# A stand-in 'aws' and 'ssh' first on PATH: if any step ever tried to reach AWS or a
# machine, it would stop here with an error instead.
mkdir -p "$TMP/bin"
for tool in aws ssh scp; do
  printf '#!/bin/sh\necho "demo: %s is disabled" >&2\nexit 99\n' "$tool" > "$TMP/bin/$tool"
  chmod +x "$TMP/bin/$tool"
done
export PATH="$TMP/bin:$PATH"

step() {
  echo
  echo "================================================================"
  echo "  $1"
  echo "================================================================"
  if [ "$PAUSE" = 1 ]; then
    # Forget any key pressed while the last step ran, so no pause is skipped.
    python3 -c 'import sys, termios; termios.tcflush(sys.stdin, termios.TCIFLUSH)' \
      2>/dev/null || true
    read -r -p "  (Enter to run) " _
  fi
}

step "1. Measure a start (stored): vLLM cold starts on an L40S, stock vs best (Table 1)"
python3 -m demo.show stages

step "2. Measure a start (live): the boot timer against a fake EC2 machine and a mock vLLM"
python3 -m experiments.boot_timer --dry-run --name fake_1 --out-dir "$TMP/boot"

step "3. That timer on a real machine (stored): one real autoscaling run, event by event"
python3 -m demo.show timeline

step "4. Decide to scale (live): the real autoscaler on fake machines, sped up, a burst of load"
python3 -m experiments.controller --dry-run --quiet --period 0.25 --dry-load 1:2,5:20,6:1 \
  --log "$TMP/dry.jsonl" 2>&1 | sed 's/; log .*//'
python3 -m demo.show events "$TMP/dry.jsonl"

step "5. Effect on users (stored): real scale-outs from one replica to two, 5 per start"
python3 -m demo.show scaleout

step "6. Effect on users (stored): one hour of a production trace"
python3 -m demo.show autoscale

step "7. It all checks (live): tests that tell the story, then type checking"
python3 -m pytest -v --no-header -p no:cacheprovider --basetemp "$TMP/pytest" \
  tests/test_coldstart.py \
  tests/test_boot_timer.py::test_a_boot_is_timed_from_the_start_request_to_the_first_token \
  tests/test_controller.py::test_an_expired_aws_sign_in_ends_the_run \
  tests/test_controller.py::test_running_time_and_gpu_hours_come_from_ec2_states \
  tests/test_cloud.py::test_guard_allow_list_cap_and_stop_all \
  tests/test_analyze_demo.py::test_slow_requests_split_at_the_moment_replica_1_joined
python3 -m mypy --strict --cache-dir "$MYPY_CACHE" experiments tests demo

step "8. The five summaries behind the report's tables are rebuilt from the raw run files, unchanged"
python3 -m demo.show same

echo
echo "Done."
