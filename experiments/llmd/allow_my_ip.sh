#!/usr/bin/env bash
# Add this computer's current public address to the SSH rule of the testbed's
# security group, if it is not there yet. What it adds is recorded in
# results/gpu_night/added_ips.txt, and gpu_night.sh removes those entries
# again when it finishes. Prints one line only when it added something.
set -uo pipefail
R=us-east-1; SG=sg-055ce5bba10e4c0c6
STATE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/results/gpu_night
mkdir -p "$STATE"
ip=$(curl -s --max-time 8 https://checkip.amazonaws.com) || exit 0
[[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 0
if ! aws ec2 describe-security-groups --region $R --group-ids $SG --output text \
    --query 'SecurityGroups[0].IpPermissions[?FromPort==`22`].IpRanges[].CidrIp' \
    | tr '\t' '\n' | grep -qx "$ip/32"; then
  aws ec2 authorize-security-group-ingress --region $R --group-id $SG --protocol tcp --port 22 \
    --cidr "$ip/32" > /dev/null 2>&1 && { echo "$ip/32" >> "$STATE/added_ips.txt"; echo "allowed SSH from $ip"; }
fi
