#!/usr/bin/env bash
# Start the llm-d endpoint picker and Envoy on this machine (replica 0).
# Follows llm-d's no-Kubernetes guide; run from the directory holding
# config.yaml, endpoints.yaml and envoy.yaml.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

EPP_IMAGE=${EPP_IMAGE:-ghcr.io/llm-d/llm-d-router-endpoint-picker:main}
ENVOY_IMAGE=${ENVOY_IMAGE:-docker.io/envoyproxy/envoy:distroless-v1.33.2}

CONFIG=${CONFIG:-config.yaml}  # config_loadonly.yaml for the load-only baseline
sudo mkdir -p /etc/epp /etc/envoy
sudo cp "$CONFIG" /etc/epp/config.yaml
ENDPOINTS=${ENDPOINTS:-endpoints.yaml}  # endpoints_one.yaml to start with replica 0 only
sudo cp "$ENDPOINTS" /etc/epp/endpoints.yaml
sudo cp envoy.yaml /etc/envoy/envoy.yaml

docker rm -f epp envoy >/dev/null 2>&1 || true

docker run -d --name epp --network host \
    -v /etc/epp:/etc/epp:ro \
    "$EPP_IMAGE" \
    --config-file=/etc/epp/config.yaml \
    --pool-name=file-discovery \
    --pool-namespace=default \
    --grpc-port=9002 \
    --grpc-health-port=9003 \
    --metrics-port=9090 \
    --secure-serving=false \
    --health-checking=true \
    --v=2

# The guide uses --concurrency 8 for a 16-core host; these machines have 4.
docker run -d --name envoy --network host \
    -v /etc/envoy/envoy.yaml:/etc/envoy/envoy.yaml:ro \
    "$ENVOY_IMAGE" \
    --service-node envoy-proxy \
    --log-level warn \
    --concurrency 2 \
    --drain-strategy immediate \
    --drain-time-s 60 \
    -c /etc/envoy/envoy.yaml

sleep 5
echo "images (record these with the results):"
docker inspect --format '{{.Config.Image}} {{.Image}}' epp envoy
echo "envoy ready: $(curl -s http://127.0.0.1:19000/ready || echo no)"
echo "envoy -> epp:"
curl -s http://127.0.0.1:19000/clusters | grep '^ext_proc.*health_flags' || true
