# llm-d in front of two vLLM replicas, without Kubernetes

`config.yaml` and `envoy.yaml` are copied unchanged from llm-d's official
guide (github.com/llm-d/llm-d, guides/no-kubernetes-deployment, read
2026-11-21). `endpoints.yaml` and `start_router.sh` are this project's.

Layout: vLLM runs natively on each GPU machine on port 8000. The llm-d
endpoint picker (EPP) and Envoy run as containers on replica 0. Clients send
OpenAI-style requests to Envoy on port 8081; Envoy asks the EPP which replica
to use and forwards the request there.

The scheduling profile in `config.yaml` is llm-d's weighted mix:
prefix-cache-scorer 3, queue-scorer 2, kv-cache-utilization-scorer 2,
no-hit-lru-scorer 2, combined by max-score-picker.

    ./start_router.sh          # on replica 0, from this directory
    curl -s localhost:8081/v1/completions -H 'Content-Type: application/json' \
      -d '{"model":"Qwen/Qwen3.5-9B","prompt":"Hello","max_tokens":8}'

## Versions used on 2026-11-21

- vLLM 0.34.0 (native, Python 3.12), model Qwen/Qwen3.5-9B, `--max-model-len 32768`
- GPU machines: 2x AWS g6e.xlarge (one NVIDIA L40S, 46 GB, each), us-east-1b
- EPP image `ghcr.io/llm-d/llm-d-router-endpoint-picker:main`
  sha256:25b6aa75963360c6d975bddbebb197e527ce46c77afa5b6b69a7fa23596826f4
- Envoy image `docker.io/envoyproxy/envoy:distroless-v1.33.2`
  sha256:85500e28ed088ec39ff0adc1be3d358a8ad062926aaa62c36b28bde00919e4e8
