# llm-d on two real GPUs, run 1 (2026-11-22, about 00:05 ET)

Setup: 2x g6e.xlarge (one L40S each), vLLM 0.34.0, Qwen/Qwen3.5-9B,
`--max-model-len 32768`; llm-d EPP + Envoy on replica 0 with the guide's
default profile (prefix 3, queue 2, kv-util 2, no-hit-lru 2). Versions and
image digests are in experiments/llmd/README.md.

Workload: `experiments/loadgen.py --n 240 --rate 2 --sharing 0.5
--prompt-words 3000 --max-tokens 16 --seed 1`, sent to Envoy on port 8081.
Both replicas had just started; one 5-token test request preceded the run.

Client side (first 10% of requests excluded): 216 of 216 succeeded,
TTFT p50 0.209 s, p99 0.429 s, mean 0.233 s.
The load generator's own `hit_rate` printed 0.0. That is not a measurement:
vLLM did not return per-request cached-token counts, so the field stayed 0.

Per replica, from vLLM's /metrics after the run (includes the test request):

| replica | requests | prompt tokens queried | tokens served from cache | share |
|---|---|---|---|---|
| 172.31.82.116 | 130 | 387,710 | 115,200 | 29.7% |
| 172.31.90.179 | 111 | 333,625 | 95,616 | 28.7% |
| both | 241 | 721,335 | 210,816 | 29.2% |

Notes: prompts came out at about 2,993 tokens each. This model caches in
576-token blocks (vLLM log: "Setting attention block size to 576 tokens"),
so only 2 full blocks (1,152 tokens) of each 1,500-token shared prefix can be
reused, a ceiling of about 38%. The hits are 366 blocks, i.e. 183 of 240
requests found both blocks.

No baseline has been run on these machines yet, so this does not show whether
llm-d's cache-aware scoring helped compared with load-only routing.
