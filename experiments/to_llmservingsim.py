"""Convert a Mooncake trace into LLMServingSim's JSONL workload format.

    python3 -m experiments.to_llmservingsim data/mooncake/toolagent_trace.jsonl \
        out.jsonl --limit 200 --max-prompt-tokens 8000

LLMServingSim reads one request per line with `input_toks`, `output_toks`,
`arrival_time_ns` and, for prefix caching to apply, `input_tok_ids`
(llmservingsim.ai/docs/workloads/jsonl-format). Mooncake releases no tokens,
only one hash id per 512-token block, with the property that two requests
share a hash id exactly when they share the prompt up to that block.

So each hash id is expanded into 512 made-up token ids that depend only on
the hash id. Requests that share hash ids then share token ids, and nothing
else does, which preserves exactly the prefix structure the trace records.
The last block is cut to the request's real `input_length`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

BLOCK = 512
VOCAB = 128_000  # roughly Llama 3's vocabulary size; ids stay in range


def block_tokens(hash_id: int, n: int = BLOCK) -> list[int]:
    """The same `n` token ids for the same hash id, in every process."""
    rng = random.Random(hash_id * 1_000_003 + 17)
    return [rng.randrange(1, VOCAB) for _ in range(n)]


def convert(lines: Iterable[str], *, limit: int | None = None,
            max_prompt_tokens: int | None = None,
            time_scale: float = 1.0) -> Iterator[dict[str, object]]:
    kept = 0
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        n_in = int(row["input_length"])
        if max_prompt_tokens is not None and n_in > max_prompt_tokens:
            continue
        ids: list[int] = []
        for h in row["hash_ids"]:
            ids.extend(block_tokens(int(h)))
        ids = ids[:n_in]
        if len(ids) < n_in:  # trace lists fewer blocks than tokens: pad uniquely
            ids.extend(block_tokens(-(kept + 1), n_in - len(ids)))
        yield {
            "input_toks": n_in,
            "output_toks": int(row["output_length"]),
            "arrival_time_ns": int(float(row["timestamp"]) * 1e6 * time_scale),
            "input_tok_ids": ids,
        }
        kept += 1
        if limit is not None and kept >= limit:
            return


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--max-prompt-tokens", type=int)
    p.add_argument("--time-scale", type=float, default=1.0)
    a = p.parse_args(argv)
    with a.src.open() as f, a.dst.open("w") as out:
        n = 0
        for req in convert(f, limit=a.limit, max_prompt_tokens=a.max_prompt_tokens,
                           time_scale=a.time_scale):
            out.write(json.dumps(req) + "\n")
            n += 1
    print(f"wrote {n} requests to {a.dst}")


if __name__ == "__main__":
    main()
