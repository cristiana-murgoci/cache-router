"""Log what vLLM's scheduler puts into every engine step.

Used once on the testbed to check the simulator's step model against the real
scheduler: copy this file to the replica's home directory and start vLLM with
    EXTRA_ENV="PYTHONPATH=$HOME" ./start_vllm.sh --scheduler-cls sched_trace.TracingScheduler
Lines of ~/sched_trace.jsonl, each with the time on the machine's monotonic clock
("t", the clock engine_probe.py stamps its requests with) and the wall clock ("w"):
  {"add": id, "prompt": n}   a request reached the scheduler
  {"req": {...}, ...}        one step was planned: how many requests were running and
                             waiting, and for every request in the step [tokens
                             scheduled, tokens computed once the step is done, prompt
                             tokens]
  {"out": n}                 the results of a step with n tokens came back
Scheduling itself is unchanged.
"""
import json
import os
import time
from typing import Any

from vllm.v1.core.sched.async_scheduler import (  # type: ignore[import-not-found]
    AsyncScheduler,  # vLLM is installed on the testbed machines only
)

_OUT = open(os.path.expanduser("~/sched_trace.jsonl"), "a", buffering=1)


def _log(row: dict[str, Any]) -> None:
    _OUT.write(json.dumps({"t": time.perf_counter(), "w": time.time(), **row}) + "\n")


class TracingScheduler(AsyncScheduler):  # type: ignore[misc]
    def add_request(self, request: Any) -> Any:
        _log({"add": request.request_id, "prompt": request.num_prompt_tokens})
        return super().add_request(request)

    def update_from_output(self, scheduler_output: Any, model_runner_output: Any) -> Any:
        result = super().update_from_output(scheduler_output, model_runner_output)
        _log({"out": scheduler_output.total_num_scheduled_tokens})
        return result

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        out = super().schedule(*args, **kwargs)
        if out.num_scheduled_tokens:
            running, waiting = self.get_request_counts()
            row = {}
            for rid, n in out.num_scheduled_tokens.items():
                r = self.requests.get(rid)
                row[rid] = [n] if r is None else [n, r.num_computed_tokens, r.num_prompt_tokens]
            _log({"running": running, "waiting": waiting, "req": row})
        return out
