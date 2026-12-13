"""The cold-start timing tool: log parsing, and one real launch of a fake server."""

from __future__ import annotations

import socket
import sys

from experiments.coldstart import Timing, measure, parse, stages

SAMPLE = [
    (0.8, "INFO api_server.py: vLLM API server version 0.31.0"),
    (2.1, "INFO core.py: Initializing a V1 LLM engine (v0.31.0) with config: ..."),
    (3.0, "INFO loader.py: Starting to load model meta-llama/Llama-3.1-8B-Instruct..."),
    (9.4, "INFO loader.py: Loading weights took 6.31 seconds"),
    (9.5, "INFO gpu_model_runner.py: Model loading took 14.99 GiB and 6.52 seconds"),
    (11.0, "INFO kv_cache_utils.py: GPU KV cache size: 46,512 tokens"),
    (19.2, "INFO gpu_model_runner.py: Graph capturing finished in 8 secs, took 0.51 GiB"),
    (19.6, "INFO core.py: init engine (profile, create kv cache, warmup model) took 10.05 seconds"),
    (21.3, "INFO:     Application startup complete."),
]


def test_parse_finds_markers_and_reported_durations() -> None:
    markers, reported = parse(SAMPLE)
    assert markers["api_server_started"] == 0.8
    assert markers["weights_load_started"] == 3.0
    assert markers["weights_loaded"] == 9.4  # first match wins, not the 9.5 line
    assert markers["kv_cache_sized"] == 11.0
    assert markers["graph_capture_done"] == 19.2
    assert markers["http_ready"] == 21.3
    secs = [s for _, _, s in reported]
    assert secs == [6.31, 6.52, 8.0, 10.05]
    assert reported[1][1].endswith("Model loading took 14.99 GiB and")
    assert parse([]) == ({}, [])


def test_stages_are_gaps_between_observed_events_in_time_order() -> None:
    t = Timing(command=["x"], ready_s=21.5, first_token_s=22.0,
               markers={"weights_loaded": 9.4, "api_server_started": 0.8})
    got = stages(t)
    assert [name for name, _ in got] == [
        "launch -> api_server_started", "api_server_started -> weights_loaded",
        "weights_loaded -> health_ok", "health_ok -> first_token"]
    assert [round(s, 2) for _, s in got] == [0.8, 8.6, 12.1, 0.5]
    assert abs(sum(s for _, s in got) - 22.0) < 1e-9  # the gaps add up to the total
    assert stages(Timing(command=["x"])) == []


def test_measure_times_a_real_child_process() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    fake = ("echo 'Starting to load model fake'; sleep 0.4; "
            "echo 'Loading weights took 0.40 seconds'; "
            f"exec {sys.executable} -m router.mock_backend --port {port}")
    t = measure(["sh", "-c", fake], f"http://127.0.0.1:{port}", "mock-model", timeout_s=30)
    assert t.ready_s is not None and t.first_token_s is not None
    assert 0.4 <= t.markers["weights_loaded"] < t.ready_s < t.first_token_s
    assert t.markers["weights_load_started"] < 0.4
    assert t.first_request_s is not None and 0 < t.first_request_s < 5
    # The line is printed 0.4 s in; how soon it is seen depends on how busy the machine is.
    assert any(0.4 <= a < 1.5 and w == "Loading weights took" and s == 0.4
               for a, w, s in t.reported)
    assert t.exit_code is not None  # the child was stopped


def test_measure_reports_a_server_that_dies() -> None:
    t = measure(["sh", "-c", "echo boom; exit 3"], "http://127.0.0.1:9", "m", timeout_s=10)
    assert t.ready_s is None and t.first_token_s is None and t.exit_code == 3
    assert [line for _, line in t.log] == ["boom"]
