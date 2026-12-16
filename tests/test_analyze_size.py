"""analyze_boot size: the CPU side of a start by machine size, from synthetic
cold-start breakdown files (g6e.xlarge from the existing folders, larger types
from results/size/<type>/)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments import analyze_boot as ab
from experiments.analyze_coldstart import cut

CMD = ["vllm", "serve", "Qwen/Qwen3.5-9B", "--port", "8000", "--max-model-len", "32768"]


def start_log(api: float, config: float, engine: float, cuda: float, *, weights: float = 10.0,
              download: float = 0.0, engine_line: bool = True) -> tuple[list[tuple[float, str]],
                                                                         float]:
    """A vLLM log with the lines the stages are cut at; returns it and ready_s."""
    t = api
    log = [(t, "(APIServer pid=1) INFO [startup.py:38] banner")]
    t += config
    log.append((t, "(APIServer pid=1) INFO [numa_utils.py:575] Automatic NUMA binding"))
    t += engine
    if engine_line:
        log.append((t, "(EngineCore pid=2) INFO [core.py:153] Initializing a V1 LLM engine "
                       "(v0.34.0) with config: model='Qwen/Qwen3.5-9B'"))
    t += cuda
    log.append((t, "(EngineCore pid=2) INFO [model_runner.py:412] Loading model from scratch..."))
    if download:
        log.append((t + 1, f"INFO Time spent downloading weights for Qwen/Qwen3.5-9B: "
                           f"{download} seconds"))
    t += weights
    log.append((t, "INFO [model_runner.py:441] Model loading took 17.57 GiB memory"))
    t += 13.0
    log.append((t, "INFO [gpu_worker.py:795] Available KV cache memory: 24.72 GiB"))
    t += 8.0
    log.append((t, "INFO [model_runner.py:1216] Graph capturing finished in 7 secs"))
    return log, t + 3.0


def write(folder: Path, stem: str, api: float, config: float, engine: float, cuda: float,
          download: float = 0.0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    log, ready = start_log(api, config, engine, cuda, download=download)
    (folder / f"{stem}.json").write_text(json.dumps(
        {"command": CMD, "ready_s": ready, "first_token_s": ready + 0.5,
         "log": [list(x) for x in log]}))


@pytest.fixture
def tree(tmp_path: Path) -> tuple[Path, list[Path]]:
    cs2, cs3, size = tmp_path / "coldstart2", tmp_path / "coldstart3", tmp_path / "size"
    # 4 vCPUs: the existing runs
    write(cs2 / "gpu0" / "breakdown", "stock_cold_1", 20, 26, 7, 3)  # 56 s CPU side
    write(cs2 / "gpu1" / "breakdown", "stock_cold_2", 22, 28, 7, 3)  # 60 s
    write(cs2 / "gpu0" / "breakdown", "shipped_cold_1", 20, 15, 7, 3)
    write(cs2 / "gpu0" / "breakdown", "plan_apply_1", 8, 10, 7, 3)  # not run on the others
    write(cs2 / "gpu1" / "breakdown", "shipped_cold_nvme_1", 21, 12, 7, 3, download=98.8)
    write(cs3 / "gpu0" / "breakdown3", "best_1", 20, 13, 7, 3)
    (cs3 / "gpu0" / "breakdown3" / "best_1.prefetch.json").write_text('{"seconds": 9.0}')
    write(cs3 / "gpu0" / "breakdown3", "filelist_probe", 20, 8, 6, 3)
    # 8 and 16 vCPUs
    big2, big4 = size / "g6e.2xlarge" / "breakdown", size / "g6e.4xlarge" / "breakdown"
    write(big2, "stock_cold_1", 12, 20, 4, 2)  # 38 s
    write(big2, "best_1", 12, 8, 4, 2)  # 26 s
    (big2 / "best_1.prefetch.json").write_text('{"seconds": 9.0}')
    (big2 / "machine.txt").write_text("NVIDIA L40S\n")
    (big2 / "disk_read.jsonl").write_text('{"disk": "ebs"}\n')
    write(big4, "stock_cold_1", 8, 16, 3, 2)  # 29 s
    write(big4, "stock_cold_2", 8, 18, 3, 2)  # 31 s
    write(big4, "best_textonly_1", 8, 6, 3, 2)  # only on 16 vCPUs
    (big4 / "unfinished_1.json").write_text('{"ready_s": null, "log": []}')
    # Not starts to compare: the timed launch (disk still filling) and a set-aside attempt.
    write(size / "g6e.2xlarge", "size_g6e_2xlarge", 40, 60, 10, 5)
    write(size / "failed" / "g6e.4xlarge.0130" / "breakdown", "stock_cold_1", 9, 9, 9, 9)
    return size, [cs2, cs3]


def test_the_cpu_side_is_cut_into_four_steps_that_add_up_to_the_first_three_stages() -> None:
    log, ready = start_log(20.5, 12.8, 7.1, 3.5)
    steps = ab.cpu_steps(log)
    assert steps == pytest.approx([20.5, 12.8, 7.1, 3.5])
    assert sum(steps) == pytest.approx(sum(cut(log, ready)[:3]))
    # No engine line: its imports count 0 s and the time goes to the next step.
    log, ready = start_log(20.5, 12.8, 7.1, 3.5, engine_line=False)
    assert ab.cpu_steps(log) == pytest.approx([20.5, 12.8, 0.0, 10.6])


def test_starts_are_read_by_instance_type(tree: tuple[Path, list[Path]]) -> None:
    size, baseline = tree
    by = ab.load_size(size, baseline)
    assert sorted(by) == ["g6e.2xlarge", "g6e.4xlarge", "g6e.xlarge"]
    assert sorted(s.condition for s in by["g6e.xlarge"]) == [
        "best", "filelist_probe", "plan_apply", "shipped_cold", "shipped_cold_nvme",
        "stock_cold", "stock_cold"]
    assert sorted(s.condition for s in by["g6e.2xlarge"]) == ["best", "stock_cold"]
    assert sorted(s.condition for s in by["g6e.4xlarge"]) == [
        "best_textonly", "stock_cold", "stock_cold"]
    (dl,) = [s for s in by["g6e.xlarge"] if s.download_s > 0]
    assert dl.condition == "shipped_cold_nvme" and dl.download_s == 98.8


def test_the_summary_compares_the_cpu_side_by_vcpu_count(tree: tuple[Path, list[Path]]) -> None:
    size, baseline = tree
    text = ab.size_summary(size, baseline)
    head = "| condition | what it is | 4 vCPUs (g6e.xlarge) | 8 vCPUs (g6e.2xlarge) | " \
           "16 vCPUs (g6e.4xlarge) |"
    cpu = text.partition("## CPU side")[2].partition("## Launch")[0]
    assert head in cpu
    assert "| `stock_cold` | Stock vLLM (page cache emptied) | 58.0 ± 2.8 (2) | 38.0 (1) | " \
           "30.0 ± 1.4 (2) |" in cpu
    assert "| `shipped_cold` | Shipped compile caches (page cache emptied) | 45.0 (1) | - | - |" \
        in cpu
    assert "| `best` | Shipped caches, model on NVMe read in the background (page cache " \
           "emptied; `cpufix` runs) | 43.0 (1) | 26.0 (1) | - |" in cpu
    assert "| `best_textonly` | + text-only (--language-model-only) (page cache emptied) | - | " \
           "- | 19.0 (1) |" in cpu
    # Conditions run on 4 vCPUs only stay out; so do downloads and the probe.
    assert "plan_apply" not in text and "| `shipped_cold_nvme`" not in text
    assert cpu.index("`stock_cold`") < cpu.index("`shipped_cold`") < cpu.index("`best`") \
        < cpu.index("`best_textonly`")
    ready = text.partition("## Launch until /health answers")[2].partition("## Each step")[0]
    # 56 + 10 + 13 + 8 + 3 = 90 and 94 s on 4 vCPUs
    assert "| `stock_cold` | Stock vLLM (page cache emptied) | 92.0 ± 2.8 (2) |" in ready
    steps = text.partition("## Each step")[2]
    assert "| `stock_cold` | 16 | g6e.4xlarge | 2 | 8.0 | 17.0 | 3.0 | 2.0 | 30.0 ± 1.4 | " \
           "10.0 | 13.0 | 8.0 | 3.0 | 64.0 ± 1.4 |" in steps
    assert f"- g6e.2xlarge (8 vCPUs): 2 starts: {size / 'g6e.2xlarge' / 'breakdown'} (2)." \
        in text
    assert "Left out: 1 start of conditions not run on the other sizes." in text
    assert "shipped_cold_nvme_1.json` downloaded the weights (98.8 s" in text
    assert "filelist_probe.json`, the start used to list the files a start reads." in text
    assert "No starts on other machine sizes" not in text


def test_without_size_runs_the_tables_show_the_existing_machine(
        tree: tuple[Path, list[Path]], tmp_path: Path) -> None:
    _, baseline = tree
    text = ab.size_summary(tmp_path / "nothing", baseline)
    assert "No starts on other machine sizes" in text
    assert "| condition | what it is | 4 vCPUs (g6e.xlarge) |\n" in text
    assert "| `stock_cold` | Stock vLLM (page cache emptied) | 58.0 ± 2.8 (2) |" in text


def test_main_writes_the_size_summary_only_when_asked(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ab, "SIZE", tmp_path / "size")
    monkeypatch.setattr(ab, "size_summary", lambda: "size table\n")
    ab.main(["size"])
    assert (tmp_path / "size" / "summary.md").read_text() == "size table\n"
    with pytest.raises(SystemExit):
        ab.main(["sizes"])
