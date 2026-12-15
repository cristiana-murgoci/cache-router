"""analyze_boot: boot times count from the request EC2 accepted, not from refused ones;
runs on other GPUs, side experiments and probes are kept apart."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.analyze_boot import (boot_table, load_boots, load_ports, port_section,
                                      retry_note, summary)

CMD = ["vllm", "serve", "Qwen/Qwen3.5-9B", "--port", "8000", "--max-model-len", "4096",
       "--max-num-seqs", "16"]


def write_ec2(folder: Path, name: str, call: float, ok: float | None, **extra: object) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    ec2: dict[str, object] = {"name": name, "start_call_epoch": call, "running_epoch": 1010.0,
                              "ssh_epoch": 1050.0, **extra}
    if ok is not None:
        ec2["start_ok_epoch"] = ok
    (folder / f"{name}.ec2.json").write_text(json.dumps(ec2))


def write_run(folder: Path, stem: str, ready: float | None = 40.0, token: float | None = 41.0,
              log: list[tuple[float, str]] | None = None, command: list[str] | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    run = {"launched_epoch": 1060.0, "ready_s": ready, "first_token_s": token,
           "log": [list(x) for x in log or []], "command": command or CMD}
    (folder / f"{stem}.json").write_text(json.dumps(run))


def write_boot(folder: Path, name: str, call: float, ok: float | None, **extra: object) -> None:
    write_ec2(folder, name, call, ok, **extra)
    write_run(folder, name)


def test_refused_requests_are_kept_out_of_the_boot_times(tmp_path: Path) -> None:
    write_boot(tmp_path, "ami_lazy_1", call=850.0, ok=1000.0)  # 150 s of refusals first
    (boot,) = load_boots(tmp_path)
    assert boot.accept_wait == 150.0
    assert (boot.to_running, boot.to_ssh, boot.to_launch) == (10.0, 50.0, 60.0)
    assert (boot.to_ready, boot.to_token) == (100.0, 101.0)
    assert "AWS accept wait" in boot_table([boot])


def test_older_records_without_the_accepted_time_count_from_the_first_request(tmp_path: Path) -> None:
    write_boot(tmp_path, "stock_ebs_1", call=1000.0, ok=None)
    (boot,) = load_boots(tmp_path)
    assert boot.accept_wait == 0.0 and boot.to_ready == 100.0


def test_other_gpus_stay_out_of_the_table_and_side_experiments_come_last(tmp_path: Path) -> None:
    write_boot(tmp_path, "best_ebsfast_1", call=998.0, ok=1000.0, start_tries=1, disk_mbps=750)
    write_boot(tmp_path, "stock_ebs_1", call=998.5, ok=1000.0, start_tries=1, disk_mbps=125)
    write_boot(tmp_path, "ami_lazy_1", call=850.0, ok=1000.0, start_tries=5)
    write_boot(tmp_path, "port_g6", call=900.0, ok=1000.0, start_tries=3, instance_type="g6.xlarge")

    boots = load_boots(tmp_path)
    assert sorted(b.name for b in boots) == ["ami_lazy_1", "best_ebsfast_1", "stock_ebs_1"]
    rows = [r for r in boot_table(boots).splitlines() if r.startswith("| `")]
    assert [r.split("`")[1] for r in rows] == ["stock_ebs", "ami_lazy", "best_ebsfast"]
    assert "Side experiment" in rows[2] and "| 750 |" in rows[2] and "| 125 |" in rows[0]

    note = retry_note(load_boots(tmp_path, include_ports=True))
    assert "- `ami_lazy_1`: 5 requests, 150.0 s from the first" in note
    assert "- `port_g6` (other GPUs, not in the boot table): 3 requests, 100.0 s" in note
    assert "Every other run (2) was accepted at the first request; its accept wait (1.5 to 2.0 s)" in note


def test_other_gpus_compare_vllm_init_with_and_without_the_l40s_caches(tmp_path: Path) -> None:
    boots, failed = tmp_path / "boot_gpu", tmp_path / "boot_gpu" / "failed_14dec"

    def vllm_log(weights: float, init: float) -> list[tuple[float, str]]:
        return [(100.0, f"(EngineCore pid=1) INFO [default_loader.py:543] Loading weights took {weights} seconds"),
                (130.0, "(EngineCore pid=1) INFO [core.py:458] init engine (profile, create kv cache, "
                        f"warmup model) took {init} s")]

    write_ec2(boots, "port_g6", call=1000.0, ok=1001.0, instance_type="g6.xlarge")
    write_run(boots, "port_g6", ready=332.2, token=332.3, log=vllm_log(177.44, 32.93))
    write_run(boots, "port_g6_stock", ready=383.8, token=383.9, log=vllm_log(142.74, 177.96))
    (boots / "port_g6.rebuilt.txt").write_text(
        "/home/ubuntu/.triton/cache/AAA/k.cubin\n/home/ubuntu/.triton/cache/AAA/k.json\n"
        "/home/ubuntu/.triton/cache/BBB/j.cubin\n/home/ubuntu/.cache/flashinfer/0.7.3/86/x.so\n\n")
    # The first A10G attempt: the start is kept as NAME.failed.json, no stock start, no file list.
    write_ec2(failed, "port_g5", call=1000.0, ok=1001.0, instance_type="g5.xlarge")
    write_run(failed, "port_g5.failed", ready=None, token=None, command=CMD[:-2], log=[
        (50.0, "(EngineCore pid=2) INFO [default_loader.py:543] Loading weights took 2539.17 seconds"),
        (60.0, "(EngineCore pid=2) ERROR [core.py:1757]     raise ValueError("),
        (60.1, "(EngineCore pid=2) ERROR [core.py:1757] ValueError: max_num_seqs (256) exceeds "
               "available Mamba cache blocks (72). Each decode sequence requires one block")])

    l4, a10g = load_ports((boots, failed))
    assert (l4.name, l4.gpu) == ("port_g6", "L4 (g6.xlarge)")
    assert l4.shipped is not None and l4.cleared is not None
    assert (l4.shipped.init_engine_s, l4.cleared.init_engine_s) == (32.93, 177.96)
    assert (l4.shipped.weights_s, l4.cleared.weights_s) == (177.44, 142.74)
    assert l4.rebuilt == {"~/.triton/cache": 3, "~/.cache/flashinfer": 1} and l4.triton_entries == 2
    assert (a10g.name, a10g.gpu) == ("failed_14dec/port_g5", "A10G (g5.xlarge)")
    assert a10g.shipped is not None and not a10g.shipped.healthy and a10g.shipped.init_engine_s is None
    assert a10g.shipped.error == "ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (72)"
    assert a10g.cleared is None and a10g.rebuilt is None

    text = port_section([l4, a10g])
    assert "| L4 (g6.xlarge) | `port_g6` | yes / yes | 32.9 / 178.0 | 177.4 / 142.7 | 332.2 / 383.8 |" in text
    assert "| A10G (g5.xlarge) | `failed_14dec/port_g5` | no / - | - / - | 2539.2 / - | - / - |" in text
    assert "~/.cache/flashinfer 1, ~/.triton/cache 3 (2 Triton cache entries)" in text
    assert "vLLM options of both starts: `--max-model-len 4096 --max-num-seqs 16`" in text
    assert "`port_g5.failed.json` failed with `ValueError: max_num_seqs (256)" in text
    assert "not recorded" in text


def test_the_summary_names_other_models_and_leaves_out_the_probe(tmp_path: Path) -> None:
    boots, cold = tmp_path / "boot_gpu", tmp_path / "coldstart3"
    write_boot(boots, "stock_ebs_1", call=1000.0, ok=1001.0, disk_mbps=125)
    write_boot(boots, "port_g6", call=1000.0, ok=1001.0, instance_type="g6.xlarge")
    (boots / "best_fresh_1.download.json").write_text(json.dumps({"seconds": 100.0, "bytes": 2e10}))
    bd = cold / "gpu0" / "breakdown3"
    anchors = [(10.0, "[startup.py] banner"), (20.0, "[numa_utils.py] spawn"),
               (30.0, "Starting to load model")]
    write_run(bd, "best_1", ready=78.0, log=anchors)
    (bd / "best_1.prefetch.json").write_text(json.dumps({"seconds": 50.0}))  # a helper, skipped
    q8 = ["vllm", "serve", "Qwen/Qwen3-8B", "--port", "8000", "--max-model-len", "32768"]
    write_run(bd, "qwen3-8b_native_warm_1", ready=34.6, command=q8)
    write_run(bd, "qwen3-8b_stock_cold_1", ready=209.0, command=q8)
    write_run(bd, "filelist_probe", ready=104.0)

    text = summary(boots, boots / "failed_14dec", cold)
    table_part, _, rest = text.partition("## Runs with retries")
    assert "port_g6" not in table_part
    assert "| Stopped machine, stock, EBS | `stock_ebs` | 1 | 49.0 | 99.0 | 100.0 |" in text
    assert "| Fast Snapshot Restore | `ami_fsr` | 0 | - | - | - |" in text
    assert "- `best_fresh`: 1 download of 20.00 GB in 100.0 s, 200.0 MB/s." in text
    assert "| `best` | Shipped caches, model on NVMe read in the background | 1 |" in text
    assert "| 30.0 | 78.0 |" in text  # CPU side until the weights load, then the total
    models = text.partition("## Other models")[2]
    stock = models.index("Qwen/Qwen3-8B (max len 32768): no compile caches, page cache dropped")
    warm = models.index("Qwen/Qwen3-8B (max len 32768): own compile caches, files in memory")
    assert stock < warm and "| `filelist_probe`" not in models
    assert "Left out of both tables: `filelist_probe`, 1 start, the start used to list" in models
    assert "## Other GPUs" in rest
