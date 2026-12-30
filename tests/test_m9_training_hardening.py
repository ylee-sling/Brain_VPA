# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Training-infrastructure hardening before GPU training: resume, validation, the
bounded-memory data path, calibration loading and device safety.

Resume is checked against the uninterrupted run, bit for bit, through the command line
(every logged loss, gradient norm and validation metric, every weight, the EMA target, the
VICReg queue, the latent-scale EMA and the random streams). The data path is checked for
identical batches in RAM, through the memory-mapped cache, in forked and in spawned
workers, and for keeping frames out of anonymous memory. Calibration is checked to mean
the same thing to ``brain-vpa-run``, ``brain-vpa-eval`` and ``brain-vpa-collect``. Device
safety is checked without a GPU: the losses run on fake tensors on a non-CPU device,
where any CPU tensor mixed into the graph raises as it would on a GPU.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import itertools
import json
import math
import os
import pickle
import shutil
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from brain_vpa.app import collect_dagger, run_brain_vpa, run_eval
from brain_vpa.app.calibration import load_calibration
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.eval import runner as eval_runner
from brain_vpa.eval.dagger import DaggerConfig, collect
from brain_vpa.eval.missions import MissionConfig
from brain_vpa.eval.runner import EvalConfig, run_paired
from brain_vpa.models import ModelConfig
from brain_vpa.training import calibrate, train_stage1_jepa, train_stage2_flow
from brain_vpa.training.common import (
    OptimConfig,
    Stage1Config,
    Stage2Config,
    base_parser,
    fit,
    load_config,
    open_training_data,
)
from brain_vpa.training.data import (
    DTYPES,
    OPTIONAL,
    REQUIRED,
    Batch,
    Episode,
    EpisodeSet,
    load_episodes,
    synthetic_episodes,
    write_synthetic_dataset,
)
from brain_vpa.training.loader import (
    TRAIN_STREAM,
    CachedSource,
    MemorySource,
    StepBatches,
    batch_loader,
    split_names,
)
from brain_vpa.training.shards import ShardCache, default_cache_dir
from brain_vpa.training.vicreg import LatentQueue, VicRegConfig
from brain_vpa.verification.report import build_report
from brain_vpa.verification.source_scan import host_reads_without_cpu, scan_device_path


# ===========================================================================
# Helpers
# ===========================================================================
def _same_batch(a: Batch, b: Batch) -> bool:
    for name in a.__dataclass_fields__:
        x, y = getattr(a, name), getattr(b, name)
        if (x is None) != (y is None):
            return False
        if x is not None and not (x.dtype == y.dtype and torch.equal(x, y)):
            return False
    return True


def _run(main: Callable[[Sequence[str] | None], int], *args: str) -> None:
    assert main(list(args)) == 0


def _logged(path: Path) -> dict[Any, dict[str, Any]]:
    """Training lines by step, validation lines by ``("val", step)`` (wall time dropped)."""
    out: dict[Any, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        record.pop("wall_time", None)
        if "total" in record:
            out[record["step"]] = record
        elif "val_total" in record:
            out[("val", record["step"])] = record
    return out


def _same_weights(a: Path, b: Path) -> bool:
    x = torch.load(a, map_location="cpu", weights_only=True)
    y = torch.load(b, map_location="cpu", weights_only=True)
    return x["state"].keys() == y["state"].keys() and all(
        torch.equal(x["state"][k], y["state"][k]) for k in x["state"]
    )


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


# ===========================================================================
# Bounded-memory data path
# ===========================================================================
def test_shard_cache_mirrors_load_episodes_and_syncs_incrementally(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    write_synthetic_dataset(data, spec, n_episodes=3, length=24, seed=1)
    cache = ShardCache(default_cache_dir(data)).sync(data, spec)
    assert cache.names == tuple(sorted(p.name for p in data.glob("*.npz")))
    for reference, mapped in zip(load_episodes(data), cache.episodes(), strict=True):
        for name in (*REQUIRED, *OPTIONAL):
            x, y = getattr(reference, name), getattr(mapped, name)
            assert (x is None) == (y is None)
            if x is not None:
                assert np.array_equal(x, y) and y.dtype == DTYPES[name]
        assert isinstance(mapped.views, np.memmap) and not mapped.views.flags.writeable
    assert len(load_episodes(data)) == 3  # the hidden cache directory is not data
    # A new shard is appended; nothing already cached is rewritten.
    views = cache.root / "views.bin"
    before = views.stat().st_size
    extra = synthetic_episodes(spec, n_episodes=1, length=24, seed=9)[0]
    extra.save(data / "episode-000010.npz")
    cache = ShardCache(cache.root).sync(data, spec)
    assert len(cache.names) == 4 and views.stat().st_size == before + extra.views.nbytes
    assert np.array_equal(cache.episodes(["episode-000010.npz"])[0].views, extra.views)
    # Bytes past the manifest (an interrupted append) are trimmed by the next sync.
    with views.open("ab") as handle:
        handle.write(b"\x07" * 1234)
    cache = ShardCache(cache.root).sync(data, spec)
    assert views.stat().st_size == before + extra.views.nbytes
    # A rewritten shard rebuilds the cache, and so does a removed one.
    changed = synthetic_episodes(spec, n_episodes=1, length=24, seed=5)[0]
    target = data / "episode-000000.npz"
    stat = target.stat()
    changed.save(target)
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    cache = ShardCache(cache.root).sync(data, spec)
    assert np.array_equal(cache.episodes([target.name])[0].views, changed.views)
    (data / "episode-000001.npz").unlink()
    cache = ShardCache(cache.root).sync(data, spec)
    assert cache.names == ("episode-000000.npz", "episode-000002.npz", "episode-000010.npz")
    # A foreign manifest is not trusted.
    (cache.root / "manifest.json").write_text('{"format": "something else"}')
    assert ShardCache(cache.root).names == ()
    assert len(ShardCache(cache.root).sync(data, spec).names) == 3
    with pytest.raises(FileNotFoundError):
        ShardCache(tmp_path / "cache").sync(tmp_path / "empty", spec)
    with pytest.raises(KeyError):
        cache.episodes(["episode-999999.npz"])


def test_episode_loading_casts_to_the_canonical_dtypes(spec: InterfaceSpec, tmp_path: Path) -> None:
    episode = synthetic_episodes(spec, n_episodes=1, length=20, seed=3)[0]
    arrays = {n: getattr(episode, n) for n in (*REQUIRED, *OPTIONAL)}
    np.savez(tmp_path / "wide.npz", **{**arrays, "geometry": arrays["geometry"].astype(np.float64)})
    loaded = Episode.load(tmp_path / "wide.npz")
    assert loaded.geometry is not None and loaded.geometry.dtype == np.float32
    np.savez(tmp_path / "float.npz", **{**arrays, "views": arrays["views"] / 255.0})
    with pytest.raises(ValueError, match="views must be uint8"):  # refused, never wrapped
        Episode.load(tmp_path / "float.npz").check(spec)


def test_batches_are_identical_in_ram_through_the_cache_and_in_workers(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    paths = write_synthetic_dataset(data, spec, n_episodes=3, length=24, seed=2)
    memory = MemorySource(load_episodes(data), [p.name for p in paths])
    cached = CachedSource(ShardCache(default_cache_dir(data)).sync(data, spec))
    options: dict[str, Any] = {"nu": 5, "batch_size": 6, "seed": 11, "stream": TRAIN_STREAM}
    in_ram, mapped = StepBatches(memory, spec, **options), StepBatches(cached, spec, **options)
    for k in (0, 1, 17, 4096):
        assert _same_batch(in_ram[k], mapped[k])
    # Transport form: uint8 frames, normalised on the device to the float form exactly.
    raw = mapped[3]
    assert raw.views.dtype == torch.uint8 and raw.views_goal.dtype == torch.uint8
    assert _same_batch(raw.to(torch.device("cpu")), mapped.episode_set.batch(mapped.picks(3)))
    # The step index decides the batch, not the process that assembles it: two workers
    # from a fork server (the default) and one spawned worker match the calling thread.
    serial = list(batch_loader(mapped, start=5, stop=9))
    served = list(batch_loader(mapped, start=5, stop=9, num_workers=2))
    spawned = list(
        batch_loader(mapped, start=5, stop=7, num_workers=1, multiprocessing_context="spawn")
    )
    assert all(_same_batch(a, b) for a, b in zip(serial, served, strict=True))
    assert all(_same_batch(a, b) for a, b in zip(serial[:2], spawned, strict=True))
    # Workers receive the location of the cache, never the frames.
    assert len(pickle.dumps(mapped)) < 16_384 and len(pickle.dumps(in_ram)) > 1_000_000
    # Negative controls: another seed or another stream draws other samples.
    assert not np.array_equal(
        StepBatches(cached, spec, **{**options, "seed": 12}).picks(0), mapped.picks(0)
    )
    assert not np.array_equal(
        StepBatches(cached, spec, **{**options, "stream": 2}).picks(0), mapped.picks(0)
    )
    if torch.cuda.is_available():  # pragma: no cover - exercised on the GPU box
        pinned = raw.pin_memory()
        assert pinned.views.is_pinned() and _same_batch(pinned, raw)


def test_expert_targets_are_chosen_per_sample(spec: InterfaceSpec) -> None:
    labelled, plain = synthetic_episodes(spec, n_episodes=2, length=24, seed=6)
    plain = Episode(plain.views, plain.state, plain.action, plain.u, plain.c_text, plain.milestone)
    data = EpisodeSet([labelled, plain], spec, nu=5)
    usable = len(labelled) - 16
    batch = data.batch(np.array([2, usable + 2]))  # step 2 of each episode
    assert labelled.expert_action is not None
    assert torch.equal(batch.chunk[0], torch.from_numpy(labelled.expert_action[3:19]))  # K3
    assert torch.equal(batch.chunk[1], torch.from_numpy(plain.action[3:19]))


def _anonymous_mib() -> float | None:
    """Anonymous resident memory [MiB] after returning the allocator's free blocks to the
    kernel (glibc keeps freed blocks of up to 32 MB in its heap, which would hide or fake
    growth); ``None`` off Linux/glibc."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        text = Path("/proc/self/status").read_text()
    except OSError:
        return None
    gc.collect()
    libc.malloc_trim(0)
    text = Path("/proc/self/status").read_text()
    for line in text.splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) / 1024
    return None


def test_memory_mapped_training_data_keeps_frames_out_of_anonymous_memory(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    if _anonymous_mib() is None:
        pytest.skip("needs /proc/self/status and glibc")
    data = tmp_path / "data"
    write_synthetic_dataset(data, spec, n_episodes=8, length=96, seed=3)
    frames_mib = 8 * 96 * spec.n_views * math.prod(spec.obs_shape) / 2**20  # 60 MiB
    cache = ShardCache(default_cache_dir(data)).sync(data, spec)
    base = _anonymous_mib() or 0.0
    batches = StepBatches(CachedSource(cache), spec, nu=5, batch_size=8, seed=0, stream=1)
    for k in range(200):  # about 4800 frame reads: most frames are touched
        batches[k]
    mapped = (_anonymous_mib() or 0.0) - base
    episodes = load_episodes(data)  # negative control: the in-RAM loader holds every frame
    in_ram = (_anonymous_mib() or 0.0) - base - mapped
    assert mapped < 0.25 * frames_mib < 0.75 * frames_mib < in_ram, (mapped, in_ram)
    del episodes


# ===========================================================================
# Resume
# ===========================================================================
STAGE1_YAML = """
optim: {max_steps: 6, save_every: 3, log_every: 1, warmup_steps: 2, batch_size: 8,
        keep_checkpoints: 0}
validation: {every: 2, batches: 2, fraction: 0.3}
synthetic: {n_episodes: 4, length: 24}
vicreg: {mode: queue, queue_batches: 2}
"""


def _config_args(config: Path) -> argparse.Namespace:
    return base_parser("test").parse_args(
        ["--synthetic", "--tiny", "--config", str(config), "--out", "unused"]
    )


def test_stage1_resume_continues_the_interrupted_run_bit_for_bit(tmp_path: Path) -> None:
    config = _write(tmp_path / "stage1.yaml", STAGE1_YAML)
    common = ["--synthetic", "--tiny", "--config", str(config)]
    whole, resumed = tmp_path / "whole", tmp_path / "resumed"
    _run(train_stage1_jepa.main, *common, "--out", str(whole))
    snapshot = whole / "checkpoints" / "stage1-00000003.pt"
    _run(train_stage1_jepa.main, *common, "--out", str(resumed), "--resume", str(snapshot))
    a, b = _logged(whole / "train.jsonl"), _logged(resumed / "train.jsonl")
    assert sorted(b, key=str) == [("val", 3), ("val", 5), 3, 4, 5]
    assert all(b[key] == a[key] for key in b)  # losses, gradient norms, validation metrics
    assert _same_weights(whole / "models.pt", resumed / "models.pt")
    first = torch.load(whole / "stage1.pt", weights_only=True)
    second = torch.load(resumed / "stage1.pt", weights_only=True)
    target = first["target_encoder"]
    assert all(torch.equal(target[k], second["target_encoder"][k]) for k in target)
    assert torch.equal(first["queue"]["data"], second["queue"]["data"])
    assert first["queue"]["head"] == second["queue"]["head"] and first["queue"]["size"] == 16
    assert first["scale_ema"] == second["scale_ema"] and first["best"] == second["best"]
    assert all(torch.equal(first["rng"][k], second["rng"][k]) for k in ("generator", "torch"))
    assert first["rng"]["numpy"] == second["rng"]["numpy"]
    # Negative control: the weights alone (no optimiser, EMA target, queue or random
    # streams) do not continue the run.
    args = _config_args(config)
    cfg: Stage1Config = load_config(Stage1Config, args)
    spec = train_stage1_jepa.resolve_spec(cfg.embodiment)
    data = open_training_data(
        spec,
        args,
        nu=cfg.model.nu,
        optim=cfg.optim,
        synthetic=cfg.synthetic,
        loader=cfg.loader,
        validation=cfg.validation,
        log=lambda _: None,
        train_pairs=cfg.training_pairs(),
        val_pairs=cfg.validation_pairs(),
    )
    partial = train_stage1_jepa.Stage1Trainer(spec, cfg, torch.device("cpu"))
    partial.models.load_checkpoint(torch.load(snapshot, weights_only=True)["models"])
    partial.step_index = 3
    assert float(partial.step(data.train[3])["total"]) != a[3]["total"]


def test_stage2_resume_is_exact_with_workers_and_refuses_foreign_states(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    _run(train_stage1_jepa.main, "--synthetic", "--tiny", "--max-steps", "1", "--batch-size", "8",
         "--out", str(stage1))  # fmt: skip
    config = _write(
        tmp_path / "stage2.yaml",
        """
optim: {max_steps: 6, save_every: 3, log_every: 1, warmup_steps: 2, batch_size: 8}
validation: {every: 2, batches: 2, fraction: 0.3, metric: selector_acc}
synthetic: {n_episodes: 4, length: 24}
scale_batches: 2
""",
    )
    common = ["--synthetic", "--tiny", "--config", str(config)]
    whole, resumed = tmp_path / "whole", tmp_path / "resumed"
    _run(
        train_stage2_flow.main, *common, "--stage1", str(stage1 / "models.pt"), "--out", str(whole)
    )
    _run(train_stage2_flow.main, *common, "--out", str(resumed), "--num-workers", "2",
         "--resume", str(whole / "checkpoints" / "stage2-00000003.pt"))  # fmt: skip
    a, b = _logged(whole / "train.jsonl"), _logged(resumed / "train.jsonl")
    assert sorted(b, key=str) == [("val", 3), ("val", 5), 3, 4, 5]
    assert all(b[key] == a[key] for key in b)
    assert _same_weights(whole / "models.pt", resumed / "models.pt")  # K2 scale included
    accuracy = [r["val_selector_acc"] for k, r in a.items() if isinstance(k, tuple)]
    best = json.loads((whole / "best.json").read_text())
    assert best["metric"] == "selector_acc" and best["value"] == max(accuracy)  # maximised
    # --resume auto on a finished run has nothing to do and changes nothing.
    stamp = (whole / "models.pt").stat().st_mtime_ns
    _run(train_stage2_flow.main, *common, "--out", str(whole), "--resume", "auto")
    assert (whole / "models.pt").stat().st_mtime_ns == stamp
    # A first-stage state is refused, and so is a missing one.
    with pytest.raises(ValueError, match="not a stage2 training state"):
        train_stage2_flow.main([*common, "--out", str(tmp_path / "x"), "--resume",
                                str(stage1 / "stage1.pt")])  # fmt: skip
    with pytest.raises(SystemExit, match="no training state"):
        train_stage2_flow.main([*common, "--out", str(tmp_path / "y"), "--resume",
                                str(tmp_path / "missing.pt")])  # fmt: skip


def test_resuming_in_place_trims_the_log_and_rotates_checkpoints(tmp_path: Path) -> None:
    config = _write(
        tmp_path / "stage1.yaml",
        """
optim: {max_steps: 6, save_every: 2, log_every: 1, warmup_steps: 2, batch_size: 8,
        keep_checkpoints: 2}
validation: {fraction: 0.0}
synthetic: {n_episodes: 3, length: 24}
""",
    )
    run = tmp_path / "run"
    common = ["--synthetic", "--tiny", "--config", str(config), "--out", str(run)]
    _run(train_stage1_jepa.main, *common)
    kept = sorted(p.name for p in (run / "checkpoints").glob("*.pt"))
    assert kept == ["stage1-00000004.pt", "stage1-00000006.pt"]  # rotation keeps the last 2
    finished = run / "finished.pt"
    shutil.copy2(run / "models.pt", finished)
    _run(train_stage1_jepa.main, *common, "--resume", str(run / "checkpoints" / kept[0]))
    lines = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines()]
    steps = [r["step"] for r in lines if "total" in r]
    assert steps == [0, 1, 2, 3, 4, 5]  # steps 4 and 5 logged once, after the resume
    events = [r for r in lines if r.get("event") == "resume"]
    assert len(events) == 1 and events[0]["at_step"] == 4 and events[0]["dropped"] == 2
    assert _same_weights(finished, run / "models.pt")
    assert not (run / "best.pt").exists()  # no held-out episodes: no best checkpoint


def test_a_non_finite_loss_stops_the_run_before_it_overwrites_a_state(tmp_path: Path) -> None:
    cfg = Stage1Config(
        optim=OptimConfig(max_steps=4, save_every=2, log_every=10, warmup_steps=1, batch_size=8)
    )
    args = argparse.Namespace(synthetic=True, data=None, cache_dir=None, val_data=None)
    spec = train_stage1_jepa.resolve_spec(cfg.embodiment)
    tiny = load_config(Stage1Config, _config_args(_write(tmp_path / "c.yaml", "{}"))).model
    cfg = Stage1Config(model=tiny, optim=cfg.optim)
    data = open_training_data(
        spec, args, nu=5, optim=cfg.optim, synthetic=cfg.synthetic, loader=cfg.loader,
        validation=cfg.validation, log=lambda _: None, train_pairs=cfg.training_pairs(),
        val_pairs=cfg.validation_pairs(),
    )  # fmt: skip
    trainer = train_stage1_jepa.Stage1Trainer(spec, cfg, torch.device("cpu"))
    honest = trainer.step

    def poisoned(batch: Batch) -> dict[str, torch.Tensor]:
        metrics = honest(batch)
        if trainer.step_index == 4:
            metrics["total"] = torch.tensor(math.nan)
        return metrics

    trainer.step = poisoned  # type: ignore[method-assign]
    with pytest.raises(FloatingPointError, match="non-finite loss at step 3"):
        fit(trainer, data, out=tmp_path, optim=cfg.optim, validation=cfg.validation,
            loader=cfg.loader, log=lambda _: None)  # fmt: skip
    assert torch.load(tmp_path / "stage1.pt", weights_only=True)["step"] == 2  # the good state


# ===========================================================================
# Validation and best checkpoint
# ===========================================================================
def test_validation_split_is_deterministic_disjoint_and_stable_as_data_grows() -> None:
    names = [f"dagger-it0-{i:07d}.npz" for i in range(200)]
    train, val = split_names(names, 0.1)
    assert set(train).isdisjoint(val) and set(train) | set(val) == set(names)
    assert 0.03 < len(val) / len(names) < 0.2 and split_names(names, 0.1) == (train, val)
    grown = names + [f"dagger-it1-{i:07d}.npz" for i in range(200)]
    train2, val2 = split_names(grown, 0.1)
    assert set(val) <= set(val2) and set(train) <= set(train2)  # nothing crosses the split
    assert len(split_names(names[:2], 0.01)[1]) == 1  # at least one episode held out
    assert split_names(names, 0.0) == (tuple(names), ())
    with pytest.raises(ValueError, match="at least two episodes"):
        split_names(names[:1], 0.5)
    with pytest.raises(ValueError):
        split_names(names, 1.0)


def test_validation_changes_nothing_and_best_pt_holds_the_best_step(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    data, held = tmp_path / "data", tmp_path / "held"
    write_synthetic_dataset(data, spec, n_episodes=2, length=24, seed=4)
    write_synthetic_dataset(held, spec, n_episodes=1, length=24, seed=8)
    config = _write(
        tmp_path / "stage1.yaml",
        """
optim: {max_steps: 5, save_every: 1, log_every: 1, warmup_steps: 2, batch_size: 8,
        keep_checkpoints: 0}
validation: {every: 1, batches: 2, fraction: 0.0, metric: rank}
""",
    )
    common = ["--tiny", "--config", str(config), "--data", str(data)]
    with_val, without_val = tmp_path / "with", tmp_path / "without"
    _run(train_stage1_jepa.main, *common, "--val-data", str(held), "--out", str(with_val))
    _run(train_stage1_jepa.main, *common, "--out", str(without_val))
    assert _same_weights(with_val / "models.pt", without_val / "models.pt")  # no side effects
    assert not (without_val / "best.pt").exists()
    lines = [json.loads(x) for x in (with_val / "train.jsonl").read_text().splitlines()]
    scores = [r for r in lines if "val_total" in r]
    assert len(scores) == 5 and {
        "val_pred", "val_variance", "val_covariance", "val_geometry", "val_bilipschitz",
        "val_rank", "val_scale_mean", "val_scale_min",
    } <= set(scores[0])  # fmt: skip
    ranks = [r["val_rank"] for r in scores]
    best = json.loads((with_val / "best.json").read_text())
    assert best["metric"] == "rank" and best["value"] == max(ranks)  # rank is maximised
    assert best["step"] == scores[ranks.index(max(ranks))]["step"] + 1
    snapshot = torch.load(
        with_val / "checkpoints" / f"stage1-{best['step']:08d}.pt", weights_only=True
    )["models"]
    best_weights = torch.load(with_val / "best.pt", weights_only=True)
    assert all(
        torch.equal(best_weights["state"][k], snapshot["state"][k]) for k in snapshot["state"]
    )
    # A metric this stage does not compute is refused before any training.
    wrong = _write(tmp_path / "wrong.yaml", "validation: {metric: selector_acc}\n")
    with pytest.raises(SystemExit, match=r"validation\.metric"):
        train_stage1_jepa.main(["--tiny", "--config", str(wrong), "--data", str(data),
                                "--val-data", str(held), "--out", str(tmp_path / "w")])  # fmt: skip


def test_latent_queue_state_round_trips() -> None:
    queue = LatentQueue(2, 4, 3)
    queue.push(torch.arange(18.0).reshape(6, 3))
    copy = LatentQueue(2, 4, 3)
    copy.load_state_dict(queue.state_dict())
    assert torch.equal(copy.contents(), queue.contents()) and len(copy) == len(queue) == 6
    copy.push(torch.ones(4, 3))
    queue.push(torch.ones(4, 3))
    assert torch.equal(copy.contents(), queue.contents())  # same ring position
    with pytest.raises(ValueError, match="queue shape"):
        LatentQueue(1, 4, 3).load_state_dict(queue.state_dict())


# ===========================================================================
# Calibration loading: one meaning for run, eval and collect
# ===========================================================================
@pytest.fixture(scope="module")
def calibration_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("calibration")
    assert calibrate.main(["--synthetic", "--tiny", "--out", str(out)]) == 0
    return out


def test_calibration_loader_is_what_brain_vpa_run_applies(
    calibration_dir: Path, tmp_path: Path
) -> None:
    calibration = load_calibration(calibration_dir)
    written = yaml.safe_load((calibration_dir / "calibration.yaml").read_text())
    assert calibration.overrides == written
    assert load_calibration(calibration_dir / "calibration.yaml").overrides == written
    tau, sigma_lo = written["fast"]["gate_threshold"], written["attenuation"]["sigma_lo"]
    cfg = calibration.apply(StackConfig())
    assert cfg.fast.gate_threshold == tau and cfg.attenuation.sigma_lo == sigma_lo
    assert calibration.banks is not None and calibration.banks["k"] == 5
    first, second = calibration.ood_monitor(), calibration.ood_monitor()
    assert first is not None and second is not None and first is not second  # one per mission
    args = run_brain_vpa._parser().parse_args(["--tiny", "--calibration", str(calibration_dir)])
    inputs = run_brain_vpa.load_stack_inputs(args)
    assert inputs.cfg.fast.gate_threshold == tau and inputs.cfg.attenuation.sigma_lo == sigma_lo
    support = calibration.support()
    assert inputs.support is not None and inputs.ood is not None and support is not None
    with np.load(calibration_dir / "calibration.npz") as banks:
        probe = banks["support_bank"][0] + 0.01
        tokens = banks["ood_bank"][0] + 0.01
    assert inputs.support.score(probe) == support.score(probe)
    assert inputs.ood.update(tokens) == first.update(tokens)
    # Without banks: thresholds only. An unknown key or a missing file is refused.
    only = tmp_path / "thresholds"
    only.mkdir()
    shutil.copy2(calibration_dir / "calibration.yaml", only / "calibration.yaml")
    assert load_calibration(only).ood_monitor() is None and not load_calibration(only).has_banks
    bad = _write(tmp_path / "bad.yaml", "fast:\n  no_such_key: 1.0\n")
    with pytest.raises(KeyError, match="no_such_key"):
        load_calibration(bad).apply(StackConfig())
    with pytest.raises(FileNotFoundError):
        load_calibration(tmp_path / "nowhere")


def test_eval_applies_the_calibration_to_every_arm_like_brain_vpa_run(
    calibration_dir: Path,
    tiny_cfg: ModelConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written = yaml.safe_load((calibration_dir / "calibration.yaml").read_text())
    tau, sigma_lo = written["fast"]["gate_threshold"], written["attenuation"]["sigma_lo"]
    monitors: list[Any] = []
    build = eval_runner.mission_stack

    def spy(*args: Any, **kwargs: Any) -> Any:
        stack = build(*args, **kwargs)
        monitors.append(kwargs["ood"])
        assert stack.fast._ood is kwargs["ood"]  # the thalamic monitor of this mission
        return stack

    def no_stand_in(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the corridor stand-in was used despite calibrated banks")

    monkeypatch.setattr(eval_runner, "mission_stack", spy)
    monkeypatch.setattr(eval_runner, "corridor_support", no_stand_in)
    arms = ("A1.surprise", "A5.dwell", "A5.conformal", "A10.projected_admissible")
    cfg = EvalConfig(
        arms=arms,
        episodes=1,
        policy="expert",
        mission=MissionConfig(duration_s=2.0, tail_s=0.2),
        calibration=str(calibration_dir),
    )
    result = run_paired(cfg, StackConfig(model=tiny_cfg))
    assert result.stack["A1.surprise"]["fast.gate_threshold"] == tau  # deployed threshold
    assert result.stack["A5.conformal"]["fast.gate_threshold"] == tau
    assert result.stack["A5.dwell"]["fast.gate_threshold"] is None  # tau* by definition
    assert all(result.stack[a]["attenuation.sigma_lo"] == sigma_lo for a in arms)
    assert len(monitors) == len(arms) and len({id(m) for m in monitors}) == len(arms)
    assert all(m is not None for m in monitors)
    assert result.calibration is not None and result.calibration["banks"]["k"] == 5
    # The command line takes the directory, and the report records it.
    monkeypatch.undo()
    config = _write(
        tmp_path / "eval.yaml", "episodes: 1\nmission: {duration_s: 2.0, tail_s: 0.2}\n"
    )
    out = tmp_path / "eval"
    _run(run_eval.main, "--config", str(config), "--out", str(out), "--tiny", "--policy",
         "expert", "--arms", "A5.conformal", "--calibration", str(calibration_dir))  # fmt: skip
    report = json.loads((out / "report.json").read_text())
    assert report["calibration"]["overrides"]["fast.gate_threshold"] == tau


def test_collect_applies_the_calibration_like_brain_vpa_run(
    calibration_dir: Path, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    written = yaml.safe_load((calibration_dir / "calibration.yaml").read_text())
    tau, sigma_lo = written["fast"]["gate_threshold"], written["attenuation"]["sigma_lo"]
    config = _write(
        tmp_path / "dagger.yaml",
        "episodes: 1\nmin_decisions: 1\nmission: {duration_s: 2.0, tail_s: 0.2}\n",
    )
    data = tmp_path / "data"
    _run(collect_dagger.main, "--config", str(config), "--out", str(data), "--tiny",
         "--calibration", str(calibration_dir))  # fmt: skip
    manifest = json.loads((data / "manifest-it0.json").read_text())
    assert manifest["calibration"]["overrides"]["fast.gate_threshold"] == tau
    assert manifest["stack"]["attenuation"]["sigma_lo"] == sigma_lo  # calibrated
    assert manifest["stack"]["fast"]["gate_threshold"] == 1.0e9  # the bootstrap still wins
    _run(collect_dagger.main, "--config", str(config), "--out", str(data), "--tiny",
         "--calibration", str(calibration_dir), "--no-bootstrap", "--tag", "it1")  # fmt: skip
    manifest = json.loads((data / "manifest-it1.json").read_text())
    assert manifest["stack"]["fast"]["gate_threshold"] == tau
    # Runtime options that use a latent support need the banks.
    with pytest.raises(ValueError, match="calibration banks"):
        collect(
            DaggerConfig(episodes=0, runtime={"admissibility": True}),
            StackConfig(model=tiny_cfg),
            tmp_path / "none",
        )


# ===========================================================================
# Device safety without a GPU
# ===========================================================================
def _fake_device_tools() -> tuple[Any, Any, Any]:
    fake_tensor = pytest.importorskip("torch._subclasses.fake_tensor")
    stateless = pytest.importorskip("torch.nn.utils.stateless")
    if not hasattr(stateless, "_reparametrize_module"):  # pragma: no cover
        pytest.skip("this torch has no module reparametrisation")
    return fake_tensor.FakeTensorMode, fake_tensor.FakeTensor, stateless._reparametrize_module


def test_training_losses_stay_on_the_device_under_fake_tensors(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """The losses and the step's state updates of both stages, with every parameter, buffer
    and input a fake tensor on a non-CPU device: a CPU tensor created inside (a CPU
    generator's noise that was not moved, a constant without a device) raises
    ``FakeTensorDeviceMismatchError``, as it would on a GPU.

    The stand-in device is ``meta``, which every torch build has: the CPU-only build that CI
    installs refuses ``cuda`` even for fake tensors, and the device checks are the same for
    any device. ``fel_loss`` branches on the values of the shield mask, which fake tensors do
    not hold; the stage-2 check runs without it, and the GPU smoke run covers that branch."""
    mode_cls, fake_cls, reparametrize = _fake_device_tools()
    device = torch.device("meta")

    def fake(mode: Any, t: torch.Tensor) -> Any:
        meta = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="meta")
        out = fake_cls(mode, meta, device)
        return out.requires_grad_(t.requires_grad) if t.is_floating_point() else out

    @contextlib.contextmanager
    def on_fake_device(mode: Any, *modules: torch.nn.Module) -> Iterator[None]:
        with contextlib.ExitStack() as stack:
            for module in modules:
                tensors = itertools.chain(module.named_parameters(), module.named_buffers())
                stack.enter_context(reparametrize(module, {n: fake(mode, t) for n, t in tensors}))
            yield

    def fake_batch(mode: Any, size: int = 8) -> Batch:
        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> Any:
            return fake(mode, torch.zeros(*shape, dtype=dtype))

        horizon, d_action = spec.horizon_knots, spec.d_action
        frames = (size, spec.n_views, *spec.obs_shape)
        return Batch(
            views=zeros(*frames, dtype=torch.uint8),
            views_next=zeros(*frames, dtype=torch.uint8),
            views_goal=zeros(*frames, dtype=torch.uint8),
            state=zeros(size, spec.d_state),
            a_bar=zeros(size, d_action),
            chunk=zeros(size, horizon, d_action),
            executed=zeros(size, horizon, d_action),
            u=zeros(size, dtype=torch.long),
            c_text=zeros(size, spec.d_text),
            shield=zeros(size, dtype=torch.bool),
            geometry=zeros(size, 3 + spec.n_sectors),
            task_state=zeros(size, 3),
            views_pair=zeros(*frames, dtype=torch.uint8),  # Eq. (30) partners (M13)
            task_state_pair=zeros(size, 3),
            pair_near=zeros(size, dtype=torch.bool),
            # Stage 2's default counts the selector's loss on these (D15, J42).
            milestone_active=fake(mode, torch.ones(size, dtype=torch.bool)),
        )

    cpu = torch.device("cpu")
    for vicreg_mode in ("split", "queue", "grouped"):
        stage1 = train_stage1_jepa.Stage1Trainer(
            spec,
            Stage1Config(
                model=tiny_cfg,
                optim=OptimConfig(batch_size=8),
                vicreg=VicRegConfig(mode=vicreg_mode, queue_batches=2),
            ),
            cpu,
        )
        mode = mode_cls()
        with mode, on_fake_device(mode, stage1.models, stage1.target, stage1.geometry):
            if stage1.queue is not None:
                stage1.queue._data = fake(mode, stage1.queue._data)
            terms = stage1.losses(fake_batch(mode).to(device))
            assert {v.device for v in terms.losses.values()} == {device}
            if stage1.queue is not None:
                stage1.queue.push(terms.z_target)
                assert stage1.queue.contents().device == device
            stage1._update_scale(terms.z)
            assert stage1._scale is not None and stage1._scale.device == device
            # Negative controls: a constant without a device, and a CPU generator's noise
            # that was not moved, are both caught.
            with pytest.raises(Exception, match=r"(?i)device"):
                terms.z + torch.ones(8, spec.d_latent)
            noise = torch.randn(terms.z.shape, generator=torch.Generator().manual_seed(0))
            with pytest.raises(Exception, match=r"(?i)device"):
                terms.z * noise
    stage2 = train_stage2_flow.Stage2Trainer(
        spec, Stage2Config(model=tiny_cfg, optim=OptimConfig(batch_size=8), lambda_fel=0.0), cpu
    )
    mode = mode_cls()
    with mode, on_fake_device(mode, stage2.models):
        terms2 = stage2.losses(fake_batch(mode).to(device))
        assert {v.device for v in terms2.losses.values()} == {device}
        assert set(terms2.losses) == {"selector", "flow", "swap", "total"}


def test_training_code_never_reads_a_device_tensor_into_numpy_without_cpu() -> None:
    assert host_reads_without_cpu("y = x.float().numpy()") == [1]  # the scan bites
    assert host_reads_without_cpu("y = x.detach().cpu().double().numpy()") == []
    assert scan_device_path() == {}
    report, ready = build_report()
    assert ready and report["checks"]["the package reads device tensors through .cpu()"]
