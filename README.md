# Brain-VPA

**Official Implementation of Brain-VPA (arXiv:2612.16461v1)**

[![arXiv](https://img.shields.io/badge/arXiv-2612.16461v1-b31b1b.svg)](https://arxiv.org/abs/2612.16461v1)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A5%202.2-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-GPL--3.0--only-blue.svg)](LICENSE)
![Patent pending](https://img.shields.io/badge/Patent-pending-lightgrey.svg)

This repository is the official open-source implementation of

> Yeonseok Lee (SLING AI Inc.), *Brain-VPA: A Unified Eight-Part Cortico-Cerebellar Architecture
> for Multi-Rate Embodied Control*, [arXiv:2612.16461v1](https://arxiv.org/abs/2612.16461v1) [cs.RO], 2026.

Brain-VPA is a control stack for embodied agents that runs **entirely on the device**: a small,
fast subcortical loop (encoder, forward predictor, flow-matching solver, deterministic shield)
keeps the vehicle moving at 50 Hz, while a local language-model planner is woken only when the
fast loop cannot proceed. The paper and its `verify_brain_vpa.py` are the source of truth for
every equation and bound; the code cites them by number.

> **Patent pending.** SLING AI Inc. filed a patent application covering the technology
> underlying Brain-VPA before this code was first released publicly. The code is licensed only
> under the GNU General Public License v3.0 (`GPL-3.0-only`); commercial licensing is available
> on request from SLING AI Inc. See [License and patent notice](#license-and-patent-notice).

## Status

The repository is **pre-training ready**. All six milestones are implemented, typed and tested;
the training commands below launch as written once episodes are mounted.

| | State |
|---|---|
| Code for all eight parts, three buses, training, calibration, consolidation, runtime | complete, no stubs |
| Tests | 322 passing (`pytest`), strict `mypy`, `ruff` |
| Trained weights | **none**: nothing has been trained beyond one-step smoke runs on synthetic data |
| Closed-loop results, latency, power, memory on a Jetson | **not measured**: budget figures below are analytic or planning values |
| Plant | kinematic mock quadrotor (Stage S0); PX4 SITL adapter (MAVLink offboard), tested against a built-in fake PX4, not yet against a PX4 binary; the C++ reflex tier is Stage S1 work |
| `llama.cpp`, TensorRT-LLM and CLIP adapters, Jetson sysfs sensor | written; exercised against test doubles only, not against real weights or a board |

## Architecture

Eight parts in three nested clock tiers (`delta_b` = 10 ms, `T_d` = 20 ms, `T_g` = 500 ms by
default), connected by three assume-guarantee buses. The reflex tier and the fast loop never
wait for the cortex or the governor.

```
                       D-bus (goal packets, epoch-fenced)
   cortex  ──────────────────────────────────────────────►  basal ganglia ─► cerebellum
 C_Theta (local VLM,                                         selector, FSM      P_omega, v_theta
 own process)      ◄──────────────────────────────────────       ▲                  │ X-bus
        ▲                I-bus (interrupts: cause, z, b_t)        │                  ▼ (chunks)
        │                                                     thalamus          brainstem ─► actuators
   association tracts                                          E_psi, o_t     time index, cross-fade,
   P_down, P_up, support test        hypothalamus ─ settings ─►               amygdala shield Pi
                                     chi, v_bar, theta_w                      (sole actuator writer)
   hippocampus: episodic store M (online)  ─►  SWR consolidation (offline, cortex unloaded)
```

| # | Part | Package | What it implements |
|---|---|---|---|
| 1 | Cerebral cortex | `brain_vpa/cortex/` | Black-box planner interface, mock cortex, prompt and strict plan parsing, `llama.cpp` and loopback OpenAI-compatible backends, token throttle, worker process |
| 2 | Basal ganglia | `brain_vpa/basal_ganglia/` | Masked selector (Eq. 3), debounced conjunctive gate (Eq. 28), split-conformal thresholds (Lemma 1), stop line, escalation ladder L0-L4 (Prop. 10), rule engine |
| 3 | Association tracts, callosum | `brain_vpa/association/` | `W_cc` fusion (Eq. 2), `P_down`, `P_up`, k-NN support test with retrieval fallback (G1), goal composer |
| 4 | Hippocampus | `brain_vpa/hippocampus/` | FP16 episodic store, episodes and salience (Eq. 13); `swr/`: replay (Eq. 14), novelty (Eq. 15), skill-gated LoRA installation (Eqs. 16-17, Prop. 2), Z3 rule checks V1-V5, promotion gate, versioned registry |
| 5 | Amygdala | `brain_vpa/amygdala/` | Dispersion attenuation (Eq. 7), zero-parameter barrier shield `Pi` with constraint summary `b_t` (Prop. 9) |
| 6 | Cerebellum | `brain_vpa/cerebellum/` | Five-head forward predictor (Eqs. 4-5), four-block flow-matching solver with K-step Euler (Eq. 6), rank-8 skill-gated adapters |
| 7 | Diencephalon | `brain_vpa/diencephalon/` | Thalamus: ViT encoder (11.17M reference or about 22M ViT-S), OOD score, routing gate. Hypothalamus: governor (Eq. 25), thermal barrier (Prop. 3), energy price (Eq. 26), safe speed (Prop. 4), bandwidth budget (Prop. 1) |
| 8 | Brainstem, LC-NE | `brain_vpa/brainstem/` | Capture-time indexing and cross-fade (Eq. 35, Prop. 8), executor (Eq. 8), priced wake gate and noise modes (Eq. 27) |

Supporting layers: `contracts/` (clock, packets, buses; depends on NumPy only), `runtime/` (reflex,
fast, governor and cortex loops), `training/`, `app/` (composition root and command-line tools),
`verification/` (source scans, mission suite, readiness report). Regions never import each other;
`docs/ARCHITECTURE.md` has the dependency rules and `docs/DECISIONS.md` lists every design choice
that the paper leaves open.

## Hardware and memory budget

Targets: NVIDIA Jetson Orin Nano Super (8 GB, 68 to 102 GB/s) and Jetson Orin NX (16 GB, 102 GB/s).
The fast loop and its adapters stay in FP16; only the cortical VLM is quantised.

| Fast loop (quadrotor interface) | Parameters |
|---|---|
| Encoder `E_psi` (ViT, width 384, depth 6, patch 16, 4 x 128 x 160) | 11,171,200 |
| Forward model `P_omega` (5 heads) | 2,720,000 |
| Solver `v_theta` (4 blocks, width 256, K1 conditioning of 1065) | 3,570,436 |
| Selector `pi_phi^h`, primitive embedding | 792,774 |
| Total | 18,254,410 |
| One consolidated skill (rank-8 adapters) | 251,296 |

| Quantity (analytic, from Eq. 1 and Proposition 1) | Value |
|---|---|
| Weight traffic per decision, FP16, K = 2 | 43.7 MB |
| Bandwidth floor of one decision at 68 GB/s | 0.64 ms |
| Fast-loop load at 50 Hz | 2.18 GB/s (3.2 % of 68 GB/s) |
| Cortical weight passes per second left for a 3B FP16 planner | 10.97 at 68 GB/s, 16.6 at 102 GB/s |
| Episodic latents, every decision at 50 Hz | 92.16 MB/h (the routing gate stores about 1/25 of routine steps) |

| Memory plan (planning values; measure on the board) | Orin Nano Super 8 GB | Orin NX 16 GB |
|---|---|---|
| Cortical VLM, 3B | INT4 | FP16 or INT8 |
| Online peak (system, fast loop, VLM weights and cache) | 4.56 GB of 5.5 GB | 9.51 GB of 12 GB |
| Docked consolidation (VLM unloaded) | 3.19 GB | 3.19 GB |

`python -m brain_vpa.verification.report` prints these numbers for the current build and checks
them. The governor enforces the bandwidth budget at run time by capping cortical token rate; it
never slows the fast loop.

## Installation

Python 3.11 or newer.

```bash
git clone https://github.com/ylee-sling/Brain_VPA.git
cd Brain_VPA
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip

# PyTorch: pick the build for your machine first (CPU shown; on a Jetson use NVIDIA's wheel).
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

python -m pip install -e ".[dev]"          # core + pytest, mypy, ruff
python -m pip install -e ".[llama]"        # optional: in-process llama.cpp cortex
python -m pip install -e ".[clip]"         # optional: frozen CLIP text encoder
python -m pip install -e ".[px4]"          # optional: PX4 SITL adapter (pymavlink)
```

## Verification

```bash
pytest                                     # 322 tests: gates P1-P10, L1, C1, V1-V5, PX4 adapter, smoke runs
mypy                                       # strict typing of brain_vpa/
ruff check brain_vpa tests && ruff format --check brain_vpa tests
python -m brain_vpa.verification.report    # parameter counts, traffic, memory plans, source scans
```

What the tests cover, by milestone:

| File | Tests | Gates |
|---|---|---|
| `tests/test_m1_contracts.py` | 149 | Clocks, packets, buses; Prop. 8 timing (Eq. 36); epoch fencing, TTL, staleness (Eq. 37) |
| `tests/test_m2_fast_core.py` | 27 | Table 3 parameter counts, K1 routing, LoRA bit-identity, Eqs. 4-8, Prop. 9 with a bypass control |
| `tests/test_m3_selection_arbitration.py` | 30 | Lemma 1 (L1), Corollary 1 (C1), Eq. 28, Prop. 10 with a control, Eq. 27, closed loop in lockstep, source scans |
| `tests/test_m4_allostasis_cortex.py` | 41 | Prop. 1, Prop. 3 and Prop. 4 with controls, Eq. 25 by brute force, Eq. 26, memory plans, cortex over the buses, worker-process kill test |
| `tests/test_m5_hippocampus_swr.py` | 22 | Storage figure, Eqs. 13-15, Prop. 2 with controls, Z3 checks V1-V5 (each passing and failing), promotion criteria, registry rollback, Algorithm 2 end to end |
| `tests/test_m6_training_app.py` | 15 | Props. 6-7, Eq. 30, K1-K5, delay identification, one-step Stage 1, Stage 2, calibration, runtime and consolidation |
| `tests/test_px4_adapter.py` | 35 | PX4 adapter: frames, MAVLink codec, offboard bring-up, one setpoint per executor command, hover and land fallbacks, take-over, envelope keeps the shield's constraints, full stack with cortex loss, UDP, launcher |

The source scan asserts that the reflex and fast paths contain no lock, wait or sleep and that no
brain region imports another. The paper's own script can be run next to the test suite:
`python verify_brain_vpa.py` (from the arXiv ancillary files).

A dry run of the whole closed loop on the mock plant needs no weights:

```bash
brain-vpa-run --tiny --duration 20 --waypoints "4,0,1.5,0;4,4,1.5,0" --store runs/episodes
```

With random weights the run exercises timing, buses, shield, governor and logging; its
milestone gates and commands carry no meaning (`plan_complete` only says that the latent gates
fired, and the vehicle does not reach the waypoints).

### PX4 SITL

The PX4 plant adapter flies the threaded stack through MAVLink offboard control
(`docs/PX4_SITL.md`). A built-in fake PX4 runs it without a PX4 binary:

```bash
brain-vpa-sitl --fake --engage --tiny --duration 10      # or: python scripts/run_px4_sitl.py ...
```

Against PX4 SITL (`make px4_sitl gz_x500` in a PX4-Autopilot checkout), run once without
`--engage` (shadow: telemetry only, nothing armed), then:

```bash
brain-vpa-sitl --engage --duration 30 --waypoints "4,0,1.5,0" --tiny
```

## Training

### 1. Mount the data

One episode is one `.npz` file. Frames are consecutive decisions at the decision period (20 ms).

| Key | Shape, dtype | Meaning |
|---|---|---|
| `views` | `(T, 1, 4, 128, 160)` uint8 | RGB-D views, 0..255 |
| `state` | `(T, 17)` float32 | `S_t`: velocity and yaw rate, quaternion, altitude, goal offset, previous command |
| `action` | `(T, 4)` float32 | executed command `(v_x, v_y, v_z, yaw_rate)`, body frame [m/s, rad/s] |
| `u` | `(T,)` int64 | primitive label, `0..5` |
| `c_text` | `(512,)` float32 | frozen text code of the instruction |
| `milestone` | `(T,)` int64 | index of the frame that is the current milestone (hindsight goal) |
| `expert_action` | `(T, 4)` float32, optional | privileged expert's command on these states (K3) |
| `shield_active` | `(T,)` bool, optional | the shield altered the command (K5) |
| `geometry` | `(T, 19)` float32, optional | nearest clearance, cos and sin of its bearing, 16 free ranges (K4) |
| `task_state` | `(T, d_y)` float32, optional | simulator task state for Eq. (30) |

Optional arrays switch the corresponding loss on. `brain_vpa/training/data.py` documents and
validates the format; `write_synthetic_dataset` writes a random data set in the same layout.

### 2. Launch

```bash
# Stage 1: encoder E_psi and forward JEPA P_omega
#   split-batch VICReg c_hat_x (Props. 6-7), bi-Lipschitz regulariser (Eq. 30), K4 heads
brain-vpa-train-stage1 --config configs/train_stage1.yaml \
    --data /data/brain_vpa/stage1 --out runs/stage1 --device cuda

# Stage 2: selector and flow-matching solver on the frozen first stage
#   K1 routing, K2 innovation targets, K3 L_swap (Eq. 33), K5 L_FEL (Eq. 34)
brain-vpa-train-stage2 --config configs/train_stage2.yaml \
    --stage1 runs/stage1/models.pt --data /data/brain_vpa/stage2 --out runs/stage2 --device cuda

# Calibration on held-out data from the domain the stack will run in
#   conformal gate threshold (Lemma 1), dispersion thresholds, k-NN banks,
#   plant delays T_dead and T_lag from a logged step response, latency profile
brain-vpa-calibrate --checkpoint runs/stage2/models.pt --data /data/brain_vpa/val \
    --out runs/calibration --delay-log logs/step_response.npz --profile-latency 200

# Closed loop with the trained weights and a local planner on the loopback interface
brain-vpa-run --config configs/quadrotor_px4_sitl.yaml \
    --checkpoint runs/stage2/models.pt --calibration runs/calibration \
    --cortex server --cortex-url http://127.0.0.1:8080 \
    --store runs/episodes --registry runs/registry

# Offline consolidation while docked (unload the cortical VLM first)
brain-vpa-consolidate --config configs/quadrotor_px4_sitl.yaml --consolidation configs/consolidation.yaml \
    --store runs/episodes --registry runs/registry --checkpoint runs/stage2/models.pt
```

Each training command writes `models.pt` (the checkpoint the next stage and the runtime load),
its training state, `config.json` and `train.jsonl`. To check a machine before committing GPU
time, add `--synthetic --tiny --max-steps 1`.

Covariance-term variants for Stage 1 are selected with `vicreg.mode` in the YAML: `split`
(default, unbiased for any batch size of at least four), `queue` (MoCo-style latent queue,
`Q >= 5` at `B = 64`, `d = 256`), `grouped`, or `plain` for the ablation arm.

### 3. Local cortex

The planner is a black box behind `brain_vpa.cortex.planner.Planner`. Three options:

```bash
brain-vpa-run ... --cortex mock                                   # deterministic, no model
brain-vpa-run ... --cortex llama --cortex-model planner-q4_k_m.gguf   # in-process llama.cpp (INT4)
brain-vpa-run ... --cortex server --cortex-url http://127.0.0.1:8080  # llama-server or trtllm-serve
```

Non-loopback planner URLs are refused: the stack has no cloud dependency at run time.

## Citation

```bibtex
@misc{lee2026brainvpa,
  title         = {Brain-{VPA}: A Unified Eight-Part Cortico-Cerebellar Architecture for Multi-Rate Embodied Control},
  author        = {Lee, Yeonseok},
  year          = {2026},
  eprint        = {2612.16461},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  note          = {arXiv:2612.16461v1},
  url           = {https://arxiv.org/abs/2612.16461v1}
}
```

`CITATION.cff` carries the same reference for GitHub's "Cite this repository" button.

## License and patent notice

Copyright (C) 2026 SLING AI Inc.

This program is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License version 3 only (`GPL-3.0-only`), as published by the Free Software
Foundation. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See
[LICENSE](LICENSE) for the full terms.

**Patent pending.** SLING AI Inc. filed a patent application covering the technology underlying
Brain-VPA before the first public release of this code. Use, modification and distribution of
this code are governed strictly by `GPL-3.0-only`. For use under other terms, separate
commercial licensing is available on request from SLING AI Inc. (ylee@sling.ai.kr).
