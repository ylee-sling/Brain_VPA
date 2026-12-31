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

Paper: [arXiv:2612.16461](https://doi.org/10.48550/arXiv.2612.16461) · Code: [https://github.com/ylee-sling/Brain_VPA](https://github.com/ylee-sling/Brain_VPA) · Weights (run 6's three seeds, with
their calibrations and evaluation reports): [https://huggingface.co/ylee-sling/Brain-VPA](https://huggingface.co/ylee-sling/Brain-VPA)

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

Milestones M1-M17 are implemented, typed and tested, and six pilot runs have trained and flown
on them; run 6's weights are published.
`brain-vpa-collect` writes DAgger episodes in the training format, and the training commands
below launch as written on them, resume after an interruption, validate on held-out episodes
and read data sets larger than host RAM. `brain-vpa-eval` runs the paired ablations of Table 6.

| | State |
|---|---|
| Code for all eight parts, three buses, training, calibration, consolidation, runtime | complete, no stubs |
| Tests | 867 (`pytest`), strict `mypy` on 154 source files, `ruff` |
| Trained weights | run 6's three seeds (Stage 1, `P_down` and Stage 2, with their calibrations and evaluation reports) at [https://huggingface.co/ylee-sling/Brain-VPA](https://huggingface.co/ylee-sling/Brain-VPA); six pilot runs trained Stage 1 and Stage 2 at pilot scale on one GPU, runs 4 to 6 also `P_down` (`docs/DECISIONS.md`) |
| Closed-loop results, latency, power, memory on a Jetson | **not measured**: budget figures below are analytic or planning values |
| Plant | kinematic mock quadrotor (Stage S0); PX4 SITL adapter (MAVLink offboard), tested against a built-in fake PX4 and flown against PX4 v1.17.0, with its SIH simulator and in Gazebo Harmonic, on Gazebo's camera in generated worlds, through pilot run 5 in real time (`docs/DECISIONS.md`, J22-J26); the C++ reflex tier is Stage S1 work |
| `llama.cpp`, TensorRT-LLM and CLIP adapters, the VLM planner on the OpenAI-compatible chat wire (Milestone 17), Jetson sysfs sensor | written; exercised against test doubles only (the chat wire against a local fake server), not against real weights or a board; a live VLM is Milestone 18 |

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
| 1 | Cerebral cortex | `brain_vpa/cortex/` | Black-box planner interface, mock cortex, prompt and strict plan parsing, `llama.cpp` and loopback OpenAI-compatible backends, token throttle, worker process; a VLM planner on an OpenAI-compatible chat wire with images and metric admission of its subgoals (Milestone 17) |
| 2 | Basal ganglia | `brain_vpa/basal_ganglia/` | Masked selector (Eq. 3), debounced conjunctive gate (Eq. 28), split-conformal thresholds (Lemma 1), stop line, escalation ladder L0-L4 (Prop. 10), rule engine |
| 3 | Association tracts, callosum | `brain_vpa/association/` | `W_cc` fusion (Eq. 2), `P_down`, `P_up`, k-NN support test with retrieval fallback (G1), goal composer |
| 4 | Hippocampus | `brain_vpa/hippocampus/` | FP16 episodic store, episodes and salience (Eq. 13); `swr/`: replay (Eq. 14), novelty (Eq. 15), skill-gated LoRA installation (Eqs. 16-17, Prop. 2), Z3 rule checks V1-V5, promotion gate, versioned registry |
| 5 | Amygdala | `brain_vpa/amygdala/` | Dispersion attenuation (Eq. 7), zero-parameter barrier shield `Pi` with constraint summary `b_t` (Prop. 9) |
| 6 | Cerebellum | `brain_vpa/cerebellum/` | Five-head forward predictor (Eqs. 4-5), four-block flow-matching solver with K-step Euler (Eq. 6), rank-8 skill-gated adapters |
| 7 | Diencephalon | `brain_vpa/diencephalon/` | Thalamus: ViT encoder (11.17M reference or about 22M ViT-S), OOD score, routing gate. Hypothalamus: governor (Eq. 25), thermal barrier (Prop. 3), energy price (Eq. 26), safe speed (Prop. 4), bandwidth budget (Prop. 1) |
| 8 | Brainstem, LC-NE | `brain_vpa/brainstem/` | Capture-time indexing and cross-fade (Eq. 35, Prop. 8), executor (Eq. 8), priced wake gate and noise modes (Eq. 27) |

Supporting layers: `contracts/` (clock, packets, buses; depends on NumPy only), `runtime/` (reflex,
fast, governor and cortex loops), `training/`, `app/` (composition root and command-line tools),
`eval/` (ablation registry, paired runner, statistics, DAgger collector), `verification/`
(source scans, mission suite, readiness report). Regions never import each other;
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
pytest                                     # 867 tests: gates P1-P10, L1, C1, V1-V5, PX4 adapter, eval and DAgger, training infrastructure, closed loop, smoke runs
mypy                                       # strict typing of brain_vpa/
ruff check brain_vpa tests && ruff format --check brain_vpa tests
python -m brain_vpa.verification.report    # parameter counts, traffic, memory plans, source scans, harness checks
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
| `tests/test_m8_eval_dagger.py` | 26 | Wilson, McNemar, Holm, sign test and sample size against closed forms and the paper's own numbers; Table 6 coverage and override isolation; probe transparency; hot paths never wait on a stalled recorder; DAgger shards on the mock and through the PX4 adapter, then one step of Stage 1 and Stage 2; paired runner determinism; report |
| `tests/test_m9_training_hardening.py` | 17 | Resume bit-identical to the uninterrupted run (both stages, VICReg queue, workers, log trimming, foreign states refused); validation without side effects and `best.pt`; identical batches in RAM, through the memory-mapped cache and in forked and spawned workers; anonymous memory flat against the in-RAM loader; NaN guard; one calibration for run, eval and collect; losses on fake tensors of a non-CPU device; host reads through `.cpu()` |
| `tests/test_m10_pilot_closed_loop.py` | 13 | Closed loop from collected expert demonstrations (and K2 as a negative control, swap test of H4); routing switches recorded and checked at every load path; dispersion thresholds on the replayed Eq. 5 statistic; non-positive `tau` left out; once-per-episode escalation; Eq. 30 in M3 units; goal alignment |
| `tests/test_m11_dagger_novel_calibration.py` | 8 | DAgger labels on decisions held for a cortical reply, and a round-1 retrain on them that flies (pilot labels: it stops in mid-course); NOVEL's split-conformal scale on held-out episodes against out-of-distribution latents and the leave-one-out control, and its trigger in the calibration file; a first plan refused by A3 replanned around the obstacle (control: the mission never starts); conditional sidesteps; K5 off by default with every A7 arm explicit |
| `tests/test_m12_runtime_eval_reliability.py` | 17 | k-NN queries on one BLAS thread with bitwise-equal values; workers and threads never oversubscribe the CPUs; one and two worker processes fly identical episodes; raise origins separate gate wakes from refusal re-raises (control: the wire causes cannot) and hard triggers; alarm rates per trigger in reports; calibration reads every held-out episode (control: a cap, reported); split-conformal `theta_0`, the recording gate and its statistic deciding exactly which flights wake, written and loaded through the calibration; stop-then-snapshot at rest within its bound (control: in mid-flight without it), `T_esc` unchanged; the pilot script |
| `tests/test_m13_imagery_goal_latents.py`, `tests/test_m13_goal_latents_phase2.py` | 23, 21 | Stop-then-snapshot by default; the per-flight UNCERTAINTY sustain; renderer 2 (place-dependent, continuous, bitwise equal across processes) and renderer records; Eq. 30 on same-episode pairs; `P_down` on the run-time goal route with its split-conformal support scale; `tau` per decision and per segment; `kappa_stale`; the oracle goal |
| `tests/test_m14_housekeeping.py` | 15 | Milestones as poses (a waypoint yaw 90 degrees off never passes), the clamped per-flight sustain, the yaw tolerance per plant |
| `tests/test_m14_px4_bringup.py`, `tests/test_m14_sitl_sim.py` | 17, 8 | Arming readiness, PX4's status texts, the clock map and `TIMESYNC`, the timing recorder, a stalled runtime hovering then landing; the simulator script |
| `tests/test_m14_gazebo_world.py`, `tests/test_m14_gazebo_camera.py` | 13, 14 | Worlds generated from scenarios, the camera's wire format, frames paired with the pose of their capture time, a decision per new frame, depth points in shadow, renderer 3 |
| `tests/test_m14_missions.py`, `tests/test_m14_timing.py` | 20, 13 | Missions in real time against the fake PX4 and a fake camera bridge (hand-overs, outcomes, recorded shards that train); the interpreter's settings, timing records and validity per flight |
| `tests/test_m14_inference.py` | 22 | The fast loop on its models' device and type, every host read through `.cpu()`, strict FP32, the governor's `T_age` floor, the inference check, where each flight's models ran |
| `tests/test_m14_depth_shield.py`, `tests/test_m14_shield_memory.py` | 9, 1 | The shield on the depth memory (height band, one point per column), the A/B's pairing and its refusals, the shield's memory walk against the walk as it was |
| `tests/test_m15_diagnosis.py`, `tests/test_m15_repeat.py` | 7, 5 | What held a flight, from the recorder's logs (flights unchanged with it), and repeatability pairing with its refusals |
| `tests/test_m15_camera_study.py` | 22 | The probe-camera study: the encoder path against the fast loop's (control: unscaled frames), the sign check, fidelity, replay, sensitivity, channel swaps, supersampled depth, retrieval from an earlier flight with its own-donor and swapped controls |
| `tests/test_m15_chunk_tail.py`, `tests/test_m15_defaults.py` | 6, 7 | The chunk tail recorded in checkpoints and checked against the stack's; the depth shield and `ell_max` 60 ms as the defaults, equal in the stack and Stage 2 |
| `tests/test_m15_pdown_study.py`, `tests/test_m15_hold_study.py` | 12, 13 | `P_down`'s learning curve, ceilings and probe; why the selector holds, on stub selectors and on flight choices repeated decision by decision (control: choices it did not make), a retrained checkpoint beside run 5's and D15's rule at its bars |
| `tests/test_m16_selector_decisions.py`, `tests/test_m16_progress_metres.py` | 12, 8 | D15: the selector's cross-entropy on the decisions with an active milestone (control: under `all` the others carry gradient; the solver's losses bit for bit), the flag recorded and derived, its cache and refusal; D13 (c): the ladder's progress in metres, a stall after 2 s short of a waypoint (control: latent progress at 60 s declares none), Proposition 10 in metres |
| `tests/test_m16_eval_options.py`, `tests/test_m16_stall_audit.py` | 2, 7 | `--progress` and `--t-det-us` after the gate's settings; the would-stall audit on recorded flights (a stop short of a waypoint, a slow turn in the box against a fast one, the 2 s boundary) |
| `tests/test_m16_run6.py`, `tests/test_m16_defaults.py` | 9, 4 | Run 6's registered readings R1-R6 at their rules' boundaries and against hand counts, Cochran's Q, the reports they refuse; the defaults run 6 decided (J42): D13 (c) in evaluations under the geometric gate (controls: run 5's options, the other gates, the wake calibration and the collection), `selector_decisions: active`, and run 6's script naming both arms |
| `tests/test_m17_cortical_contract.py` | 54 | The cortical contract's types at their bounds (read-only arrays, frames never copied); the anchoring transform against the embodiment's goal feature (control: anchored at a later pose); one snapshot window per decision, a context before its interrupt and none after a suppressed raise; a request carries the raising decision's pose (control: the two-mailbox read); flights equal with and without the window |
| `tests/test_m17_chat_wire.py` | 40 | The chat wire against a local fake server: one request body for every endpoint setting, streamed and whole replies, a deadline and a cancellation during prefill ending the call on time (control: without the cancellation), a remote host refused without its opt-in and https, the key never in a report; frames as PNG |
| `tests/test_m17_vlm_planner.py` | 49 | Admission's reasons at their boundaries and block 2's bounds within 1 nm; anchored subgoals, the approach yaw (Y2), the split; the VLM planner's repair, fallback and token bucket (Prop. 1); a lockstep mission on a VLM double (control: without admission a waypoint 30 m out is installed) |
| `tests/test_m17_link.py` | 12 | The failure reply: a superseded call cancelled (control: the worker in order), a hung call handed off at its deadline (control: the heartbeat alone), a hand-off at L4 within one decision, a failed first plan tried again, a lost link before a first plan terminal; verdicts in the next request; the TTL clamp; the pass budget through the pipe; tapes |
| `tests/test_m17_closed_loop.py` | 18 | The closed loop at 0.2-20 s by seven faults in open and blocked worlds: named outcomes, verdicts at the planner's time, chunks and commands equal to the flight without cortical traffic until the D-bus judged (controls: the token model, supersession); Props. 9 and 10 against a silent, lying and flooding cortex (control: without `M_max` no L4) and a burst; out-of-range waypoints and the D-bus's opt-in fence and band (control: off); the real-time path on the fake simulator |
| `tests/test_configs.py` | 4 | The YAML files state the defaults |

The source scan asserts that the reflex and fast paths contain no lock, wait or sleep, that no
brain region imports another, and that the package (training and, since Milestone 14, the flying stack) reads device tensors only through `.cpu()`. The paper's own script can be run next to the test suite:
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

Against PX4 SITL (`make px4_sitl gz_x500` in a PX4-Autopilot checkout, or
`scripts/sitl_sim.sh start` on a headless server, Gazebo or PX4's own SIH quadrotor), run once
without `--engage` (shadow: telemetry only, nothing armed), then:

```bash
brain-vpa-sitl --engage --duration 30 --waypoints "4,0,1.5,0" --tiny
```

Bring-up tests (Milestone 14): `--stall-runtime-after S` (the runtime falls silent: the link
hovers, then lands on its own), `--drop-telemetry S,D` (PX4's messages lost for `D` seconds),
`--kill-cortex-after S`, `--step-response steps.npz` (the plant's `T_dead` and `T_lag`) and
`--timing-report timing.json` (latency, period, chunk age and setpoint-gap distributions,
PX4's clock and messages). The link has flown PX4 v1.17.0, with SIH and in Gazebo (here and on
the NCP L4 server), through the fallbacks of `docs/PX4_SITL.md`, except the descent for a PX4
that refuses its land mode (fake PX4 only).

On Gazebo's own camera (Milestone 14, phase B): `brain-vpa-gz-world --seed 7 --out DIR` writes
a scenario's world (its cylinders on a textured ground under a skyline, the x500 with an RGB-D
sensor), `scripts/sitl_sim.sh start -w DIR/world.sdf` runs it with the camera bridge, and
`brain-vpa-sitl --gazebo-world DIR --engage` flies the stack on its frames (renderer 3), each
paired with the pose of its capture time, with the points from depth in shadow.

Missions in real time (Milestone 14, phase C): `brain-vpa-collect`, `brain-vpa-eval` and
`brain-vpa-calibrate-wake` take `--plant px4_gazebo`, one simulator per worker (started and
stopped by the tool; `--simulator fake` for a dry run without PX4 or Gazebo), with a world
swapped in for each mission, the outcome from Gazebo's true pose and a timing-validity record
per flight; `brain-vpa-sitl --gazebo-world DIR --engage --record OUT` writes the shard of a
running world's mission, `scripts/pilot_sitl.sh` is run 5's protocol (`docs/PX4_SITL.md`) and
`scripts/run6_sitl.sh` run 6's (J41).
Real-time behaviour (phase D): `--gc`, `--switch-interval-us`, `--affinity-reserve` and
`--shadow-every` set the flying process's interpreter, every flight's record holds the reflex
period, the garbage collector's pauses and the command gaps they cover, and
`scripts/timing_sweep.sh` sweeps the settings and the number of simulators on the box. The fast
loop on the GPU (E0): `--device cuda` (strict FP32) and `--precision fp16` say where the models
run, and `python -m brain_vpa.eval.inference_check` sets CUDA beside the CPU on recorded frames.
Run 5 (phase E) flew one simulator with the models on CUDA in FP32, and its reports say where
each flight's models ran. From Milestone 15 the shield reads the depth camera's memory by
default on Gazebo (`--shield-points depth`, J22; `known`, run 5's known map, must be said by a
run without the depth shadow), `ell_max` is 60 ms (J25), and a stack refuses a checkpoint whose
`L_swap` tail starts after its own (D9; run 5's checkpoints fly, with a note). Results
(`docs/DECISIONS.md`, J22-J26): no collision or contact in 2,050 real-time flights; with the
geometric milestone gate the pilot-scale learner flew 47 and 44 of 50 test worlds (the expert 50
and 49); the latent gate is not usable yet; the shield on depth met its A/B's rule. Run 6
(Milestone 16; J39-J42) trained three seeds on run 5's data and flew 200 paired test worlds by
readings registered before it: no collision, contact or timing-invalid flight in 1,400; the
expert flew 194 of 200 and the learner 464 of 600 at run 5's settings and 509 with the ladder's
progress counted in metres and a 2 s stall budget (D13 (c)), better by 0.075 per world and no
less safe. Since then an evaluation under the geometric gate flies D13 (c), and Stage 2 trains
the selector on the decisions with an active milestone (`selector_decisions: active`, D15).

## Evaluation and data collection

### DAgger collection

`brain-vpa-collect` flies the full stack on generated worlds with a privileged expert and
writes one shard per episode in the training format below, so the Stage 1 and Stage 2
commands read the directory as it is. The expert drives in segments drawn with probability
`beta`; otherwise the learner drives. A bounded perturbation is added either way (K3). Labels
are the expert's commands on the visited states, also on decisions where the fast loop held for
a cortical reply (zero only without an active milestone). Shield corrections are tagged (K5)
and the shield's geometry is kept (K4).

```bash
# Iteration 0: random weights, the expert drives (beta = 1), geometric milestone gate
brain-vpa-collect --config configs/dagger.yaml --out /data/brain_vpa/dagger --episodes 64 --tag it0
# Iteration k: trained weights, the learner drives, the expert labels
brain-vpa-collect --out /data/brain_vpa/dagger --episodes 64 --tag it1 --beta 0 \
    --checkpoint runs/stage2/best.pt --calibration runs/calibration --no-bootstrap
# The same through the PX4 adapter and link, against the built-in fake PX4 (lockstep)
brain-vpa-collect --out /data/brain_vpa/dagger-px4 --episodes 8 --plant px4_loopback --tiny
```

The collector taps the stack at two points. The fast loop pushes a trace of every decision
into one bounded SPSC ring, and an executor probe pushes a record of every brainstem tick into
another. Both pushes use `try_push`: a full ring drops the record and counts it, and the hot
path never waits. A background party drains both rings, off the 100 Hz and 50 Hz paths. The
probe and the expert run inside the brainstem tick, so they are on the scanned fast path. The
expert's command replaces the cerebellar reference only; attenuation, the speed cap, the stop
line, the back-off and the shield still apply.

### Ablations and paired statistics

`brain-vpa-eval` flies arms of Table 6 on the same test worlds with the same seeds. It writes
`report.json` and `report.md` with Wilson intervals, McNemar's test (exact and asymptotic),
the exact sign test for continuous metrics, and Holm's correction over the primary family.

```bash
brain-vpa-eval --list                                         # all arms of A1-A10, what each needs
brain-vpa-eval --out runs/eval --arms A2.none,A2.shield,A2.attenuation,A2.both \
    --episodes 180 --checkpoint runs/stage2/best.pt --calibration runs/calibration --gate latent \
    --goal-support retrieval --workers 8                      # 8 processes of one torch thread
brain-vpa-eval --out runs/eval-s0 --tiny --policy expert --gate geometric --episodes 10   # S0 dry run
```

The milestone gate is chosen with `--gate`: `geometric` (the pose test: the waypoint within
0.5 m along both body axes and its yaw within `--gate-yaw-deg` of the vehicle's, for random
weights; `--bootstrap`; an evaluation then counts the ladder's progress in metres to the
waypoint with a 2 s stall budget, D13 (c), and `--progress latent --t-det-us 60000000` gives the
collection's settings of runs 1-5), `latent` (`||z_t - z_g|| < tau` with the calibrated `tau`;
`--no-bootstrap`) or `combined` (both terms of Eq. 28: `tau` and the waypoint within
`--combined-radius-m`, 1 m by default, with the same yaw test). Milestones are poses (Milestone
14): a waypoint's yaw is the bearing of the leg that approaches it, `--gate-yaw-deg off` drops
the yaw test, and reports count the segments with a pose arrival and the delay from entering
the radius to the gate's firing. Goal latents come from `P_down` (`--goal projected`, the
system); `--goal-support retrieval` replaces a projected goal outside the calibrated latent
support by the nearest stored latent (G1), and the report gives the fallback rate. `--goal
oracle` uses the encoded view at each milestone's waypoint, rendered by the simulator: a
diagnostic of the latent gate without the projection's error (mock plant only; calibrate its
`tau` in its own calibration directory).

`--workers N` flies the missions in N spawned processes and merges them in seed order; the
episodes are those one process flies at the same thread count. `--threads T` sets the torch
threads per worker; `N x T` never exceeds the CPUs (a larger request is reduced, with a note),
and `report.json` records the plan and the wall time under `execution`. Reports count the
interrupts per mission by kind (hard cause, LC-NE wake, re-raise after a refused plan,
escalation timeout, link loss) and give, per trigger, the share of flights it alarmed at least
once. The stop-then-snapshot at L3 waits up to 2 s by default (`docs/DECISIONS.md` Q6, F1);
`--settle-us T` changes the bound and `--settle-us 0` turns it off.

Each arm is a set of declarative overrides (`brain_vpa/eval/registry.py`), and every arm runs
through the same assembly code and lockstep loop. Arms that need trained checkpoints,
calibration, the sleep-cycle protocol, the target hardware, or a switch this release does not
have are declared as such. The runner refuses them with the reason instead of faking them.
With random weights, `--policy expert` lets the privileged expert stand in for a trained
cerebellum, so that the safety, cortical and allostatic arms can be dry-run in Stage S0.

`--calibration` means the same to `brain-vpa-run`, `brain-vpa-eval` and `brain-vpa-collect`: the
directory written by `brain-vpa-calibrate` (or its `calibration.yaml`). Its thresholds override
the stack of every arm or mission; its OOD bank gives each mission a fresh thalamic monitor;
its support bank serves the arms that use a latent support (A10). A5's `tau*` arms keep the
variance-scaled threshold by definition, and `stack_overrides` (the bootstrap among them) still
apply after the calibration, so pass `--gate latent` or `--gate combined` with trained weights.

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
| `geometry` | `(T, 15)` float32, optional | nearest clearance, cos and sin of its bearing, 12 free ranges (K4) |
| `task_state` | `(T, d_y)` float32, optional | simulator task state for Eq. (30) |
| `snapshot` | `(T,)` int64, optional | frame whose latent was the snapshot of the goal packet active at each decision |
| `pose` | `(T, 4)` float32, optional | vehicle pose `(x, y, z, yaw)` (builds the run-time goal features of `P_down` and Stage 2; never a model input) |
| `waypoint` | `(T, 4)` float32, optional | waypoint of the active milestone, NaN without one |

Optional arrays switch the corresponding loss on. `brain_vpa/training/data.py` documents and
validates the format; `write_synthetic_dataset` writes a random data set in the same layout.

The trainers never decompress the whole directory into RAM. On first use they write a
memory-mapped cache of it (`DATA/.brain_vpa_cache`, or `--cache-dir` on a local NVMe disk). The
cache holds one raw file per array, about 80 KB of disk per frame, and frames are read from it
on demand. Shards added later, such as a new DAgger iteration, are appended on the next launch;
a changed or removed shard rebuilds the cache. Data-loader workers assemble batches from it,
`--num-workers` of them (default 0 on the CPU, up to 8 on CUDA), with pinned memory on CUDA.
They start from a fork server, so they never inherit the trainer's threads or CUDA context.
A script that trains through the Python API with workers therefore needs the usual
`if __name__ == "__main__":` guard (workers re-import the main module); the console scripts
have it, and `loader.start_method: fork` is the escape hatch.

### 2. Launch

```bash
# Stage 1: encoder E_psi and forward JEPA P_omega
#   split-batch VICReg c_hat_x (Props. 6-7), bi-Lipschitz regulariser (Eq. 30), K4 heads
brain-vpa-train-stage1 --config configs/train_stage1.yaml \
    --data /data/brain_vpa/stage1 --out runs/stage1 --device cuda

# P_down (Eq. 9, G1) on the frozen first stage: the goal latent of a milestone from the
#   instruction, the snapshot latent and the waypoint's goal feature at the snapshot pose,
#   trained on (instruction, current latent, later milestone latent) triples; best.pt holds
#   the Stage 1 models with P_down
brain-vpa-train-pdown --config configs/train_pdown.yaml \
    --stage1 runs/stage1/best.pt --data /data/brain_vpa/stage2 --out runs/pdown --device cuda

# Stage 2: selector and flow-matching solver on the frozen first stage; with P_down in the
#   --stage1 checkpoint the selector trains on the goal P_down composes at run time
#   (goal_source), and P_down travels on in every checkpoint; the selector's targets are the
#   decisions with an active milestone (selector_decisions: active, D15; all for shards with
#   neither milestone_active nor x_hold)
#   K1 routing, K3 L_swap (Eq. 33); K2 innovation targets (model.k2: true) and K5 L_FEL
#   (Eq. 34, lambda_fel: 0.05) are A7 ablation arms, off by default (docs/DECISIONS.md N1, D5)
brain-vpa-train-stage2 --config configs/train_stage2.yaml \
    --stage1 runs/pdown/best.pt --data /data/brain_vpa/stage2 --out runs/stage2 --device cuda

# Calibration on held-out data from the domain the stack will run in (every episode;
#   at least 38 for --ood-eps 0.05): conformal gate threshold on replayed episodes (Lemma 1),
#   dispersion thresholds, k-NN banks, the support scale of P_down's goals (split conformal
#   against a bank of other episodes, --support-eps: the fallback rate), the NOVEL scale
#   (--ood-eps), plant delays T_dead and T_lag from a logged step response, latency profile;
#   writes the per-flight UNCERTAINTY sustain, clamped to 5-25 decisions
#   (--no-apply-uncertainty-sustain reports it only)
brain-vpa-calibrate --checkpoint runs/stage2/best.pt --data /data/brain_vpa/cal \
    --out runs/calibration --delay-log logs/step_response.npz --profile-latency 200
# On 50 held-out flights (gate recording only, geometric milestone gate): theta_0 of the
#   LC-NE gate (Eq. 27), tau of the latent gate on the run-time goal route (Lemma 1: decisions
#   farther than 1 m from their waypoint, --tau-eps; reports the certified false-pass level
#   and the arrival power at the pose test) and kappa_stale (Eq. 37, --stale-alpha); writes
#   lcne.theta0, fast.gate_threshold and bus.kappa_stale into runs/calibration
brain-vpa-calibrate-wake --checkpoint runs/stage2/best.pt --calibration runs/calibration \
    --flights 50 --workers 8 --goal-support retrieval

# Closed loop with the trained weights and a local planner on the loopback interface
brain-vpa-run --config configs/quadrotor_px4_sitl.yaml \
    --checkpoint runs/stage2/best.pt --calibration runs/calibration \
    --cortex server --cortex-url http://127.0.0.1:8080 \
    --store runs/episodes --registry runs/registry

# Offline consolidation while docked (unload the cortical VLM first)
brain-vpa-consolidate --config configs/quadrotor_px4_sitl.yaml --consolidation configs/consolidation.yaml \
    --store runs/episodes --registry runs/registry --checkpoint runs/stage2/models.pt
```

Each training command writes into `--out`:

| File | Content |
|---|---|
| `models.pt` | deployable weights of the latest save (the next stage and the runtime load it) |
| `best.pt`, `best.json` | deployable weights at the best `validation.metric` so far (default `total`; `rank` and `selector_acc` are maximised) |
| `stage1.pt` / `stage2.pt` | complete training state of the latest save: weights, optimiser, step, every random stream, EMA target, VICReg queue, latent-scale EMA |
| `checkpoints/stageN-*.pt` | the training state at every `save_every`, the last `keep_checkpoints` (3) kept |
| `train.jsonl`, `config.json` | one line per logged step and per validation pass (`val_*`), the resolved configuration |

`--resume auto` continues from `OUT/stageN.pt` if it exists and starts fresh otherwise, so one
command line serves as both start and restart. `--resume FILE` continues from any state, such as
an earlier `checkpoints/` entry after a divergence. On the CPU the continuation is bit-identical
to an uninterrupted run; on CUDA it is exact up to the nondeterminism of the kernels. A
non-finite loss stops the run before it overwrites a state.

5 % of the episodes, chosen by a hash of the file name, are held out for validation, or
`--val-data DIR` names them. Validation runs every 1000 steps and at the end, with fixed batches
and noise, and changes nothing in the run. Stage 1 also reports the effective rank and the
per-dimension scale of the held-out latents. Keep the calibration set separate from both.

To check a machine before committing GPU time, add `--synthetic --tiny --max-steps 1`.

Covariance-term variants for Stage 1 are selected with `vicreg.mode` in the YAML: `split`
(default, unbiased for any batch size of at least four), `queue` (MoCo-style latent queue,
`Q >= 5` at `B = 64`, `d = 256`), `grouped`, or `plain` for the ablation arm.

One-day pilot on a GPU box (`scripts/pilot.sh`): DAgger round 0 and round 1, each collected,
trained (Stage 1, `P_down`, Stage 2), calibrated (2 x 50 held-out episodes, then `theta_0`,
`tau` and `kappa_stale` on 50 held-out flights, also on the oracle goal route) and evaluated on
50 paired test worlds with the geometric, latent and combined milestone gates (the latent,
combined and oracle gates also with the expert driving; the geometric one also at the stack's
UNCERTAINTY sustain of 5, the control arm) and every CPU as an evaluation worker.
Settings are
environment variables at the top of the script; it copies itself to `$WORK_DIR/pilot.sh`
before it pulls the repository, resumes after an interruption, and logs every step's wall time:

```bash
mkdir -p ~/brain-vpa-pilot && git clone https://github.com/ylee-sling/Brain_VPA.git ~/brain-vpa-pilot/Brain_VPA
tmux new-session -d -s brain-vpa-pilot \
    "CACHE_DIR=/mnt/nvme/brain-vpa-cache bash ~/brain-vpa-pilot/Brain_VPA/scripts/pilot.sh; exec bash"
```

### 3. Local cortex

The planner is a black box behind `brain_vpa.cortex.planner.Planner`. Three options:

```bash
brain-vpa-run ... --cortex mock                                   # deterministic, no model
brain-vpa-run ... --cortex llama --cortex-model planner-q4_k_m.gguf   # in-process llama.cpp (INT4)
brain-vpa-run ... --cortex server --cortex-url http://127.0.0.1:8080  # llama-server or trtllm-serve
```

The text backends refuse non-loopback URLs: the stack has no cloud dependency at run time.

A VLM (Milestone 17, `docs/DECISIONS.md` J43-J53) plans from the snapshot window's frames on
the OpenAI-compatible `chat/completions` wire (`brain_vpa.cortex.vlm.VlmPlanner` on
`brain_vpa.cortex.chat.ChatCompletionsBackend`; `vlm_mission_planner` adds the mock as its
fallback).
- **The endpoint** is a setting: the URL, the model, the token-limit field, streaming, and
  the API key by environment variable. It is loopback by default; another host needs the
  endpoint's own `allow_remote` and https.
- **Admission** refuses subgoals outside the fence, the altitude band or the leg bounds, with
  reasons for one repair.
- **The deadline.** Every request is answered within `T_C^max` (15 s), with a plan or with
  the hand-off that takes the fast loop to L4.
- **Not yet flown:** no real model has flown. Milestone 18 first names Gemma 4's variant and
  passes block 3's timing gate.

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
