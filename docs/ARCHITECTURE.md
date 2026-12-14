# Brain-VPA: architecture

Reference: arXiv:2612.16461v1. This document describes how the code is laid out, what may
depend on what, which thread or process owns which piece of state, and how the three buses are
wired. Design choices that the paper leaves open are listed in `DECISIONS.md`.

## Repository layout

```
brain_vpa/
  contracts/            L0  clock.py, packets.py, buses.py, world.py, rules.py   (NumPy only)
  numerics.py           L1  k-NN score, small geometry helpers
  platform/             L1  traffic.py (Eq. 1, Prop. 1), jetson.py (profiles, memory plans),
                            resources.py (Eqs. 19-20, power and thermal sensors)
  embodiments/          L1  quadrotor.py (state layout, goal features, mock plant)
  cortex/               L2  planner.py, prompt.py, backends.py, text.py, worker.py
  basal_ganglia/        L2  selector.py, milestone_fsm.py, escalation.py
  association/          L2  callosum.py, projectors.py, composer.py
  hippocampus/          L2  store.py, episodes.py
    swr/                    replay.py, novelty.py, install.py, rule_check.py, promotion.py,
                            registry.py, daemon.py          (offline; may import other regions)
  amygdala/             L2  attenuation.py, shield.py
  cerebellum/           L2  forward.py, inverse.py, lora.py
  diencephalon/
    thalamus/           L2  encoder.py, ood.py
    hypothalamus/       L2  governor.py, barriers.py, speed.py, profiles.py
  brainstem/            L2  timeindex.py, executor.py, lc_ne.py
  models.py             L3  the trainable fast loop as one nn.Module
  config.py             L3  StackConfig and YAML loading
  analysis.py           L3  Corollary 1
  runtime/              L3  reflex_loop.py, fast_loop.py, governor_loop.py, cortex_link.py,
                            lockstep.py
  training/             L3  vicreg.py, losses.py, data.py, common.py, train_stage1_jepa.py,
                            train_stage2_flow.py, calibrate.py
  app/                  L4  assembly.py (composition root), run_brain_vpa.py, consolidate.py
  verification/         L4  source_scan.py, suites.py, report.py
configs/                    quadrotor_px4_sitl.yaml, train_stage1.yaml, train_stage2.yaml,
                            consolidation.yaml
tests/                      one file per milestone
```

## Dependency rules

1. A layer imports only from lower layers. `contracts/` imports nothing but NumPy.
2. The eight regions (L2) never import each other. What two regions share lives in
   `contracts/`: the `Shield` protocol, `Pose`, `Observation`, `StepRecord`,
   `GovernorSettings`, recovery rules and the plan schema. `hippocampus/swr/` is the one
   exception: the offline engine trains the cerebellar and basal-ganglia models, so it imports
   them, and it never runs while the online stack does.
3. Only `models.py`, `runtime/`, `training/`, `app/` and `verification/` compose regions.
4. The cortex worker process imports `contracts/` and `cortex/` only; it does not load PyTorch.

`verification/source_scan.py` enforces rule 2 (`cross_region_imports`) and scans the fast path
(`scan_fast_path`) for locks, conditions, queues, sleeps and blocking I/O. Both run in the tests.

## Tiers, threads and processes

| Tier | Rate | Code | Owns (single writer) |
|---|---|---|---|
| Reflex | `f_b` = 100 Hz | `runtime/reflex_loop.py`, `brainstem/executor.py`, `amygdala/shield.py` | actuator port, efference copy, shield summary `b_t`, "shield active" |
| Fast loop | `f_d` = 50 Hz | `runtime/fast_loop.py` | X-bus publisher, I-bus raiser, D-bus swap, milestone pointer, ladder, "recover", shield index, pose and latent snapshots, episodic log ring |
| Governor | `f_g` = 2 Hz | `runtime/governor_loop.py` | governor settings, energy and thermal state, governor source of the stop line |
| Cortex side | event-driven | `runtime/cortex_link.py` | D-bus submit and keep-alive, cortex subscription of the I-bus, cortical-trace ring |
| Hippocampus writer | background | `hippocampus/episodes.py` | episodic store, episode book, sleep pressure |
| Cortex worker | own process | `cortex/worker.py` | the planner and the text encoder |
| Consolidation | offline, docked | `hippocampus/swr/daemon.py` | registry versions |

Every cross-tier value travels through a `LatestValue` mailbox or a bounded `SpscRing`; neither
blocks its reader or its writer, and both carry thread-identity guards that raise on a second
writer. The reflex tier and the fast loop contain no lock, wait or sleep.

Two runners drive the tiers. `LockstepRunner` executes Algorithm 1 in virtual time on one
thread, with an emulated decision latency; every run with the same seeds is identical, which
is what Stage S0 and paired missions need. `ThreadedRunner` runs the reflex and fast tiers on
two threads against the wall clock as a functional test bed. In Stage S1 the reflex tier moves
to a C++20 real-time thread behind the same interface.

## Buses

| Bus | Payload | Sender ensures | Receiver guarantees |
|---|---|---|---|
| D-bus, cortex to subcortex | `GoalPacket` (Eq. 11) | typed packet, monotone `k`, `ack` of the interrupt answered, milestones inside the latent support, keep-alive within `T_C^max` | validation of epoch, TTL, staleness (Eq. 37), admissibility and shield feasibility; atomic swap at a chunk boundary; ACK or NACK; the fast loop never blocks |
| X-bus, fast loop to brainstem | `ExecutionChunk` | age at most `ell_max`; consecutive chunks agree on their overlap | capture-time indexing, cross-fade (Eq. 35), tolerance of `n_miss` missed decisions (Eq. 36), hold on expiry, shield on every tick |
| I-bus, subcortex to cortex and hippocampus | `InterruptPacket` (Eq. 12) | causes in `C` only, refractory period, hold until resolved | a packet with `ack = j` or an explicit hand-off to the terminal safe behaviour |

A refused goal packet is answered with a NACK and one reason code: `SPEC_MISMATCH`,
`NON_MONOTONE_K`, `EPOCH_MISMATCH`, `CLOCK_SKEW`, `TTL_EXPIRED`, `LATENT_STALE`, `INADMISSIBLE`,
`SHIELD_PARAMS_NOT_VERIFIED`, `SHIELD_INFEASIBLE`, `VALIDATOR_FAULT` or `SUPERSEDED_BY_NEWER`.
`TTL_EXPIRED` and `LATENT_STALE` also ask the fast loop for a fresh interrupt (J4).

Authority is fixed: shield, then allostasis (speed cap, stop line), then amygdala attenuation,
then the cerebellar chunk, then the basal-ganglia selection, then the cortical plan. Commands
that reduce motion (stop, slow) take effect at once; commands that add motion pass every check
of the D-bus.

## Data flow of one decision

1. Thalamus encodes the views to `z_t` and scores novelty `o_t`.
2. A pending goal packet is validated and swapped in, or refused with a reason.
3. The milestone gate (Eq. 28) advances the pointer; progress resets the ladder.
4. The selector picks `u_t` under the mask; `P_omega` predicts `z_hat` and its dispersion; the
   solver integrates `K` Euler steps to a chunk; the chunk goes on the X-bus.
5. The LC-NE gate prices surprise against the wake threshold; the ladder escalates stalls and
   hard causes; an interrupt is raised if the cortex is needed.
6. The step is logged if the routing gate admits it.

Every brainstem tick, independently: time-index the chunks, cross-fade, attenuate, cap speed,
apply the stop line, project through the shield, write the actuators.

## Memory lifecycle

Online the device holds the FP16 fast loop with its adapters, the quantised cortical VLM and its
cache, and a small episodic write buffer (`platform/jetson.py: online_memory_plan`). When the
governor reports sleep pressure above threshold on an idle platform with thermal headroom, the
cortical VLM is unloaded and its memory is used for the FP32 training copy, adapter gradients,
the replay set and the rule verifier (`consolidation_memory_plan`). Both plans are checked
against the device limit before anything is loaded.
