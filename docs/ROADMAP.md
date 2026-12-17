# Brain-VPA: roadmap

Reference: arXiv:2612.16461v1. Milestones M1 to M6 are complete; the repository is at the
verified pre-training state. M7, the PX4 SITL plant adapter, is implemented and tested against
a fake PX4; it has not yet run against a PX4 binary. M8, the evaluation harness and the DAgger
collector, is implemented and tested in Stage S0 (mock plant, PX4 loopback); no ablation has
been run with trained weights. M9 hardens the training infrastructure for GPU runs (resume,
validation, a bounded-memory data path, one meaning of `--calibration`, device safety). The
one-day NCP pilot ran it on a GPU: both stages converged, and the learner flew 0-2 % of 50
test missions. M10 fixes what the pilot's diagnostic found (`docs/DECISIONS.md`, N1-N7). The
second run reached 66 % with the expert and 58 % with the round-0 learner, and the round-1
learner fell to 10 %; M11 fixes the DAgger labels, NOVEL's calibration, the deadlock after an A3
refusal and the mock cortex's detours, and turns K5 off by default (R1-R5).
Gate labels (P1-P10, L1, C1, V1-V5) follow the paper and its verification script.

## Completed

| Milestone | Packages | Gates covered by tests | Tests |
|---|---|---|---|
| M1 Contracts | `contracts/` | P8 timing and Eq. (36), epoch fencing, TTL, Eq. (37), single-writer guards | 149 |
| M2 Fast subcortical and reflex core | `diencephalon/thalamus/`, `cerebellum/`, `amygdala/`, `brainstem/`, `models.py` | Table 3 parameter counts, K1 routing, Eqs. (2)-(8), P8 cross-fade rows, P9 with a bypass control, adapter bit-identity | 27 |
| M3 Selection and arbitration | `basal_ganglia/`, `association/`, `brainstem/lc_ne.py`, `runtime/` | L1 rows 1-8, C1, Eq. (28), P10 with a control, Eq. (27), closed loop in lockstep, source scans | 30 |
| M4 Allostasis and cortex | `diencephalon/hypothalamus/`, `platform/`, `cortex/`, `runtime/governor_loop.py`, `runtime/cortex_link.py` | P1 rows a-f, P3 rows a-h, P4 rows a-f, Eq. (25) by brute force, Eq. (26), memory plans, cortex over the buses, worker-process kill | 41 |
| M5 Hippocampus and consolidation | `hippocampus/`, `hippocampus/swr/` | 92.16 MB/h figure, Eqs. (13)-(15), P2 with three controls, V1-V5 each passing and failing, promotion criteria, registry rollback, Algorithm 2 end to end | 22 |
| M6 Training, app, verification | `training/`, `app/`, `verification/` | P6 rows a-d, P7 rows a-g, Eq. (30), K1-K5, delay identification, one-step Stage 1, Stage 2, calibration, runtime and consolidation | 15 |
| M7 PX4 SITL plant adapter | `embodiments/px4/`, `drivers/`, `app/run_px4_sitl.py` | frames, MAVLink codec, offboard bring-up and refusals, one setpoint per executor command, hover and land on stale commands or telemetry, operator take-over, PX4 offboard-loss control, envelope keeps the shield's constraints, full stack with cortex loss (LINK, L4, land), UDP in both connection modes, launcher | 35 |
| M8 Evaluation harness and DAgger collector | `eval/`, `app/collect_dagger.py`, `app/run_eval.py` | Wilson intervals of Section 1 and the 167-per-arm size of Section 4.1 reproduced; exact and asymptotic McNemar, Holm, sign test against closed forms; Table 6 registry coverage and override isolation; collection probe and decision trace leave the flight bit-identical; hot paths never wait on a stalled consumer; K3 perturbation, beta mixture, K5 tags, hindsight goals; shards from the mock and through the PX4 adapter train Stage 1 and Stage 2; paired runner determinism; A1 cortex modes, A2 monitor shield and attenuation switch, A4 baselines, A9 indexing switch | 26 |
| M9 Training infrastructure hardening | `training/shards.py`, `training/loader.py`, `training/common.py`, `app/calibration.py` | resume bit-identical to the uninterrupted run through the command line (both stages, VICReg queue, two workers, in-place log trimming, foreign states refused); validation without side effects (a run with it trains bit-identically to one without) and `best.pt` at the best step; identical batches in RAM, through the cache, in forked and in spawned workers; anonymous memory flat against the in-RAM loader (0.1 vs 60 MiB); a non-finite loss never overwrites a state; one calibration for run, eval and collect (fresh OOD monitor per mission, A5 `tau*` arms, A10 support bank); losses of both stages on fake tensors of a non-CPU device, with two mixing controls; host reads through `.cpu()` | 17 |
| M10 NCP pilot fixes | `models.py`, `training/`, `runtime/fast_loop.py`, `cerebellum/forward.py`, `eval/runner.py`, `eval/registry.py` | closed loop from collected expert demonstrations: Stage 2 reaches every goal with alignment above 0.7, and under K2 (negative control) fails with the output copying `a_bar` one for one (swap test of H4); routing switches recorded in checkpoints and a mismatch refused at every load path; `sigma_lo` and `sigma_crit` as quantiles of the replayed Eq. (5) statistic, with a raw-quantile control; a non-positive `tau` left out with a warning; NOVEL and UNCERTAINTY escalate once per episode across progress resets and re-arm; Eq. (30) in M3 units is scale-free and satisfied by an isometry at the VICReg spread that raw units penalise; goal-alignment metric | 13 |
| M11 Pilot run 2: DAgger round 1 | `eval/dagger.py`, `training/calibrate.py`, `app/calibration.py`, `diencephalon/thalamus/ood.py`, `contracts/buses.py`, `runtime/fast_loop.py`, `cortex/planner.py`, `training/common.py`, `eval/registry.py` | decisions held for a cortical reply keep the expert's label, and a round-1 retrain on them reaches every goal with alignment above 0.9 (pilot labels, negative control: it stops in mid-course); NOVEL's split-conformal scale bounds false alarms on new in-distribution worlds and fires on shifted latents (leave-one-out scale, control: fires on nearly all), with its `k` and sustain carried to the runtime monitor and the certified level reported; a first plan refused for a blocked sector is replanned around it (control: the mission never starts); sidesteps only where `b_t` blocks the way; K5 off by default and stated by every A7 arm | 8 |

Total: 387 tests (four of them check that the YAML files state the defaults), strict `mypy` on 117 source files, `ruff` clean, readiness report 12/12.

## Next: from pre-training to Stage S1

0. **Run 3** with the M11 defaults: collect round 1 afresh (the shards of runs 1-2 carry zero
   labels on held decisions and the old NOVEL scale shaped their flights), calibrate on 100
   episodes (half form the NOVEL bank; `eps = 0.05` needs 38 in all, and below 78 the scale is
   the largest calibration statistic), and fly the expert, the round-0 and the round-1 learners
   on the same 50 worlds. Open points, CPU numbers from the M11 reproduction:
   - *Round-1 learner.* It no longer collapses (9/20 against 5/20), but does not yet beat the
     round-0 learner (13/20). On the same round-1 data, flown without interrupts, Stage 2 on a
     Stage 1 retrained from scratch on the aggregate reaches 8/20 and 10/20 (two Stage 1 seeds;
     7/20 with another Stage 2 seed), and on the run-2 reproduction's Stage 1 15/20 (11/20 with
     interrupts). Where it fails, the selector holds about 1 m from the goal or goes forward
     with the goal to the side, while the goal feature `g_t` shows the offset: the selector also
     reads `z_goal`, the hindsight milestone frame in training but the snapshot latent at run
     time (untrained `P_down`). Next: train Stage 2 on the goal latent the runtime will supply
     (or train `P_down`), and keep the encoder across DAgger rounds or select Stage 1 by a
     closed-loop check.
   - *UNCERTAINTY.* `sigma_crit` is the per-decision 99 % quantile, so a mission raises it
     about once (expert 0.4-1.0 per mission, round-1 learner 1.7-3.3); an episode-level
     conformal calibration like R2's would bound the rate per mission.
   - *Staleness.* `kappa_stale = 0.5` (B9, a planning value) refuses replans as stale while the
     vehicle decelerates during a hold (expert: 0.85-1.5 refusals per mission).
   - The support bank (G1) is built like the old NOVEL scale (leave-one-out within one set).
   - The clocked cortex arm (A1.clocked) can fall behind when a replan takes longer than its
     period; its M8 test now flies a world without a blocker.
1. **Data.** Collect expert and on-policy episodes with `brain-vpa-collect` (M8): iteration 0
   with the expert driving, then DAgger iterations with trained checkpoints. In PX4 SITL this
   needs the collector attached to the threaded `brain-vpa-sitl` run (the recorder already
   drains on the slow thread; the launcher has no `--record` option yet) and a world whose
   obstacles the expert knows.
2. **Stage 1 and Stage 2 training** with the commands in the README. Validation reports
   representation health on `40 x 64 = 2560 >= 10 d` held-out latents (effective rank,
   per-dimension scale) in `train.jsonl`. Before full-scale runs, smoke-test both stages on
   CUDA and compare the first seeded losses with the CPU (fake-tensor tests check device
   placement, not numerics; `L_FEL`'s shielded-row branch runs only on a real device).
3. **Probes** for the two copycat hypotheses of Section 3.3.3 (clearance and expert innovation
   from frozen latents) before choosing between objective and representation remedies.
4. **Calibration** on held-out data of the target domain: conformal `tau`, dispersion
   thresholds, k-NN banks, plant delays, latency profile per power mode.
5. **PX4 SITL in the loop**: run the adapter (M7) against a PX4 SITL binary
   (`docs/PX4_SITL.md`), add a Gazebo or ROS 2 camera bridge for `perception.source:
   external`, and build a `MissionSuite` on it for the promotion gate.
6. **Measurements on the boards**: sustained DRAM bandwidth per power mode, resident memory
   with the quantised planner loaded, decision latency and age, power and junction temperature.
   These replace the planning values in `platform/jetson.py` and `hypothalamus/profiles.py`.
7. **C++20 reflex tier** behind the interface of `runtime/reflex_loop.py`.
8. **Hypothesis tests H1-H7** of the paper's evaluation plan, paired by seed, with
   `brain-vpa-eval` (M8) once checkpoints and calibration exist.

## Evaluation plan (not yet run)

The hypotheses H1-H7 and the ablations A1-A10 of the paper are decided by Stage S0 and S1 runs
with trained models; none has been run. Proposition gates are analytic and are the ones the
tests above cover.

M8 provides the harness: a registry of 49 arms covering every variant of Table 6, a paired
runner, the statistics and the DAgger collector. Arms by what they need:

| Kind | Arms | Status |
|---|---|---|
| runtime | A1 (3), A2 (4), A4 (3), A5 latent, precondition, dwell, A6 single and five heads, A7 Euler steps (3), A9 arrival indexing and fade widths (5), A10 projected and retrieved, each with and without the admissibility test (4) | flyable now with any checkpoint |
| training | A7 K1-K5 singly and combined (7), A8 (6) | flyable with a checkpoint per arm; training and collection overrides are declared |
| calibration | A5 conformal threshold | needs `brain-vpa-calibrate` output |
| consolidation | A3 none, unprioritized, skill-gated | need a sleep-cycle protocol (mission blocks with consolidation in between) |
| hardware | A9 single-threaded vs partitioned | threaded runtime on the target |
| missing | A3 full fine-tuning, A6 solver without `z_hat`, A10 generated goals | the switch does not exist yet |

Still to write: the sleep-cycle protocol for A3 (wake-rate decay, forgetting), the three
missing switches, the swap-sensitivity metric of A7 (a model-level measurement, not a mission
metric), the probes of step 3, process-parallel episode runs (one lockstep mission takes about
3 s of CPU per 15 s of flight with tiny models), and the hardware-in-the-loop harness.

## Out of scope for this release

Trained weights, hardware results, the 7-DoF manipulator preset beyond its `InterfaceSpec`
(`contracts.manipulator_spec`), and multi-agent operation.
