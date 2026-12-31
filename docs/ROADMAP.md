# Brain-VPA: roadmap

Reference: arXiv:2612.16461v1 (https://doi.org/10.48550/arXiv.2612.16461); the code is at
https://github.com/ylee-sling/Brain_VPA, and run 6's weights at
https://huggingface.co/ylee-sling/Brain-VPA.
Milestones M1 to M6 built the verified pre-training state. M7, the PX4 SITL plant adapter, was
tested against a fake PX4 and, since Milestone 14, has flown PX4 v1.17.0 with SIH and in
Gazebo. M8, the evaluation harness and the DAgger
collector, is implemented and tested in Stage S0 (mock plant, PX4 loopback); no ablation has
been run with trained weights. M9 hardens the training infrastructure for GPU runs (resume,
validation, a bounded-memory data path, one meaning of `--calibration`, device safety). The
one-day NCP pilot ran it on a GPU: both stages converged, and the learner flew 0-2 % of 50
test missions. M10 fixes what the pilot's diagnostic found (`docs/DECISIONS.md`, N1-N7). The
second run reached 66 % with the expert and 58 % with the round-0 learner, and the round-1
learner fell to 10 %; M11 fixes the DAgger labels, NOVEL's calibration, the deadlock after an A3
refusal and the mock cortex's detours, and turns K5 off by default (D1-D5). The third run reached
82 % with the expert, 78 % and 80 % with the round-0 and round-1 learners; its timeouts were all
blocked worlds, and its evaluations took 8 h. M12 makes decisions fast again (one BLAS thread in
k-NN queries), evaluates in parallel worker processes, accounts for every interrupt by origin,
calibrates the LC-NE wake threshold and adds an optional stop-then-snapshot at L3 (Q1-Q6), with
no change to any equation and no retraining. M13 prepares run 4, which retrains from scratch:
renderer-2 imagery, the stop-then-snapshot by default, same-episode Eq. (30) pairs (F1-F4), a
trained `P_down` on the runtime's goal route with a split-conformal support scale, Stage 2 on
its goal, and `tau` and `kappa_stale` calibrated on held-out flights (F5-F9). At CPU scale the
latent gate's arrival power is the open number (`docs/DECISIONS.md`, Milestone 13).
Milestones 14 to 17 are summarised after the table: PX4 SITL in Gazebo and runs 4 and 5 (M14),
the latent near arrival (M15), run 6 (M16), and the cortical VLM interface (M17).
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
| M12 Run-time and evaluation reliability | `threads.py`, `numerics.py`, `runtime/fast_loop.py`, `basal_ganglia/escalation.py`, `brainstem/lc_ne.py`, `embodiments/quadrotor.py`, `eval/runner.py`, `eval/recorder.py`, `eval/report.py`, `eval/wake.py`, `training/calibrate.py`, `app/run_eval.py`, `app/calibrate_wake.py`, `scripts/pilot.sh` | k-NN queries on one BLAS thread with bitwise-equal values; workers and threads never oversubscribe the CPUs, and one and two worker processes fly identical episodes; raise origins separate gate wakes from refusal re-raises (control: the wire causes cannot) and hard triggers, with alarm rates per trigger in reports; the calibration reads every held-out episode (control: a cap, reported); split-conformal `theta_0` from flights with the gate recording only, whose statistic decides exactly which flights wake, written to and loaded from the calibration; stop-then-snapshot at rest within its bound (control: in mid-flight without it) with `T_esc` unchanged; the pilot script | 17 |
| M13 Imagery and goal latents | `embodiments/rendering.py`, `embodiments/quadrotor.py`, `association/projectors.py`, `association/composer.py`, `models.py`, `training/data.py`, `training/loader.py`, `training/shards.py`, `training/train_pdown.py`, `training/train_stage1_jepa.py`, `training/train_stage2_flow.py`, `training/calibrate.py`, `eval/wake.py`, `eval/missions.py`, `eval/runner.py`, `eval/report.py`, `app/run_eval.py`, `app/calibrate_wake.py`, `scripts/pilot.sh` | stop-then-snapshot by default with every wait reported; the per-flight UNCERTAINTY sustain as a split-conformal order statistic, applied only on request; renderer-2 frames that depend on the place alone, move continuously with the pose and are bitwise equal across processes and plants, with renderers recorded and mismatches refused; Eq. (30) on same-episode pairs outside the VICReg batch, with the M3 stretch; the training goal route equals the composer's, milestones planned from an earlier snapshot included (control: the goal slots of `S` point elsewhere); `P_down` on later-milestone triples, only where the milestone was reached, resumed and carried bit-identically into Stage 2 (control: `goal_source: pdown` without one is refused); a split-conformal support scale and the fallback rate in reports (controls: a support that admits nothing and one that admits everything); `tau` per decision (Lemma 1, marginal over calibration sets) and per debounced milestone segment (control: the per-decision `tau` fires falsely in most segments); `kappa_stale` bounds refusals, admits its order statistic, and is not written when it admits unrelated places (controls: well below, forced); the oracle goal is the encoded arrival view | 44 |
| M14 Gazebo and PX4 SITL in the loop | `embodiments/px4/`, `embodiments/gazebo/`, `drivers/`, `runtime/interpreter.py`, `runtime/placement.py`, `runtime/fast_loop.py`, `amygdala/shield.py`, `eval/realtime.py`, `eval/imagery.py`, `eval/timing_sweep.py`, `eval/inference_check.py`, `eval/shield_ab.py`, `eval/report.py`, `eval/wake.py`, `app/`, `scripts/sitl_sim.sh`, `scripts/gz_bridge.py`, `scripts/pilot_sitl.sh`, `scripts/timing_sweep.sh` | milestones as poses and the clamped per-flight sustain (control: a waypoint yaw 90 degrees off never passes); arming readiness, PX4's status texts, the clock map and `TIMESYNC` against a fake PX4 (controls: a denied arming fails at once, delayed packets do not move the map); worlds bitwise equal across processes, the wire format with corrupt packets dropped, frames paired with the pose of their capture time (control: the newest pose is off by speed times latency), a decision per new frame, depth points against the known map; missions in real time with hand-overs inside the command timeout (control: without the hold writer the link hovers, then lands) and timing validity per flight (control: an injected stall); the interpreter's settings and the records that tell a late tick from a stopped process; the fast loop on its models' device with every host read through `.cpu()` (controls: CPU noise on a device raises, a planted host read is found), strict FP32, the `T_age` floor; where each flight's models ran; the depth shield's points (height band, one point per column), the shield's memory walk against the walk as it was (control: skipping a repeated observation differs), and the A/B's pairing (control: a mismatched pair is refused) | 131 |
| M15 The latent near arrival and the next run's settings | `eval/diagnosis.py`, `eval/repeat.py`, `eval/camera_study.py`, `eval/pdown_study.py`, `eval/hold_study.py`, `contracts/clock.py`, `models.py`, `training/train_stage2_flow.py`, `embodiments/px4/`, `app/`, `scripts/sitl_sim.sh` | the post-flight record leaves flights unchanged (equal digests with and without it); the repeatability pairing refuses pairs whose settings, shields or worlds differ; the camera study's encoder path bit for bit against the fast loop's float path (control: unscaled frames), its sign check (control: mirrored attitudes stop it), fidelity, replay, sensitivity, channel swaps and supersampled depth on the fake simulator; `P_down`'s learning curve from scratch, its ceilings and its probe (control: a projector on another device and type); the chunk tail recorded in checkpoints and refused when it starts after the stack's; the depth shield and `ell_max` 60 ms as the defaults, equal in the stack and Stage 2; the camera bridge without the user's site-packages (control: a Python without the bindings is refused before Gazebo starts); retrieval from an earlier flight with its own-donor and swapped controls (control: a placement 2 m off voids the verdict); why the selector holds, on stub selectors driven by the goal latent, the goal feature and neither, with flight choices repeated decision by decision (control: choices the selector did not make give no verdict) | 69 |
| M16 Run 6, the selector's training decisions and progress in metres | `training/data.py`, `training/shards.py`, `training/common.py`, `training/train_stage2_flow.py`, `models.py`, `basal_ganglia/milestone_fsm.py`, `runtime/fast_loop.py`, `eval/dagger.py`, `eval/diagnosis.py`, `eval/hold_study.py`, `eval/stall_audit.py`, `eval/run6.py`, `eval/stats.py`, `app/run_eval.py`, `app/calibrate_wake.py`, `scripts/run6_sitl.sh` | the selector's cross-entropy on the decisions with an active milestone only, the solver's losses and gradients the same bit for bit under both settings (control: under `all` the other decisions carry gradient); the flag of those decisions recorded by DAgger, derived for run 5's shards and kept by the cache, which is rebuilt once for it (control: the same stripped cache labelled current is served without it), and data without it refused; a tiny Stage 2 on shards whose only holds follow a completed plan learns to hold near a waypoint under `all` and not under `active`; D15's rule at its bars; progress in metres at every 5 cm gain and at no smaller one, a stop 0.8 m short declared stalled after 2 s (control: latent progress at 60 s declares nothing in 20 s), Proposition 10's bound in metres, and latent progress still the stack's own default, report for report; C0's would-stalls on synthetic recordings (controls: a steady approach and a fast turn make none); run 6's readings R1-R6 at their rules' boundaries and against hand counts, Cochran's Q against a table worked by hand, and reports that flew other settings, other worlds or another shield refused; the defaults run 6 decided (controls: run 5's settings by name, the other gates, the wake calibration and the collection) | 46 |
| M17 The cortical VLM interface and its multi-rate contract | `contracts/cortical.py`, `contracts/buses.py`, `contracts/rules.py`, `cortex/chat.py`, `cortex/vlm.py`, `cortex/admission.py`, `cortex/worker.py`, `cortex/tape.py`, `cortex/doubles.py`, `cortex/fake_server.py`, `runtime/cortex_link.py`, `runtime/fast_loop.py`, `eval/missions.py`, `eval/realtime.py`, `app/assembly.py` | the contract's types at their bounds, with read-only arrays and frames never copied; the anchoring transform against the embodiment's goal feature (control: anchored at a later pose, off by the travel); one snapshot window per decision, a context before its interrupt and none after a suppressed raise (control: the two-mailbox read takes the newest pose), flights equal with and without it; the chat wire against a local fake server, one body for every endpoint setting, a deadline and a cancellation during prefill ending the call on time (control: without the cancellation), a remote host refused without its opt-in; admission's eight reasons at their boundaries and block 2's bounds within 1 nm (control: without admission a waypoint 30 m out is installed); the failure reply, a superseded call cancelled (control: in order), a hung call handed off at its deadline (control: the heartbeat alone), a hand-off at L4 within one decision; the closed loop at 0.2-20 s by seven faults, every proposal a named outcome and the fast loop chunk for chunk the flight without cortical traffic until the D-bus judged (controls: the token model, supersession); Propositions 9 and 10 against a silent, lying and flooding cortex (control: without `M_max` no L4 in five `T_esc`) and the D-bus's fence and altitude band (control: off, a waypoint 60 m out is flown); the real-time path on the fake simulator | 173 |

Total: 867 tests (four of them check that the YAML files state the defaults), strict `mypy` on 154 source files, `ruff` clean, readiness report 12/12.

M14, Gazebo and PX4 SITL in the loop, by phase: phase 0 (milestones as poses, the
per-flight UNCERTAINTY sustain by default; `docs/DECISIONS.md` Y1-Y6, 14 tests), phase A
(PX4 bring-up, PX4's clock and run-time timing, flown against PX4 v1.17.0 with SIH and in
Gazebo, here and on the NCP L4 server; Z1-Z10, 19 tests), phase B (worlds generated from
scenarios, Gazebo's camera through a bridge process, frames paired with the pose of their
capture time, a decision per new frame, depth points in shadow, renderer 3, the compass
aligned; G1-G11, 30 tests; on the L4 2026-12-22) and phase C (missions in real time: a session
per simulator, a hold writer between missions, worlds swapped in, the outcome from Gazebo's
true pose, timing validity per flight, `--plant px4_gazebo` for the mission tools,
`brain-vpa-sitl --record`, `scripts/pilot_sitl.sh`; U1-U10; block C on the L4 2026-12-22: the
expert 50 of 50, the exit not met on timing alone) and phase D (the flying process's interpreter
as a setting: the garbage collector, the switch interval, CPU affinity, the depth shadow's rate;
records that tell a late tick from a stopped process; validity by outcome, H1 as targets; the
pose test at 10 degrees on Gazebo; the depth shadow in arrays; a chunk's arrival at its
publication in real time; the timing sweep; J1-J8). Block D (the L4, 2026-12-22): the expert 379
of 380 with no collision and every flight timing-invalid, because the full-size fast loop on
the CPU takes 50-320 ms per decision beside the simulators; E0 runs it on the GPU (the device
seam the Jetson needs too; `--device`, `--precision`; strict FP32; the governor's `T_age` at
least `ell_max` on Gazebo; the inference check; J9-J14), and block E0 set run 5's settings
(J15-J17). Run 5 (the L4, 2026-12-23 and 24) trained, calibrated and evaluated on Gazebo frames
in real time: no collision or contact in 2,050 flights; with the geometric gate the expert flew
50 and 49 of 50 test worlds and the learner 47 and 44; the latent gate has no arrival power on
`P_down`'s goals and little on the oracle's; 5.5 % of evaluation flights were timing-invalid,
most by 1-2 ms of chunk age. D3's A/B met its rule for both policies, so the shield reads the
depth memory by default from the next run (J22-J26).

M15, the latent near arrival and the next run's settings (2026-12-25 to 29; on the L4 one
flight phase, the rest probes and offline studies): every flight's report says what held it
(J27), and a pairing measures repeatability; the probe-camera study (J28) shows that attitude
is the oracle's gap and that one `tau` is worth about a pixel of image shift (J30, J31), and
that silhouette flips are not the cause (J35); the round-1 learner's outcomes vary between two
flights of one evaluation about as much as depth and the map differed, and in 8 of its 15
failures its own selector held (J32); the shield on depth, `ell_max` 60 ms and a checked
chunk-tail record are the code's defaults (J33); `P_down` is limited by neither its data nor
its model, and its goals have no arrival power (J34); a goal retrieved from an earlier flight
reaches about half of the goal frame's own power (J36); the round-0 selector's early holds
follow the goal feature, and every hold label the selector trains on is a decision the runtime
holds itself (J37). Run 6's design is J38.

M16, run 6 (2026-12-29 and 30; on the L4 two checks without a flight, then the run): Stage 2 can
train its selector on the decisions with an active milestone only (D15), which removed the
round-0 selector's early holds offline (J39); the ladder's progress can be counted in metres to
the milestone's waypoint with the stack's `T_det` of 2 s (D13 (c)), which replayed on run 5's
recorded flights declares no stall in the expert's and one in 25 of the learner's 30 timeouts
(C0, J40). Run 6 trained three seeds on run 5's 800 episodes and flew 200 paired test worlds by
readings registered before it: no collision, contact or timing-invalid flight in 1,400; the
expert 194 of 200; the learner 464 of 600 at run 5's settings and 509 with D13 (c), better by
0.075 per world (p = 1.1e-05) and no less safe, with no failure a selector's hold (J41). Both
are the code's defaults: evaluations under the geometric gate fly D13 (c), and Stage 2 trains
the selector on active decisions (J42).

M17, the cortical VLM interface and its multi-rate contract (2026-12-30 and 31; on the L4 two
read-only blocks and no flight). What was built:
- the contract a cortex receives and may emit (J43), and one snapshot window per decision that
  ties a request's snapshot to its latent (J44);
- a backend-agnostic chat wire for multimodal Gemma 4, loopback by default (J45);
- admission of a VLM's metric subgoals, with repair and split (J46), at bounds from run 5's
  held-out goal features, 4.0 m and 0.1 m (J48);
- a link that answers every request within `T_C^max`, with a plan or an explicit hand-off
  to L4 (J49).

Run 6's L3 episodes were read (J47): a third of the learners' L3 interrupts got no judged
reply. Doubles prove the link in closed loop (J50): 70 lockstep flights at 0.2-20 s of
latency by seven faults, each verdict when the planner's time said, and the fast loop chunk
for chunk the flight without cortical traffic until the D-bus judged.

Against an adversarial cortex, Propositions 9 and 10 hold, with one exception (J51): a
cortex that re-issues its plan can keep a mission from L4, because Proposition 10's mission
bound assumes `M_max`. The D-bus can now enforce `M_max`, and admission's fence and altitude
band too (J52); all three are opt-in, for live VLM flights and run 7. Default flights are
unchanged: the 13 arm digests equal `main`'s. Block 3, the load double and its timing
sweep, is the entry gate for a live Gemma 4 (J53).

## Next: from pre-training to Stage S1

0. **Milestone 18: a live VLM.**
   - Name Gemma 4's variant (E2B or E4B) and its quantisation, and set `cortex_params` from
     them (J45).
   - **The entry gate: block 3** on the L4, the load double and its timing-sweep cell (J53).
     With the planner capped by Proposition 1, the fast loop's 99th-percentile latency may
     rise by at most 10 % (to 19.1-20.2 ms from run 6's 17.4-18.4 ms), and the timing gates
     must pass.
   - Then each server (llama-server, Ollama, vLLM) is checked with Gemma 4 on the chat wire,
     and the prompt meets a real model.
   - The first live arm flies in lockstep on the mock plant, then in SITL, with the D-bus's
     fence, altitude band and `M_max` on (J51, J52).
1. **The flights that stall** (after run 6: `docs/DECISIONS.md` J41 and J42; the follow-up
   there is exploratory). With D13 (c) the learner flies 84.8 % of 200 test worlds over three
   seeds and the expert 97.0 %. The learner's flights that declare no stall succeed like the
   expert's (96.1 %); those that declare one, a quarter of them, succeed in half, and they are
   73 of its 91 failures. The stalls come on the goal's milestone, about 1.35 m from its
   waypoint, about when a successful flight ends; 38 of the 91 failures end in an L3 replan with
   the subcortex holding. To measure before the next run is designed, from J27's record and the
   recorded flights: what stops the approach there (the solver's command, the speed cap, the
   selector's primitive), and what the L3 waits wait for. Open with it:
   - collection and the wake calibration under D13 (c), which J42 left at the collection's
     settings because run 6 did not fly them otherwise;
   - a second DAgger round on the new defaults (round 1 never beat round 0, J26), and whether
     D15 raises success, which run 6 had no arm to show (on the mock plant at test scale a tiny
     policy flew 17 of 25 with it and 21 without, J42);
   - as before run 6: a retrieval arm (J36; back as A10 once an attitude remedy is measured)
     and a Stage 1 change (levelling the frames or attitude augmentation, Eq. (30)'s targets
     from (M3)'s estimates), which wait for a Stage 1 study;
   - from Milestone 17, for run 7:
     - `M_max` on, above the most milestones any of run 6's flights installed, A1.clocked
       included (J51);
     - the D-bus's fence and altitude band on (J52);
     - the composer at the snapshot's pose, with `t_snap` on the capture time (J43, J44);
     - a turn bound for admission once live proposals exist (J48);
     - and why each L1 attempt's 0.5 to the wake gate sends D13 (c)'s flights to L3 (J47).
2. **Data.** Collect expert and on-policy episodes with `brain-vpa-collect` (M8): iteration 0
   with the expert driving, then DAgger iterations with trained checkpoints; on PX4 SITL in
   Gazebo with `--plant px4_gazebo` (or `brain-vpa-sitl --record` on a running world).
3. **Stage 1 and Stage 2 training** with the commands in the README. Validation reports
   representation health on `40 x 64 = 2560 >= 10 d` held-out latents (effective rank,
   per-dimension scale) in `train.jsonl`. Before full-scale runs, smoke-test both stages on
   CUDA and compare the first seeded losses with the CPU (fake-tensor tests check device
   placement, not numerics; `L_FEL`'s shielded-row branch runs only on a real device).
4. **Probes** for the two copycat hypotheses of Section 3.3.3 (clearance and expert innovation
   from frozen latents) before choosing between objective and representation remedies.
5. **Calibration** on held-out data of the target domain: conformal `tau`, dispersion
   thresholds, k-NN banks, plant delays, latency profile per power mode.
6. **PX4 SITL in the loop** (Milestone 14): the adapter has flown PX4 v1.17.0 with SIH and in
   Gazebo, here and on the NCP L4 server (`docs/PX4_SITL.md`, Z1-Z10), on Gazebo's camera
   (G1-G11), through missions in real time (U1-U10) and through run 5 (J15-J26); next a
   `MissionSuite` on it for the promotion gate.
7. **Measurements on the boards**: sustained DRAM bandwidth per power mode, resident memory
   with the quantised planner loaded, decision latency and age, power and junction temperature.
   These replace the planning values in `platform/jetson.py` and `hypothalamus/profiles.py`.
8. **C++20 reflex tier** behind the interface of `runtime/reflex_loop.py`.
9. **Hypothesis tests H1-H7** of the paper's evaluation plan, paired by seed, with
   `brain-vpa-eval` (M8) once checkpoints and calibration exist.

## Evaluation plan

The hypotheses H1-H7 and the ablations A1-A10 of the paper are decided by Stage S0 and S1 runs
with trained models. Runs 4 to 6 flew trained checkpoints in paired evaluations of a few arms,
which set the code's defaults (J22-J26, J41, J42). None of them decides a hypothesis or a full
ablation of Table 6. Proposition gates are analytic and are the ones the tests above cover.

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
metric), the probes of step 4 and the hardware-in-the-loop harness. (Process-parallel
episode runs exist since M12.)

## Out of scope for this release

Hardware results, a live VLM (Milestone 18), the 7-DoF manipulator preset beyond its
`InterfaceSpec` (`contracts.manipulator_spec`), and multi-agent operation. Run 6's trained
weights (three seeds, with their calibrations and evaluation reports) are published at
https://huggingface.co/ylee-sling/Brain-VPA.
