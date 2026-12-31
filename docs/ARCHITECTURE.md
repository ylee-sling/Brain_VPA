# Brain-VPA: architecture

Reference: arXiv:2612.16461v1. This document describes how the code is laid out, what may
depend on what, which thread or process owns which piece of state, and how the three buses are
wired. Design choices that the paper leaves open are listed in `DECISIONS.md`.

## Repository layout

```
brain_vpa/
  contracts/            L0  clock.py, packets.py, buses.py, world.py, rules.py, timing.py,
                            cortical.py (NumPy only; timing.py: run-time histograms, one
                            writer each; cortical.py: the cortical contract, Milestone 17)
  numerics.py           L1  k-NN score, small geometry helpers
  threads.py            L1  thread pools: one BLAS thread in k-NN queries, worker plans
  torch_utils.py        L1  typed wrappers of PyTorch calls that lack annotations
  platform/             L1  traffic.py (Eq. 1, Prop. 1), jetson.py (profiles, memory plans),
                            resources.py (Eqs. 19-20, power and thermal sensors)
  embodiments/          L1  quadrotor.py (state layout, goal features, mock plant), rendering.py
    px4/                    adapter.py (PX4SITLPlantAdapter), link.py (offboard state machine),
                            mavlink.py (typed codec), frames.py, ports.py, perception.py,
                            supervisor.py, clock.py (PX4's clock on ours, TIMESYNC),
                            config.py (link, safety envelope, perception), fake.py (fake PX4,
                            lockstep loopback)
    gazebo/                 textures.py, world.py (worlds from scenarios), camera.py (views,
                            depth to points, voxel memory, simulation clock), wire.py (the
                            camera bridge's format; standard library only)
  cortex/               L2  planner.py, prompt.py, backends.py, text.py, worker.py (drains to
                            the newest request, cancels a superseded call), chat.py (the
                            OpenAI-compatible chat wire with images), vlm.py (the VLM
                            planner), admission.py (metric admission of its subgoals),
                            tape.py (record and replay of chat calls), doubles.py
                            (planners for drills), fake_server.py (a local chat server)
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
                            lockstep.py, interpreter.py (a flying process's garbage
                            collector, switch interval and CPU affinity; the collector's
                            pauses), placement.py (the device and precision of the
                            fast-loop models: CPU or CUDA in strict FP32, FP16)
  drivers/              L3  mavlink_udp.py (I/O thread of the PX4 link), fake_px4_udp.py,
                            gz_camera.py (I/O thread of Gazebo's camera, depth in shadow),
                            fake_gz_bridge.py (a fake camera bridge and PX4 in one process)
  training/             L3  vicreg.py, losses.py, data.py, shards.py (memory-mapped episode
                            cache), loader.py (split, step-indexed batches, prefetching
                            loader), common.py (configs, resume, fit loop),
                            train_stage1_jepa.py, train_pdown.py (P_down, G1),
                            train_stage2_flow.py, calibrate.py
  app/                  L4  assembly.py (composition root), calibration.py (one meaning of
                            --calibration), run_brain_vpa.py, run_px4_sitl.py,
                            consolidate.py, collect_dagger.py, run_eval.py, calibrate_wake.py,
                            gz_world.py (brain-vpa-gz-world), gazebo_plant.py (--plant
                            px4_gazebo of the mission tools), realtime_options.py (the flying
                            tools' interpreter, device and precision options)
  eval/                 L4  stats.py, scenarios.py, registry.py (Table 6), missions.py,
                            runner.py (paired runner, worker processes), report.py,
                            recorder.py, dagger.py, baselines.py, wake.py (theta_0 of
                            Eq. 27, tau of Lemma 1 and kappa_stale of Eq. 37 from held-out
                            flights), imagery.py (F3's aliasing and sensitivity checks),
                            realtime.py (missions in real time on PX4 SITL in Gazebo: a
                            session per simulator, the hold writer, the outcome from the true
                            pose, timing validity), timing_sweep.py (phase D's and E0's sweep
                            summary), inference_check.py (the models on each device and
                            precision beside the CPU in FP32), shield_ab.py (D3's A/B: the
                            shield on depth against the known map, world by world),
                            diagnosis.py (what held a flight, from its recording),
                            repeat.py (two flights of one evaluation, paired by world),
                            camera_study.py (the probe camera against the vehicle's, through
                            run 5's encoders), pdown_study.py (what limits P_down),
                            hold_study.py (why the selector holds early; D15's rule),
                            stall_audit.py (C0: where D13 (c) would declare stalls on
                            recorded flights), run6.py (run 6's registered readings, R1-R6);
                            probe.py and expert.py run inside the brainstem tick
  verification/         L4  source_scan.py, suites.py, report.py
configs/                    quadrotor_px4_sitl.yaml, sitl_px4.yaml, train_stage1.yaml,
                            train_pdown.yaml, train_stage2.yaml, consolidation.yaml,
                            dagger.yaml, eval_ablations.yaml, stack_run5_timing.yaml (runs
                            1-5's ell_max of 45 ms, for flights that replay run 5)
scripts/                    run_px4_sitl.py, sitl_sim.sh (one PX4 simulator: Gazebo or SIH),
                            gz_bridge.py (Gazebo's camera to a Unix socket; its own process,
                            under Gazebo's Python), pilot.sh (the one-day GPU pilot),
                            pilot_sitl.sh (run 5: the pilot on PX4 SITL in Gazebo, one
                            simulator, the fast loop on CUDA in FP32), run6_sitl.sh (run 6:
                            three seeds on run 5's data, the expert and the learner's two
                            arms on 200 worlds), timing_sweep.sh (M14's timing sweeps)
tests/                      test_mN_*.py per milestone (several each from M13 on),
                            test_px4_adapter.py (M7), test_configs.py, conftest.py
```

## Dependency rules

1. A layer imports only from lower layers. `contracts/` imports nothing but NumPy.
2. The eight regions (L2) never import each other. What two regions share lives in
   `contracts/`: the `Shield` protocol, `Pose`, `Observation`, `StepRecord`,
   `GovernorSettings`, recovery rules and the plan schema. `hippocampus/swr/` is the one
   exception: the offline engine trains the cerebellar and basal-ganglia models, so it imports
   them, and it never runs while the online stack does.
3. Only `models.py`, `runtime/`, `training/`, `app/`, `eval/` and `verification/` compose
   regions.
   `embodiments/` imports `contracts/` and `numerics.py` (and `pymavlink` in `px4/`);
   `drivers/` adds sockets and threads on top of it and is never on the fast path.
4. The cortex worker process imports `contracts/` and `cortex/` only; it does not load PyTorch.

`verification/source_scan.py` enforces rule 2 (`cross_region_imports`) and scans the fast path
(`scan_fast_path`) for locks, conditions, queues, sleeps and blocking I/O. Both run in the tests.
The fast path includes `eval/probe.py` and `eval/expert.py`: an attached collection probe, and
the expert it may call, run inside the brainstem tick. The rest of `eval/` runs off the hot
paths. Its recorder drains the probe's and the fast loop's collection rings as a background
party.

## Tiers, threads and processes

| Tier | Rate | Code | Owns (single writer) |
|---|---|---|---|
| Reflex | `f_b` = 100 Hz | `runtime/reflex_loop.py`, `brainstem/executor.py`, `amygdala/shield.py` | actuator port, efference copy, shield summary `b_t`, "shield active" |
| Fast loop | `f_d` = 50 Hz | `runtime/fast_loop.py` | X-bus publisher, I-bus raiser, D-bus swap, milestone pointer, ladder, "recover", shield index, pose and latent snapshots, the snapshot window, episodic log ring |
| Governor | `f_g` = 2 Hz | `runtime/governor_loop.py` | governor settings, energy and thermal state, governor source of the stop line |
| Cortex side | event-driven | `runtime/cortex_link.py` | D-bus submit, keep-alive and hand-off, cortex subscription of the I-bus, cortical-trace ring, plan ledger (deadlines, retries, verdicts) |
| Hippocampus writer | background | `hippocampus/episodes.py` | episodic store, episode book, sleep pressure |
| Cortex worker | own process | `cortex/worker.py` | the planner and the text encoder; the newest request only, a superseded call cancelled |
| Consolidation | offline, docked | `hippocampus/swr/daemon.py` | registry versions |
| Slow thread (threaded runs) | `T_d`, governor every `T_g` | `runtime/lockstep.py` (`ThreadedRunner`) | the governor's outputs above; plant supervisor (`supervisor_fallback`) |
| PX4 link (I/O thread) | 1 ms poll and every datagram | `drivers/mavlink_udp.py`, `embodiments/px4/link.py` | the MAVLink socket; PX4 telemetry, telemetry history and link status mailboxes; the clock map of PX4's time and the link's timing histograms |
| Gazebo camera (I/O thread) | every packet of the bridge | `drivers/gz_camera.py` | the camera socket; the frames and depth-points mailboxes of `GazeboPerception`; the simulation clock track; the voxel memory; the `camera.*` histograms |
| Camera bridge | own process | `scripts/gz_bridge.py` | Gazebo's subscriptions; the socket's send queue |
| Hold writer (between real-time missions) | `delta_b` | `eval/realtime.py` (`HoldWriter`) | the adapter's command mailbox while no stack runs (it is handed over with `release_writer`) |
| Mission monitor (real-time missions) | 20 ms | `eval/realtime.py` (`RealtimeSession.fly`) | the mission's outcome from Gazebo's true pose; the hand-over measurements |
| Operator | main thread | `app/run_px4_sitl.py` | `engage` and the operator's fallback request |

Every cross-tier value travels through a `LatestValue` mailbox or a bounded `SpscRing`; neither
blocks its reader or its writer, and both carry thread-identity guards that raise on a second
writer. The reflex tier and the fast loop contain no lock, wait or sleep.

Thread pools. The fast loop runs torch (OpenMP) and NumPy in one thread. A k-NN query
(`numerics.KnnScore`, the NOVEL bank and the latent support) runs its product with NumPy's
BLAS pool at one thread (`threads.single_thread_blas`): a multi-threaded product of a
2,048-frame bank competed with torch's spinning threads and made a decision ten times slower
(DECISIONS Q1). Evaluations fly missions in spawned worker processes, each with its own models,
a fixed number of torch threads and one BLAS thread, never more threads in all than CPUs
(`threads.plan_parallelism`); missions are independent, so the episodes do not depend on the
number of workers (Q2).

Two runners drive the tiers. `LockstepRunner` executes Algorithm 1 in virtual time on one
thread, with an emulated decision latency; every run with the same seeds is identical, which
is what Stage S0 and paired missions need. `ThreadedRunner` runs the reflex and fast tiers on
two threads against the wall clock as a functional test bed, with the governor and background
parties on an optional third thread. In Stage S1 the reflex tier moves to a C++20 real-time
thread behind the same interface.

## Plants

A plant implements `embodiments.quadrotor.Plant` (`observe`, `shield_observation`, `write`,
`step`) and is also the actuator port that the executor claims. `MockQuadrotor` is the
kinematic Stage S0 plant. `PX4SITLPlantAdapter` (`embodiments/px4/`) is the PX4 plant: its
four methods only read and publish mailboxes (`LinkPorts`), and `Px4Link`, a sans-IO MAVLink
state machine, does the offboard protocol on the I/O thread. Commands go to PX4 as local-frame
velocity setpoints, one per reflex tick, rotated with the yaw the shield checked; telemetry
comes back as the mock's state layout. The link owns the bring-up (prestream, OFFBOARD, arm,
climb), the fallbacks (hover on stale commands or telemetry, land after longer losses or on
request) and the hand-over to PX4 when PX4 or the operator takes control. For lockstep runs
`LoopbackPx4Plant` couples adapter, link and a fake PX4 in virtual time. See `PX4_SITL.md`.

Gazebo's camera (Milestone 14) is a *timed* perception source: `GazeboPerception` holds the
newest frame and its capture time, which the camera thread derives from Gazebo's clock, and
`observe()` pairs it with the pose and state of that time from the link's telemetry history,
while the shield keeps the newest pose. The fast loop decides only on a new frame. The bridge
is a separate process because Gazebo's Python bindings belong to the system's Python; it and
the camera thread share `embodiments/gazebo/wire.py`, which therefore imports the standard
library only. Real-time missions (`eval/realtime.py`) keep one adapter, link and camera thread
per simulator across missions and build a new stack per mission on them; between two stacks a
hold writer is the command mailbox's writer, so the link always has a fresh command. The
process's interpreter settings (`runtime/interpreter.py`) apply from a session's first opening
to its close: the threads that write commands (reflex, hold writer, MAVLink I/O) start on a
reserved CPU when one is set, every other thread and child process on the rest, and the garbage
collector can be frozen after the warm-up and kept off while a stack flies.

## Buses

| Bus | Payload | Sender ensures | Receiver guarantees |
|---|---|---|---|
| D-bus, cortex to subcortex | `GoalPacket` (Eq. 11) | typed packet, monotone `k`, `ack` of the interrupt answered, milestones inside the latent support, keep-alive within `T_C^max` | validation of epoch, TTL, staleness (Eq. 37), admissibility and shield feasibility; atomic swap at a chunk boundary; ACK or NACK; the fast loop never blocks; opt-in, a fence, an altitude band and `M_max` (J51, J52) |
| X-bus, fast loop to brainstem | `ExecutionChunk` | age at most `ell_max`; consecutive chunks agree on their overlap | capture-time indexing, cross-fade (Eq. 35), tolerance of `n_miss` missed decisions (Eq. 36), hold on expiry, shield on every tick |
| I-bus, subcortex to cortex and hippocampus | `InterruptPacket` (Eq. 12) | causes in `C` only, refractory period, hold until resolved | a packet with `ack = j` or an explicit hand-off to the terminal safe behaviour (`DBus.hand_off`, fenced by epoch: L4 at the fast loop's next decision; J49) |

A refused goal packet is answered with a NACK and one reason code: `SPEC_MISMATCH`,
`NON_MONOTONE_K`, `EPOCH_MISMATCH`, `CLOCK_SKEW`, `TTL_EXPIRED`, `LATENT_STALE`, `INADMISSIBLE`,
`SHIELD_PARAMS_NOT_VERIFIED`, `SHIELD_INFEASIBLE`, `VALIDATOR_FAULT`, `SUPERSEDED_BY_NEWER`, or,
where the opt-in bounds are on, `OUTSIDE_FENCE`, `OUTSIDE_ALTITUDE` or `MILESTONE_BUDGET` (none
of the three asks for a fresh interrupt; J51, J52).
`TTL_EXPIRED` and `LATENT_STALE` also ask the fast loop for a fresh interrupt (J4);
`SHIELD_INFEASIBLE` makes it raise BLOCKED with `b_t`, so the cortex replans around the obstacle.

Authority is fixed: shield, then allostasis (speed cap, stop line), then amygdala attenuation,
then the cerebellar chunk, then the basal-ganglia selection, then the cortical plan. Commands
that reduce motion (stop, slow) take effect at once; commands that add motion pass every check
of the D-bus.

## Data flow of one decision

1. Thalamus encodes the views to `z_t` and scores novelty `o_t` (k-NN distance over the
   calibrated scale; NOVEL after five consecutive decisions above 1).
2. A pending goal packet is validated and swapped in, or refused with a reason (staleness
   against `kappa_stale`, calibrated on held-out flights).
3. The milestone gate (Eq. 28) advances the pointer; progress resets the ladder. A progress
   event (A5) is a new best distance to the milestone by `delta_p`: the latent distance
   (`fast.progress: latent`), or the horizontal distance in metres to the milestone's waypoint
   (`metres`, 5 cm; D13 (c)), which evaluations under the geometric gate use with the stack's
   `T_det` of 2 s since run 6 (J41, J42); `D_0` and `delta_p` share the units, as Proposition
   10's bound needs. The gate's latent term uses `tau`, calibrated on held-out flights on the
   run-time goal route (Lemma 1); the geometric gate (random weights) and the combined gate
   add the waypoint precondition, a pose test since Milestone 14 (position and yaw).
4. The selector picks `u_t` under the mask; `P_omega` predicts `z_hat` and its dispersion,
   which the filter of Eq. (5) turns into `sigma_bar` (the statistic `sigma_lo` and
   `sigma_crit` are calibrated on); the solver integrates `K` Euler steps to a chunk (absolute
   commands; innovations on `a_bar` only in the K2 ablation); the chunk goes on the X-bus.
5. The LC-NE gate prices surprise against the wake threshold (`theta_0` calibrated by
   `brain-vpa-calibrate-wake`); the ladder escalates stalls and hard causes, a lasting
   condition (UNCERTAINTY, NOVEL) once per episode; an interrupt is raised if the cortex is
   needed. The decision report records what escalated and why each interrupt was raised
   (hard cause, gate wake, re-raise after a refused plan, timeout, link loss). With
   `ladder.t_settle_us > 0` an interrupt raised for an L3 replan waits, while the subcortex
   holds, until the vehicle is at rest or that time has passed (stop-then-snapshot).
6. The step is logged if the routing gate admits it.

Every brainstem tick, independently: time-index the chunks, cross-fade, attenuate, cap speed,
apply the stop line, project through the shield, write the actuators.

## The goal route

The cortex answers a request (snapshot latent `z_snap`; since Milestone 17 also the snapshot
window's capture pose and frames, J44) with every remaining milestone. The composer projects
each with `P_down(c_text, z_snap, g)`, where `g` is the milestone waypoint's goal feature
(`Embodiment.goal_feature`) at `PlanRequest.pose`: the snapshot's pose in lockstep; in real time
the newest pose when the request is built, which can be a decision later (the composer at the
snapshot's pose, with `t_snap` on the capture time, is run 7's design; J43, J44), and
replaces a goal outside the calibrated latent support by the nearest stored latent (G1,
`goal_support: retrieval`). Later milestones of a packet are therefore projected from an older
snapshot than their own segment. Training follows the same route: shards record each
decision's snapshot frame, pose and waypoint, `brain-vpa-train-pdown` learns `P_down` on
(instruction, current latent, later milestone latent) triples, and Stage 2 trains the selector
on the goal the frozen `P_down` composes from each decision's recorded snapshot
(`training.data.Episode.route_goals`), on the decisions with an active milestone
(`selector_decisions: active`, D15: where there is none the runtime holds itself; J39, J42).
The calibration's support scale and the flight calibration of `tau` use the same goals.
`P_down` lives in the model checkpoint next to the fast loop's state (not in its `state_dict`
or memory budget) and is read by the composer only.

## The cortical link (Milestone 17)

A request carries the contract of `contracts/cortical.py` (J43): the task, why the cortex is
asked (`origin`), the snapshot of the decision that raised the interrupt with its keyframes,
taken from the fast loop's snapshot window (J44), the last verdicts and the reply budget.
- **The VLM** (`cortex/vlm.py`) renders the request as text and frames on the chat wire (J45)
  and answers with metric subgoals anchored at a named keyframe's capture pose.
- **Admission** (`cortex/admission.py`) refuses a plan outside its bounds with reasons for one
  repair, and splits over-long legs when the repairs run out (J46, J48).
- **The deadline.** The link answers every request within `T_C^max` from its first sending,
  with a plan or with the epoch's hand-off on the D-bus, after which the fast loop goes to L4
  at its next decision (J49).
- **In real time** the worker process drains to the newest request and cancels a superseded
  call. The bridge thread sends the governor's pass budget (Proposition 1) and records every
  request in the plan ledger. A plan's TTL covers its reply time.
- **In lockstep** a planner on a virtual clock takes its own time (J50).
- **The receiver's checks.** By default they are Table 4's list. A fence, an altitude band and
  `M_max` can be turned on (`bus.fence_radius_m`, `bus.altitude_band_m`,
  `bus.max_milestones`; J51, J52), and live VLM flights turn them on.
- **A known limitation.** A planner that cannot be cancelled keeps its worker busy: each later
  request is handed off at its deadline, and restarting the worker is not built (J49).

## Memory lifecycle

Online the device holds the FP16 fast loop with its adapters, the quantised cortical VLM and its
cache, and a small episodic write buffer (`platform/jetson.py: online_memory_plan`). When the
governor reports sleep pressure above threshold on an idle platform with thermal headroom, the
cortical VLM is unloaded and its memory is used for the FP32 training copy, adapter gradients,
the replay set and the rule verifier (`consolidation_memory_plan`). Both plans are checked
against the device limit before anything is loaded.
