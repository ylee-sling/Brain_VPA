# Brain-VPA: decisions log

Choices made where the paper leaves a detail open, or where an implementation needs a
concrete form. Each entry gives the decision and the reason. Equations, propositions and
remedy labels refer to arXiv:2612.16461v1. Values called *planning values* are not
measurements and must be identified on the target before any Stage S1 claim.

## Confirmed by the author

| # | Decision |
|---|---|
| A1 | Goals are latent milestones `R^{M x 256}` (Eq. 11). `GoalPacket.goal_features` (`R^{M x 4}`, or `R^4` tiled) is optional and carries Aero-VPA waypoints. |
| A2 | Cross-fade window `w = 10_000 us` at 50 Hz, which cannot overlap. The blender also handles overlapping fades (bounded by `L_a + 3 eps_c / w`, Prop. 8). |
| A3 | Action channels `(v_x, v_y, v_z, yaw_rate)` in the body frame [m/s, rad/s], set by `InterfaceSpec`. |

## Contracts (Milestone 1)

| # | Decision | Where |
|---|---|---|
| B1 | The allostatic envelope `B` has the fields `energy_budget_j`, `theta_max_c`, `v_ref_mps`, `time_budget_us`. | `AllostaticEnvelope` |
| B2 | A keyframe in `I_j` is a time-stamped latent with an optional raw-frame handle. | `Keyframe` |
| B3 | `Gamma^(m)` is a conjunction of linear inequalities `a @ S <= b`, the SMT-decidable fragment of Section 3.1. | `SymbolicPrecondition` |
| B4 | `H_t` in the X-bus payload is the number of knots and must equal `H` of the specification. | `ExecutionChunk` |
| B5 | The age for the TTL is `now - t_snap`; an age equal to the TTL is within it. | `GoalPacket` |
| B6 | A refusal for staleness or TTL expiry asks for a fresh interrupt (J4); a refusal for shield sector feasibility raises BLOCKED with `b_t` (D3). | `SwapResult` |
| B7 | A goal outside the free-range histogram is accepted unless `refuse_unobserved_sector` is set; safety rests on the shield (Prop. 9). | `DBusConfig` |
| B8 | The refractory period is global over all causes, as in Algorithm 1. | `IBus` |
| B9 | `DBusConfig` has no defaults for `kappa_stale`, `T_C^max` and the minimum free range; `config.BusConfig` supplies uncalibrated starting values (0.5, 15 s, 1.0 m; `T_ref` 0.5 s). | `config.py` |
| B10 | D-bus validation order: specification, monotone `k`, epoch fencing, clock skew, TTL, staleness, admissibility, `xi_Pi` in `Xi`, shield sector feasibility. Each refusal carries a reason code. | `DBus` |

## Interfaces and state

| # | Decision | Reason |
|---|---|---|
| I1 | Quadrotor state `S_t` (17): 0-3 measured velocity and yaw rate, 4-7 quaternion, 8 altitude, 9-12 goal offset in the body frame, 13-16 efference copy. | Matches `d_s = 17` and the 1073-wide conditioning of Table 3. |
| I2 | K1 removes state slots 0-3 and 13-16 from `e_t`; the conditioning is 1065 wide. `ModelConfig.k1 = false` restores 1073 for the ablation arm. | Section 3.3.3: neither `a_bar` nor measured velocity may reach the solver. |
| I3 | `goal_features` in a packet are waypoints `(x, y, z, yaw)` in the odometry frame; the embodiment adapter converts them to body-frame offsets at every decision. | A packet must stay valid while the vehicle moves. |
| I4 | Row `i` of a chunk `A_t` is the knot at `t_cap + (i + 1) Delta`; the knot at `t_cap` is the executed command from the brainstem's own record. | Keeps the reference continuous at the capture time without trusting the model for the present. |
| I5 | All times are `int64` microseconds from one monotonic clock; tier periods must nest exactly. | Proposition 8 has integer boundary cases. |
| I6 | `ModelConfig.nu = 5` decisions (0.1 s at 50 Hz) is the prediction stride of `P_omega`. | Aero-VPA predicts 0.1 s ahead. |
| I7 | `StepRecord` carries the plan number `k`, and the free range per sector with the retrace flag from `b_t`. | Replay needs the plan context, and rule guards (Eq. 18) range over `b_t`; V5 could not be evaluated otherwise. |

## Reference architecture

| # | Decision | Reason |
|---|---|---|
| M1 | Encoder: ViT, width 384, depth 6, 6 heads, patch 16, pre-norm blocks, plus `W_cc`: 11,171,200 parameters on 4 x 128 x 160 and 11,117,440 on 3 x 224 x 224. `encoder: vit_s` uses depth 12 (21.8M). | Reproduces Table 3 exactly. |
| M2 | Forward model: 5 heads, each an MLP 292-512-512-256 on `[z, Embed(u), a_bar]`, residual on `z`: 2,720,000. | Table 3. |
| M3 | Solver: 4 pre-norm blocks, width 256, 4 heads, separate q, k, v, o matrices, 4x MLP: 3,572,484 with the 1073 conditioning, 3,570,436 under K1. | Table 3. |
| M4 | Rank-8 adapters on solver q, k, v, o and both MLP matrices, and on the three layers of each forward head: 251,296 per skill. Output and input projections are not adapted. | Matches the 0.25M of Section 3.1; extra traffic 1.84 %. |
| M5 | New selector logits and embedding rows are separate parameters; old ones are never re-allocated. | Makes Proposition 2 hold bit for bit, not only numerically. |

## Shield and executor

| # | Decision | Reason |
|---|---|---|
| S1 | `Pi` is a discrete-time barrier filter on velocity: for each obstacle point, `n . v >= -gamma h / delta_b`; if the iterative projection fails, the command is zero. | Zero parameters, deterministic, forward invariant for the commanded velocity (hypothesis of Prop. 9). |
| S2 | Default `Xi`: margins 0.55, 0.55, 0.80, 1.00 m; `gamma` 0.012, 0.010, 0.008, 0.005 (about `delta_b / T_r`); caps 2.0, 1.5, 1.0, 0.5 m/s. | With dead time and lag a per-tick `gamma` near 1 lets the vehicle arrive too fast. Planning values. |
| S3 | Shield back-off (L1) retraces a breadcrumb trail of past positions. | A recovery that needs no map and no model. |
| S4 | One writer per actuator port, enforced by a claim at construction and thread-identity guards on every mailbox. | Rule A1. |

## Arbitration

| # | Decision | Reason |
|---|---|---|
| R1 | One interrupt is outstanding at a time. It is raised when the ladder starts an L3 attempt, when the D-bus asks for a fresh one (stale or expired plan), or when the cortical link expires. | The I-bus contract: raise, hold, then a packet with `ack = j` or a terminal hand-off. |
| R2 | L1 is shield back-off, L2 is re-selection with the stalled primitive masked, or a consolidated rule if one matches. A rule that works keeps the cortex asleep. | Hypothesis H5 measures exactly this. |
| R3 | Progress events are milestone advances and improvements of the best distance by `delta_p`. Steps of a recovery rule do not count; plan completion does. | Proposition 10 needs a counter that cannot be reset without progress. |
| R4 | A plan installed at L1-L3 does not reset the ladder; only a progress event does. A hard cause can only move the ladder forward, and never later than nominal timing. | Keeps `T_esc` a true bound under replanning. |
| R5 | `BUDGET` is raised only while a plan is active. Without a plan the vehicle already holds. | Nothing to interrupt. |
| R6 | An episode stays on record from the first sign of trouble until progress resumes, plus 10 decisions (`StepFlags.EPISODE`). | Replay needs contiguous recoveries, which a 1/25 reservoir would not give. |
| R7 | Routine records are stored in windows of 24 consecutive decisions at a mean rate of 1/25. | An action chunk (16 knots) can only be rebuilt from consecutive records; rehearsal needs chunks. |

## Hypothalamus

| # | Decision | Reason |
|---|---|---|
| H1 | `P_act(v) = p0 + k v^2`. For fixed `chi` the objective of Eq. (25) is convex in `v_bar`, so the best speed is the interior optimum clipped by the three upper bounds, and enumeration over `X` is exact. | Tested against a grid search. |
| H2 | If no configuration fits with the cortex awake, the governor denies cortical compute (pass budget 0) and chooses as if the cortex were asleep. If none fits at all it publishes `budget_infeasible`, a zero speed cap and a stop request. | The loop is protected by capping the cortex. |
| H3 | `d_free` is the free range in the sector of the commanded velocity and its two neighbours; when hovering, the minimum over all sectors; never more than the sensing range minus the margin. | Proposition 4 is about motion towards an obstacle. |
| H4 | A plan's envelope sets an energy floor (energy at installation minus its budget) and may tighten `Theta_max`. | Gives `B` of Eq. (11) an effect. |
| H5 | `planning_profiles` fills `T_age`, `l_99`, `P_cmp` and `q` from the roofline model (Eq. 21) and stated assumptions. `brain-vpa-calibrate --profile-latency` measures latency on the machine it runs on. | Profiles are measured quantities; none exist yet. |
| H6 | Power modes: Orin Nano 7 W and 15 W at 68 GB/s, 25 W (Super) at 102 GB/s; Orin NX 10, 15, 25, 40 W at 102 GB/s. Runtime memory limit 5.5 GB (8 GB board, given) and 12 GB (16 GB board, chosen). System reserve 2 GB, cortical cache for 28 layers x 2048 width x 2048 tokens. | Planning values for the memory and bandwidth budgets. |

## Cortex

| # | Decision | Reason |
|---|---|---|
| C1 | The cortex is a `Planner`: `PlanRequest -> PlanResponse`. The cortical code `h^(m)` of a milestone is the frozen text embedding of its description; `P_down` is a residual on `z_snap`, zero at initialisation. | A text-only planner produces no latents (G1). An untrained projector proposes "stay here". |
| C2 | `HashTextEncoder` (deterministic feature hashing) is the default text encoder; CLIP ViT-B/32 is optional and loads local weights only. | Offline CI; no downloads. |
| C3 | Backends: in-process `llama-cpp-python`, and an OpenAI-compatible completion endpoint for `llama-server` and `trtllm-serve`. Hosts other than loopback are refused. | 100 % local. |
| C4 | Decoding is sliced; a token bucket books the passes of a slice before it is decoded, at the rate the governor publishes. | Proposition 1 at run time. |
| C5 | The planner states rules as drafts that point at milestones of the same plan; the goal composer inserts the composed latents. | A planner cannot write `z_g`. |
| C6 | The planner runs in a worker process behind a pipe; a bridge thread relays to the buses and sends keep-alives only while the worker is heard. | A dead or slow planner ends in `LINK` and L4, and never delays a decision (G4). |
| C7 | A retrieved goal is the nearest stored latent that passes the support test itself; the support bank is kept at FP16, the precision of the D-bus. | "In-support by construction" then holds exactly. |

## Consolidation

| # | Decision | Reason |
|---|---|---|
| W1 | Segment boundaries are placed where the forward surprise crosses the calibrated quantile (in either direction), at proprioceptive events and at sub-goal switches. | "Start/stop boundaries": a stretch that is surprising throughout stays one segment. |
| W2 | Novelty (Eq. 15) is computed on the solver's own targets. Under K2 these are innovations, so a steady command carries no novelty whatever its size. | Follows from K2 and Eq. (15) as written; noted because it is not obvious. |
| W3 | Novel segments are clustered by leader clustering on normalised latent displacement and mean chunk. | Deterministic, no hyper-parameter beyond a radius. |
| W4 | The installer trains a deep copy, then measures the largest change of any old-primitive output and refuses to return the copy unless it is exactly 0.0. | Proposition 2 as a run-time check. |
| W5 | V2 holds if the rule's cause differs, its priority differs, or Z3 proves the guards disjoint under domain facts (`m >= 0`, free ranges at least the minimum, the minimum attained, retrace flag 0 or 1). A solver timeout counts as overlap. | Sound by default. |
| W6 | Promotion: paired one-sided normal bound on the success difference; rates may not increase beyond a tolerance; the wake rate on anomalies must fall. | Criteria (a)-(c). With few missions the bound is wide by design. |
| W7 | The registry is a directory of immutable versions with an atomically replaced `CURRENT` file; rollback moves the pointer. Growth is capped at one primitive per cycle. | G3. |
| W8 | A candidate whose false-recruitment rate on rehearsal data exceeds 1 % is dropped in shadow mode, before any canary. | Proposition 2 reduces forgetting to this one number. |

## Training

| # | Decision | Reason |
|---|---|---|
| T1 | Stage 1 uses the split-batch estimator `c_hat_x` by default; `queue`, `grouped` and `plain` are selectable. Weights 25 and 1 as in VPA. | Propositions 6-7. |
| T2 | Each forward head sees a random 80 % of the batch. | Ensemble diversity beyond initialisation. |
| T3 | The goal latent of a training sample is the encoding of its milestone frame (hindsight). | No goal images to store. |
| T4 | `L_swap` (Eq. 33) compares solver outputs under a swapped efference copy fed to `P_omega`; `T_tail` starts at knot `floor((ell_max + w) / Delta)`. | Under K1 the swap acts through `z_hat` only. |
| T5 | `L_FEL` (Eq. 34) uses the first 3 knots with weight 0.05 in the A7 arms that keep K5; K5 is off by default (D5). | The shield is safe, not goal-optimal. |
| T6 | K4 heads predict nearest clearance, cosine and sine of its bearing, and the free range per sector. | Quantities the shield already computes. |
| T7 | The running latent scale `gamma_bar` is an EMA of the mean per-dimension standard deviation and is stored in the checkpoint. | It sets `tau*` and normalises dispersion. |
| T8 | Batch `k` of a run is drawn by `default_rng([seed, stream, k])`: stream 1 for training, 2 for the fixed validation batches, 3 for the K2 scale estimate, 4 seeds the validation noise. | A batch depends on the data and `k` only: the same in any worker and process, and after a resume. |
| T9 | `--data` goes through a memory-mapped cache (`DATA/.brain_vpa_cache` or `--cache-dir`): one raw file per array, and a manifest with each source's size and mtime. New shards are appended; a changed or removed shard rebuilds the cache, unlinking files instead of truncating them; syncs hold an advisory file lock. The cache costs about the uncompressed frames on disk (80 KB per frame). | Uniform sampling over 10^6 frames without decompressing them into RAM; anonymous memory stays at the step index (tested against the in-RAM loader). Workers receive the cache's path, not its frames, and readers stay valid while another process appends. |
| T10 | Batches travel between processes as `uint8` frames, pinned when the device is CUDA, and `Batch.to` normalises them on the device with the host form's `float() / 255`. `num_workers` defaults to 0 on the CPU and `min(8, cores - 1)` on CUDA, `prefetch_factor` to 4. Workers start from a fork server (`spawn` where none exists) that has preloaded the loader. | A quarter of the shared-memory, pinned-memory and PCIe bytes; bit-identical to the float form on the CPU. `fork` would copy the trainer's thread pools and CUDA context into each worker (Python 3.12+ warns of deadlocks), and the batches pickle without their frames, so a fresh worker is cheap. |
| T11 | Validation episodes are held out by episode: `SHA-256(name) < fraction` (5 %, at least one episode), or the episodes of `--val-data`. The calibration set stays separate from both. | An episode's correlated samples never straddle the split, and a growing DAgger set never moves an episode across it. Selecting checkpoints on the calibration data would bias the conformal threshold. |
| T12 | Validation changes nothing: every forward head is scored (no bootstrap mask), the noise comes from a generator re-seeded on every pass, and the queue, the EMA target and the latent scale are not updated. Stage 1 adds the effective rank and the per-dimension scale of the held-out latents; Stage 2 adds the selector's top-1 accuracy. `best.pt` (deployable format) is written when `validation.metric` strictly improves; `rank` and `selector_acc` are maximised, the rest minimised. | Passes are comparable, and a run with validation trains bit-identically to one without (tested). |
| T13 | The training state (`stage1.pt`, `stage2.pt`, and their copies in `checkpoints/`, of which the last `keep_checkpoints` are kept) holds the models, the optimiser, the step, every random stream (the trainer's generator, the torch CPU and CUDA generators, NumPy), the best record, and the stage's own state: EMA target, geometry head, VICReg queue contents and ring position, latent-scale EMA. It loads with `weights_only=True`. `--resume` takes a file, a run directory or `auto` (resume if a state exists, else start), and the log is trimmed back to the resumed step. | Bit-identical continuation on the CPU, tested through the command line for both stages and with workers. One command line serves as both start and restart. |
| T14 | Loss metrics stay on the device between logging steps; the latent-scale EMA is a float64 device scalar; the VICReg queue lives on the training device. A non-finite loss on a logging or saving step stops the run before a state is written. | No host synchronisation or device-host copy on every step. A diverged run never overwrites its last good state. `L_FEL`'s selection of shielded rows remains a data-dependent sync. |
| T15 | K3 chunk targets are chosen per sample: the expert's commands where the episode carries them, otherwise the executed ones. Previously one unlabelled episode in a batch switched the whole batch to executed commands. | Mixed data sets keep every label they have. |
| T16 | One loader for `--calibration` in `brain-vpa-run`, `-eval` and `-collect`. `calibration.yaml` is merged section by section, and unknown keys are refused. `calibration.npz` becomes shared k-NN scores (`k = min(5, n - 1)`, or the `ood_k` and `ood_sustain` the file records, D2), with a fresh OOD monitor per mission. In the harness, every arm gets the calibrated thresholds and the OOD monitor. A10 arms use the calibrated support bank in place of the corridor stand-in. A5's `tau*` arms pin `fast.gate_threshold: None`. `stack_overrides`, the bootstrap among them, still apply after the calibration. | Evaluation, collection and deployment run the same calibrated stack; an OOD monitor counts novel decisions, so it must not carry its count from one mission into the next. |

## PX4 SITL adapter

| # | Decision | Reason |
|---|---|---|
| P1 | MAVLink through `pymavlink`, used only as an in-process encoder and decoder behind a typed codec (`embodiments/px4/mavlink.py`); no `mavutil` connection object, no MAVSDK. | MAVSDK-Python drives a separate `mavsdk_server` process over gRPC behind an asyncio API: an extra process hop and an event loop between the reflex tier and PX4. In-process pymavlink costs about 28 us per setpoint and 61 us per telemetry wake here (no server, no event loop). It depends on `lxml` and `fastcrc`, and the codec confines its untyped objects, so another MAVLink implementation replaces it in one file. |
| P2 | Setpoints are `SET_POSITION_TARGET_LOCAL_NED` in `MAV_FRAME_LOCAL_NED` with type mask 1479 (velocity and yaw rate only). The body command is rotated with the yaw of the pose the shield checked it against: `shield_observation()` records that yaw and `write()` sends it along. | The stack's body frame turns with the heading only; MAVLink's body frames for velocity (`BODY_FRD`, and `BODY_NED`, which means the same for velocities) follow the full attitude. A local-frame setpoint is the world velocity the shield approved, independent of roll, pitch and any yaw change after the check. |
| P3 | The facade on the reflex and fast threads only loads and stores references in single-writer `LatestValue` mailboxes. All MAVLink work is in `Px4Link`, a sans-IO state machine, driven by one I/O thread (`drivers/mavlink_udp.py`: `select` with a 1 ms timeout on a non-blocking UDP socket). `embodiments/` stays on the scanned fast path; `drivers/` is outside it. | Zero lock, wait or sleep on the hot path, enforced by the source scan. Forwarding latency is at most one poll period; waking the I/O thread through a pipe would put a system call into the reflex tick. |
| P4 | In ACTIVE every new runtime command becomes exactly one setpoint; keep-alives are sent only after 50 ms without one. | The brainstem's cross-faded reference reaches PX4 sample for sample (tested against the executor's output); PX4 needs more than 2 Hz. |
| P5 | Fallback levels `NONE < HOVER < LAND`; the largest request of operator, plant supervisor and link wins. HOVER (zero velocity) when the newest runtime command is older than 100 ms or pose telemetry older than 300 ms; LAND after 5 s and 3 s. Every change of setpoint source (runtime, hold, takeoff, descent) fades linearly over `fallback_fade_us = w = 10 ms`. | Hover keeps the vehicle where a stale runtime left it, and land bounds how long. The fade carries the brainstem's cross-fade over to the link's own transitions. |
| P6 | LAND requests PX4's land mode (`MAV_CMD_NAV_LAND`) and stops streaming once PX4 confirms it. If PX4 refuses or never answers, the link descends in offboard at 0.5 m/s and disarms on the ground. | PX4's land detector and auto-disarm are the better landing; the descent covers a refusal. |
| P7 | Cortex loss keeps the runtime's own G4 path (finish the held milestones, then the L4 hold). A plant supervisor requests LAND once the stack has been terminal for `terminal_hover_us = 10 s`; it writes one mailbox and never the actuators. | The terminal safe behaviour of a multicopter is a hold, which cannot last; the supervisor turns it into a landing outside the actuator path. |
| P8 | Nothing is streamed before an explicit `engage()`. Then: hold setpoints for 1 s, OFFBOARD, arm, offboard climb to 1.5 m, ACTIVE. Each request waits for an acknowledgement or a heartbeat and is retried every 0.5 s, 10 times; a refusal or exhaustion ends in FAILED. The runtime starts when the link is ACTIVE; the cortex worker starts before the bring-up, so its heartbeats keep the D-bus link alive. | Arming is the operator's decision, and PX4 refuses OFFBOARD without a setpoint stream. Started earlier, the runtime would count the climb as a stall, since its commands are not forwarded yet. |
| P9 | Once PX4 leaves OFFBOARD or disarms on its own (operator, failsafe), the link stops streaming for good (PREEMPTED). A heartbeat counts against a confirmed mode only if it arrived at least 200 ms after the confirmation. | Never fight the operator or a PX4 failsafe. The settle time ignores a heartbeat that was sent before the mode change took effect. |
| P10 | A platform envelope follows the shield: a non-finite setpoint becomes zero; all speeds share one scale factor (3 m/s horizontal, 1 m/s vertical); the yaw rate is clipped at 1.5 rad/s; a setpoint leaving the 0.3-10 m altitude band or the 50 m fence becomes zero velocity. | Scaling towards zero, and zero itself, satisfy every shield constraint `n . v >= -c` with `c >= 0`, so the envelope never undoes the shield (tested on 200 random scenes). The shield does not bound the yaw rate; the untrained policy asks for more than 10 rad/s. |
| P11 | Telemetry is `ODOMETRY` requested at 100 Hz with `SET_MESSAGE_INTERVAL` (body FRD velocity rotated with the full attitude), or `LOCAL_POSITION_NED` with `ATTITUDE_QUATERNION` while no `ODOMETRY` arrives. `S_t` keeps layout I1: heading-frame velocity, yaw rate from `psi_dot = (q sin(roll) + r cos(roll)) / cos(pitch)` with the ENU sign, attitude of FLU in ENU, altitude `-z_NED`. The capture time is the arrival time of the pose sample. | Same state as the mock plant (tested equal). At 100 Hz the chunk age stays far below `ell_max`. |
| P12 | MAVLink carries no camera. `known_map` perception renders the RGB-D views and the shield's obstacle points from configured cylinders at the PX4 pose, with the mock's renderer (moved to `embodiments/rendering.py`, bit-identical); `external` takes frames and points that a bridge thread publishes. | Stage S0-style runs in a SITL world whose obstacles are known. A Gazebo or ROS 2 camera bridge is not in this release. |
| P13 | `FakePx4Vehicle` speaks MAVLink 2 through the same codec: dead time 240 ms, lag 500 ms, quasi-static tilt from the acceleration, PX4's mode, arming, land and offboard-loss behaviour, operator hooks. It is a protocol and frame model, not a flight model. | CI tests the adapter without a PX4 binary, deterministically in virtual time (`LoopbackPx4Plant`) and over loopback UDP. |
| P14 | `ThreadedRunner` takes an optional governor and background parties and runs them on a third, slow thread (period `T_d`, governor every `T_g`). | The threaded SITL run needs the governor's speed cap and the plant supervisor; neither may run on the reflex or fast thread. |

## Evaluation harness and DAgger (Milestone 8)

| # | Decision | Reason |
|---|---|---|
| E1 | Two optional collection points: `FastLoop.attach_trace` pushes a `DecisionTrace` (observation, `S_t` as fed to the models, the milestone's waypoint, the report, host compute time) of every decision; `Executor.attach_probe` lets an `ExecutorProbe` see the reference before every other stage and the outcome after the shield. Both use `try_push` on bounded SPSC rings. Without them the stack is unchanged (tested bit-identical with them). | The hippocampal log is gated and has one consumer; DAgger needs every decision. Recomputing `S_t` outside the fast loop would duplicate its logic. |
| E2 | The probe may replace or perturb the cerebellar reference `r` only. Attenuation, the speed cap, the stop line, the back-off and the shield apply to what it returns. It never acts on a hold of the brainstem or of the fast loop (no plan, waiting at L3, complete, terminal). | Keeps the order of authority; an L4 hold stays a hold during collection. |
| E3 | The probe and the expert are on the scanned fast path (`eval/probe.py`, `eval/expert.py`). The recorder, which converts frames, samples resources and publishes the learner context, runs as a background party (lockstep: after the fast tiers; threaded: the slow thread). | Code that runs inside the tick is held to the tick's rules. |
| E4 | Safety ablations are `build_stack` arguments, not configuration keys: `shield_mode="monitor"` (`MonitorShield`: runs `Pi`, executes the candidate, counts would-be interventions, keeps memory, breadcrumbs and `b_t`) and `attenuation=False` (`alpha = 1`, no brake-and-hold; `sigma_crit` still drives UNCERTAINTY and the LC-NE term). | No deployment YAML can switch a safety layer off. |
| E5 | A1 is a `CortexInvocation` of `InlineCortexLink`: `surprise` (default), `fixed` (first plan only; interrupts are drained and counted, keep-alives continue, so the ladder ends a failed mission at L4), `clocked` (every `T`: the newest held interrupt, or an unsolicited re-plan with `ack` = newest epoch received). | One cortex driver; epoch fencing accepts the clocked plan unless a newer interrupt is outstanding. |
| E6 | A4 baselines subclass `Governor`: fixed mode (least quality loss, cortex always allowed, no barrier, no price, no budget stop) and reactive throttling (lowest-power profile and no cortex at `Theta_max - 2 K`, release at `- 5 K`; stop only at the reserve). Both keep the safe-speed coupling of Proposition 4. | Same loop, same settings mailbox; Proposition 4 is a safety bound, not what A4 ablates. |
| E7 | A9 "without capture-time indexing" is `chunk.capture_time_indexing: false`: knot 0 at the arrival time, boundary knot the command executed then. | The one brainstem switch Table 6 needs; default unchanged. |
| E8 | Every arm is declarative: dotted stack overrides, runtime-option overrides on a base, and training, collection and consolidation overrides. Its kind (runtime, training, calibration, consolidation, hardware, missing) says what it needs; the runner refuses the last three with the reason. | No duplicated loops; nothing faked. |
| E9 | Paired design: scenario seeds outer, arms inner; worlds are pure functions of the seed; development and test seeds come from disjoint ranges; arms with the same model configuration share weights drawn from one seed. | Section 4.1; an interrupted run stays paired. |
| E10 | Outcomes per H7: collision (first contact), terminal (L4), success (within 0.75 m of the final waypoint for 1 s; completion time is the start of that stay), otherwise timeout, which counts as an H7 violation. | "No silent stall" becomes countable. |
| E11 | Exact McNemar is the two-sided binomial test on the discordant pairs; the asymptotic form is chi-square (1 df) with Edwards' correction by default. Continuous metrics get the exact sign test (ties dropped). The primary family has one hypothesis per comparison, on the family's first primary metric measured per episode; Holm adjusts it. | Paper's tests [80]-[82]; the sign test reuses the exact binomial. |
| E12 | Metric definitions: latency is the host time of `decide` (not the target's); setpoint gap is the longest run of brainstem holds; setpoint step is the largest change between consecutive executed commands (the observable side of `eps_c`); a decision is dangerous if the shield acts or contact occurs within 1 s of its capture (AUROC of `sigma_bar` and `o_t`); a gate firing farther than 1 m from its waypoint is a false pass; stalls are DWELL interrupts. | Section 4.5 names the metrics, not their operational form. |
| E13 | Expert: stateless feedback law over the known cylinders (position gain 0.8/s, 1 m/s, approach speed limited to `0.5 (d - 1.1 m)` within 2 m of a surface with a tangential slide, heading along travel). Planning values; on 60 worlds it never collides. | Stateless, so labels recomputed at a recorded state equal what it would have commanded. |
| E14 | Labels: `expert_action[t]` is the expert's command toward decision `t`'s own milestone, zero where no milestone is active (no plan, plan complete, L4; D1); `u[t]` is its heuristic primitive (hold, forward, left, right, back, reorient: a planning vocabulary). The learner's own primitive is kept as `x_u_learner`. | The goal slots of `S_t` and the label always agree, whatever the learner's pointer did (the phase structure of Proposition 5). |
| E15 | Mixture in segments of 1 s drawn with probability `beta` (keyed by segment); K3 `omega` uniform within `(0.2, 0.2, 0.05, 0.2)`, held 20 ms, added whoever drives. | A 0.24 s dead time ignores per-tick switching; keyed draws are reproducible. |
| E16 | Alignment: `action[t]` is the command executed at the capture of frame `t` (the boundary knot of `A_t`); `geometry[t]` is the tick's `b_t` then; `shield_active[t]` is set if the shield changed a command by more than 0.05 during decision period `t`, outside back-off (Eq. 34's "more than a tolerance ... not during back-off"). `S_t` is kept as the models saw it, so its efference slots hold the command at decision time (one decision latency later in lockstep). | Consistent with the trainers' `a_bar` and chunk targets. |
| E17 | `milestone[t]` is the frame of closest approach to `t`'s waypoint, from `t` to the end of the stretch with that waypoint; `task_state` is `(x, y, z, cos psi, sin psi)`. | Hindsight goal (T3) achieved by the trajectory; heading on a one-metre circle keeps yaw in `y`. |
| E18 | Bootstrap for random weights: an untrained `P_down` returns the snapshot latent, so the latent gate fires at once. Collection (and S0 dry runs with `--bootstrap`) use `fast.gate_threshold = 1e9` with a geometric precondition (waypoint within 0.5 m in the body frame), and collection pushes `T_det` to 60 s. | The conjunctive gate of Eq. (28) with an uninformative latent part; latent stall detection carries no information yet. |
| E19 | Shards keep `x_`-prefixed extras (ignored by the loader), a JSON sidecar per episode, and a manifest per iteration; names are `dagger-<tag>-<seed>.npz`, so iterations aggregate in one directory. | Provenance without touching the training format. |
| E20 | In A2 without the shield, the governor's safe-speed cap (Proposition 4) still slows the vehicle before obstacles. Tests isolate the shield with `governor: none`. | Two independent layers; A2 removes only the amygdala's. |

## NCP pilot fixes (Milestone 10)

The one-day NCP pilot (it0, it1) converged in both stages and flew 0-2 % of 50 test missions,
all timeouts, no collision. A diagnostic on the pilot's checkpoint and its reproduction on the
CPU at tiny scale traced the timeouts to the decisions below. Numbers marked CPU come from
that reproduction (60 expert episodes, tiny models, 2,000 steps per stage).

| # | Decision | Reason |
|---|---|---|
| N1 | K2 is off by default (`model.k2: false` in `ModelConfig`, `configs/train_stage2.yaml` and the stack YAML) and remains the A7 ablation arm. | Under K1 the solver sees `a_bar` only through `z_hat`, and the decode `A = 1 a_bar^T + s_Delta Delta` passes the previous command to the output with unit gain. Where `z_hat` does not reveal `a_bar` (featureless frames), the closed loop integrates the predicted innovations: the pilot's learner flew away from the goal at 1.93 m/s, the shield's cap. CPU, same data, Stage 1 and steps: K2 on 0/6, goal alignment +0.20; K2 off 6/6, +0.90; K1 off with K2 on 3/6, +0.72. Swap test of H4: a swapped `a_bar` moves the output by 0.380 m/s (the mean `abs(a_bar - a_bar')` is 0.381) against 0.019 for a swapped image; without K2, 0.003 against 0.077. Under K2, `L_swap` (T4) acts on innovations, so it asks the decoded tail to follow `a_bar` one for one. The paper treats K1-K5 as hypotheses (Section 3.3.3, H4). |
| N2 | Checkpoints record `routing = {k1, k2}`, and `load_checkpoint` refuses a mismatch; a payload without a record was trained with `k1 = k2 = true`, the defaults then. Stage 2 skips the check when it starts from a Stage 1 checkpoint (no solver is trained yet), as does a resumed Stage 1 run. `brain-vpa-calibrate` builds its models with the checkpoint's switches. A7 arms set both switches explicitly. | Under K2 and without it the solver's output has the same shape: a mismatch loaded, ran without error and decoded wrongly. |
| N3 | `sigma_lo` and `sigma_crit` are the 90 % and 99 % quantiles of the filtered dispersion of Eq. (5), replayed in decision order over whole held-out episodes from zero (as at the start of a mission), standstill and hold decisions included. `attenuation.alpha_sigma` is written with them. The fast loop and the calibration call one filter (`cerebellum.forward.filter_step`). The profile takes whole held-out episodes (every one since M12, Q4; at most 20,000 decisions before), with all forward heads (the nominal compute mode). | The amygdala compares the filtered, peak-holding statistic, and quantiles of the raw per-sample dispersion lie below it: on a flight with rare disagreements of the heads, the raw 99 % quantile is exceeded by the filtered statistic on 24 % of the decisions. Pilot: calibrated `sigma_crit` 0.127 against an on-policy `sigma_bar` p90 of 0.128, brake-and-hold on 27-39 % of the ticks of the blocked world. |
| N4 | A conformal `tau` that is not positive is left out of `calibration.yaml`, with a warning on stderr and in `summary.json`; the stack keeps `tau*`. | Lemma 1's threshold is an `eps`-quantile of pre-milestone distances: once more than `eps` (5 %) of held-out frames equal their milestone frame (featureless views), `tau` is 0, and the runtime refused the calibration (CPU: 21 % such frames). |
| N5 | UNCERTAINTY and NOVEL escalate the ladder once per contiguous episode of their condition (`sigma_bar >= sigma_crit`, `o_t > 1`), whether as a hard cause or as the dominant term of an LC-NE wake, and re-arm when it clears. DWELL, BLOCKED and the stall budgets are unchanged. | A lasting condition fired again whenever a progress event returned the ladder to L0, each time costing a hold for a cortical reply (and, with `MockCortex`, a 1.5 m detour): in the pilot's diagnostic, 6 NOVEL interrupts, 7 plans and 47 % of the decisions held at L3 for the expert in one blocked world. A stall that outlasts the condition still escalates through the dwell and stall budgets (Proposition 10). |
| N6 | Eq. (30) is evaluated in the units of M3 by default (`bilipschitz_units: scaled`): latent distances in units of `sqrt(2 d) gamma_bar` (the running latent scale, T7), task-state distances in units of `r_y = sqrt(2 tr Cov(y))` over the training data, measured once and kept in the training state. `mu0` and `L0` are then dimensionless (defaults 0.5 and 4), and the term is reported in units of `(sqrt(2 d) gamma_bar)^2`. `raw` restores the units of `z` and `y`. | With `v(Z) = 0`, `E ||z - z'||^2 = 2 d gamma^2`, which a fixed `L0 = 4` in metres cannot allow when `4 r_y < sqrt(2 d) gamma` (here 4 x 3.5 m against 22.6): the regulariser held the latent scale near half of `gamma` (pilot: 0.45 to 42 while the variance hinge stalled at 0.46). CPU, same data: scaled 0.05 and flat, variance hinge 0.10, latent scale 0.91, effective rank 35.8; raw 40.2 and rising, 0.47, 0.53, 34.1. |
| N7 | `EpisodeMetrics.goal_alignment` is the mean cosine between the executed horizontal velocity (world frame) and the direction to the current milestone's waypoint, over ticks faster than 0.1 m/s and farther than 0.3 m from it; NaN for an interface without body-frame velocity actions. It is in `report.json` and in the arm table of `report.md`. | The pilot's failure (learner alignment +0.11 and -0.23 while both stages had converged) did not show in any existing metric. |

## Pilot run 2: DAgger round 1 (Milestone 11)

The second NCP run (M10 defaults) flew 66 % of 50 test missions with the expert and 58 % with
the round-0 learner; the round-1 learner fell to 10 % (goal alignment -0.31 on its timeouts).
Its diagnostic and a CPU reproduction (tiny models, paired test worlds 1,000,000 onward) traced
that and the expert's ceiling to the decisions below. "Before" is `main` at d897547, "after"
this milestone, on the same checkpoints and worlds unless stated.

| # | Decision | Reason |
|---|---|---|
| D1 | A decision with an active milestone is labelled with the expert's command at its state also when the fast loop held for a cortical reply (L3); only decisions without one (no plan, plan complete, L4) keep the zero label (E14). The shard sidecar counts them (`held_labelled`). | DAgger's label is the expert's action in the visited state; the hold is the runtime's, which the learner does not observe. Run 2's round-1 shards held 42 % of decisions (38.5 % waiting at L3) and labelled 37.6 % of the decisions farther than 0.75 m from their milestone zero, where the expert commanded 0.90 m/s on average. At run time the selector's `z_goal` is the snapshot latent (untrained `P_down`), so a state just after an install looks like those held states, and under the hold primitive the solver emits the phasic-noise offset (0.2-0.3 m/s, often backwards). CPU, on the reproduction's round-1 shards (6,000 steps, NOVEL off): 4/20 with the pilot's labels (alignment -0.23), 14/20 relabelled (+0.67). A fresh round-1 collection has no zero label farther than 0.75 m, and the retrained learner chooses the hold on 10 % of its active decisions while far from the milestone (41 % before). |
| D2 | NOVEL's scale is the split-conformal `(1 - eps)` quantile of the statistic the runtime trigger acts on, over whole held-out episodes: per episode, the largest over decisions of the smallest k-NN distance in `NOVEL_SUSTAIN = 5` consecutive decisions. Half of the calibration episodes (seeded) form the bank (at most 2,048 frames), the other half calibrate; `eps = --ood-eps` (0.05). `summary.json` reports the level actually certified (`1 - rank / (n + 1)`), the leave-one-out scale and the share of held-out episodes each would alarm; fewer episodes than `eps` needs (38 in all at 0.05) take the largest statistic with a warning, and below 78 the largest statistic is the scale anyway. `ood_k` and `ood_sustain` travel with the bank, and the loader builds the runtime monitor from them. G2 and Eq. (27) are unchanged (`o_t = d_k / scale`, NOVEL after 5 decisions above 1). | The scale was the 95 % quantile of leave-one-out 5-NN distances of 512 bank frames: their neighbours are frames of the same episode, so it measured the spacing within an episode, not the distance of a new flight. CPU, 48 calibration episodes: 75 % of the held-out episodes cross it for 5 decisions, 0 % cross the new scale (certified level 0.04 with 24 calibration episodes). The expert raised NOVEL 2.95 times per mission before and 0.95 after (20 worlds), each a hold for a cortical reply. |
| D3 | A goal packet refused for shield sector feasibility (A3: the first milestone's sector has less free range than `min_free_range_m`) makes the fast loop raise BLOCKED with `b_t` as a fresh interrupt (`SwapResult.replan_blocked`), so the cortex replans around the obstacle. Other refusals keep B6. The shield and the A3 check are unchanged. | A refused first plan left the vehicle with no plan and no interrupt: the mission never started. Run 2: 4 SHIELD_INFEASIBLE refusals and no interrupt. CPU: worlds 1,000,026, 046, 048 and 049 (blockers) each refused their only plan and timed out 4.0 m from the goal; with the replan (NOVEL off), BLOCKED once, two plans, all four succeed. |
| D4 | `MockCortex` adds its 1.5 m sidestep to a recoverable replan only where `b_t` shows the way to the current milestone blocked: the free range at its bearing is below `max(min_free_range_m, min(distance, sensing range))`; an unobserved bearing is not blocked. Sidesteps left from earlier plans are dropped on each recoverable replan. `sidestep="always"` restores the previous behaviour (tests whose stalls are unreachable latent goals use it). | Every NOVEL or UNCERTAINTY interrupt cost a detour in open space (2.25 sidesteps per round-1 episode before, 0.33 after), and sidesteps kept from refused proposals nested, sending the vehicle back toward earlier poses (CPU trace of world 1,000,009). With D2, the expert's detour flight fell from 2.6 to 0.5 s per mission. |
| D5 | K5 (`L_FEL`, Eq. 34) is an A7 ablation arm, off by default (`lambda_fel: 0` in `Stage2Config` and `configs/train_stage2.yaml`). Every remedy arm of A7 sets the weight explicitly, 0.05 where K5 is kept (T5), and `brain-vpa-train-stage2` prints a note when it is on. | Feedback-error learning teaches the inverse model with the feedback command computed for its own output. On aggregated DAgger data the executed command is the shield's projection of an earlier policy's command (K3 perturbation and attenuation included), so Eq. (34) regresses on that policy: on run 2's K5 rows it was orthogonal to the expert's label (cosine 0.00, difference 2.01 m/s). Recording the shield's correction `delta = a_exe - candidate` and using `sg(A + delta)` as the target is not a fix: its gradient is the constant `-2 delta`, which no output satisfies. CPU round 1, same data and Stage 1: 0/20 with it (alignment -0.02, the shield active on 48 % of ticks), 9/20 without. The exact off-policy target, the shield's projection of the current output through the constraints active at that tick, needs every potentially binding half-space recorded per decision (`b_t` carries the nearest 8 points, while a point binds up to `v_cap delta_b / gamma` = 1.7 m of clearance), so it is deferred to learning on the vehicle's own episodes, where Eq. (34) holds as written. |

CPU check, 20 paired test worlds (the expert also on 50):

| | Before | After |
|---|---|---|
| Expert: success, L3 wait per mission, NOVEL per mission | 13/20, 5.2 s, 2.95 | 18/20, 1.5 s, 0.95 |
| Expert, 50 worlds (blocked worlds) | 32/50 (7/24) | 44/50 (18/24) |
| Round-0 learner, same checkpoint: success, alignment | 8/20, +0.60 | 13/20, +0.73 |
| Round-1 learner, each version's own collection and training: success, alignment, hold while far | 5/20, +0.11, 41 % | 9/20, +0.53, 10 % |

The round-1 learner no longer collapses, but it does not yet beat round 0. On the same data,
flown without interrupts, it varies with the Stage 1 retrained from scratch on the aggregate
(7-15/20 over the Stage 1 and Stage 2 seeds tried; ROADMAP, step 0).

## Pilot run 3: run-time and evaluation reliability (Milestone 12)

The third NCP run (M11 defaults, 100 calibration episodes) flew the expert to 82 % of 50 test
missions, the round-0 learner to 78 % and the round-1 learner to 80 %. Every timeout left was
a blocked world, and the five evaluations took 8 h 04 min. The run's diagnostic (`diag3`) and a
CPU reproduction traced both to the decisions below. M12 changes no equation and needs no
retraining: run 3's checkpoints are re-evaluated as they are.

| # | Decision | Reason |
|---|---|---|
| Q1 | A single k-NN query (`KnnScore.score`, `distance`, `nearest`) runs its matrix-vector product with NumPy's BLAS pool at one thread (`threads.single_thread_blas`, through threadpoolctl) and restores the pool afterwards. Worker processes pin BLAS to one thread for their lifetime. `threads.py` is on the scanned fast path. | D2's NOVEL bank holds 2,048 frames where M10's held 512 sampled tokens. OpenBLAS 0.3.31 multi-threads a product of 1,536 or more rows of 384 columns, and its threads then compete with torch's OpenMP threads, which spin between parallel regions. NCP (8-core Xeon Silver 4416+, no other load): decision p50 8.2-13.3 ms in run 2 and 149-156 ms in run 3; on one test mission, 157 ms at the defaults, 14.4 ms with OpenBLAS at one thread, 37.4 ms with both pools at one thread, 154 ms with denormals flushed. CPU (2 cores, full-size models, the eval mission stack, BLAS at its default of 2 threads): p50 30.9 ms and p95 127 ms before, 12.9 ms and 15.2 ms after; with BLAS at one thread both are 13 ms, so the limit costs nothing measurable. A row-major bank times one query is split by output rows, so its value does not depend on the thread count (tested bitwise). The fix also keeps the Jetson's decision budget of 20 ms at 50 Hz (Prop. 8). |
| Q2 | `brain-vpa-eval --workers N --threads T` (and `run_paired(workers=, threads=)`) flies the seeds in N spawned processes, each with its own models, T torch threads and one BLAS thread, and merges them in seed order. `threads.plan_parallelism` keeps `workers x threads` at or below the CPUs (affinity mask and cgroup quota): an explicit T above a worker's share is reduced, with a note; without T, one worker keeps torch's thread count and several get `CPUs // N` each. `report.json` records the plan, the BLAS library and the wall time under `execution`. | Missions are independent (each builds its plant, stack, OOD monitor and solver noise from its seed; the models are only read), so one and two workers fly identical episodes at the same thread count (tested). NCP: 8 workers of one thread fly 214 decisions per second, one process of 8 threads 69. CPU, 20 test worlds: 33.8 s in one process of 2 threads, 19.2 s in 2 workers, the same episodes. |
| Q3 | Every raised interrupt carries a `RaiseOrigin` in its decision report: `hard` (sustained UNCERTAINTY, NOVEL, BUDGET), `gate` (an Eq. 27 wake, with the cause of its largest term), `refusal` (the fresh interrupt after a plan refused under J4 or A3, with the refusal reason), `timeout` (milestone dwell, a rule step's dwell, a stall of the ladder) or `link`. The trigger that escalated the ladder is recorded as well, whether or not the cortex was asked. Reports give interrupts per mission by kind and by origin and, per trigger, the share of flights it alarmed at least once (Wilson intervals); every report states hard UNCERTAINTY, hard NOVEL and the gate. The I-bus and the cause set `C` are unchanged. | Run 3 counted 139 NOVEL interrupts for the expert, while NOVEL's hard trigger had a certified false-alarm level of 0.04. Of the expert's 169 interrupts, 112 were J4 re-raises, which keep the cause of the interrupt they replace (65-67 % in all three evaluations). Most of the others were Eq. (27) wakes whose largest term was `o_t`. CPU, 8 worlds: 61 % re-raises and 34 % gate wakes (median `sigma_bar / sigma_crit` 0.94, `o_t` 0.97, score 2.03 against a threshold of 2.00), and no hard trigger. |
| Q4 | `brain-vpa-calibrate` reads every held-out episode by default. `--max-decisions` is an optional cap on both the dispersion profile and the NOVEL calibration. The command prints and records (`summary.json`, `episodes`) how many episodes it read, and warns when a cap leaves episodes out or when NOVEL reads fewer than `ood_eps` needs (`2 conformal_minimum(eps)`, 38 at 0.05). | The default of 20,000 decisions (N3) read about 56 of a 100-episode calibration set unless `--max-decisions` was raised, and said nothing about it. |
| Q5 | `theta_0` of Eq. (27) is calibrated. `brain-vpa-calibrate-wake` flies 50 held-out missions (development split, worlds 600,000 onward) under the evaluation protocol with the gate recording only (`lcne.shadow`). Per flight it takes `S = max (s_LC - kappa_w mu_E E_wake)` over the decisions at which a wake would escalate, and sets `theta_0` just above the `ceil((n + 1)(1 - alpha))`-th smallest `S` (`alpha = 0.05`: the 49th of 50, level 0.039). It writes `lcne.theta0` into `calibration.yaml`, the statistics into `calibration.npz` and a `wake` block into `summary.json`. Eq. (27), its weights, the price term and the hard causes are unchanged. | Eq. (27) leaves `theta_0` free, and its planning value of 2.0 sat near the median of normal flights' `S`: on the CPU it woke the cortex in 28 of 50 held-out expert flights (1 at the calibrated 2.202) and in 52 % of the expert's flights on the 50 test worlds (8 % after calibration). A flight wakes exactly when `S >= theta_0`, and up to its first wake a recording flight is the deployed flight (tested), so the bound holds for exchangeable flights. The flights run in the evaluation's closed loop, holds and replans around blockers included; they are not replays of interrupt-free episodes. |
| Q6 | Stop-then-snapshot at L3 (`ladder.t_settle_us`, off in M12 and 2 s by default since M13, F1; `brain-vpa-eval --settle-us`). An interrupt that asks for a replan while the subcortex holds waits until the vehicle is at rest (speed at most 0.05 m/s and yaw rate at most 0.1 rad/s, from the measured state through `Embodiment.motion`), for at most `t_settle_us` after it was requested. The snapshot the cortex plans on is then the state its plan will be installed in. `t_settle_us < t3_us`, so the request stays inside its L3 attempt, and the ladder's times, `T_esc` included, are unchanged (Prop. 10). Link loss, an interrupt without a hold, and an embodiment without motion data raise at once. | A replan requested while the vehicle braked from 0.5-0.6 m/s arrived about 1.3 s later, after 0.43-0.74 m of travel (`D_stale` 1.1-1.3), and was refused as stale (J4). Eq. (37) and `kappa_stale` stay as they are; only the moment of the snapshot moves. On the CPU (50 worlds, calibrated `theta_0`) it cuts stale refusals from 0.70 to 0.10 per mission for the expert (0.76 to 0.24 for the round-0 learner) and cortical plans from 2.06 to 1.46 (2.24 to 1.70), with the same success (50/50; 34/50). It stayed off by default until the NCP A/B confirmed this at full scale (below). |

CPU check (tiny models, the M11 checkpoints and calibrations, paired test worlds 1,000,000
onward). Before is `main` at afa5bc1. M12 with the planning `theta_0` flies the same episodes in
every shared field, so the breakdowns of the first column come from it. `theta_0` calibrated as
in Q5 is 2.202.

| | Before (`theta_0` = 2.0) | `theta_0` calibrated | `theta_0` calibrated + stop-then-snapshot |
|---|---|---|---|
| Expert, 50 worlds: success (blocked worlds) | 44/50 (18/24) | 50/50 (24/24) | 50/50 (24/24) |
| Expert: interrupts per mission (gate, hard, refusal) | 2.40 (0.72, 0.06, 1.62) | 1.14 (0.08, 0.28, 0.78) | 0.46 (0.02, 0.26, 0.18) |
| Expert: flights alarmed by the gate, by hard UNCERTAINTY | 52 %, 4 % | 8 %, 22 % | 8 %, 22 % |
| Expert: stale refusals, cortical plans per mission | 1.52, 3.26 | 0.70, 2.06 | 0.10, 1.46 |
| Round-0 learner, 50 worlds: success (blocked worlds) | 29/50 (11/24) | 34/50 (13/24) | 34/50 (14/24) |
| Round-0 learner: interrupts, stale refusals per mission | 2.48, 1.60 | 1.28, 0.76 | 0.70, 0.24 |
| 20 worlds: expert, round-0 learner | 18/20, 13/20 | 20/20, 16/20 | 20/20, 15/20 |

With the gate quieter, hard UNCERTAINTY becomes the main trigger: it alarms 22 % of the expert's
flights, because `sigma_crit` is a per-decision quantile and its exceedances come in runs of
seconds. Whether to calibrate `sigma_crit` per flight as well (S3, which also moves the brake of
Eq. 5) waits for the alarm rates of the full-scale models.

NCP A/B on run 3's checkpoints (2026-12-18): no retraining, the same 50 paired test worlds, the
geometric milestone gate unless stated. A dash marks a number that is not available: run 3's
reports record interrupt causes, not kinds or alarms.

| | Run 3 | M12, `theta_0` calibrated | M12, `theta_0` + stop-then-snapshot |
|---|---|---|---|
| Expert: success (blocked worlds) | 41/50 (15/24) | 47/50 (21/24), +6/-0 | 46/50, +5/-0 |
| Expert: interrupts, stale refusals per mission | 3.38, 2.24 | 1.24, 0.82 | 0.82, 0.42 |
| Expert: flights alarmed by hard UNCERTAINTY | - | 22 % | 24 % |
| Round-0 learner: success (blocked worlds) | 39/50 (14/24) | 48/50 (22/24), +9/-0 | - |
| Round-0 learner: interrupts, stale refusals per mission | 4.10, 2.66 | 1.30, 0.90 | - |
| Round-0 learner: flights alarmed by the gate, by hard UNCERTAINTY | - | 2 %, 20 % | - |
| Round-1 learner: success (blocked worlds) | 40/50 (14/24) | 46/50, +7/-1 | 47/50 (21/24), +8/-1 |
| Round-1 learner: interrupts, stale refusals per mission | - | 1.04, 0.62 | 0.54, 0.22 |
| Round-1 learner: flights alarmed by the gate, by hard UNCERTAINTY | - | 20 %, 10 % | 18 %, 10 % |
| Both learners, latent milestone gate | 0/50 | 0/50 | - |

`theta_0` came out at 2.5821 (it0) and 2.3523 (it1), from 2.4 and 2.1 min of held-out flights.
Paired exact McNemar tests of `theta_0` alone against run 3 give p = 0.004 (round-0 learner),
0.031 (expert) and 0.070 (round-1 learner); only the first survives a Holm correction over the
three, and the other two point the same way. A control, the expert on run 3's own calibration
(`theta_0` = 2.0) in the same 8 workers, flew 42/50 (+1/-0) with 3.34 interrupts and 2.22 stale
refusals per mission (run 3: 3.38 and 2.24), and its gate alarmed 54 % of the flights (none at
the calibrated `theta_0`): the workers' thread count changes at most one world, and the gain
comes from `theta_0`.

Stop-then-snapshot against `theta_0` alone cut interrupts by 34 % (expert) and 48 % (round-1
learner) and stale refusals by 49 % and 65 %, and moved success by -1 and +1 world. The worlds
it changed: the expert lost seed 1,000,019 (blocked; 4 interrupts and 5 plans before, 5 and 6
after, a timeout 3.83 m short), and the round-1 learner won seed 1,000,021 (blocked; 6
interrupts and 7 plans before, 1 and 2 after). On the 46 worlds both settings flew, the median
completion time (4.9 s, 7.9 s) and hold fraction did not change.

The five evaluations took 14.4 min (run 3: 484.1 min), and a latent-gate evaluation 3.7-3.8
min. One-process decision latency on run 3's seeds, p50 / p95: 14.1 / 15.9 ms for the expert
(run 3: 154.7 / 165.1 ms) and 15.4 / 17.4 ms for the round-1 learner (155.9 / 166.3 ms), within
the 20 ms of a 50 Hz decision.

## Imagery and goal latents (Milestone 13)

Run 4 trains from scratch on new imagery. F1-F4 prepare it (phase 1); F5-F9 put `P_down` and
the latent milestone gate on the runtime's goal route (phase 2).

| # | Decision | Reason |
|---|---|---|
| F1 | Stop-then-snapshot is on by default: `LadderConfig.t_settle_us` is 2 s (and the stack YAML says so). An embodiment without motion data still raises at once; a ladder with a shorter L3 attempt must set `t_settle_us` below it (validated, with a message); `--settle-us 0` turns it off. The report of the decision that raises a waiting interrupt gives the wait and whether it ended at the bound, and every evaluation report gives per arm the median, 95th percentile and largest wait and the waits that ended at the bound. | In the NCP A/B (Milestone 12, above) it cut stale refusals by 49-65 % and interrupts by 34-48 %, with success unchanged within noise. It fixes real braking travel, which smoother imagery will not remove, and `kappa_stale` (J4), `theta_0` (Q5) and run 4's DAgger data should be calibrated and collected with the snapshot policy that will be deployed. The ladder's times and `T_esc` are unchanged (Prop. 10), and the 2 s bound is a tenth of an L3 attempt. |
| F2 | `sigma_crit` stays a per-decision quantile of the replayed Eq. (5) statistic (S3, Lemma 1). The sustain of the UNCERTAINTY cause gets an optional per-flight calibration. `brain-vpa-calibrate` replays the filtered dispersion of each held-out episode from zero and takes its longest run at or above `sigma_crit`. It reports in `summary.json` (block `uncertainty`) one more than the `ceil((n + 1)(1 - alpha))`-th smallest run (`--uncertainty-alpha`, 0.05), with the share of episodes the current sustain (5 decisions) alarms. It is applied only with `--apply-uncertainty-sustain` (then `fast.sustain` in `calibration.yaml`), or with `--uncertainty-sustain calibrated` (or a number) on `brain-vpa-eval` and `brain-vpa-calibrate-wake`. It is off by default. | Run 3 alarmed 10-24 % of flights with hard UNCERTAINTY. `sigma_crit` also sets the brake of Eq. (5), which acts within a decision, so a per-flight quantile there would weaken braking. The cause set says only "sustained": the sustain is where a flight-level rate belongs. Over exchangeable held-out episodes, that order statistic bounds the share of normal flights that raise UNCERTAINTY by `alpha` (Lemma 1's argument, per flight). It stays off until run 4's A/B shows it keeps the alarms that matter. |
| F3 | Renderer 2 is the default (`scenario.renderer`, `MockQuadConfig.renderer`, `PerceptionConfig.renderer`). It uses a level camera with equal angles per pixel (1.5 rad across, 1.2 rad up and down), and each pixel averages 2 x 2 sub-pixels. The ground has a texture anchored in the world (seeded value noise, 1/16 m texels, a 32 m period), prefiltered with a mip level per image row and faded into haze. The cylinders are textured by the angle around their axis and by height, and shaded by a sun. Above them are a sky with a sun glow and a skyline at infinity. Cylinder silhouettes, cylinder bases and the skyline cover each sub-pixel by their exact fraction. Each world's seed is its texture seed. The mip level per row is chosen at a fixed reference altitude, so a frame is a pure function of the pose and the world. It is NumPy only, with no BLAS call. Renderer 1 stays available (`renderer: 1`). | Renderer 1 drew one identical frame wherever no cylinder was in view, and the altitude was invisible. That made the conformal `tau` 0 and the latent gate pass falsely (finding of 2026-12-16, run 3's 0/50). Measured on 20 expert episodes of the same development worlds, renderer 1 against renderer 2. **Aliasing:** the most common frame fell from 32.7 % of frames to 0.18 % (frames at rest at one place). Frames identical to a frame somewhere else (more than 5 cm or 1 degree away) fell from 32.7 % to none. Samples whose frame equals their milestone frame fell from 30.6 % (1,039 of them more than 1 m away) to none. **Sensitivity**, over 200 random poses: after a 1 mm move the largest pixel change fell from 0.93 to 0.098, and poses with a pixel jumping by more than 0.25 fell from 7 to 0. After a 0.05 degree turn the change fell from 0.88 to 0.098, and the poses with jumps from 28 to 0. **Determinism:** the frames are bitwise the same in two spawned processes and here, and in the mock plant and the PX4 known-map perception. **Cost:** collection went from 1.85 to 3.68 s per episode (1.99 times), at 3.0 ms per frame on one core. Gazebo follows in Milestone 14. |
| F3b | Frames carry their renderer. Shard sidecars record `scenario.renderer`, and Stage 1 and 2 record the renderer of their data in the checkpoint (`renderer`). They refuse data that mixes renderers, and refuse to continue from weights trained on another renderer's frames. `brain-vpa-calibrate` records the renderer in `summary.json` and refuses held-out episodes of a renderer other than the checkpoint's. Evaluation, `brain-vpa-calibrate-wake`, collection, `brain-vpa-run` and the PX4 known-map launcher refuse a checkpoint or calibration of a renderer other than the worlds' (`--renderer 1` selects the old one). A checkpoint, calibration or sidecar without a record counts as renderer 1. Synthetic data records none and is never refused. | Like the routing record (N2): both renderers give the same tensor shapes, so a model would run without error on frames it never saw. Run 3's checkpoints and calibrations keep working with `--renderer 1`. |
| F4 | Eq. (30) pairs come from each sample's own episode (`bilipschitz_pairs: episode`, `pairs`). Half are near partners, 1-10 decisions away; the rest are far partners, any other frame of the episode. The partners are extra frames through the online encoder, outside the batch that VICReg sees; `batch` restores the batch permutation. Validation draws same-episode pairs in both modes and reports the M3 stretch:<br>- `stretch_local`: the 99th percentile of `dz / dy` over near pairs beyond the nuisance scale, `L_E`;<br>- `stretch_min`: the 1st percentile over far pairs, `mu_E`;<br>- `stretch_ratio`: their ratio;<br>- `hover_dstale`: the 99th percentile of `D_stale` (Eq. 37) over pairs within 5 mm.<br>The batch's own samples and their order are unchanged (the partners use a fourth seed word). | A batch permutation mostly pairs frames of different worlds, whose task states say nothing about the images, and never pairs neighbours. So Eq. (30) could not shape the local stretch that sets hover sensitivity (`D_stale`, J4) and the margin of the milestone gate. Proposition 7 needs an i.i.d. batch for the split-batch estimator, so the partners stay out of it. CPU comparison: tiny models, 3,000 Stage 1 steps, renderer 2, 40 training worlds; the metrics are taken on 12 held-out worlds. Against batch pairs, the episode pairs moved two numbers:<br>- the median stretch of near pairs, from 11.0 to 10.2, from 9.7 to 9.5 (a second seed) and from 10.2 to 8.8 (`lambda_reg` 1.0);<br>- the AUROC of the latent distance to the milestone frame (frames within 0.5 m against frames beyond 1 m), from 0.815 to 0.821, from 0.855 to 0.860 and from 0.826 to 0.843.<br>The direction was the same every time, and every gain was smaller than the spread between seeds. Stage 1 took 40-50 % longer (155-168 s against 110-116 s). Renderer 1 under the same protocol, with batch pairs (Milestone 12's setup), gave a minimum stretch of 0 (aliased frames share a latent), a hover `D_stale` 99th percentile of 0.54, above `kappa_stale` (renderer 2: 0.21-0.29), and a milestone AUROC of 0.71 (renderer 2: 0.82-0.86). The imagery carries the gain. The pairing is the version of Eq. (30) that can shape the local stretch at all, and run 4 decides whether it earns its cost at full scale. |

Phase 2 puts `P_down` and the latent gate on the runtime's goal route.

| # | Decision | Reason |
|---|---|---|
| F5 | `P_down` reads a waypoint-aware code: `P_down(c_text, z_snap, g)`, where `g` is the goal feature (`Embodiment.goal_feature`: the waypoint's body-frame offset and relative yaw) of the milestone's waypoint at the snapshot pose. It is a residual MLP whose output layer starts at zero, so an untrained `P_down` proposes `z_snap`, as before M13. The milestone's text code `h^(m)` is validated, not read. `brain-vpa-train-pdown` trains it offline on the frozen Stage 1 latents, on G1's triples: a decision `s`, a later decision `t' >= s` of the same episode drawn uniformly, `g` of `t'`'s milestone waypoint at the pose of `s`, and the latent of `t'`'s hindsight milestone frame as the target. Only milestones that were reached (closest approach within 0.5 m) count; the loss is in latent-scale units, and the snapshot enters at FP16, as on the buses. Its `best.pt` is the Stage 1 models with `P_down` (`p_down` in the payload, outside the fast loop's `state_dict` and memory budget): Stage 2 takes it as `--stage1`, every later checkpoint carries it, and the runtime composer uses it. Shards record the goal route: `snapshot` (the frame of each decision's packet snapshot), `pose` and `waypoint`. Older shards' `x_pose` and `x_waypoint` are read as `pose` and `waypoint`, and their snapshot is the segment's first frame. The shard cache format is version 2 (rebuilt once). | G1 trains the projector on (instruction, current latent, later milestone latent) from successful episodes. The cortex plans every remaining milestone in one packet, and the composer projects each from that packet's snapshot, so a snapshot meets later milestones' waypoints too. Training on later milestones, with `g` rebuilt from poses, makes the training goals the run-time goals (a test pins the two equal). A description hash ("fly to waypoint 3") names an index, not a place. CPU (tiny models, 3,000 steps on 40 renderer-2 worlds, 115 s): validation `rel_err` 0.84 (1 is proposing the snapshot) and `m3_err` 0.81. |
| F6 | `P_down`'s support scale is split conformal. `brain-vpa-calibrate` splits the held-out episodes at random. The bank episodes' encoded frames (FP16 values) form `support_bank`. The calibration episodes' decisions with a milestone give run-time goals (each decision's snapshot and goal route). The scale is the `ceil((n + 1)(1 - eps))`-th smallest k-NN distance of these goals to the bank (`--support-eps` 0.05), never below the bank's FP16 resolution. A new exchangeable goal then falls back to retrieval with probability at most `1 - rank / (n + 1) <= eps`. `summary.json` (block `support`) reports the scale, the share admitted, the leave-one-out scale and the share of milestone frames admitted. Evaluations report per arm the milestones composed, the retrievals (the fallback rate), the gate firings and the false passes (firings more than 1 m from the waypoint). | The leave-one-out scale of a bank measures neighbours within one set of frames, while a goal is a new point, usually from another world. CPU: scale 13.47, against a leave-one-out scale of 11.84 that would send 36 % of the held-out goals to retrieval. At the conformal scale 3.2 % of 4,096 fall back (level 0.050), and 92.5 % of the milestone frames are admitted. In flight, 1.5-5.5 % of the composed goals fell back. |
| F7 | Stage 2 trains the selector on the goal the frozen `P_down` composes at run time (`goal_source: auto`, `pdown` or `milestone`). It is `P_down(c_text, z_snap, g)` from each decision's recorded snapshot and the goal feature of its milestone at the snapshot pose (older shards: the segment's first frame and its goal slots), and the snapshot and the goal are rounded to FP16 as on the buses. `pdown` is refused without a `P_down` in the checkpoint. | This was M12's open point: the selector read the hindsight milestone frame in training but a goal composed from the snapshot at run time. CPU: validation `selector_acc` 0.59 and flow 0.14 (166 s). |
| F8 | `tau` and `kappa_stale` from held-out flights. The 50 flights of `brain-vpa-calibrate-wake` use the geometric gate, so `tau` does not shape its own data. At every decision with a milestone they record the gate's latent distance to the goal of the run-time route (`--goal`, `--goal-support`), the horizontal distance to the waypoint and the milestone segment; they also record `D_stale` of every judged packet. `tau` (`fast.gate_threshold`) is the smaller of two split-conformal thresholds at `--tau-eps` 0.05 over draws outside the 1 m ball. One is per decision (Lemma 1). The other is per milestone segment, over each segment's smallest maximum of `n_dw` consecutive distances that ends outside the ball: a debounced false pass. Both levels are reported, with the arrival power within 0.5 m per decision and per segment; `brain-vpa-calibrate`'s replay `tau` is kept as `tau_before`. `kappa_stale` (`bus.kappa_stale`) is the `ceil((n + 1)(1 - alpha))`-th smallest `D_stale` (`--stale-alpha` 0.05), and the D-bus admits its own order statistic. `brain-vpa-calibrate` records `D_stale` between frames of different held-out worlds (`stale_reference`). A `kappa_stale` at or above its 5 % quantile is reported but not written, unless `--force-kappa-stale`; with too few packets for `alpha` it is not written either. | Lemma 1 bounds one decision, but a flight asks the gate hundreds of times per milestone, and the gate fires after `n_dw` = 3 consecutive passes. On the CPU the per-decision `tau` (11.59 on the projected route, 4.66 on the oracle route) let most approaches pass before 1 m: 16 of 17 firings were false passes with `P_down`'s goals, and 16 of 25 with the oracle's. The segment certificate lowers `tau` to 7.26 and 1.89 (levels 0.048 and 0.034 over 62 and 58 segments). `kappa_stale` came out at 0.843 from 63 packets: the planning 0.5 refused 5 of them, 0.843 refuses 2. `D_stale` between held-out worlds has a 5 % quantile of 0.738 (median 1.01), and consecutive decisions differ by up to 0.80 (95th percentile), so on these latents Eq. (37) cannot separate a stale snapshot from another world's at any calibrated value. The draws above 0.5 are plans made in motion. |
| F9 | Gate modes and goal routes are shared by `brain-vpa-eval` and `brain-vpa-calibrate-wake`. `--gate` selects `geometric` (the waypoint within 0.5 m; `--bootstrap`), `latent` (the calibrated `tau`; `--no-bootstrap`) or `combined` (`tau` and the waypoint within `--combined-radius-m`, 1 m). `--goal` selects `projected` or `oracle` (`RuntimeOptions.goal`: the encoded view at each milestone's waypoint pose, rendered with the mock plant's camera in the scenario's world; a simulation-only diagnostic, calibrated in its own directory). `--goal-support` is `none` or `retrieval`. The pilot trains `P_down`, calibrates both routes and evaluates the geometric, latent, combined and oracle arms. | The oracle separates the latent gate's two errors: how well the latent resolves places, and how well `P_down` imagines them. |

CPU comparison (tiny models; Stage 1, `P_down` and Stage 2 trained for 3,000 steps each on 40
renderer-2 worlds; 40 held-out calibration worlds; 50 held-out flights per route; the same 20
paired test worlds for every arm, A1.surprise; `theta_0` 2.166 on the projected route and 2.163
on the oracle route, from 21 and 20 of 50 flights woken at 2.0). Each cell gives success, then
gate firings, then false passes (firings beyond 1 m), then for `P_down`'s goals the fallback
rate.

| Gate (goals) | `tau` | Expert | Round-0 learner |
|---|---|---|---|
| Geometric | - | 19/20; 22, 0 | 15/20; 15, 0 |
| Latent (`P_down`, retrieval) | per decision, 11.59 | 6/20; 17, 16; 4.0 % | 4/20; 16, 13; 1.5 % |
| Latent (`P_down`, retrieval) | per segment, 7.26 | 11/20; 7, 7; 5.0 % | 6/20; 5, 5; 4.2 % |
| Latent (oracle) | per decision, 4.66 | 12/20; 25, 16 | 5/20; 11, 9 |
| Latent (oracle) | per segment, 1.89 | 16/20; 16, 4 | 7/20; 3, 2 |
| Combined (`P_down`, retrieval) | per decision, 11.59 | 16/20; 10, 3; 5.5 % | 9/20; 8, 3; 2.9 % |
| Combined (`P_down`, retrieval) | per segment, 7.26 | 17/20; 2, 2; 4.8 % | 9/20; 0, 0; 4.0 % |

The per-decision rows ran with `kappa_stale` 0.843 written, as the code first did; the
per-segment rows and the geometric row ran with the final code, which leaves it at 0.5 (with
0.843 the geometric gate flew 20/20 and 16/20, with 0.00 against 0.10 and 0.20 stale refusals
per mission). Each evaluation took 38-84 s in 2 workers.

What the comparison shows, at CPU scale:

* `tau` is positive on both routes, and the segment certificate cuts false passes 2-4 times
  (expert: 16 to 7 with `P_down`'s goals, 16 to 4 with the oracle's). With the oracle,
  firings beyond 1 m fell from 64 % to 25 % of firings.
* Arrival power is the open number. At the segment-certified `tau`, `P_down`'s goals pass at
  arrival in none of 118 decisions within 0.5 m (44 segments). The oracle's goals pass in 29 %
  of decisions and 28 % of segments. At the per-decision `tau`, the figures were 20 % and 66 %,
  but almost every firing came before 1 m. The latent resolves places only coarsely here:
  consecutive decisions differ by `D_stale` 0.07 at the median and 0.80 at the 95th
  percentile, and a frame differs from its milestone frame by 0.81 at the median (unrelated
  worlds: 1.01).
* The false passes left with `P_down`'s goals come from replans 1-3 m from the waypoint. On
  10 test worlds, 4 of 5 firings came 1.9-3.0 m from the waypoint, all on the third decision of
  a new segment (`n_dw` = 3), with the snapshot taken where the gate fired. From a snapshot that
  close, a `P_down` with `rel_err` 0.84 proposes nearly the snapshot itself. Calibration flights
  with the geometric gate seldom replan there, so the calibration segments are not exchangeable
  with these. A better `P_down` (or calibration flights that replan along the approach) is
  needed before the latent gate can stand alone.
* Missions in these worlds end at one waypoint, and the expert reaches it whether or not the
  gate fires. A gate that never fires fails at detours: it holds until the dwell timeout. A
  false completion stops the vehicle short. Success rates therefore rank the gates more weakly
  than the firing counts do.
* The fallback rate stays near its certified 5 %: 3.2 % of held-out goals and 4.0-5.0 % of
  goals composed in flight. The oracle never falls back, since it has no support test.
* `kappa_stale` (0.843 from 63 judged packets) reaches the 5 % quantile of `D_stale` between
  held-out worlds (0.738), so it is not written. On these latents no calibrated value keeps
  Eq. (37) meaningful.

For run 4 the geometric gate stays the primary gate. The latent, combined and oracle arms are
measurements, and the latent gate earns its place only if full-scale arrival power at the
segment-certified `tau` holds up on the oracle route and `P_down` comes close to it.

## Milestones as poses (Milestone 14, phase 0)

Milestone 14 puts PX4 SITL and Gazebo in the loop. Phase 0 first settles three points that run 4
left open: the per-flight UNCERTAINTY sustain, the yaw of a milestone, and gate arms flown by
the expert.

| # | Decision | Reason |
|---|---|---|
| Y1 | The per-flight UNCERTAINTY sustain (F2) is applied by default. `brain-vpa-calibrate` writes it as `fast.sustain`, clamped to 5-25 decisions (`UNCERTAINTY_SUSTAIN_RANGE`), with a warning when the clamp acts; `--no-apply-uncertainty-sustain` only reports it. `summary.json` (block `uncertainty`) adds the bounds, the clamped value and the episodes it alarms, and `--uncertainty-sustain calibrated` reads the clamped value. The pilot flies the geometric gate again at the stack's sustain of 5 (`SUSTAIN_CONTROL`, `eval-*-geometric-sustain5`): the control arm. | Run 4's expert flew 49/50 at the sustain of 5 and 50/50 with the per-flight sustain. The floor is the stack's own 5, so the default never alarms sooner than before. The ceiling, 0.5 s at 20 ms decisions, bounds how long a sustained UNCERTAINTY can go unreported when a small calibration set holds one long run. CPU (40 held-out episodes): 11 decisions (6 episodes alarmed at 5, 1 at 11); on 50 paired test worlds the round-0 learner flew 35/50 at 11 and 36/50 at 5. |
| Y2 | Milestones are poses: a waypoint's yaw is the bearing of the leg that approaches it. Scenarios take it from the previous waypoint (from the start for the first). `MockCortex` (`pose_yaw`, on by default) gives a sidestep the bearing of its own leg and re-aims the later waypoints along the plan from the pose it plans at; a leg shorter than `reaim_min_leg_m` (1 m) keeps its yaw. `leg_bearing` is in `contracts/world.py` (NumPy only), so the cortex worker still never imports torch. | Run 4's follow-up probe: the oracle's view at a waypoint pose passed `tau` at arrival in 1 of 20 blocked segments, the arrival frame itself in 11. The waypoints had kept yaw 0 whatever the route, and a sidestep took the vehicle's yaw. Default worlds (one waypoint straight ahead) are bitwise unchanged (digest `0fc400e65a40cf6a`; three-waypoint positions `d9a30619b1b23377`). |
| Y3 | `Gamma` of Eq. (28) gets two rows on the relative yaw of `S_t` (slot 12): `|dyaw| <= POSE_YAW_RAD` wherever the waypoint precondition is on, so in the geometric and combined gates (`RuntimeOptions.precondition_yaw_rad`; `--gate-yaw-deg DEG\|off` on `brain-vpa-eval` and `brain-vpa-calibrate-wake`). `POSE_YAW_RAD` is the 95th percentile of the expert's yaw error on entering the arrival box over 100 development worlds, rounded up and at least 10 degrees: 13 degrees, with the expert's heading of Y6. | A linear row on `S_t`, like the box, so Eq. (28) is unchanged. With the expert's heading of Milestone 13 (along travel until 1 m out, then 1/s and at most 1 rad/s towards the waypoint's yaw) the same rule gave 57 degrees, which barely tests anything. In the 47 blocked worlds where the expert went around the blocker by itself (the cortex sidestepped in 6), it approached 44 degrees off the leg's bearing at the median (61 at the 95th percentile) and entered the box 42 degrees off (57). At 57 degrees the gate fired as without the yaw rows. |
| Y4 | One pose test for the gate, `tau`'s arrivals and the reports: `missions.pose_test` evaluates the gate's precondition on logged poses and waypoints. `tau`'s arrival power (F8) counts the decisions where it holds. Reports add the pose arrivals (segments where it held for `n_dw` decisions) and the firing delay (from the segment's first decision inside the box to a firing that is not a false pass). A segment follows the gate's milestone (`m - advanced`): the decision at which a milestone fires belongs to its own segment. The false-pass radius stays 1 m. | Arrival by distance alone counted frames that face elsewhere as arrivals. The report's pointer moves in the decision that fires, so the firing decision used to open the next milestone's segment. |
| Y5 | The pilot flies the latent, combined and oracle gates with the expert driving as well (`EXPERT_GATES`). | The gate is then measured apart from the learner. |
| Y6 | The expert turns to the waypoint's yaw from 2 m (`face_travel_m`, was 1 m) at 2/s (`k_yaw`, was 1/s); its yaw-rate limit stays 1 rad/s, and beyond 2 m it still faces its travel. This revises the heading of E13. | A milestone's pose is what the expert should demonstrate arriving at. Around a blocker it now enters the arrival box 8.3 degrees off at the median (13.4 at the 95th percentile; before, 41.9 and 57.1). On the oracle route the goal view then passes `tau` at arrival in 4 of 28 blocked segments (none before), at a median latent distance of 2.15 (13.29). In the expert's evaluations success, collisions and completion time are unchanged, and the geometric gate waited at most 140 ms for the yaw. A faster turn alone made arrivals worse. A 1.5 rad/s limit also aligned the sidesteps, but it sits on the PX4 adapter's 1.5 rad/s envelope (P10), which K3's perturbation would then cross. Beyond 2 m the camera still looks where the vehicle goes, where the blocker is first seen. The learner check below was trained on the 1.5 rad/s variant's data, the closest variant trained. |

CPU check (tiny models; Stage 1, `P_down` and Stage 2 trained for 3,000 steps each on 40
renderer-2 worlds collected by the expert; 40 held-out calibration worlds; mock plant). Each
`tau` comes from 50 held-out flights on the oracle route; each arm flies the same 50 paired test
worlds (A1.surprise, geometric gate). Heading variants of the expert, as entry yaw errors
(degrees) on 100 development worlds with the yaw rows off:

| Expert heading | Open, 95 % | Blocked final, median / 95 % | Sidestep, 95 % (6) | Pooled 95 % | Rule |
|---|---|---|---|---|---|
| Milestone 13: travel until 1 m, 1/s, 1 rad/s | 0.0 | 41.9 / 57.1 | 44.9 | 56.5 | 57 |
| Waypoint's yaw from 2 m | 0.0 | 10.2 / 18.2 | 44.8 | 15.8 | 16 |
| 2/s, 1.5 rad/s | 0.0 | 61.3 / 73.5 | 13.5 | 72.9 | 73 |
| From 2 m, 2/s, 1.5 rad/s | 0.0 | 7.8 / 15.7 | 9.6 | 10.5 | 11 |
| From 2 m, 2/s, 1 rad/s | 0.0 | 8.3 / 13.4 | 43.9 | 12.5 | 13 |

A faster turn alone makes it worse: the heading then follows the travel more closely until
1 m out, and the curve around the blocker is steeper there. All 100 flights succeed in every
variant, without a collision.

Oracle arrival power, same checkpoint (segments passing `tau` at arrival / segments with an
arrival; the latent distance at arrival in blocked worlds, median):

| Code, expert, yaw tolerance | `tau` | Open | Blocked | All | Blocked distance |
|---|---|---|---|---|---|
| Milestone 13 (`main`): distance only | 1.417 | 9/24 | 0/22 | 9/46 | 12.42 |
| Milestone 13's expert, off | 1.417 | 9/24 | 0/28 | 9/52 | 13.29 |
| Milestone 13's expert, 57 | 1.417 | 9/24 | 0/28 | 9/52 | 13.29 |
| From 2 m, 2/s, 1.5 rad/s; 11 | 1.224 | 8/24 | 5/24 | 13/48 | 2.39 |
| From 2 m, 2/s, 1 rad/s; 13 | 1.218 | 7/24 | 4/28 | 11/52 | 2.15 |

(The pose test's box is square in the body frame, so it admits more decisions than the 0.5 m
disc of Milestone 13.)

Evaluations (success; collisions; gate firings; blocked final waypoints whose gate fired before
the mission ended; firing delay at the 95th percentile and the largest, ms):

| Arm, yaw tolerance | Success | Coll. | Firings | Blocked fired | Delay |
|---|---|---|---|---|---|
| Expert of Milestone 13, off | 50/50 | 0 | 54 | 24/24 | 40, 40 |
| Expert of Milestone 13, 57 | 50/50 | 0 | 54 | 24/24 | 40, 40 |
| Expert of Milestone 13, 11 | 50/50 | 0 | 32 | 2/24 | 331, 580 |
| Expert from 2 m, 2/s, 1.5 rad/s; 11 | 50/50 | 0 | 55 | 24/25 | 698, 1240 |
| Expert from 2 m, 2/s, 1 rad/s; 13 | 50/50 | 0 | 54 | 24/24 | 40, 140 |
| Round-0 learner, off | 35/50 | 0 | 30 | 10/25 | 40, 40 |
| Round-0 learner, 57 | 35/50 | 0 | 30 | 10/25 | 40, 40 |
| Round-0 learner, 11 | 35/50 | 0 | 17 | 2/25 | 92, 300 |
| Round-0 learner, 57, sustain 5 | 36/50 | 0 | 31 | 10/28 | 40, 40 |
| Learner on data from 2 m, 2/s, 1.5 rad/s; off | 38/50 | 0 | 39 | 13/25 | 40, 40 |
| Learner on data from 2 m, 2/s, 1.5 rad/s; 11 | 37/50 | 0 | 26 | 7/25 | 300, 600 |
| Learner on data from 2 m, 2/s, 1.5 rad/s; 13 | 37/50 | 0 | 27 | 8/25 | 208, 500 |

The learner trained on that expert's data entered the box in blocked worlds 11.0 degrees off at
the median (21.6 at the 95th percentile), against 24.3 (41.7) for the round-0 learner. Its
median completion time was 7.4 s against 6.3 s, with the yaw rows off as well. No arm had a
false pass. Missions here end at one waypoint, and success is a stay within
0.75 m, so a gate that waits for the yaw costs no success; it costs firings, and with them the
arrival frames that `tau` and the latent gate need.

## PX4 SITL bring-up (Milestone 14, phase A)

Phase A brings the adapter of Milestone 7 up against PX4. Before the NCP box ran it, the link
flew PX4 v1.17.0 here, on two x86 cores: first PX4's own SITL build with its built-in SIH
quadrotor (airframe 10040, no Gazebo), with `NAV_DLL_ACT 2` as the x500's Gazebo airframe
(4001) sets it, then that x500 in Gazebo. What SIH showed is in the rows below and in the first
table after them, what Gazebo added in the second.

| # | Decision | Reason |
|---|---|---|
| Z1 | An arming or OFFBOARD command that PX4 answers with `TEMPORARILY_REJECTED` or `IN_PROGRESS` is "not yet". The link sends it again every `command_retry_us` (0.5 s), as a new command (confirmation 0), for up to `link.ready_timeout_us` (60 s), then fails with the time and the number of commands. `DENIED`, `UNSUPPORTED`, `FAILED` and `CANCELLED` still end the bring-up at once, and an unanswered command is still sent 11 times. | Milestone 7 retransmitted a rejected command and failed after 11 commands over 5.5 s, which a PX4 still aligning its estimator after a Gazebo start can outlast. PX4 v1.17 answers every refused arming with `TEMPORARILY_REJECTED` (`Commander.cpp`), whether a check will pass soon or never, so the timeout is also how a permanent refusal ends, with PX4's words (Z3). SIH: the first arming, 1.2 s after PX4 started, was refused ("Arming denied: Resolve system health failures first"); the next, 0.5 s later, armed. |
| Z2 | The link's heartbeat claims a ground station (`link.heartbeat_type: gcs`, the default; `onboard_controller` is Milestone 7's). | PX4 sends `STATUSTEXT` only on a link that has received a ground station's heartbeat within 2.5 s (`streams/STATUSTEXT.hpp`, `is_gcs_connected`). With `NAV_DLL_ACT` above 0, its data-link check refuses to arm until such a heartbeat arrives (`gcs_connection_lost` starts true), and the x500's Gazebo airframe sets 2. SIH with `NAV_DLL_ACT 2`: the onboard controller's heartbeat was refused for the whole 10 s test, and the link heard nothing from PX4 (PX4's console said "Preflight Fail: No connection to the GCS"). With the ground station's heartbeat PX4 armed at once, and its messages arrived. In exchange, PX4's data-link-loss action covers this process too: after the launcher was killed, the offboard-loss failsafe started a return at once, and PX4 declared the data link lost 10.9 s later, after landing. |
| Z3 | `STATUSTEXT` is decoded as PX4 sends it. A text gets one id (the first is 0), a longer text comes as consecutive 50-character chunks, and a text of exactly 50 characters is a single chunk with no terminator. So a chunk is logged at once, and the next chunk of the same id extends it in place. PX4's trailing tab (a text that also has an event) is dropped from the log only, since a chunk may end in a space of its text. The newest 64 are kept and written to the timing report. `LinkStatus.px4_text` is the newest warning or worse, and a reason for waiting or failing quotes up to three distinct warnings received since the command was first sent. | A `COMMAND_ACK` carries only a result code, while PX4 says why in text, the failed check first ("Preflight Fail: ...") and the refusal after it ("Arming denied: ..."), both repeated on every attempt. Waiting for a terminator would lose PX4's 50-character texts. |
| Z4 | A clock map of PX4's time onto ours (`embodiments/px4/clock.py`): from every `ODOMETRY` stamp and its arrival, the line below all pairs that minimises their mean distance to it (Moon, Skelly and Towsley 1999), the supporting line of their lower convex hull at the mean PX4 time, over two 5 s halves of a 10 s window (`link.clock_window_us`). It gives PX4's clock rate (the real-time factor of a lockstep simulation) and the earliest arrival of a PX4 time. The distance of each pair above the line is recorded (`odometry.excess_delay_us`). A stamp that goes back more than 1 s starts the map over, and an older one is skipped. | Milestone 7 kept `ODOMETRY.time_usec` and never used it. Chunk age on PX4's clock and the real-time factor (Phase D) need the map, and a delayed packet cannot move a lower hull, while a least-squares line follows it (the test's control moves by more than 1 ms). PX4 stamps `ODOMETRY` with the estimator's sample time, on SIH's 4 ms step, so the line also holds PX4's own latency from a sample to its sending. SIH: PX4's clock ran at 0.981-0.989 of ours. One line per window cannot follow a lockstep clock that stalls under load: the excess delay had a 99th percentile of 13 ms in a capture with nothing else running and in one flight, and 76 ms in another flight with the stack on the same two cores. |
| Z5 | Missing `ODOMETRY` samples are the shortfall against the requested interval by PX4's own stamps: the samples the span since counting began (1 s after PX4 accepted the interval) should hold, minus those received. Gaps between stamps go to `odometry.px4_gap_us`. | A gap is not a loss. Asked for 10 ms, PX4 sent stamps 8 or 16 ms apart (440 and 148 of 588 gaps), 10 ms on average, because it schedules streams on its simulation step. The first rule (a gap of at least 1.5 intervals hides samples) counted 205 and 900 missing samples in runs that lost none. The shortfall counted 0 or 1, and 3 when the test dropped 3. |
| Z6 | `TIMESYNC`: the link answers PX4's requests and sends its own once a second. The round trips go to `timesync.rtt_us`. The *map check* is the map's arrival time of PX4's answer time minus the middle of the round trip, over the recent replies inside the map's window (minimum, median, maximum). | It checks the map independently of `ODOMETRY`. It belongs between minus one simulator step (PX4 answered late in its step) and PX4's smallest latency from a sample to its arrival. Values far below that band mean PX4's clock stalled, which is what Phase D has to know. SIH: round trips of 135-175 µs at the median. With nothing else running, the check was +1.8 ms at the median (-3.2 to +3.9 ms, over replies with round trips below 1 ms); in a loaded flight it was -5.4 ms (-61 to -0.7 ms), with the stall of Z4. |
| Z7 | Run-time timing in fixed-bin histograms (`contracts/timing.py`): exact below 64 µs, then 32 bins per octave (a bin at most about 3 % of its value wide) up to 2^34 µs, with negative and overflow counts. Each histogram has one writer thread, which creates it (checked), so recording takes no lock and allocates nothing; readers take snapshots. The threaded runner records the lateness, period and compute of the reflex, fast and slow threads and the age of every chunk the fast loop publishes. The link records the gap between setpoints PX4 receives, the `ODOMETRY` inter-arrival and PX4-time gaps, the excess delay and the round trips. The I/O thread records its wake-up period and its work. `brain-vpa-sitl --timing-report` writes them with the clock map, the map check and PX4's messages. | D1's real-time run needs distributions, not Milestone 7's largest reflex lateness. A percentile is the upper edge of its bin, so it is never below the true value and at most a bin above it. SIH, one flight on two cores with the tiny stack: decision compute 7.2 ms at the median and 12.3 ms at the 99th percentile; chunk age 5.2 and 12.5 ms (none late at `ell_max` 45 ms); reflex lateness 0.15 and 1.5 ms; setpoint gap 10 and 50 ms (50 ms is the keep-alive outside ACTIVE). |
| Z8 | In ACTIVE before the runtime's first command, the link hovers with its own reason ("waiting for the runtime's first command"), and if none comes it lands with "no runtime command for N s". A stall keeps "runtime commands stale" and "runtime commands lost for N s". | The launcher starts the runtime once the link is ACTIVE, so every flight began with a "stale" hover of 10-30 ms, and a fallback test could not tell it from a stall. |
| Z9 | Bring-up tests in the launcher: `--stall-runtime-after S` (the runtime's threads stop), `--drop-telemetry S,D` (the driver discards what PX4 sends for `D` seconds), `--step-response` (a forward-velocity step sequence on a 10 ms grid instead of the stack, for `identify_delay`), and the summary's `transitions` (every change of the link's state and override, sampled every 10 ms). The operator's take-over is a mode change from PX4's console (`commander mode auto:loiter`). `scripts/sitl_sim.sh` starts, stops and reports one simulator per instance: Gazebo's server rendering headless through EGL and PX4 standalone bound to its x500 (`-s gz`), or PX4 alone with SIH (`-s sih`). Every start has its own tmux server and begins from the airframe's parameters. | Phase A's exit is every row of the fallback table observed on PX4, and the plant's delays for Proposition 4. Each test runs on the fake (CI) and ran here on PX4 (below). A tmux server that already runs would start Gazebo with the groups of an older login (without `render`), and PX4 keeps an instance's parameters between runs, so a value tried once would stay. |
| Z10 | Under Gazebo, `scripts/sitl_sim.sh` starts PX4 with `EKF2_GPS_DELAY 0`; `PX4_PARAM_EKF2_GPS_DELAY=110` restores PX4's value, and SIH's airframe sets 0 itself. | PX4's estimator takes GPS measurements to be 110 ms old, and Gazebo's GPS has no delay, so with PX4's value the estimate ran 110-132 ms ahead of the vehicle: 0.15 m at the 95th percentile at 1 m/s, here and on the NCP L4 server (below). With 0 it stayed within 9 ms and 0.05-0.09 m, inside the plan's 0.10 m, so run 5 can keep PX4's simulated GPS. |

PX4 v1.17.0 with SIH (airframe 10040, `NAV_DLL_ACT 2`), the tiny stack, two x86 cores. Times count
from the event each row names:

| Test | What happened |
|---|---|
| Shadow run | connected within 0.9 s; `ODOMETRY` at 100 Hz accepted; nothing sent but heartbeats, the interval request and `TIMESYNC` |
| Engage, hover, land | armed in offboard 1.0 s after engaging; PX4 spun up and left the ground about 1.8 s after arming ("Takeoff detected"); the climb to 1.5 m took 5-8 s more (the link's climb, 1/s capped at 0.8 m/s, followed at 0.3-0.4 m/s), so ACTIVE came 7-10 s after arming; after a land request, PX4's land mode had the vehicle "landed and disarmed" in 8-13 s (18 s once) |
| Arming at PX4's start | one refusal (Z1), armed 0.5 s later (1.5 s after engaging) |
| Onboard controller's heartbeat | arming refused until the 10 s timeout, no text from PX4 (Z2) |
| Runtime stalled after 4 s | hover 0.1 s after the stall ("runtime commands stale"), land 5.0 s after it, landed 8.6 s later |
| Runtime never starts | hover on entering ACTIVE ("waiting for the runtime's first command"), land 5.0 s later ("no runtime command for 5.00 s"), landed |
| Telemetry lost for 0.8 s | hover after 307 ms ("telemetry stale"), forwarding again when telemetry returned |
| Telemetry lost for 4 s | hover after 302 ms, land after 3.0 s ("telemetry lost for 3.00 s"), landed |
| Cortex killed after 3 s | the stack went terminal (L4), the plant supervisor requested land, landed |
| Operator: hover request, then release | hover while requested ("operator requested hover"), forwarding again on release |
| Operator: Hold from PX4's console | PREEMPTED ("PX4 left offboard mode (now AUTO)"), streaming stopped, never re-engaged |
| Launcher killed | PX4's offboard-loss failsafe: return at once (without RC the offboard-loss action falls back to it), landed at home; data link lost 10.9 s later |
| Step response | `T_dead` 160 and 170 ms, `T_lag` 939 and 871 ms in two flights (residuals below 0.004); the mock's are 240 and 500 ms |

PX4 never refused its land mode and never gave a hard refusal (`DENIED`, `FAILED`), so the
offboard descent and that end of the bring-up have run on the fake only.

**The x500 in Gazebo** (Gazebo Harmonic 8.16.0, PX4's default world, no cameras), first here on
the same two cores, then on the NCP L4 server (8 cores; block A2, 12 flights). Every test went as
with SIH: the shadow run, engage and land, a waypoint, the stalled runtime, both telemetry
losses, the killed cortex, Hold from PX4's console, the killed launcher (PX4 returned home and
landed) and the step response. ACTIVE came 9-10 s after arming, and the vehicle was landed about
6 s after a land request. No chunk was late in any flight, PX4's clock ran within 0.1 % of ours
(a real-time factor of 1.000 on the server), and no `ODOMETRY` sample was missing apart from
those the telemetry tests drop (80 and 399 on the server). Reflex lateness at the 99th
percentile was 1.2-3.1 ms here and 0.2-0.5 ms on the server; `TIMESYNC` round trips took
0.1-0.2 ms, and the map check stayed within 4.1 ms. The step response, from the stack's
estimate: `T_dead` 180 ms and `T_lag` 586 ms here, 180 and 591 ms on the server.

A scripted pattern through the adapter (54 s, up to 1 m/s on both axes, a quarter turn) then
compared the pose the stack receives with Gazebo's true pose, on simulation time:

| `EKF2_GPS_DELAY` | Flights | Estimate ahead of the vehicle | Horizontal error, 95 % | Largest |
|---|---|---|---|---|
| 110 ms (PX4's default) | 4 here | 110-132 ms | 0.145-0.158 m | 0.190 m |
| 110 ms | NCP L4 | 113 ms | 0.146 m | 0.173 m |
| 0 | 4 here | -8 to 0 ms | 0.052-0.085 m | 0.105 m |
| 0 | NCP L4 | 9 ms | 0.053 m | 0.074 m |

- PX4's estimator takes GPS measurements to be 110 ms old, and Gazebo's are new, so the estimate
  is ahead by the speed times 110 ms. PX4's clock was 3.5 ms behind Gazebo's: this is not a
  clock error. Hence Z10.
- The yaw estimate was 6 degrees off after a fresh start and in the first hover, 0 to 4 while
  the vehicle moved, and about 5 again in the last hover (on the server, with Z10: -5.9 on the
  ground, 5.8 at the 95th percentile): Gazebo simulates a declination of -2.5 degrees where PX4
  corrects for +3.4. That is almost half of the 13 degrees of Y3; phase B aligns the simulated
  compass in the vehicle model it generates.
- The plant, from the true velocity: `T_dead` 140-150 ms and `T_lag` 526-546 ms here, 140 and
  538 ms on the server (the mock: 240 and 500 ms). From the stack's estimate: 170-180 and
  586-629 ms, so `--step-response` errs on the long side, which is the safe one for
  Proposition 4. With Z10, the vertical error was 0.031 m at the 95th percentile on the server.

## Gazebo world and camera (Milestone 14, phase B)

Phase B puts Gazebo's camera in the loop: a world generated from each scenario, the x500 with
Brain-VPA's RGB-D sensor, a bridge process from Gazebo to the stack, frames paired with the pose
of their capture time, and the points from depth in shadow. Cameras rendered here in software
(Mesa's llvmpipe through EGL), so the local timing below is that renderer's; the NCP L4's numbers
come from block B.

| # | Decision | Reason |
|---|---|---|
| G1 | **Worlds from scenarios** (`embodiments/gazebo/world.py`, `brain-vpa-gz-world`). PX4's `default.sdf` is the template: its physics, gravity, magnetic field, atmosphere, spherical coordinates and its ground plane's collision stay (the grey visual goes), and PX4's server configuration loads the systems as for its own worlds. A `scenery` model draws the ground (renderer 2's ground tile on a 128 m mesh, repeating every 32 m), the scenario's cylinders (8 m tall, each with renderer 2's pattern shifted and tinted as renderer 2 does) and a skyline ring 60 m away and 60 m tall (renderer 2's mountains and sky, unlit). The sun comes from the seed's azimuth at 0.9 rad; lit textures have an emissive fill of 0.4 under an ambient light of 0.6. The probe camera waits below the ground. Files name each other as `model://` resources and by relative paths, so a world directory is a pure function of the scenario and PX4's files. | PX4's grey plane would repeat renderer 1's aliasing (finding of 2026-12-16). One look per seed in both renderers keeps a world recognisable. Gazebo's ambient light alone left the cylinders' shaded sides nearly black, and its PBR materials ignore `<lighting>false</lighting>` (the sky ring came out at 0.4 of its colours), so the ring is emissive only and the rest gets a fill. Gazebo filters textures without anisotropy, so the ground blurs at grazing angles and only its coarse octaves show; the cylinders and the skyline carry the detail. Generated worlds are bitwise equal in two processes and two directories (test), and `gz sdf -k` calls them valid. A scenery swap keeps PX4's ground under the vehicle. |
| G2 | **The camera** (D4) is two sensors on `base_link` at its origin, looking along the body's x axis: a camera (colour, anti-aliased with Gazebo's 4 samples, far plane 200 m) and a depth camera (planar depth, far plane 8 m), 160 x 128, 1.5 rad across, 50 Hz of simulation time, near plane 0.4 m. Their topics (`brain_vpa/camera/...`) are outside the pattern of PX4's GStreamer camera system. | Gazebo's `rgbd_camera` renders colour without anti-aliasing (2 levels across an edge against 5). The depth image is planar (measured: a wall 4 m ahead reads 4 m in every column), so the views' range channel multiplies it by each pixel's ray length. `base_link`'s origin is the point PX4 estimates. The x500's frame and propellers all lie within 0.373 m of it, so the near plane hides them; the colour camera must reach the skyline; PX4's camera system would stream any camera on the default topic pattern over UDP. |
| G3 | **The compass**: the generated x500's magnetometer is mounted with a yaw of +0.103 rad (5.9 degrees). | Gazebo simulates a declination of -2.5 degrees at PX4's default coordinates and PX4 corrects for +3.4, so PX4's heading was 5.9 degrees off at rest (phase A), and no PX4 parameter fixes it cleanly. With the mount, the declination PX4 receives is +3.34 degrees (-0.07 off), and the truth flight measured -0.1 to -0.2 degrees of yaw at rest in three runs (in flight 0.3 at the median, 2.1-4.9 at the 95th percentile; horizontal error 0.047 m and the plant's 150 and 528 ms unchanged). The opposite mount (control) doubled the error: -11.9 at rest, 12.0 at the 95th percentile. |
| G4 | **PX4 binds by name.** `scripts/sitl_sim.sh` reads a generated world's `world.env` (checked, not sourced): Gazebo finds the world's models first on its resource path, PX4 starts with `PX4_GZ_MODEL_NAME=x500_0` and the stock airframe 4001, and the camera bridge starts after Gazebo's clock and before PX4, under `GZ_PYTHON`. The x500 is PX4's own with three changes (the RGB-D sensor, the compass mount, its visuals hidden from the probe camera); a layout the patch does not know is refused. | D4: PX4 is not rebuilt, and the vehicle the world places is the one the camera and the compass belong to. |
| G5 | **The bridge** (`scripts/gz_bridge.py`, D2) runs under the Python of Gazebo's bindings: standard library and bindings only, syntax valid from 3.8, the wire format loaded by path. It pairs colour and depth by simulation time, forwards every message of Gazebo's clock (250 Hz) with its arrival on `CLOCK_MONOTONIC`, and the vehicle's true pose, to one client over a Unix socket. It subscribes to the vehicle's camera only while a client is connected, since Gazebo renders a camera that has a subscriber (here the real-time factor was 1.0 without a client and 0.52 with one). When the client falls behind, frames go first (4 queued at most). It answers `ping`, `stats`, `set_pose` (Gazebo's blocking service), `render_probe` (moves the triggered probe camera, which does not see the vehicle, and returns one frame) and `swap_scenery`. **The wire format** (`embodiments/gazebo/wire.py`) is a 36-byte header with a CRC-32 and a payload; a corrupt packet is dropped and counted, and a stream that lost its framing is closed and reconnected. | The bridge must not share the stack's interpreter, and Gazebo's bindings belong to the system's Python (3.10 on the NCP box, 3.14 here). One frame of 143 kB per 20 ms is 7 MB/s, which a Unix socket carries with 0.7 ms between the bridge and the stack here (median). The probe stands still, so colour and depth rendered a step apart show the same view (they did, once in three requests here). |
| G6 | **Capture time.** The receiver (`drivers/gz_camera.py`) places a frame at the moment the simulation was at its time: the lower envelope of the (simulation time, arrival at the bridge) pairs within 100 ms of it (`SimClockTrack`). | A lockstep simulation's real-time factor follows its load: here it fell from 1.0 to 0.35 when the cameras began to render. One line over seconds, like the clock map of Z4, then put frames seconds off (camera latency 2.6 s at the 99th percentile, observation age 0.7 s at the median in one flight); the local envelope gave 94 and 119 ms at the median and the 99th percentile, the software renderer's own latency. A late clock message lies above the envelope and cannot move it (test). |
| G7 | **Pairing** (Algorithm 1, a capture-time-indexed observation). With a timed perception source, `observe()` returns the views of the newest frame with the pose and state at its capture time, interpolated in the link's history of the last 64 telemetry samples (positions, velocities and rates linearly, yaw on the shorter arc, attitude by normalised interpolation). A sample's time is its PX4 stamp placed on the stack's clock by the lower envelope of the history's (PX4 time, arrival) pairs. The shield keeps the newest pose. | The newest pose sample is younger than the frame by the frame's latency and waiting. Three flights through the adapter here (open world, 326-529 frames): the paired sample's PX4 time was 4.1-9.1 ms behind the frame's simulation time at the median (PX4's clock runs 3.5 ms behind Gazebo's; the rest is PX4's smallest delay from a sample to its sending, which the arrival envelope keeps), the newest sample's 14-16 ms ahead. In position the two were alike (1.8-3.5 cm at the 95th percentile while moving), because PX4's estimate itself trails Gazebo's truth: by about 12 ms in phase A's truth flight and 20 ms here. Pairing aligns the stamps; the estimator's own delay stays PX4's. |
| G8 | **A decision needs a new frame** (the plan's choice). The threaded runner decides only on an observation captured later than the last one it decided on, and after time 0; a period without one counts as a missed decision (Eq. (36)) and the executor plays on. A timed source returns a blank frame at time 0 before its first frame (also `ExternalPerception`, which returned the request time). | Algorithm 1, line 6. Deciding again on the same frame would publish chunks from an old observation as new. |
| G9 | **Depth points in shadow** (D3). Each frame's depth is unprojected through the pinhole model at the pose of its capture time (every second row and column), returns below -0.08 m are dropped as ground, and the rest go into a voxel memory (0.1 m voxels, kept 2 s, at most 4,096) that `GazeboPerception.depth_points` publishes. When the known map has an obstacle within 4 m, the memory's horizontal clearance is compared with the map's. The shield reads the known map. | The ground lies at -0.23 m in the stack's frame (PX4's altitude is 0 at `base_link` resting on the ground). In the seed-7 world here, over 1,267 frames: clearance error 0.042 m at the median, 0.052 m at the 95th percentile, 0.054 m at most, and no near obstacle unseen. Synthetic pinhole depth of known cylinders reproduces the map's clearance within a voxel, and wrong intrinsics do not (test). |
| G10 | **Renderer 3** (F3b): Gazebo's camera. Checkpoints, shards, calibrations and scenarios may record 1, 2 or 3; the procedural renderer, the mock plant and the known-map perception draw 1 and 2 and refuse 3; the perception source `gazebo` requires 3, and `brain-vpa-sitl --gazebo-world` refuses a checkpoint or calibration of another renderer. | The tensors have the same shape, so a model trained on renderer 2 would run on Gazebo's frames without error. |
| G11 | **Depth stays point-sampled at silhouettes** (decided on block B's 200 poses, below). The range channel and the points from depth come from Gazebo's depth image as it is rendered; colour keeps its 4 samples. | On the L4, a 1 mm move or a 0.05 degree turn moved a cylinder's silhouette by about a tenth of a pixel, and the pixels whose centres it crossed changed by up to 0.87 (26 and 61 of 200 poses above 0.25; renderer 2, with exact coverage, none); colour, bounded by its samples, by up to 0.42 (10 and 30 poses). Only an average makes depth continuous there, and an averaged depth at an edge is a point on no surface: the shield's points from depth would gain phantom obstacles (they agree with the known map now: 0.063 m at the 95th percentile, nothing unseen), and no RGB-D sensor reports one (stereo leaves holes and fattens edges; time of flight mixes them, with noise). Depth rendered twice at one pose was identical at all 200 poses, and none of 764 frames aliased. The thresholds such flips could disturb (`tau`, `kappa_stale`, `theta_0`, the UNCERTAINTY sustain) are split-conformal over flights on these frames, so flips can cost arrival power, not their bounds. Revisited if run 5's Stage 1 validation (F4's `hover_dstale`, `stretch_local`) or the oracle's arrival power comes out well below run 4's on renderer 2: then a 2 x 2 supersampled depth image, averaged into the range channel and min-pooled for the shield's points, which needs frames whose colour and depth carry their own sizes on the wire. |

The stack on Gazebo's frames here (seed-7 world, tiny stack, 25 s, real-time factor 0.35): frames
at 50 Hz of simulation time arrived 18 times a second, 94 ms after their capture at the median;
the fast thread decided 741 times and missed 1,353 periods for want of a new frame; chunk ages
were 111 ms at the median, so every chunk was late against `ell_max` 45 ms. These are the
software renderer's numbers. On F3's checks, over 35 frames of two expert episodes and 16
random poses: no frame was identical to another, a 1 mm move changed a pixel by 0.165 at most
(colour), and a 0.05 degree turn by 0.714 (depth), with 3 of 16 poses jumping by more than 0.25
(renderer 2: 0.098 and none). Gazebo anti-aliases colour with 4 samples and depth not at all, so
a silhouette that crosses a pixel's centre flips its range. Rendering the same pose twice changed
colour by 0.043 (shadows), depth not at all.

Block B on the NCP L4 (2026-12-22, 13 minutes; Gazebo rendered on the GPU through EGL,
`GL_RENDERER = NVIDIA L4`):

* **Worlds** seed 7 and seed 7 without cylinders: both valid (`gz sdf -k`).
* **Compass and estimate** (G3): the declination PX4 receives is +3.34 degrees (-0.07 off). In
  the truth flight, yaw -0.1 degrees at rest and 0.3 / 2.7 / 4.2 degrees in flight (median,
  95th percentile, largest); horizontal error 0.023 / 0.049 / 0.075 m, with the estimate 7 ms
  behind the vehicle and PX4's clock 3.8 ms behind Gazebo's. The plant from the true velocity:
  `T_dead` 140 ms, `T_lag` 534 ms (from the stack's estimate 180 and 621).
* **Pairing** (G7), 1,292 frames (613 moving): the paired sample's PX4 time 6.0 ms behind the
  frame at the median, the newest sample's 4.0 ms; 0.039 m at the 95th percentile while moving
  for both, and 0.94 degrees of yaw. Frames arrive 5.6 ms after their capture here, so the newest
  sample is about as old as the frame; pairing keeps them together when the latency grows (94 ms
  in software rendering).
* **Camera** at a real-time factor of 1.0: latency 5.6 / 6.3 ms (median, 99th percentile; 645
  ms once, at the start), period 20.5 ms, transport 0.7 ms; 2,136 frames, none corrupt.
* **The stack on Gazebo's frames** (seed-7 world, 30 s, landed): 1,815 decisions and none
  missed (G8), every pose paired by interpolation; observation and chunk age 12.8 / 13.3 /
  13.7 ms (median, 99th percentile, largest), decision compute 2.9 / 3.9 / 11.7 ms, reflex
  lateness 0.1 / 0.8 / 2.3 ms, no late chunk of 1,815 against `ell_max` 45 ms. The depth shadow
  over 2,370 frames (G9): clearance error 0.034 / 0.063 / 0.066 m, nothing unseen, nothing 1 m
  farther.
* **F3** on 764 frames of 20 expert episodes: the most common frame 0.26 % (at rest), none
  aliased. At 200 random poses, a 1 mm move changed a pixel by 0.87 at most (depth; colour
  0.42; median 0.031) and 26 poses by more than 0.25 (10 in colour); a 0.05 degree turn by 0.87
  (colour 0.41; median 0.13), 61 poses (30 in colour); the same pose rendered twice changed
  colour by 0.051 at most (152 poses not at all) and depth never (G11). A probe frame took 0.27 s.

Phase B's exit holds on the L4: 50 Hz frames at the encoder's shape with capture times on the
stack's clock, and no frame identical to a frame more than 5 cm or 1 degree away.

## Missions in real time (Milestone 14, phase C)

Phase C flies missions in real time on PX4 SITL in Gazebo: one simulator per worker, a world
swapped in for each mission, a new stack for each mission on the session's adapter and link, the
outcome from Gazebo's true pose, and a timing record per flight. The mission tools of
Milestones 8-13 (`brain-vpa-collect`, `-eval`, `-calibrate-wake`) take `--plant px4_gazebo`,
`brain-vpa-sitl --record` writes the shard of a running world's mission, and
`scripts/pilot_sitl.sh` is run 5. The tests fly in real time against the fake PX4 over loopback
UDP and a fake camera bridge (`drivers/fake_gz_bridge.py`: renderer 2's look at the fake
vehicle's pose, sent as Gazebo's frames with its clock and true pose).

| # | Decision | Reason |
|---|---|---|
| U1 | **A session per simulator** (`eval/realtime.py`, `RealtimeSession`): the adapter, the link, the MAVLink driver, the camera receiver and the simulator live across missions. Per mission: a new stack on the session's adapter (the arm's options as `mission_stack` applies them, a process cortex with the pose precondition and, on the oracle route, Gazebo's probe camera for the goal views), the recorder on the slow thread, then the hand-over back to the hold writer (U2). A contact, or a link that no longer flies, restarts the simulator; a mission whose preparation fails restarts it once with a new stack. | D1. PX4's start, arming and climb take 30-60 s; a session pays them once per simulator. `Stack.threaded()` leaves out the lockstep cortex, so a real-time mission carries the process cortex. |
| U2 | **A hold writer flies the vehicle between missions** (`HoldWriter`): at the reflex rate, a proportional command towards a pose (0.8/s, at most 1 m/s, 0.5 m/s vertically and 0.8 rad/s), from the moment a stack's reflex thread stops until the next stack's starts; it is the command mailbox's writer in between (`release_writer`). It ferries the vehicle back to the start: within 0.15 m, 5 degrees and 0.15 m/s for 1 s. The hand-overs are measured, the hold writer's last command to the stack's first and back, and a gap of `command_timeout_us` (100 ms) makes the flight invalid. | Without it the link hovers 0.1 s after the stack's last command and lands 5 s later (test, the control). With it: hand-overs of 18-48 ms in and 5-10 ms out here (fake and Gazebo), and no link event between missions. |
| U3 | **A world is swapped in while the vehicle stands in an empty world**: the old scenery is removed, the vehicle ferried to the start, the known map and the depth shadow reset, then the new scenery created (the bridge's `swap_scenery` with `remove` or `sdf_filename` null does one half), and 25 frames pass before the stack starts. | A ferry never crosses a cylinder of either world, and no frame of a mission shows the previous one. |
| U4 | **Everything that differs between worlds is in the scenery model** (format 2 of the world directory; G1's look unchanged): every texture carries the seed in its name, the sun is a light of the scenery (PX4's, at the world's azimuth), and a disc of the zenith's colour closes the skyline ring overhead. A cached world of format 1 is written again. | Found here: Gazebo keeps a texture it has loaded under its file name, so a world swapped in showed the first world's ground, cylinders and skyline on its own geometry (mean difference 0.034 from the first world, 0.093 from the new world started fresh), and the sun and the background of `world.sdf` stayed the first world's. In format 2 the world swapped in renders as when started fresh (largest pixel difference 0.0), and the first world as in format 1. |
| U5 | **The outcome comes from Gazebo's true pose** (`OutcomeMonitor`, on the bridge's pose stream, `base_link` in the stack's frame): a collision when the vehicle comes within the x500's reach of a cylinder's surface (0.39 m: a rotor's centre at 0.246 m plus half a propeller, 0.140 m), terminal, success (within the goal tolerance for `settle_s`) or a timeout, in that order, as `fly` checks them. | The mock's contact is a point; the x500's propellers reach further, and Gazebo's cylinders stop it physically. PX4's estimate is not the truth (G3: 0.05 m at the 95th percentile). |
| U6 | **A process cortex deliberates as the lockstep one does** (`Deliberation`): a plan waits until `100 ms + tokens / pass budget` (the governor's; 20/s without one) after its request, waits on while the governor denies cortical compute, and is dropped when a newer request supersedes it. The worker starts with the mission's stack, before the ferry, and the mission starts once it answers. | Real-time missions with the mock planner then replan as slowly as the lockstep runs they are compared with. A worker takes about 5 s to start here: started after the ferry, the D-bus link was silent and the first plan came 7 s late. |
| U7 | **Missed decisions include overruns**: a period the fast thread skips because its previous decision ran past it is missed too (`skipped_periods`, counted in `missed_decisions`), and `max_missed_run` keeps the longest run of missed decisions. Each process flies the fast loop once in lockstep before its first real-time mission (`warm_up`). | Eq. (36) counts periods without a decision, whatever kept it. Torch's first inference took 1.8 s here: 89 missed decisions in a row without the warm-up. |
| U8 | **Timing validity per flight** (D1; provisional gates, set by phase D): the real-time factor within [0.95, 1.05], the longest gap between runtime commands at the link below two ticks (H1), decision compute and chunk age at the 99th percentile within `T_d` and `ell_max`, at most `n_miss` consecutive missed decisions, no link fallback, no record dropped, hand-overs below `command_timeout_us`. Shard sidecars carry the record, and reports count timing-invalid flights by reason. | A flight slower than real time measures the stack against the wrong clock: in software rendering here (real-time factor 0.13) the vehicle progressed 7.7 times slower than the stack's timers expected, and the ladder held at L3 for two thirds of the decisions. |
| U9 | **One writer per actuator across missions**: an executor gives up its actuator port once its reflex thread has stopped (`release_actuator`), for the next mission's stack on the same adapter. | Rule A1 holds at every moment; without it the second mission was refused. |
| U10 | **The tools.** `--plant px4_gazebo` flies one simulator per worker (instance `--sim-instance + k`, started and stopped by the tool; renderer 3 for the worlds, any other refused); `brain-vpa-sitl --record DIR` writes the running world's mission as a DAgger shard; `brain-vpa-eval --split dev --seed-base N` flies development worlds; reports add the yaw error on entering the goal's arrival box (Y3's statistic, to re-measure on PX4); `scripts/pilot_sitl.sh` is run 5, run 4's protocol on the simulators. | Run 5 (D1) and the re-measurement of Y3 on the x500 (phase 0). |

Block C on the NCP L4 (2026-12-22, 14.5 minutes; tiny random weights, the expert driving): a
world swapped in rendered as the same world started fresh (mean difference 0.0000; 0.1073 from
the first world), eight development worlds were recorded and their shards trained Stage 1 and
Stage 2 on CUDA, and the expert flew 50 of 50 development worlds (700000-700049) on two
simulators with no collision, timeout, contact or restart, 58 gate firings and no false pass;
the mock flew the same 50 (paired: no difference). The x500 entered the goal's arrival box
1.0 degree off at the median and 5.3 at the 95th percentile (the mock: 0.4 and 12.6). Timing:
21 of 50 flights failed U8's provisional gates, all 21 on the longest setpoint gap (20.0 ms in
the median flight, 165.7 ms the largest), besides decision compute (2), missed decisions (2,
one run of 24), chunk age (1), a link fallback (1: the 166 ms gap passed the 100 ms command
timeout) and the real-time factor (1: 0.947). Over the flights (median, largest): decision
compute 14.7 and 27.1 ms at the 99th percentile, chunk age 26.1 and 55.3 ms, camera latency
10.8 and 49.2 ms; late chunks 0.06 %. In the single-simulator recordings 3 of 8 flights had one
gap of 66-75 ms with three decisions missed at the same time. Phase C's exit was not met, on
timing alone; the expert's gains and the shield's `gamma` need no re-identification.

## Real-time behaviour (Milestone 14, phase D)

Block C's gaps were of two kinds. In most flights the longest gap was 20-25 ms: a reflex tick
late by up to a tick, which is the interpreter lock (seven Python threads in a flying process,
a 5 ms switch interval), and the depth shadow held the lock for about 5 ms per frame at 50 Hz. A
few were 66-166 ms and stopped the fast thread too: the whole process stood still, as it does
during a full collection of CPython's cyclic garbage collector (130-285 ms for the 216,000
objects of a flying process here; 7-19 ms once they are frozen). The reflex thread's lateness
showed neither: it is measured from the newest tick due. Phase D records what tells them
apart, makes each cause a setting, and sweeps the settings on the box (block D); run 5's
settings, its gates' `ell_max` and the box's capacity are decided on block D's numbers. Building
it showed that in real time a chunk's age had left out the decision's compute (J7).

| # | Decision | Reason |
|---|---|---|
| J1 | **The pose test's yaw tolerance is 10 degrees on the Gazebo plant** (`GAZEBO_POSE_YAW_RAD`: the default of `precondition_yaw_rad` with `plant: px4_gazebo` in evaluations, collections, the wake calibration and `brain-vpa-sitl --record`); the mock keeps 13 degrees (Y3), and a tolerance set explicitly stands on either. | Y3's rule on block C's x500 flights: 5.3 degrees at the 95th percentile over 50 development worlds, so the rule gives its floor. The mock keeps its own so that run 4's comparisons stay as they were. |
| J2 | **Timing validity is about the outcome; H1's quantities are targets** (`TimingGates`). A flight is timing-invalid when its timing could have changed what it did: the real-time factor outside [0.95, 1.05], chunk age above `ell_max` at the 99th percentile (the X-bus counts such chunks late), more than `n_miss` decisions missed in a row (Eq. 36), a link fallback, a stale hand-over, recorder drops, no decision. The longest setpoint gap against two ticks, decision compute against `T_d` (H1's network latency, 20 ms) and decision age against 50 ms at the 99th percentile are reported per flight (`targets`) and per arm (the flights that met each), and invalidate a flight only with `strict` gates (U8's). | H1 is a claim about the fast loop on an Orin with partitioned scheduling; a Python runtime on x86 can report against it, not test it. A 25 ms gap between two setpoints at 100 Hz changes no outcome under PX4's 250 Hz velocity loop, and a gap long enough to matter shows as a fallback (100 ms) or as missed decisions. Under these gates at most 5 of block C's 50 flights would have been invalid (21 under U8). |
| J3 | **The flying process's interpreter is a setting of the plant** (`GazeboPlantConfig.realtime`, `runtime/interpreter.py`; `--gc`, `--switch-interval-us`, `--affinity-reserve` and `--shadow-every` on every tool that flies it, and `--threads` now on `brain-vpa-collect` and `brain-vpa-sitl --record` too). The garbage collector: `default`; `freeze` (after the process's first warm-up, a collection, then everything alive frozen, once); `flight` (also no automatic collection from hand-over to hand-over, and one collection after each flight while the hold writer flies). The switch interval. CPU affinity: the last R CPUs reserved for the threads that write commands (the reflex thread, the hold writer, the MAVLink I/O thread; simulator instance I on reserved CPU I mod R), every other thread, the cortex worker and the simulators (`sitl_sim.sh`'s `SIM_CPUS`, through `taskset`) on the rest. The depth shadow's rate. The defaults change nothing. | Each is a candidate cause of block C's gaps, measured one at a time before any becomes run 5's default. One reserved CPU can serve several simulators: the writers use little CPU (a reflex tick of about 0.3 ms every 10 ms, an I/O poll every millisecond), and a CPU reserved per simulator would leave 4 of the box's 8 to Gazebo, PX4, the bridges, the fast loops and the cortex workers at 4 simulators. Objects frozen that later become cyclic garbage are never freed, so only the start-up state is frozen. In software rendering one of Gazebo's threads (Mesa's shader cache) sets its own CPU set; with the L4's driver it does not run. |
| J4 | **A flight's record says what the process did** (`timing_record`): the reflex thread's period and the ticks it skipped; the MAVLink I/O loop's period; the depth shadow's time per frame; the collector's pauses from `gc.callbacks` (collections per generation, the total and the longest pause, objects frozen, the collection after the flight); every command gap of two ticks or more with its time and the part of it the collector's pauses cover (the collector's gap when they cover at least half of what it exceeds one tick by); the box's CPU load (`/proc/stat`), the process's CPU use and memory at both ends; the interpreter settings and where each thread ran; the occupied bins of the main histograms, so that the flights of a sweep's cell pool into one percentile (`HistogramSnapshot.pooled`). Reports add per arm the targets met, the pooled percentiles, the collector and the long gaps. | Block C's records could not tell a late tick from a stopped process. A record grows by about 12 kB. |
| J5 | **The depth shadow's voxel memory is arrays**: packed int64 keys (21 bits per axis) and their times in insertion order, with the same voxels in the same order, the same expiry and the same eviction as phase B's dictionary (600 random updates, equal at every step); points beyond the packed range (about 105 km at 0.1 m) or not finite are dropped and counted. | 1.1 ms per frame instead of 5.3 on a realistic frame (1.5 instead of 7.3 on random depth) on the workspace's CPU, and thousands fewer Python objects per frame for the collector. |
| J6 | **A histogram snapshot counts what it copied**: its count is the sum of the bins and the negative and overflowing samples it read, so a snapshot taken while its writer records holds the sample in flight everywhere or nowhere. | Found by block D's dry run: with the I/O thread on another CPU, a snapshot counted one sample more than its bins, and pooling refused it. |
| J7 | **A chunk arrives when it is published, in wall-clock runs** (`FastLoop.stamp_arrivals`, set by the threaded runner): the X-bus stamps a chunk's arrival, the switching time `tau_s` of Eq. (35)'s cross-fade, with the clock read as the chunk is published, and its age (what `ell_max` bounds in Eq. 36, and what the X-bus counts late) runs to then. Lockstep is unchanged: its decision runs at the tick its emulated latency ends, so its time is the arrival. | Found while building block D: in threaded runs the arrival was the decision's start, so a chunk's age equalled its observation's age in every flight and left the decision's compute out, and a chunk computed for longer than the fade window (`w` = 10 ms; on the L4 about 15 ms) reached the executor fully faded in: a hard switch instead of Eq. (35)'s fade. Block C's chunk ages (26.1 ms at the 99th percentile in the median flight) are therefore observation ages; block D measures ages with the compute, and `ell_max` is re-set from those. |
| J8 | **Block D, the sweep** (`scripts/timing_sweep.sh`, summarised by `python -m brain_vpa.eval.timing_sweep`): the expert on 20 development worlds (700000-700019) per cell, full-size untrained models (the fast loop computes as in run 5), one factor at a time from a baseline of two simulators (the defaults, one torch thread): the collector frozen, and off in flight; switch intervals of 1 ms and 0.2 ms; the shadow on every fifth frame, and off; two and four torch threads; one reserved CPU; the recorder of a collection; the baseline again after them (D1's repeatability check: at most 2 of 20 worlds may differ); then 1, 3 and 4 simulators with the baseline and with the combined settings (`--gc flight --switch-interval-us 1000 --affinity-reserve 1`). The summary pools each cell's flights, recomputes U8's verdicts beside J2's, and re-sets `ell_max` from the pooled chunk age (its 99th percentile rounded up to 5 ms) with Eq. (36)'s tolerance in integer microseconds and Proposition 4's safe speed at that decision age, with the configured plant delays and the x500's. About 1.5 h on the L4; a rerun resumes. | The plan's phase D with block C's diagnosis: the factors that could cause the gaps, the capacity of the box, and the numbers that set run 5's gates and defaults. |

## The fast loop on the GPU (Milestone 14, E0)

Block D (the L4, 2026-12-22, 19 cells, 380 expert flights with full-size untrained models on the
CPU): 379 successes, no collision, the baseline repeated with 0 of 20 worlds different, and every
flight timing-invalid on chunk age (late chunks 83-99.7 %). Decision compute at the 99th
percentile was 50-51 ms on one simulator, 66-76 on two, 121-197 on three and 213-320 on four;
chunk age 76-78, 88-98, 143-217 and 238-311 ms; the longest run of missed decisions 2, 4-8,
13-24 and 20-22. The interpreter's settings did their part: `--gc flight` left no collection in
flight (pauses of 80-107 ms in 5 of 200 default flights on two simulators), and one reserved CPU
brought the flights with every setpoint gap under two ticks from 2-6 to 12 of 20 on two
simulators (19 of 20 on one, with the other settings); a 1 ms switch interval was neutral or
worse, 0.2 ms harmful, and two or four torch threads slower (75.8 and 106.5 ms). What sets the
timing now is the fast loop's inference on the CPU: a full-size decision costs about 37 ms on
one thread of this Xeon (Q2: 8 one-thread workers, 214 decisions/s) and 14.5 ms on all eight, and
the encoder is three quarters of it (23 of 31 ms on one thread here, three quarters of that in
matrix products). No CPU setting brings it within `T_d` while the simulators share the CPUs, and
fewer than 3 simulators would hold (D1's contingency). At one sample per decision a GPU is
limited by launching small operations (one encode is 19 calls from Python with six fused encoder
layers, one `act` 277 with 3 host reads), which leaves the CPUs to the simulators. E0 runs the
fast loop on the L4 and measures it (block E0) before run 5; the Jetson needs the same device
seam (Stage S1).

| # | Decision | Reason |
|---|---|---|
| J9 | **Run 5's interpreter settings** (approved 2026-12-23): the collector off in flight (`--gc flight`), one reserved CPU for the command writers (`--affinity-reserve 1`), the interpreter's own switch interval (5 ms), the depth shadow on every frame, one torch thread. `ell_max`, `n_miss_required` and the number of simulators are set by block E0 (J14). | Block D, above: each held up one factor at a time (the collector's pauses gone; the reflex side the best of the single factors), the shadow on every frame is what D3's A/B reads, and the others measured neutral or worse. |
| J10 | **The fast loop runs its models where they are** (`runtime/fast_loop.py`): it reads the device and floating-point type of their parameters once, moves each decision's inputs there (the frame, the goal latent, the text code, the state, the efference copy, the goal feature, and the solver's noise, still drawn on the CPU from its seeded stream so that every device sees the same draw) and reads every result back through `.cpu()`. `act` moves its mask to the logits' device and computes the ensemble's dispersion (Eq. 5) in FP32. `P_down`'s composer, the goal oracles and the support banks follow the models the same way (`placement.to_models`); consolidation's two host reads go through `.cpu()` (its inputs are still built on the CPU: Stage S1). The source scan for `.numpy()` without `.cpu()` covers the whole package (it covered `training/`). On the CPU in FP32 nothing changes: seeded lockstep missions gave bit-identical chunks, latents, dispersions, primitives, surprise and gate distances at 58cf43f and after (595 decisions of tiny models, 380 of them acting; 118 of full-size models). | The readiness note's "CUDA in the runtime" (six host reads without `.cpu()`, three of them in the fast loop), needed on the Jetson anyway. The noise stays on the CPU's stream so that a change of device changes no draw. FP16 heads would lose the small differences that the dispersion measures; in FP32 the cast is a no-op. |
| J11 | **Where the models run is a setting of the flying process** (`runtime/placement.py`, `InferencePlacement`; `--device cpu\|cuda[:N]` and `--precision fp32\|fp16` on `brain-vpa-eval`, `-calibrate-wake`, `-collect` and `brain-vpa-sitl --record`; `inference` in the evaluation and collection configurations), applied once per process before its warm-up, which now also calls `act` at every solver step count and number of heads, through the selector and forced (`exercise_models`, 20 calls): its 10 lockstep decisions of random weights hold without calling `act`, and CUDA loads a kernel when it is first used. On CUDA the process is first set to strict FP32: TF32 off for matrix products and cuDNN's convolutions (torch leaves the latter on by default), cuDNN deterministic without autotuning, cuBLAS's deterministic workspace. In FP16 the latent scale `gamma_bar*` stays FP32. `brain-vpa-calibrate --device cuda` runs in the same strict FP32 (it ran with TF32 allowed for cuDNN's convolutions, torch's default, in runs 3 and 4). Run 5 flies CUDA in FP32 (approved 2026-12-23); FP16 is measured in E0 and stays the Jetson's policy. | The CPU cannot hold `T_d` (J9's paragraph). At batch one the GPU is launch-bound, so FP16 buys little time on the L4, while training is FP32 and the calibrated thresholds must come from the numbers the flights compute; run 5 already changes imagery, dynamics and timing, so precision stays fixed. A rounded latent scale would move the dispersion's normalisation and the gate's default `tau`. |
| J12 | **A flight's record says where its models ran** (`process.inference`: device, type and, on CUDA, the GPU, the memory the process held at its peak and the FP32 flags in effect; `execution.inference` in reports) **and lists threads on a reserved CPU other than the live command writers** (`process.strays`). CUDA's own threads run on the shared CPUs: applying the settings moves every thread of the process there, and a thread started later inherits its starter's CPUs; a writer registers before it moves, so it is never listed. | The reserved CPU is the reflex thread's guarantee; a library thread there would take it back silently. |
| J13 | **On Gazebo the governor assumes a decision age of at least `ell_max`** (`RuntimeOptions.governor_t_age = "ell_max"`, the per-plant default of evaluations, collections and `brain-vpa-sitl --record` with `plant: px4_gazebo`; `plant_runtime`): every profile's `T_age` is raised to `chunk.ell_max_us` where it is lower. The mock keeps the planning profiles. | The plan's choice ("`T_age` of the governor's profiles follows `ell_max`"): the planning profiles' 17.3-42.4 ms are the Orin's roofline, while on Gazebo the chunks are held to `ell_max`. Proposition 4 at 3.5 m with the configured delays: 2.488 m/s at 45 ms against 2.522 at 17.3 ms. |
| J14 | **Block E0** (`m14_phaseE0.sh`): the inference check (`python -m brain_vpa.eval.inference_check`) on block C's recorded Gazebo frames, CPU FP32 against CUDA FP32 and FP16, with the seeded full-size weights and run 4's trained checkpoint and calibration (latent, gate distance against `tau`, class token and `o_t` against NOVEL's 1, dispersion against `sigma_crit`, the primitive and its margin, the chunk; time per decision); it stops the block if CUDA fails. Then `timing_sweep.sh` with `SWEEP=e0`, the expert on 20 development worlds per cell with J9's settings: CUDA in FP32 on 1-4 simulators, the recorder and FP16 on 3, the CPU on 2 (the control), and the 3-simulator cell again (repeatability), with the GPU's use sampled per cell. Its reading: a CUDA cell holds when at least 95 % of its flights are valid, its real-time factor stays at 0.98 or more and no link fell back, with `ell_max` kept at 45 ms when its worst flight's chunk-age p99 is at most 40 ms (else re-set to that p99 rounded up to 5 ms, with Eq. 36 and Proposition 4); run 5 flies the most simulators that hold. | Measured before run 5 depends on it. A margin of 5 ms below `ell_max` keeps the gate from sitting on the measured tail, and the worst flight rather than the pooled tail sets it, because validity is per flight. |

## Run 5's settings (Milestone 14, phase E)

Block E0 (the L4, 2026-12-23). The inference check on 256 of block C's recorded Gazebo frames:
a decision took 33.5 ms at the median on one CPU thread in FP32 with the seeded full-size
weights (35.5 ms with run 4's trained ones), 6.55 ms (6.78) on CUDA in FP32, of which the encoder
about 2.0 ms and `act` about 4.7, and 6.53 ms (6.76) in FP16; the models held 73.5 MB of GPU
memory (36.6 in FP16). With the trained weights CUDA in FP32 against the CPU: the latent within
1.53e-3 relative at the 99th percentile (2.11e-3 at most), the gate distance within 1.38e-3 of
`tau`, the dispersion within 1.23e-3, the chunk 1.07e-3, `o_t` 3.34e-4; FP16's latent 7.2e-3
(1.02e-2 at most). No primitive and no gate decision differed on any path. The sweep (160
expert flights with J9's settings): no collision, no collector pause in flight, no thread on the
reserved CPU, and the repeated cell with 0 of 20 worlds different. One simulator held every
gate: 20 of 20 flights valid, decision compute 16.4 ms and chunk age 39.9 ms at the 99th
percentile (39.9 in its worst flight), at most 2 decisions missed in a row, 18 of 20 flights with
every setpoint gap under two ticks, the real-time factor at least 0.9983, 0.02 % of chunks late,
17.5 s per flight. Two did not (3 of 20 valid: compute 31.2 ms, age 54.3 and 59.4 in the worst
flight, 4.54 % of chunks late); on three simulators compute reached 77.8 ms (86.0 in FP16), on
four 208.9, and on the CPU with two 75.8. CUDA in FP32 differs from the CPU by about 2e-3
relative, more than reordered sums alone usually give: run 5's smoke flights and summary show
the FP32 flags each flying process recorded.

| # | Decision | Reason |
|---|---|---|
| J15 | **Run 5 flies one simulator with the fast loop on CUDA in strict FP32** (approved 2026-12-23): one torch thread, `ell_max` 45 ms and `n_miss_required` 3 (the configured defaults: Eq. (36) tolerates 12 missed decisions at 45 ms with `H Delta` = 320 ms, `T_d` = 20 ms and `w` = 10 ms), the governor's `T_age` at 45 ms (J13: Proposition 4's speed 2.488 m/s at 3.5 m and 4.110 m/s at 7.45 m with the configured delays), and J9's interpreter settings. If one simulator does not hold in run 5's flights, the fallback is two with `ell_max` at 65 ms (their worst flight's 59.4 ms with J14's 5 ms margin, rounded up to 5 ms: Eq. (36) tolerates 11, Proposition 4 gives 2.463 m/s at 3.5 m). | Block E0's reading (J14): only one simulator holds, its worst flight 5.1 ms inside `ell_max`, and it meets every H1 target at the 99th percentile (compute within `T_d`, decision age within 50 ms). Two would save about 5 of about 15 hours, but only with `ell_max` re-set from 20 flights whose chunk ages reached 54-59 ms at the 99th percentile; the reference run keeps the configured bound, and a resumed run costs nothing but time. |
| J16 | **`scripts/pilot_sitl.sh` has run 5's settings as its defaults and checks them** (`SIMS=1`, `REALTIME_ARGS="--gc flight --affinity-reserve 1 --shadow-every 1"`, `FLIGHT_THREADS=1` now also as `--threads` on the collections, `FLY_DEVICE=cuda` and `FLY_PRECISION=fp32` as `--device` and `--precision` on every tool that flies): the smoke flights stop the run unless every process ran its models where asked and, on CUDA in FP32, with TF32 off for matrix products and convolutions; reports (`real_time.inference` per arm: flights per device and type, the FP32 flags, `strict_fp32`, the GPU memory, flights without a record counted apart), collection manifests (`inference`) and the wake calibration's block (`execution.flights_inference`) say where the models ran, and the summary prints it. At least 100 GB free (`MIN_FREE_GB`; about 900 collected flights of about 600 frames: some 45 GB of memory-mapped cache and 17 GB of shards), counting what a resumed run already holds. A collection runs in chunks of 50 flights (`COLLECT_CHUNK`; tags `round-simulator-chunk`), so a resumed run flies again only the chunk it was in, not a round's 400 flights. A resumed run stays on the commit it started on (`$RUN_DIR/commit`, `NEW_COMMIT=1` takes the branch's head), and the summary lists the commits it ran on. On the box `m14_phaseE.sh` starts, resumes and stops it with the first start's settings. The test suite now passes on a host with CUDA: the inference check's test expected CUDA's path skipped, which would have stopped run 5 at its test step. D3's depth-shield A/B follows run 5 as its own block on run 5's checkpoints. | Run 5 takes about 15 hours, unattended: its settings must not depend on the shell that resumes it, and nothing pushed while it flies (D3's work) may reach its later steps. The smoke flights are the first place a wrong device or TF32 would show, before 2,000 flights depend on it. A free-space check that ignores what the run holds would refuse to resume it. On one simulator a round's collection was one process of 400 flights, about two hours to fly again after an interruption; a chunk is about 15 minutes, and each costs a simulator start. |
| J17 | **At batch one beside Gazebo the GPU's decision is bound by dispatch, not arithmetic** (a finding for Stage S1): 6.55 ms at the median alone (the inference check) against 16.4 ms at the 99th percentile in flight on one simulator and 31.2 on two, and FP16 no faster (6.53 ms alone; 86.0 against 77.8 ms at the 99th percentile in flight on three). The likely cause, not measured: some 300 operations launched from Python under the interpreter lock the flight's other threads share, and the GPU time-sliced with Gazebo's rendering at the decision's six host reads. More simulators on the L4, and the fast loop on the Orin, need the decision captured once (a CUDA graph, or compiled, e.g. with TensorRT) with fewer host reads; MPS may help the time-slicing. | The planning profiles assume the Orin's roofline; E0 measured that the time goes to launching small operations, which a slower ARM CPU on the Orin makes worse, so Stage S1 starts from that rather than from FP16. |

## The depth shield's A/B (Milestone 14, D3)

D3 kept the known map for run 5's shield and the depth camera's points in shadow, with one
paired A/B to decide when the depth memory takes over (the paper's target: Eq. 8, J2, K4). It
was built while run 5 flew, to run after it on run 5's round-1 checkpoint. Its dry run on the
fake simulator found that what the shield reads from depth has to be at the vehicle's height
(J18).

| # | Decision | Reason |
|---|---|---|
| J18 | **`--shield-points known\|depth`** (a setting of the Gazebo plant, `GazeboPlantConfig.shield_points`, on `brain-vpa-eval`, `-collect`, `-calibrate-wake` and `brain-vpa-sitl`; `perception.shield_points` in the adapter's YAML; `known` by default, run 5's). With `depth` the camera thread hands the shield, after each frame's update of the depth memory (0.1 m voxels kept 2 s, the ground filtered), the memory's points within 1 m of the vehicle's height, of each vertical column of 0.1 m the point nearest the vehicle, and of those the 256 nearest (the shield's memory holds 256): `nearest_columns`, `GazeboPerception.shield_points`, read by the reflex tick without waiting. Nothing is handed before the first frame after a world is swapped in, never a point the camera has not seen, and the option needs the depth shadow (`--shadow-every` at least 1). Flights record what the shield read (`shield.points`) and the shadow's summary of the flight (frames, comparisons with the known map where an obstacle was near, those it did not see, the points handed to the shield); reports tally both per arm. | The approved design. One point per column, because a near obstacle seen over many rows would otherwise fill the 256 points and hide a farther one (tested). The height band, because the shield's constraint summary `b_t` (free range per sector, which the D-bus checks a plan's first milestone against: A3) is horizontal, as the known map's points are all at the vehicle's height: in the dry run ground returns lifted about 0.4 m by an attitude that was off at the frame's capture (the fake renders at its vehicle's attitude, the stack unprojects at the telemetry's) sat just ahead of the vehicle, closed the goal's sector, and the D-bus refused every plan (`SHIELD_INFEASIBLE`): 6 of 54 depth flights on the fake stopped 1-2 m short of the goal (the known map's: 0 of 8). With the band 16 of 16 arrived. On Gazebo the capture-time pairing is within 0.94 degrees at the 95th percentile (block B), which lifts ground returns 8 m away by 0.13 m, near the ground filter's 0.15 m. |
| J19 | **The shield's memory reuses the rounded keys of a repeated observation and keeps its points as one array** (`BarrierShield._active`): every observation is still walked point by point, in order, as before, so the commands, the constraint summary, the back-off and the memory itself are unchanged. | The depth memory hands the shield the same points from one camera frame to the next (50 Hz, the shield ticks at 100 Hz). Per tick on this machine: 0.28 to 0.20 ms with the known map's few points, 0.90 to 0.39 ms with 256 depth points. A seeded test compares every output and the memory, in its order, with the walk as it was over sequences of new, repeated, oversized and nearly equal observations. Its control is the shortcut first tried here: skipping a repeated observation altogether differs, because a full memory can lose points of an observation to its own new points, which a second walk puts back. |
| J20 | **The A/B block** (`m14_phaseD3.sh`, once run 5 has completed; about 35 minutes): the expert and the round-1 learner fly run 5's round-1 evaluations with the geometric gate again, on the same test worlds with the same checkpoint, calibration and settings (taken from run 5's `m14_phaseE.env` and its copy of `pilot_sitl.sh`), with `--shield-points depth`. `python -m brain_vpa.eval.shield_ab` pairs each with run 5's evaluation on the known map world by world: success and collision as paired 2x2 tables with McNemar's exact test, contacts and restarts, the true clearance (paired differences, sign test, and the worlds where depth came more than 0.2 m closer), the shield's share of altered ticks, timing validity, and the depth arm's shadow. It refuses a pair that differs in anything but the shield: the policy, the worlds, the stack's overrides, the runtime options, the calibration, where the models ran, the interpreter settings of the flights. Run 5's flights, recorded before the option, read the known map. The reading, agreed on 2026-12-24 before the block flies: the depth memory takes over only if, for both the expert and the learner, depth has no collision or contact in a world where the known map had none, and its success is not significantly lower (McNemar's exact test as the summary prints it: lower means p < 0.05 with more worlds that only the known map flew successfully). The summary prints the numbers; the reading is applied to them. | The plan's D3: collisions and success on paired worlds. Run 5's evaluations are the known arm, so the block flies about 100 flights instead of 200; real-time flights are not repeatable, and McNemar's test counts only the worlds whose outcomes differ, in either direction. The refusal keeps a mismatched replay from passing for the shield's effect. |
| J21 | **Found for Stage S1: the shield's point memory never forgets** (256 points, first in, first out, Eq. 8's reference shield). A spurious point near the path stays until 256 newer points push it out, which in open terrain can be the whole mission, and the D-bus keeps refusing plans through it. The depth memory forgets after 2 s, the shield's does not. Unchanged here: the A/B measures the shield as specified; a memory that expires is the Stage S1 answer if the A/B shows such stops. | Seen in the dry run's failures (J18): at the end of each the depth memory was empty and the shield still held the lifted ground returns, after 10 s or more without a new one. |

## Run 5 and the depth shield's A/B: results (Milestone 14, exit)

Run 5 (the L4, 2026-12-23 and 24, commit bf94c60, `m14_phaseE.sh`): run 4's protocol on Gazebo
frames from scratch with J15's settings, in 14 h 38 min. 900 collected flights (100 held out,
400 per round), 200 wake-calibration flights and 950 evaluation flights (19 evaluations of the
50 paired test worlds, arm A1.surprise), every flight's models on CUDA in strict FP32. No
collision, no contact and no simulator restart in any flight. Success of 50 and, for the
latent and oracle arms, the gate's firings and its false passes (firings beyond 1 m):

| Arm | it0 expert | it0 learner | it1 expert | it1 learner |
|---|---|---|---|---|
| Geometric gate (per-flight sustain, Y1) | 50 | 47 | 49 | 44 |
| Geometric gate, the stack's sustain of 5 | 48 (+0/-2) | 44 (+0/-3) | - | 44 (+2/-2) |
| Latent gate, `P_down`'s goals | 31; 17, 14 | 27; 17, 17 | 24; 22, 19 | 23; 18, 14 |
| Combined gate | 35 | 34 | 27 | 28 |
| Latent gate, oracle goals | 37; 7, 0 | 18; 7, 0 | 43; 17, 2 | 20; 8, 5 |

| Calibration | it0 | it1 |
|---|---|---|
| `P_down`'s support scale; fallback rate (certified 5 %) | 16.29; 4.8 % | 16.81; 3.9 % |
| `theta_0` on `P_down`'s route and the oracle's; held-out flights woken at 2.0 | 2.303, 2.311; 31, 33 of 50 | 2.328, 2.331; 39, 39 of 50 |
| Per-flight UNCERTAINTY sustain; held-out episodes alarmed at the stack's 5 | 14 decisions; 20 of 100 | 15 decisions; 21 of 100 |
| `kappa_stale` on both routes (all written); judged packets refused at 0.5, then at `kappa_stale` | 0.818, 0.834; 52 of 114 then 4, 49 of 113 then 4 | 0.777, 0.864; 35 of 100 then 4, 32 of 95 then 3 |
| `tau` with `P_down`'s goals; arrival power per decision, per segment | 14.5; 0.000, 0.000 | 15.37; 0.000, 0.000 |
| `tau` with oracle goals; arrival power per decision, per segment | 5.964; 0.017, 0.000 | 7.251; 0.105, 0.093 |

Against run 4 (renderer 2, the mock plant in lockstep, the CPU). The two runs are unpaired, 50
worlds each, and the imagery, the plant, the runner and the inference changed together with
phase 0's defaults, so a few worlds either way are noise:

* The geometric gate, matched by sustain (run 4's default was the stack's 5): the round-0
  learner 45 then 47 with the per-flight sustain and 42 then 44 with 5; the round-1 learner 44
  then 44, and 45 then 44; the round-0 expert 50 then 50, and 49 then 48 (Fisher's exact test
  p >= 0.7 for each). Round 1 again does not beat round 0.
* The per-flight sustain won 7 worlds and lost 2 against the stack's 5 over run 5's three pairs
  (sign test p = 0.18), after 4 and 1 in run 4.
* The conformal thresholds landed where run 4's did: `theta_0` 2.30-2.33 (2.31, 2.35), the
  fallback rate 4.8 and 3.9 % (3.4, 4.2), the sustain 14 and 15 decisions (14, 9).
* `kappa_stale` is written in all four calibrations (run 4: once, 0.20). The judged packets
  lie 0.43-0.49 from their snapshot (`D_stale`) at the median and 0.68-0.77 at the 90th
  percentile, which is why 0.5 would refuse 34-46 % of them; in run 4, in lockstep on the mock
  plant, the median was 0, so that run is no baseline here. The margin is thin: 0.78-0.86
  against 0.93 between unrelated held-out worlds at their 5 % quantile (0.86-0.87 at their 1 %).

Timing (J2). 52 of the 950 evaluation flights were timing-invalid (27 in round 0, 25 in round
1; none in the four oracle arms), all on chunk age above `ell_max` but one on missed decisions,
and 13 of the 400 round-1 collection flights; the success counts include them. Per evaluation,
in its median flight: decision compute 15.9-21.0 ms at the 99th percentile (the combined arms
20.5-21.0, above `T_d`), chunk age 34.7-41.0 ms, camera latency 6.7-8.6 ms; the real-time factor
0.997-1.000; 0.02-0.48 % of chunks late. The round-0 learner flew 370 of the 400 round-1
collection flights to the goal (30 timeouts).

D3 (the L4, 2026-12-24, commit 68d7349, `m14_phaseD3.sh`): the expert and the round-1 learner
on the 50 test worlds with the shield on depth, paired with run 5's round-1 geometric
evaluations on the known map. No collision, contact or restart in either arm of either policy.
Success: the expert 49 with depth and 49 with the map (one world each way, McNemar's exact
p = 1), the learner 40 and 44 (2 only with depth, 6 only with the map, p = 0.289).
Timing-invalid flights 2 and 2, 1 and 1. True clearance of the median flight: 1.744 and 1.726 m
(expert), 1.267 and 1.306 m (learner; sign tests p = 0.48). The shield altered the command in
0.04 and 0.04 % of ticks (expert) and 1.54 and 1.14 % (learner; p = 0.815), reading 30 and 24.5
points per frame in the median flight. Per mission depth added 0.16 interrupts and 0.16-0.18
plans for both policies (blocked-path interrupts 0.10 to 0.16 and 0.16 to 0.18).

The read-only check (`m14_check.py`, 2026-12-24: an operator's script kept on the box beside
its summary, `logs/m14-check/20261224-135527`; it flies nothing). Its arrival probe encodes each
run's 100 held-out episodes with both rounds' encoders and takes each milestone segment's own
arrival frame as the goal, which is what `P_down` is trained to propose; `tau` is certified on
those distances as the wake calibration certifies it (`gate_threshold`), and frames within 0.2 s
of the goal frame are left out as near copies of it. Tilt is the pitch and roll a multicopter
needs for its horizontal acceleration, estimated from the recorded poses (the shards hold no
attitude). On run 4's frames the probe repeats run 4's own (AUROC 0.90 with the round-1 encoder,
47 of 47 open worlds, near copies included). What it found is in J24-J26.

| # | Decision | Reason |
|---|---|---|
| J22 | **From the next run the shield reads the depth memory by default on Gazebo** (approved 2026-12-24; `--shield-points depth`, J18). The known map stays as `known`, and every depth flight keeps the shadow's comparison with it. The defaults in the code change with that run's settings, so that this release is the code that flew run 5 and D3. | D3 met J20's rule for both policies. Recorded with it, because the rule does not measure them: (1) At 50 worlds the test calls a loss only at margins of 6-0, 8-1, 10-2 or wider. At the learner's observed rates its power is about 0.17 (about 0.78 at 200 worlds), so the learner's 4 worlds are neither shown nor excluded, and blocks D and E0 measured repeatability for the expert only. (2) The depth memory sees less than the map. Where an obstacle was within 4 m it held no point in 8.3 % of the expert's frames and 21.6 % of the learner's, and its nearest point lay more than 1 m beyond the map's clearance, or was missing, in 21.6 % and 36.2 % (the camera spans 1.5 rad and the memory keeps 2 s, while sidesteps and back-offs move beside what was seen); the shield's own 256 points do not expire (J21). (3) The learner flew more than 0.2 m closer with depth in 6 worlds, down to 0.541 m. Of the worlds the A/B lists (an outcome changed, or depth 0.2 m closer), the closest was 1000026, 0.452 m with depth and 0.474 m with the map: 0.1 m inside the nominal margin of 0.55 m. No flight of either arm came within a contact's 0.39 m. Five of the learner's six depth-only failures ended 2.9-4.8 m from the goal; in three of the six the depth memory was empty in 59-66 % of the frames with an obstacle near and the shield altered no command, with the same refusals as the map's flight. Their cause is not identified. |
| J23 | **The geometric gate stays the primary gate on Gazebo frames; the latent, combined and oracle arms stay measurements** (the rule set after run 4: the latent gate earns its place only if arrival power holds on the oracle route and `P_down` comes close to it). | With `P_down`'s goals the gate has no arrival power in either round (run 4: 0.024, 0.000), and what fires is mostly far away: 14-19 of its 17-22 firings were beyond 1 m. Its arrival decisions lie 17.8-18.4 from the goal at the median and those outside the ball 19.0-19.2, so these goals carry almost no place, as in run 4 (17.4-17.8 and 18.4-18.7). With oracle goals the gate fires seldom and mostly rightly (the expert: 7 firings with none false, 17 with 2), so a detour's milestone can wait for its dwell timeout (the round-1 expert 43 against 49, +1/-7, sign test p = 0.07). On oracle goals the learner flew about 20 worlds fewer than the expert (18 and 20 against 37 and 43; Fisher p < 0.001 in each round), while on `P_down`'s goals the two are 1-4 worlds apart: the selector reads goals it was not trained on (F7), run 4's diagnosis with the expert as its control. |
| J24 | **G11's revisit condition is met; what to change waits for a direct measurement** of the latent's sensitivity to attitude, to position and to a silhouette's sub-pixel move, on the probe camera with run 5's encoders (one simulator, no flight). Until then depth stays point-sampled and the oracle's view level. | Met twice: the oracle's arrival power in round 0 (0.017 against run 4's 0.415), and Stage 1's `hover_dstale` (0.68 and 0.89 against 0.47 and 0.27, at the 99th percentile between frames of nearly one pose; different worlds lie 0.93 apart at their 5 % quantile, and the packets judged in flight 0.43-0.49 from their snapshot at the median). It is not the encoder's place resolution at large: the rest of its validation is as good as run 4's or better (effective rank 174-184 against 147-157, `stretch_ratio` 67-79 against 105-122), and against a segment's own arrival frame it separates arrival from beyond 1 m with an AUROC of 0.93-0.94 (run 4: 0.84-0.89). But close to arrival the Gazebo latent moves with something other than place. Arrival decisions (the pose test) 0.2 s or more before the goal frame pass the certified `tau` in 0.43 and 0.58 of segments (run 4: 0.71 and 0.69): in 19 and 22 of 47 open worlds against 44 and 45, and in the blocked worlds about as often or more (24 and 35 of 52 against 27 and 24 of 53; run 5 has phase 0's pose milestones). Within 0.15 m of the goal frame's position, 10 degrees of its yaw and 2 degrees of its estimated tilt, the latent is 1.2-1.5 `tau` from it at the median (run 4: 0.5). And the oracle's view is far from what the vehicle sees on arrival: 15-17 at the median of the arrival decisions against 24-25 outside the ball (run 4: 6-7 against 24, with its yaw mismatch). Attitude is the first candidate, supported and not proven. The camera is fixed to a body that pitches to brake (4.2 degrees, estimated, at the median of the arrival decisions) and the probe renders level; the share below `tau` falls 3.5-3.6 times from a tilt difference under 2 degrees to one over 4 (run 4, whose images cannot depend on tilt: 1.2-1.4 times; not controlled for distance); the slope at equal distance is +0.05 and +0.12 `tau` per degree against -0.38 and -0.37. But the tilt is an estimate, run 4's slope is not zero (so the estimate carries something of the approach besides tilt, and the two runs' experts and plants differ), round 0's interval includes zero, and the silhouette flips of G11 act on the same frames. Supersampled depth would not answer attitude, nor a tilted oracle view the flips, so neither is built before the measurement tells them apart. |
| J25 | **`ell_max` is re-set by J14's rule when the next real-time run is set up**: the worst flight's chunk-age 99th percentile over run 5's evaluation flights plus 5 ms, rounded up to 5 ms, with Eq. (36) and Proposition 4 as there. | The invalid flights' chunk age at the 99th percentile was 46.1 ms at their median and 47.1 at their 90th percentile (valid flights: 38.9 and 42.0). Compute, observation age and camera latency are each a little higher in them (AUROC 0.84, 0.82 and 0.79 between invalid and valid flights), the number of plans and of composed goals is not (0.54, 0.52), and they are spread over each evaluation's order. The four oracle arms had none in 200 flights, against 52 in the other arms' 750 (Fisher p < 1e-5), and the lowest compute (15.9-16.9 ms at the 99th percentile; the others 17.9-21.0), which suggests that the route of `P_down`'s goals costs the flying process about 3 ms at the tail. At 50 ms Eq. (36) still tolerates 12 missed decisions and Proposition 4 gives 2.482 m/s at 3.5 m (2.488 at 45 ms); at 55 ms 11 and 2.475. None of the eight longest setpoint gaps overlapped a collection (J9); 18 flights had a gap of 40 ms or more (the longest 84.0 ms, in the one flight invalid on missed decisions), all under the 100 ms command timeout, and no link fell back. |
| J26 | **Found for the full-scale run: on this much data more steps do not help `P_down` or Stage 2, and round 1 does not beat round 0.** | `P_down`'s best validation step is 1,000 of 20,000 (it validates every 500) in every round of runs 4 and 5; its relative error is 0.82 on Gazebo frames (1.0 proposes the snapshot itself; run 4: 1.03-1.07). Stage 2's best step is 3,000-5,000 (selector accuracy 0.82; run 4: 0.88-0.89), Stage 1's 13,000-20,000. The round-1 learner flew 44 of 50 after round 0's 47 (run 4: 44 after 45). |

## Not in this release

C++20 reflex tier, trained weights, measured latency, power and memory on a Jetson, Stage S1
results, ablation results (the harness exists; A3's sleep-cycle protocol and three arms'
switches do not). The PX4 adapter has flown PX4 v1.17.0 with SIH and in Gazebo (Z1-Z10), and
on Gazebo's camera frames in generated worlds (G1-G11), and missions in real time (U1-U10;
block C on the L4) with the timing measurements of phase D (J1-J8) and the fast loop on the
GPU (E0, J9-J14), run 5's settings from block E0 (J15-J17) and the depth shield's A/B (D3,
J18-J21); run 5 trained and flew on those frames at pilot scale and the A/B ran (J22-J26), and
their weights are not part of the release. The `llama.cpp`, TensorRT-LLM and CLIP adapters and the Jetson sysfs
sensor are written and tested against doubles, not against real weights or hardware.
