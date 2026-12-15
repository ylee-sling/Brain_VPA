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
| B6 | A refusal for staleness or TTL expiry asks for a fresh interrupt (J4). | `SwapResult` |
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
| T5 | `L_FEL` (Eq. 34) uses the first 3 knots with weight 0.05. | The shield is safe, not goal-optimal. |
| T6 | K4 heads predict nearest clearance, cosine and sine of its bearing, and the free range per sector. | Quantities the shield already computes. |
| T7 | The running latent scale `gamma_bar` is an EMA of the mean per-dimension standard deviation and is stored in the checkpoint. | It sets `tau*` and normalises dispersion. |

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

## Not in this release

C++20 reflex tier, trained weights, measured latency, power and memory on a Jetson, Stage S1
results. The PX4 adapter is tested against the fake PX4, not yet against a PX4 binary, and has
no camera bridge. The `llama.cpp`, TensorRT-LLM and CLIP adapters and the Jetson sysfs sensor
are written and tested against doubles, not against real weights or hardware.
