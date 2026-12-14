# Brain-VPA software architecture

Status: Milestone 1 implemented (`brain_vpa/contracts/`). Everything else in this document is
the target design that Milestones 2 to 6 fill in.
Source of truth for equations and bounds: `Brain-VPA_preprint.pdf` and `anc/verify_brain_vpa.py`.
Section, equation, table and proposition numbers below refer to the preprint.

## 1. Targets

| Item | Value |
|---|---|
| Primary embodiment | Quadrotor UAV, PX4 SITL, RGB-D `4 x 128 x 160`, `d_a = 4`, `N_u = 6` |
| Second embodiment | 7-DoF arm (`d_a = 7..8`), by `InterfaceSpec` only |
| Rates | `f_b = 100 Hz`, `f_d = 50 Hz`, `f_g = 2 Hz` -> `delta_b = 10,000 us`, `n_d = 2`, `n_g = 25` |
| Hardware | Jetson Orin NX 16 GB and Orin Nano Super 8 GB, unified memory, no cloud at run time |
| Precision | Fast loop and LoRA adapters FP16; cortical 3B VLM INT4 (8 GB) or INT8/FP16 (16 GB) |
| Stack | Python 3.11+, PyTorch 2.x, `z3-solver`, `pytest`; C++20 + TensorRT for the reflex tier in Stage S1 |

## 2. Repository layout

```
brain-vpa/
├── pyproject.toml
├── configs/                       embodiment, hardware and schedule files (YAML)
├── docs/                          ARCHITECTURE.md, ROADMAP.md
├── brain_vpa/
│   ├── contracts/                 M1  clock.py  packets.py  buses.py      (+ settings.py, codec.py in M4)
│   ├── runtime/                   M2  lockstep.py  threaded.py  fast_loop.py  reflex_loop.py
│   ├── brainstem/                 8   timeindex.py  executor.py  lc_ne.py
│   ├── amygdala/                  5   attenuation.py  shield.py
│   ├── diencephalon/
│   │   ├── thalamus/              7a  encoder.py  ood.py  routing_gate.py
│   │   └── hypothalamus/          7b  models.py  barriers.py  safe_speed.py  governor.py  bandwidth.py
│   ├── cerebellum/                6   forward.py  inverse.py  lora.py
│   ├── basal_ganglia/             2   selector.py  milestone_fsm.py  conformal.py  hyperdirect.py
│   │                                  escalation.py  rule_exec.py
│   ├── association/               3   callosum.py  projectors.py  support.py  bearing.py
│   ├── hippocampus/               4   store.py  salience.py  retrieval.py
│   │   └── swr/                       replay.py  segmentation.py  novelty.py  install.py  rules.py
│   │                                  z3_checks.py  promotion.py  registry.py  daemon.py
│   ├── cortex/                    1   planner.py  llama_cpp_backend.py  tensorrt_llm_backend.py
│   │                                  throttle.py  bridge.py  process.py
│   ├── embodiments/                   base.py  quadrotor_px4.py  manipulator.py
│   ├── platform/                      jetson.py  traffic.py  memory_budget.py
│   ├── training/                  M6  vicreg.py  bilipschitz.py  stage1_jepa.py  stage2_flow.py
│   │                                  anticopycat.py  probes.py  dagger.py  distill_encoder.py
│   ├── verification/              M6  paper_checks.py  stats.py  ablations.py  s0_sitl.py  s1_hil.py  gates.py
│   └── app/                           assembly.py  subcortex_main.py  cortex_main.py  consolidation_main.py
├── cpp/                           S1  include/brain_vpa/{clock,spsc_ring,latest_value,packets,xbus}.hpp
│                                      src/{executor,shield}.cpp  bindings/py_reflex.cpp  CMakeLists.txt
├── export/                        S1  tensorrt_export.py
└── tests/                             test_m1_contracts.py ... test_m6_training_verification.py
```

The eight package names are the eight parts of Table 2. The corpus-callosum role (`W_cc`) is
code-owned by `association/callosum.py` and injected into the thalamic encoder, which matches
Fig. 1 ("the corpus-callosum role sits inside the thalamic encoder") without a cross-region import.

## 3. Dependency graph

Imports point downward only, and the eight region packages never import each other.

```
L4  app/  verification/                    composition roots, S0/S1 harnesses
     │
L3  training/   hippocampus/swr/           offline only: PyTorch training, z3
     │
L2  brainstem  amygdala  diencephalon  cerebellum  basal_ganglia  association  hippocampus  cortex
     │          (eight regions; each sees contracts + runtime, never another region)
L1  runtime/   embodiments/   platform/
     │
L0  contracts/                             NumPy only: clock, packets, buses
```

Rules that keep the fast tiers independent of the slow ones:

1. `contracts` depends on NumPy and nothing else. It contains no lock, no sleep and no I/O; a
   test parses its source and fails on any blocking primitive.
2. Regions exchange data only as `contracts` payloads over the three buses or through
   `LatestValue` mailboxes. Wiring happens in `app/assembly.py`, the one place that imports
   several regions.
3. Checks that the D-bus needs from other regions are injected as callables:
   `AdmissibilityCheck` (k-NN support, `association/support.py`) and `MilestoneBearing`
   (`association/bearing.py`). The contract layer therefore does not import the hippocampus or
   the association tracts.
4. `cortex` talks to the rest of the system only through `cortex/bridge.py`, which is the single
   cortex-side endpoint of the D-bus and the I-bus.
5. `hippocampus/swr` and `training` are never imported by anything that runs in flight.

## 4. Processes, threads and rates

Three operating-system processes. The cortex is a separate process so that its weights can be
unloaded for consolidation, its token rate can be throttled without touching the fast loop, and
a crash or stall in the VLM runtime cannot take the control loop with it.

| Unit | Rate | Runs | May wait on I/O? |
|---|---|---|---|
| **P_sub / T_reflex** | `f_b = 100 Hz` | Brainstem executor (Eq. 8, Eq. 35), shield `Pi`, application of `alpha(sigma_bar)` and `alpha_allo`. Algorithm 1 lines 1-5. | Never |
| **P_sub / T_fast** | `f_d = 50 Hz` | Thalamus, basal ganglia, cerebellum, LC-NE gate, D-bus swap, I-bus raise. Algorithm 1 lines 6-19 and 23-29. | Never |
| **P_sub / T_gov** | `f_g = 2 Hz` | Hypothalamic governor (Eq. 25), energy price (Eq. 26), bandwidth budget (Prop. 1), sleep pressure. Algorithm 1 lines 20-22. | Yes (sysfs, tegrastats); nobody waits for it |
| **P_sub / T_hippo** | asynchronous, low priority | Episodic-store writer; drains the log ring and its I-bus subscription. | Yes (disk) |
| **P_sub / T_bridge** | asynchronous | Relays `G_k`, ACK/NACK, `I_j` and keep-alives between the IPC socket and the in-process buses. | Yes (socket) |
| **P_cortex** | event-driven, 0.06-10 Hz | `C_Theta`: INT4 3B VLM through llama.cpp or TensorRT-LLM, with the token-rate throttle. | Yes |
| **P_swr** | docked or idle only | Algorithm 2: replay, adapter training, Z3 checks V1-V5, shadow and canary evaluation. | Yes |

Why the reflex and subcortical loops cannot block on the cortex or the governor:

- Every structure that `T_reflex` or `T_fast` touches is a `LatestValue` (one reference load or
  store) or an `SpscRing` (bounded, returns `False` when full). Neither has a lock or a wait.
- All blocking I/O lives in `T_bridge`, `T_hippo`, `T_gov`, `P_cortex` and `P_swr`. None of them is
  ever joined, awaited or called synchronously by a fast thread.
- A silent cortex is handled by a deadline, not by waiting: `DBus.link_expired` turns
  `T_C^max` of silence into a `LINK` interrupt, the fast loop finishes the milestones it holds
  and enters L4 (Section 3.4.3, G4).
- A late governor leaves the previous `GovernorSettings` in force.

Run modes over the same module code:

| Mode | Use | Clock | Threads |
|---|---|---|---|
| Lockstep | Stage S0 runs, all tests, paired missions with fixed seeds | `ManualClock`, virtual time | One; tiers are interleaved by `MultiRateTicker.step()` |
| Threaded | S0 soak and timing exploration | `SystemMonotonicClock` | As in the table above, all in Python |
| Hybrid | Stage S1 on the Jetson | `SystemMonotonicClock` | `T_reflex` is a C++20 `SCHED_FIFO` thread on an isolated core; the rest stays in Python |

Timing claims (Hypothesis 1: longest setpoint gap below two ticks) are made only in hybrid
mode. Under the GIL a Python reflex thread can be held off for a whole switch interval or
longer, so threaded mode is a functional test bed and not a timing result.

## 5. Data ownership

Each piece of shared state has exactly one writing thread. Readers never write.

| State | Sole writer | Readers | Carrier |
|---|---|---|---|
| Actuator setpoint `a_exe` | T_reflex | plant | PX4 offboard link |
| Shield state, summary `b_t`, free range `d_free` | T_reflex | T_fast, T_gov | `LatestValue` |
| Chunk window `<t_cap, u_t, A_t, sigma_bar, H_t>` | T_fast | T_reflex | **X-bus** (`LatestValue[ChunkWindow]`) |
| Epoch `j`, interrupts `I_j` | T_fast | T_bridge, T_hippo, anyone | **I-bus** (int + one `SpscRing` per subscriber + `LatestValue`) |
| Pending goal packets | T_bridge | T_fast | **D-bus** (`SpscRing[GoalPacket]`) |
| ACK / NACK | T_fast | T_bridge | **D-bus** (`SpscRing[GoalFeedback]`) |
| Active goal `G_k` | T_fast | T_reflex, T_gov | **D-bus** (`LatestValue`) |
| Cortical contact time | T_bridge | T_fast | **D-bus** (`LatestValue[int]`) |
| Milestone pointer `m`, escalation counters | T_fast | T_gov | `LatestValue` |
| `chi_t`, `alpha_allo`, `theta_w`, cortical token budget | T_gov | T_fast, T_reflex, T_bridge | `LatestValue[GovernorSettings]` |
| `(E_t, Theta_t)` | T_gov | T_fast | `LatestValue` |
| Latest camera frame, odometry | sensor I/O thread | T_fast, T_reflex | `LatestValue` |
| Episodic records | T_fast (produce) | T_hippo (consume) | `SpscRing` |
| Episodic store `M` on disk | T_hippo | P_cortex (retrieval snapshot), P_swr | files |
| Model weights, primitive registry | P_swr, offline only | P_sub at start-up or dock | versioned files |

Authority over the actuators is the fixed order of (A1): shield > hypothalamic caps > amygdala
attenuation > cerebellar chunk > basal-ganglia selection > cortical goals. Only `T_reflex` writes.
In code this is the order of composition in `brainstem/executor.py`:
`a_exe = Pi(x, min(alpha(sigma_bar), alpha_allo) * r)`, with the shield outermost.

## 6. The three buses

| Bus | Payload | Sender obligations enforced in M1 | Receiver guarantees implemented in M1 |
|---|---|---|---|
| D-bus | `GoalPacket` (Eq. 11) | Well-typed for the `InterfaceSpec`; monotone `k`; `ack` of the interrupt answered; keep-alive within `T_C^max` | Validation in fixed order: spec, monotone `k`, **epoch fencing** `ack == j`, clock skew, **TTL**, **`D_stale <= kappa_stale`** (Eq. 37), admissibility, `xi_Pi in Xi`, shield sector feasibility; swap by one reference store at a decision tick only; ACK or NACK with a reason code within `T_d`; `QUEUE_FULL` instead of waiting |
| X-bus | `ExecutionChunk` (Table 4) | Spec conformance; strictly increasing capture times; not expired on arrival; ages above `ell_max` counted | Atomic `ChunkWindow` snapshot with arrival times (`tau_s` of Eq. 35); hold flag when no chunk covers `now`; Eq. (36) checked when the buses are built (`make_buses`) |
| I-bus | `InterruptPacket` (Eq. 12) | Cause in `C`; refractory period `T_ref`; epoch incremented per raised interrupt; outstanding interrupt tracked | Fan-out to cortex bridge and hippocampus; a full subscriber ring never blocks the raise; `latest()` always holds the current interrupt |

NACK reason codes: `SPEC_MISMATCH`, `NON_MONOTONE_K`, `EPOCH_MISMATCH`, `CLOCK_SKEW`,
`TTL_EXPIRED`, `LATENT_STALE`, `INADMISSIBLE`, `SHIELD_PARAMS_NOT_VERIFIED`,
`SHIELD_INFEASIBLE`, `VALIDATOR_FAULT`, `SUPERSEDED_BY_NEWER`. `TTL_EXPIRED` and
`LATENT_STALE` set `raise_fresh_interrupt` (J4).

All times are `int` microseconds from one monotonic clock, range-checked to int64. Floats are
rejected on every timing path (Appendix A.3, row P8-h).

## 7. Memory traffic and the cortical throttle

Proposition 1 is enforced by capping the cortical token rate, never by slowing the fast loop.
The governor publishes a token budget; `cortex/throttle.py` applies it between decode steps
inside `P_cortex`.

Fast loop with a 22M ViT-S encoder, FP16, `K = 2`: 65.4 MB per decision (paper, Section 3.3.4),
hence 3.27 GB/s at `f_d = 50 Hz`, which is 4.8% of 68 GB/s and 3.2% of 102 GB/s.

Ceilings on cortical weight passes per second from Eq. (10), with the fast loop protected first.
One pass is one decoded token. These are analytic upper bounds, not measurements; INT4 is
taken as 0.5 byte per parameter and real 4-bit formats carry some overhead.

| Board bandwidth | 3B planner | Bytes per pass | `eta = 1.0` | `eta = 0.8` |
|---|---|---|---|---|
| 68 GB/s | INT4 | 1.5 GB | 43.2 | 34.1 |
| 68 GB/s | FP16 | 6.0 GB | 10.8 | 8.5 |
| 102 GB/s | INT4 | 1.5 GB | 65.8 | 52.2 |
| 102 GB/s | INT8 | 3.0 GB | 32.9 | 26.1 |
| 102 GB/s | FP16 | 6.0 GB | 16.5 | 13.1 |

Memory lifecycle: in flight the 8 GB board holds the fast loop, the INT4 planner and the
runtime within 5.5 GB peak. When the governor schedules consolidation (docked or idle, thermal
headroom, sleep pressure above threshold) it stops `P_cortex`, which frees the planner's
memory, and then starts `P_swr`. `P_swr` never runs in flight, and nothing it produces is loaded
before the promotion gate of Section 3.1 has passed.

## 8. Decisions taken in M1 that the paper leaves open

These are schema or policy choices, not new mathematics. Each is a constructor argument or a
documented field, so changing one does not touch the bus logic.

| Topic | Choice in M1 | Where |
|---|---|---|
| Fields of the allostatic envelope `B` | `energy_budget_j`, `theta_max_c`, `v_ref_mps`, `time_budget_us` | `AllostaticEnvelope` |
| `keyframes` in `I_j` | Time-stamped latent plus optional raw-frame handle | `Keyframe` |
| Form of `Gamma^(m)` | Conjunction of linear inequalities `a @ S <= b` (the SMT-decidable fragment of Section 3.1) | `SymbolicPrecondition` |
| `H_t` in the X-bus payload | Number of knots of the chunk; must equal `H` of the spec | `ExecutionChunk` |
| Age for TTL | `now - t_snap`; an age equal to TTL is within TTL | `GoalPacket.is_expired` |
| Fresh interrupt after a refusal | Staleness (as in J4) and TTL expiry | `SwapResult.raise_fresh_interrupt` |
| Goal outside the free-range histogram | Accepted by default, refusal is a config flag; safety rests on the shield (Prop. 9) | `DBusConfig.refuse_unobserved_sector` |
| Refractory period | Global over all causes, as in Algorithm 1 line 16 | `IBus` |
| Thresholds `kappa_stale`, `T_ref`, `T_C^max`, minimum free range | No defaults; must be supplied (calibrated quantities) | `DBusConfig`, `IBus` |
| `d_s` of the quadrotor | 17, from `d_u + 2d + d_s + d_c = 1073` in Table 3 | `quadrotor_px4_sitl_spec` |

## 9. Open questions for M2

1. **Goal representation for the quadrotor.** Eq. (11) carries latent milestones
   `z_g^(1:M) in R^{M x 256}`, and Eqs. (28) and (37) need them. Table 3 lists the published
   Aero-VPA goal as a feature `g_t in R^4`. M1 implements Eq. (11) as written. Either Aero-VPA's
   selector and solver are retrained on latent goals, or the goal packet gains an
   embodiment-specific goal-feature field.
2. **Cross-fade window at 50 Hz.** With `T_d = 20 ms`, Aero-VPA's `w = 40 ms` makes successive
   fades overlap on every decision, and with any arrival jitter three fades can be active at
   once, which is outside the case that Section 3.4.1 bounds by `L_a + 3 eps_c / w`. The paper's
   remedy is `w <= T_d - (ell_max - ell_min)`. Eq. (36) tolerates 10 missed decisions with
   `w = 40 ms, ell_max = 45 ms` and 12 with `w = 15 ms`.
3. **Chunk-age jitter at 50 Hz.** This matters only if inference is pipelined: when
   `ell_max - ell_min >= T_d = 20 ms`, a chunk can arrive after its successor, and the X-bus
   rejects it as `OUT_OF_ORDER`. In a sequential fast loop a slow decision shows up as missed
   decisions instead, which Eq. (36) covers.
4. **Knot placement.** `A_t` has 16 rows and the reference is defined on `[t_cap, t_cap + 16 Delta]`,
   which needs 17 knots (the verification script uses 17). One reading that fits K1 in
   Section 3.3.3 is that knot 0 is the efference copy `a_bar_t`, supplied as the executor's
   boundary condition. To be confirmed against the Aero-VPA executor.
5. **Action channels.** `(v_x, v_y, v_z, yaw_rate)` in m/s and rad/s is assumed from "four-token
   velocity command"; confirm frame and order against the Aero-VPA code.
