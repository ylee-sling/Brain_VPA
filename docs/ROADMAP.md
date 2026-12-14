# Brain-VPA implementation roadmap: M1 to M6

Six milestones, each self-contained: it adds packages, comes with its own `pytest` file, and is
complete only when its gate passes. Section, equation, table and proposition numbers refer to
`Brain-VPA_preprint.pdf`; row identifiers such as P8-h refer to `anc/verify_brain_vpa.py`
(Tables 8 and 9).

Two kinds of gate appear below and they are not interchangeable.

- **Proposition gates (P1-P10, L1)** are analytic. They are checked by deterministic unit and
  property tests the moment the code exists, each with a negative control.
- **Hypothesis gates (H1-H7)** are empirical. A milestone can only *instrument* a hypothesis
  (build the mechanism, the metric and the ablation arms). The hypothesis is *decided* by Stage
  S0 or S1 runs with trained models, which happens in M6.

The paper uses the letter A for three things. Here "rule (A4)" is an arbitration rule of
Section 3.4.2, "ablation A4" is a row of Table 6, and "Table 9 row A4" is a derived figure
checked by the verification script.

## Summary

| Milestone | Brain parts | Proposition gates | Hypotheses instrumented | Table 6 ablations | Table 7 |
|---|---|---|---|---|---|
| **M1** Contracts | 3 buses, clock | P8(ii) | H7 (fencing clause) | groundwork for A9 | S0 prerequisites |
| **M2** Reflex tier and fast loop | 5, 6, 7a, 8a | P8(i), P9 | H1 (timing probes) | A2, A6, A9 | S0: shield timing within the tick |
| **M3** Selection and arbitration | 2, 3, 8b | L1, P5 (Cor. 1), P10 | H2, H7 | A5, A10 | S0 |
| **M4** Slow loop | 1, 7b | P1, P3, P4 | H6, H1 (planner clause) | A1, A4 | S0, S1 probes |
| **M5** Consolidation | 4 | P2 | H5 | A3 | S0 |
| **M6** Training and verification | all | P6, P7 | H3, H4; decides H1-H7 | A7, A8; runs A1-A10 | S0 gate, S1 gate |

Coverage: every one of P1-P10 and L1 gates exactly one milestone (P8 is split between M1 and
M2); every one of H1-H7 is instrumented before M6 and decided in M6; every row A1-A10 of Table 6
has an owning milestone.

---

## M1. Contracts: clock, payloads, three buses (done)

Purpose: the interfaces that make the multi-rate loop composable, with nothing that can wait.

Files
- `brain_vpa/contracts/clock.py`: int64 microsecond clock, `TierSchedule` (`delta_b`, `n_d`, `n_g`),
  `MultiRateTicker`, `ChunkTiming`, Eq. (36) in integers.
- `brain_vpa/contracts/packets.py`: `InterfaceSpec` (Table 3), `GoalPacket` (Eq. 11),
  `ExecutionChunk` (Table 4), `InterruptPacket` (Eq. 12), `InterruptCause`,
  `ShieldConstraintSummary`, `EnergyThermalState`, `SymbolicPrecondition`, `AllostaticEnvelope`.
- `brain_vpa/contracts/buses.py`: `LatestValue`, `SpscRing`, `XBus`, `IBus`, `DBus`, `BusSet`.
- `tests/test_m1_contracts.py`

Gate (met: 149 tests, Python 3.11 and 3.13)
- **P8(ii)**, Eq. (36): rows P8-f (6 and 3 tolerated misses at 33 and 50 ms), P8-g (random bursts
  within the tolerance never read past the horizon, tick-level simulation), P8-h (equality edge;
  the float floor loses one miss). Project value: 10 misses at `T_d = 20 ms`.
- Section 2.4 and J3: periods nest exactly; overruns keep slow-tier boundaries and phase.
- J4, Eq. (37): `D_stale` boundary decided without square-root rounding.
- Rule (A4), a clause of **H7** ("no packet with a superseded epoch is installed"): fencing invariant under
  lockstep fuzzing and under real threads; control without the fence installs superseded plans.
- Table 4: ACK or NACK within `T_d`; refractory period `T_ref`; hold on expiry; no blocking
  primitive in the layer (source scan plus stalled-consumer run).

---

## M2. Reflex tier and fast-loop inference

Purpose: Algorithm 1 lines 1-13 with a fixed goal packet: encode, predict, solve, attenuate,
shield, execute. First closed loop in PX4 SITL (lockstep).

Files
- `brain_vpa/diencephalon/thalamus/encoder.py`: `E_psi`, ViT-S backbone about 22M, class tokens (Eq. 2).
- `brain_vpa/association/callosum.py`: view fusion `W_cc` (Eq. 2).
- `brain_vpa/diencephalon/thalamus/ood.py`: k-NN out-of-distribution score `o_t` (G2).
- `brain_vpa/diencephalon/thalamus/routing_gate.py`: salience flag for the episodic log.
- `brain_vpa/cerebellum/forward.py`: ensemble `P_omega`, residual form with efference copy,
  dispersion `sigma` and attack/release filter `sigma_bar` (Eqs. 4-5).
- `brain_vpa/cerebellum/inverse.py`: `v_theta`, conditioning `e_t`, `K`-step Euler map (Eq. 6);
  routing K1 fixed in the signature (`a_bar_t` reaches `P_omega` only).
- `brain_vpa/amygdala/attenuation.py`: `alpha(sigma_bar)` with brake-and-hold (Eq. 7).
- `brain_vpa/amygdala/shield.py`: `Pi` interface, zero-parameter reference shield, export of `b_t`.
- `brain_vpa/brainstem/timeindex.py`: capture-time indexing and running cross-fade (Eq. 35);
  measured `eps_c` and `L_a`.
- `brain_vpa/brainstem/executor.py`: Eq. (8), sole actuator writer, hold on expiry.
- `brain_vpa/runtime/{lockstep,threaded,fast_loop,reflex_loop}.py`
- `brain_vpa/embodiments/{base,quadrotor_px4,manipulator}.py`
- `brain_vpa/platform/traffic.py`: weight traffic per decision (Eqs. 1 and 21).
- `tests/test_m2_fast_loop.py`

Gate
- **P8(i)**: single-fade Lipschitz constant `L_a + eps_c / w` (rows P8-a, P8-b), two-fade
  constant `L_a + 3 eps_c / w` (P8-c), and the controls P8-d and P8-e that exceed the single-fade
  constant when fades overlap.
- **P9** (shield supremacy): for a reference shield that satisfies the hypothesis on a test plant,
  the state stays in `C_safe` under fuzzed and adversarial candidate commands, goal packets and
  weight updates; control with the shield bypassed leaves `C_safe`.
- Tensor interface of Table 3 (`e_t in R^1073` for the quadrotor); traffic rows T1-d and T1-e,
  and Table 9 row A4 (65.36 MB, 0.961 ms at 68 GB/s).
- Single-writer test: no module other than the executor can reach the actuator interface.

Instrumented: **H1** (per-module latency, decision age, longest setpoint gap). Ablations: A2
(shield and attenuation on or off), A6 (`z_hat` in `e_t`; one or five heads), A9 (single-threaded
or partitioned; capture-time indexing on or off; fade width). Table 7: the S0 clause "shield
timing within the tick" is measured here.

---

## M3. Basal ganglia, association tracts, arbitration, LC-NE

Purpose: Algorithm 1 lines 8-11 and 15-18: milestones, primitive selection, interrupts and the
escalation ladder. Supplies the two checks that M1 left as injected callables.

Files
- `brain_vpa/basal_ganglia/selector.py`: masked arg max of `pi_phi^h` (Eq. 3).
- `brain_vpa/basal_ganglia/milestone_fsm.py`: conjunctive, debounced gate held for `n_dw`
  decisions, monotone pointer, dwell timeout to `DWELL` (Eq. 28).
- `brain_vpa/basal_ganglia/conformal.py`: split-conformal thresholds `tau_m` (Lemma 1).
- `brain_vpa/basal_ganglia/hyperdirect.py`: reduce-only stop line accepted from any level, rule (A2).
- `brain_vpa/basal_ganglia/escalation.py`: ladder L0-L4 with budgets and progress events, rule (A5).
- `brain_vpa/basal_ganglia/rule_exec.py`: run-time execution of consolidated rules (Eq. 18).
- `brain_vpa/association/projectors.py`: `P_down`, `P_up` (Eq. 9).
- `brain_vpa/association/support.py`: k-NN latent support test (G1), the `AdmissibilityCheck`.
- `brain_vpa/association/bearing.py`: bearing of the first milestone, rule (A3), the `MilestoneBearing`.
- `brain_vpa/brainstem/lc_ne.py`: surprise score, priced threshold, phasic or tonic noise (Eq. 27).
- `tests/test_m3_selection_arbitration.py`

Gate
- **L1**: false-pass rate at or below `k / (n + 1)` (rows L1-1 to L1-7) and the non-exchangeable
  control L1-8.
- **P5** through Corollary 1: grid minimum against the closed form `M*` (row C1). The proposition's
  own assumptions concern an expert and a learner and are measured in S0, not here.
- **P10**: after any progress event, another progress event or L4 within
  `T_esc = T_det + sum N_l T_l`; mission bound `(M_max (1 + ceil(D_0 / delta_p)) + 1) T_esc`;
  property test over adversarial stall sequences; control with counters that reset without
  progress exceeds the bound.
- End-to-end bus test: `DWELL`, `BLOCKED` and `NOVEL` each produce an interrupt, a shield-aware
  goal packet, and a resolved epoch.

Instrumented: **H2** (onset residuals, false passes, gate variants), **H7** (timeouts, escalation
histogram, no silent stall). Ablations: A5, A10.

---

## M4. Slow loop: hypothalamus, bandwidth throttle, cortex

Purpose: Algorithm 1 lines 20-22 and the cortical side of the D-bus and I-bus, in its own
process.

Files
- `brain_vpa/diencephalon/hypothalamus/models.py`: energy and thermal models (Eqs. 19-20),
  latency roofline (Eq. 21).
- `brain_vpa/diencephalon/hypothalamus/barriers.py`: thermal cap `P_max^th` (Eq. 22), energy reserve.
- `brain_vpa/diencephalon/hypothalamus/safe_speed.py`: `D_stop` and `v_max` (Eqs. 23-24).
- `brain_vpa/diencephalon/hypothalamus/governor.py`: enumeration over `X` (Eq. 25), energy price
  (Eq. 26), sleep-pressure scheduling of consolidation.
- `brain_vpa/diencephalon/hypothalamus/bandwidth.py`: Eq. (10), cortical pass budget.
- `brain_vpa/contracts/settings.py`: `GovernorSettings` mailbox (`chi_t`, `alpha_allo`, `theta_w`, budget).
- `brain_vpa/contracts/codec.py`: wire format of `G_k`, `I_j` and ACK/NACK across the process boundary.
- `brain_vpa/cortex/planner.py`: `C_Theta` protocol (black box), prompt and trace schema.
- `brain_vpa/cortex/llama_cpp_backend.py`, `brain_vpa/cortex/tensorrt_llm_backend.py`
- `brain_vpa/cortex/throttle.py`: token-rate limiter driven by the governor's budget.
- `brain_vpa/cortex/bridge.py`: IPC bridge thread, keep-alive, `LINK`.
- `brain_vpa/cortex/process.py`: process entry point, load and unload.
- `brain_vpa/platform/jetson.py`, `brain_vpa/platform/memory_budget.py`
- `tests/test_m4_allostasis_cortex.py`

Gate
- **P1**: rows P1-a to P1-f (2.18 GB/s reference; 10.97, 16.64 and 19.13 passes per second;
  FIFO bus simulation bounded below `BW` and growing above it; the cap makes Eq. 10 an equality).
- **P3**: rows P3-a to P3-e (temperature never above the limit or below ambient, geometric
  margin, non-empty admissible set) and controls P3-f to P3-h.
- **P4**: rows P4-a to P4-f (Eq. 23 against an integrated delayed first-order plant; caps 2.21
  and 4.11 m/s at `T_r = 0.785 s`).
- Memory budget: peak at or below 5.5 GB on the 8 GB profile with the INT4 planner loaded;
  planner memory released on unload.
- Process boundary: the fast loop completes its ticks with `P_cortex` killed mid-reply.

Instrumented: **H6** (violations, energy per mission, braking distances), **H1** clause on a
co-located planner (fast-loop p99 rises by at most 10%). Ablations: A1 (fixed packet, clocked,
surprise-gated), A4 (fixed mode, reactive throttling, governor).

---

## M5. Hippocampus and sharp-wave-ripple consolidation

Purpose: the online episodic log and Algorithm 2, offline, with the planner unloaded.

Files
- `brain_vpa/hippocampus/store.py`: FP16 latent log, salience-gated with a reservoir rate.
- `brain_vpa/hippocampus/salience.py`: salience (Eq. 13) and sleep pressure.
- `brain_vpa/hippocampus/retrieval.py`: `Retrieve(M, q_k)` and keyframes for the cortex.
- `brain_vpa/hippocampus/swr/replay.py`: prioritized sampling (Eq. 14), latent replay at stride `c`.
- `brain_vpa/hippocampus/swr/segmentation.py`: start/stop boundaries from forward surprise.
- `brain_vpa/hippocampus/swr/novelty.py`: novelty `nu(c)` (Eq. 15), clustering, `n_min`.
- `brain_vpa/cerebellum/lora.py`: skill-gated rank-8 adapters, new embedding row and logit (Eq. 16).
- `brain_vpa/hippocampus/swr/install.py`: `L_cons` with rehearsal (Eq. 17).
- `brain_vpa/hippocampus/swr/rules.py`: rule language (Eq. 18).
- `brain_vpa/hippocampus/swr/z3_checks.py`: checks V1-V5.
- `brain_vpa/hippocampus/swr/promotion.py`: shadow mode, canary, non-inferiority, false recruitment.
- `brain_vpa/hippocampus/swr/registry.py`: versioned registry and rollback.
- `brain_vpa/hippocampus/swr/daemon.py`: Algorithm 2 and the unload/reload lifecycle.
- `tests/test_m5_consolidation.py`

Gate
- **P2**: after installing primitive `k`, `P_omega` and `v_theta` outputs for every old primitive
  are bit-identical in FP16 for all tested inputs and noises, and the selection changes only on
  the recruitment set; control with ungated fine-tuning changes old outputs.
- Table 9 rows A2 (251,296 parameters per rank-8 adapter, 1.39% of 18.13M, 1.84% extra traffic)
  and A3 (92.16 MB per hour of FP16 latents at 50 Hz).
- V1-V5: each check has a rule that passes and a rule that Z3 rejects for that check alone.
- Rollback restores the previous registry version byte for byte.

Instrumented: **H5** (wake-rate decay, non-inferiority margin, false recruitment below 1%,
bit-identity). Ablation: A3.

---

## M6. Training pipelines and the S0/S1 verification suite

Purpose: train the fast loop with the documented remedies, then run the registered protocol.

Files
- `brain_vpa/training/vicreg.py`: baseline penalties, split-batch estimator (Prop. 7), feature
  queue (V-b), grouped decorrelation (V-c), held-out health monitors.
- `brain_vpa/training/bilipschitz.py`: regularizer of Eq. (30).
- `brain_vpa/training/stage1_jepa.py`, `brain_vpa/training/stage2_flow.py`
- `brain_vpa/training/anticopycat.py`: K1 routing assertion, K2 innovation targets, K3
  interventional aggregation and `L_swap` (Eq. 33), K4 auxiliary heads, K5 `L_FEL` (Eq. 34).
- `brain_vpa/training/probes.py`: copycat probe and swap sensitivity.
- `brain_vpa/training/dagger.py`, `brain_vpa/training/distill_encoder.py`
- `brain_vpa/verification/paper_checks.py`: the 58 rows of `verify_brain_vpa.py` as `pytest` cases.
- `brain_vpa/verification/stats.py`: Wilson intervals, exact McNemar, Holm.
- `brain_vpa/verification/ablations.py`: arm registry A1-A10.
- `brain_vpa/verification/s0_sitl.py`: paired missions (180 over 36 unseen worlds), recurrent anomalies.
- `brain_vpa/verification/s1_hil.py`: Jetson hardware-in-the-loop, latency, power, temperature.
- `brain_vpa/verification/gates.py`: gate evaluation and report.
- `export/tensorrt_export.py`, `cpp/` (reflex tier in C++20, parity tests against M1 vectors).
- `tests/test_m6_training_verification.py`

Gate
- **P6**: floor 3.0629 at `B = 64, d = 256` (P6-a), attained by a tight-frame batch (P6-b), mean
  4.050 for identity covariance (P6-d).
- **P7**: split-batch estimator unbiased (P7-a to P7-e), queue rank 255 and 256 (P7-f), grouped
  decorrelation exact in a rank-63 batch (P7-g).
- K1 structural test: `a_bar_t` has no path into `e_t`.
- **Stage S0 gate** (Table 7): H2, H3, H4, H5 and H7 decided on paired missions with at least
  three seeds; shield timing within the tick.
- **Stage S1 gate** (Table 7): H1, and the thermal and energy parts of H6, met at 15 W on the
  Jetson module.

Ablations: A7 (K1-K5 singly and combined; `K in {1, 2, 3}`), A8 (encoder and covariance
penalties), then the full A1-A10 run.

---

## Traceability

| Statement | Milestone | Test anchor |
|---|---|---|
| P1 bandwidth schedulability | M4 | P1-a to P1-f |
| P2 non-interference | M5 | bit-identity in FP16, recruitment set |
| P3 thermal forward invariance | M4 | P3-a to P3-h |
| P4 compute-aware safe speed | M4 | P4-a to P4-f |
| P5 phase-wise composition, Cor. 1 | M3 | C1 |
| P6 mini-batch floor | M6 | P6-a to P6-d |
| P7 split-batch estimator | M6 | P7-a to P7-g |
| P8 jitter tolerance | M1 (ii), M2 (i) | P8-f to P8-h; P8-a to P8-e |
| P9 shield supremacy | M2 | induction property test and bypass control |
| P10 bounded escalation | M3 | `T_esc` and mission bound |
| L1 conformal false passes | M3 | L1-1 to L1-8 |
| H1 latency, bandwidth, jitter | instrumented M2, M4; decided M6 (S1) | |
| H2 multi-milestone resets | instrumented M3; decided M6 (S0) | |
| H3 covariance estimation | M6 (S0) | |
| H4 copycat | M6 (S0) | |
| H5 consolidation | instrumented M5; decided M6 (S0) | |
| H6 allostasis | instrumented M4; decided M6 (S1 for thermal and energy) | |
| H7 arbitration | instrumented M1, M3; decided M6 (S0) | |
