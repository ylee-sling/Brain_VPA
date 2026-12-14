# Brain-VPA

On-device implementation of *Brain-VPA: A Unified Eight-Part Cortico-Cerebellar Architecture for
Multi-Rate Embodied Control* (Y. Lee, preprint, December 2026). The preprint and
`anc/verify_brain_vpa.py` are the source of truth for every equation and bound.

Status: **Milestone 1 of 6** (contracts layer) is implemented and verified.

| Path | Content |
|---|---|
| `brain_vpa/contracts/clock.py` | int64 microsecond clock, nested tiers `delta_b`, `T_d`, `T_g`, Eq. (36) |
| `brain_vpa/contracts/packets.py` | `GoalPacket` (Eq. 11), `ExecutionChunk` (Table 4), `InterruptPacket` (Eq. 12), `InterfaceSpec` (Table 3) |
| `brain_vpa/contracts/buses.py` | Non-blocking D-bus, X-bus and I-bus: epoch fencing, TTL, `D_stale` (Eq. 37), refractory period |
| `tests/test_m1_contracts.py` | 149 deterministic tests with negative controls |
| `docs/ARCHITECTURE.md` | Layout, dependency graph, threads, processes, data ownership |
| `docs/ROADMAP.md` | Milestones M1 to M6 with files and gates |

## Quick start

```bash
python -m pip install -e ".[dev]"     # Python 3.11 or newer; M1 needs NumPy only
pytest                                 # 149 passed
mypy                                   # strict
ruff check brain_vpa tests
```

```python
from brain_vpa.contracts import ChunkTiming, TierSchedule, quadrotor_px4_sitl_spec

schedule = TierSchedule.from_rates_hz(f_b_hz=100, f_d_hz=50, f_g_hz=2)   # delta_b=10 ms, n_d=2, n_g=25
timing = ChunkTiming(horizon_knots=16, knot_spacing_us=20_000, fade_us=40_000, ell_max_us=45_000)
assert timing.missed_decision_tolerance(schedule.t_d_us) == 10           # Eq. (36), exact integers
assert quadrotor_px4_sitl_spec().solver_conditioning_dim == 1073         # Table 3
```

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
