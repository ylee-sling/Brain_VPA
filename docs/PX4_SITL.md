# Brain-VPA on PX4 SITL

The PX4 plant adapter puts the stack on a PX4 vehicle through MAVLink offboard control. The
runtime keeps its interface: `PX4SITLPlantAdapter` implements the same `Plant` protocol as the
mock quadrotor, the executor stays the only actuator writer, and the commands it writes,
`(v_x, v_y, v_z, yaw_rate)` in the body frame, reach PX4 as velocity setpoints.

```
reflex thread (100 Hz) ─ write() ─► [commands mailbox] ─► Px4Link ─► SET_POSITION_TARGET_LOCAL_NED ─► PX4
fast thread (50 Hz) ◄─ observe() ◄─ [telemetry mailbox] ◄─ Px4Link ◄─ ODOMETRY, HEARTBEAT, ...  ◄─ PX4
                                                           (I/O thread: select on one UDP socket)
```

The reflex and fast threads only store and load references in single-writer mailboxes; they
never touch the socket, never take a lock and never wait. The MAVLink side runs on its own
I/O thread. Design choices are logged in `DECISIONS.md` (section "PX4 SITL adapter").

## Dry run without PX4

The repository ships a fake PX4 that speaks real MAVLink 2 over loopback UDP (velocity response
with dead time and lag, PX4's mode, arming, land and offboard-loss behaviour). It needs no
PX4 binary and no weights:

```bash
python -m pip install -e ".[px4]"           # pymavlink
brain-vpa-sitl --fake --tiny                 # shadow run: connects, never arms
brain-vpa-sitl --fake --engage --tiny --duration 10
python scripts/run_px4_sitl.py --fake --engage --tiny --duration 10   # the same, as a script
```

`--kill-cortex-after 3` kills the cortex worker mid-flight and shows the LINK path: the stack
finishes the milestones it holds, goes terminal (L4, hold), and the plant supervisor lands
after `safety.terminal_hover_us`. With random weights the commands carry no meaning; the run
exercises the link, the frames, the fallbacks and the timing.

## Against PX4 SITL

1. Build and start PX4 SITL with Gazebo and the x500 quadrotor, in a PX4-Autopilot checkout:

   ```bash
   make px4_sitl gz_x500
   ```

   PX4's SITL MAVLink instance for offboard APIs sends to UDP port 14540 on the local
   machine, which is the adapter's default (`link.connection: udpin:0.0.0.0:14540`).

2. Shadow run first. The link connects and requests `ODOMETRY` at 100 Hz, the stack runs on
   PX4's telemetry, and nothing is streamed, switched or armed:

   ```bash
   brain-vpa-sitl --duration 10 --tiny
   ```

   Check the printed summary: `link.state` is `connected`, `odometry_interval` is
   `accepted`, `telemetry_age_ms` is around 10.

3. Fly:

   ```bash
   brain-vpa-sitl --engage --duration 30 --waypoints "4,0,1.5,0" \
       --checkpoint runs/stage2/models.pt --calibration runs/calibration
   ```

   `--engage` lets the link stream hold setpoints for `prestream_us`, switch PX4 to OFFBOARD,
   arm and climb to `takeoff_altitude_m`; the runtime starts once the link is ACTIVE. At the
   end of `--duration` the vehicle lands. The process exits with 0 only if the vehicle landed
   and disarmed.

`--calibration` and `--registry` work as for `brain-vpa-run`. Without `--checkpoint` the
models are random: use `--tiny` and treat the flight as a test of the plumbing.

Waypoints and obstacle centres are in the stack's world frame: ENU metres relative to PX4's
EKF origin (x east, y north, z up). With `perception.source: known_map` the views and the
shield's obstacle points are rendered from the cylinders in `perception.obstacles_xy` (or
`--obstacles "x,y;x,y"`); they must match the simulator world, and PX4's default world has
none. Camera frames from Gazebo need a bridge that publishes into `ExternalPerception`; that
bridge is not part of this release.

## Frames

| | Stack | PX4 |
|---|---|---|
| World | ENU: x east, y north, z up | NED: x north, y east, z down |
| Body | FLU heading frame: `v_world = R_z(yaw) v_body` | FRD, full attitude |
| Yaw | counter-clockwise from east | clockwise from north: `yaw_enu = pi/2 - yaw_ned` |
| Command | `(v_x, v_y, v_z, yaw_rate)`, body frame | `SET_POSITION_TARGET_LOCAL_NED`, `MAV_FRAME_LOCAL_NED`, type mask 1479 (velocity and yaw rate) |

A command is rotated into PX4's local frame with the yaw of the pose the shield checked it
against, so PX4 receives the world-frame velocity the shield approved, whatever the vehicle's
roll, pitch or later yaw. The state `S_t` keeps the mock plant's layout: heading-frame
velocity, yaw rate (ENU sign), attitude quaternion of FLU in ENU, altitude.

## Bring-up, fallbacks and hand-over

| Situation | What the link does |
|---|---|
| no autopilot heartbeat | WAITING; nothing sent but its own heartbeat |
| heartbeat, not engaged | CONNECTED; requests `ODOMETRY` at 100 Hz; streams nothing |
| `engage()` | hold setpoints for 1 s, OFFBOARD, arm (each retried every 0.5 s, 10 times), offboard climb, ACTIVE |
| ACTIVE | one setpoint per runtime command (the cross-faded reference, sample for sample); keep-alive after 50 ms of silence |
| runtime command older than 100 ms | HOVER: zero velocity, faded in over 10 ms (`w`) |
| pose telemetry older than 300 ms | HOVER |
| commands stale 5 s, or telemetry stale 3 s | LAND |
| stack terminal (L4) for 10 s | the plant supervisor requests LAND |
| operator | `request_fallback(HOVER / LAND / NONE)` |
| LAND | PX4 land mode (`MAV_CMD_NAV_LAND`); if refused, offboard descent at 0.5 m/s and disarm on the ground |
| PX4 leaves OFFBOARD or disarms on its own | PREEMPTED: stop streaming, never re-engage |
| OFFBOARD or arming refused | FAILED: stop streaming |

The platform envelope applied after the shield only reduces motion: one scale factor for all
speeds (3 m/s horizontal, 1 m/s vertical), a yaw-rate clip (1.5 rad/s), an altitude band
(0.3 to 10 m) and a 50 m fence that replace an outward command by zero. Scaling towards zero
and zero itself satisfy every constraint of the barrier shield, so the envelope never undoes
it. All values are in `configs/sitl_px4.yaml`.

PX4 keeps its own failsafes: if the companion goes silent, PX4 leaves offboard mode after its
offboard-loss timeout and the link reports PREEMPTED. Check the offboard-loss parameters of
your PX4 version (`COM_OF_LOSS_T` and the offboard-loss action, `COM_OBL_RC_ACT`), and, on
a setup without RC, the RC-loss exceptions (`COM_RCL_EXCEPT`). Names and defaults change
between PX4 releases: take them from the parameter reference of the version you run.

## Timing

Measured on the development machine (x86, Python 3.11; not a Jetson):

| Path | Cost |
|---|---|
| `adapter.write` (reflex tick) | 3.4 us median |
| `adapter.shield_observation` (reflex tick, known map) | 17 us median |
| I/O thread, one telemetry wake (decode) | 61 us median, 123 us p99 |
| I/O thread, one setpoint (encode) | 28 us median |
| I/O thread total at 100 Hz telemetry and 100 Hz commands | about 2 % of one core |

A command reaches the socket at most one poll period (1 ms) after the reflex tick wrote it.
All of this runs in CPython threads: the I/O thread holds the interpreter lock for well under
a millisecond at a time, but the fast thread's model inference and the garbage collector can
delay the reflex thread by more (the stack reports `max_reflex_lateness_us`). Hard real time is
the job of the C++20 reflex tier of Stage S1.

## Limits of this release

* Tested against the fake PX4 (virtual time and loopback UDP), not yet against a PX4 binary.
* No camera bridge: `known_map` perception only.
* The SITL launcher runs the mock planner in a worker process; the token budget of an LLM
  planner is not yet forwarded to the worker.
* The fake PX4 is a protocol and frame model, not a flight model: no thrust, drag, wind or
  battery, and a vehicle disarmed in the air keeps its altitude.
