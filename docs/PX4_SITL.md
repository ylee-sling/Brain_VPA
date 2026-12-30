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

   The link's heartbeat claims a ground station (`link.heartbeat_type: gcs`). PX4 sends its
   text messages (`STATUSTEXT`) only on a link that hears a ground station, and the x500's
   SITL airframe sets `NAV_DLL_ACT 2`, under which PX4 does not arm, and does not print "Ready
   for takeoff", until a ground station's heartbeat arrives ("Preflight Fail: No connection to
   the GCS" on PX4's console until then). In exchange, PX4's data-link-loss action also covers
   this process: if it dies, PX4's offboard-loss failsafe comes first, its data-link-loss
   action follows `COM_DL_LOSS_T` later. `onboard_controller` restores Milestone 7's heartbeat
   (then set `NAV_DLL_ACT 0`, and expect no text from PX4).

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

### On a headless server (Milestone 14)

A server without a display runs Gazebo's server alone, rendering through EGL, and PX4 in
standalone mode. `scripts/sitl_sim.sh` starts one such simulator per instance `I`: the Gazebo
server (`gz sim -s -r --headless-rendering`, PX4's default world unless `-w`), then PX4
(`PX4_GZ_STANDALONE=1`, airframe 4001), which spawns the x500 as `x500_I`. Each instance has
its own Gazebo partition (`brainvpa_I`), its own PX4 instance number (its API link sends to UDP
`14540 + I`), a log directory and a tmux server of its own, so that Gazebo and PX4 start with
the groups (`render`) and the environment of the shell that runs the script. PX4 starts from
the airframe's parameters every time; `PX4_PARAM_<NAME>=<VALUE>` in the environment sets one
for that start (under Gazebo `EKF2_GPS_DELAY` is 0 unless set, below). `start` waits until PX4
is up ("Ready for takeoff", or with `NAV_DLL_ACT` set, its request for a ground station). `-s
sih` runs PX4 alone with its built-in SIH quadrotor (airframe 10040), no Gazebo and no camera:
the quickest check of the link against a real PX4.

```bash
scripts/sitl_sim.sh start -i 0              # Gazebo + PX4, waits until PX4 is up
brain-vpa-sitl --duration 10 --tiny          # shadow run against instance 0
scripts/sitl_sim.sh px4 -i 0 commander mode auto:loiter   # PX4's console: operator take-over
scripts/sitl_sim.sh stop -i 0
```

Without a remote control PX4 refuses its manual modes (position, altitude), so an operator's
take-over from the console is Hold (`auto:loiter`) or Land (`auto:land`).

PX4 builds its Gazebo bridge only if gz-transport is installed when it is configured, so a
PX4 build made before Gazebo has to be rebuilt.

With PX4 v1.17's defaults, the pose PX4 reports in Gazebo differs from the true one in two ways
that are settings, not noise (measured on a scripted flight of 54 s at up to 1 m/s):

* It runs 110-130 ms ahead of the vehicle. PX4's estimator takes a GPS measurement to be
  `EKF2_GPS_DELAY` old, 110 ms by default, and Gazebo's GPS has no delay. PX4's SIH airframes
  set the parameter to 0, its Gazebo airframes do not, so `scripts/sitl_sim.sh` starts PX4 with
  0 under Gazebo (`PX4_PARAM_EKF2_GPS_DELAY=110` keeps PX4's value, and `make px4_sitl
  gz_x500` uses it). With 0 the shift is gone, and the horizontal error at the 95th percentile
  falls from 0.15 m to 0.05-0.09 m (here and on the NCP L4 server).
* Its yaw is 5-6 degrees off in hover, and 0-4 while the vehicle moves, when GPS corrects it
  in part. At the default world's coordinates Gazebo's magnetometer simulates a declination of
  -2.5 degrees and PX4 corrects for +3.4. The x500 of a generated world (below) mounts its
  magnetometer turned by the difference, and its yaw at rest is within 0.2 degrees.

Bring-up tests of the launcher:

* `--stall-runtime-after S` stops the runtime's threads after `S` seconds of flight; the link
  must hover once its commands are stale and land after `safety.command_loss_land_us`;
* `--drop-telemetry S,D` discards everything PX4 sends for `D` seconds, `S` seconds into the
  flight; the link must hover once telemetry is stale and land if the loss outlasts
  `safety.telemetry_loss_land_us`;
* `--step-response steps.npz` flies a forward-velocity step sequence (20 s, about 3 m) instead
  of the stack and writes the command/response log for `brain-vpa-calibrate --delay-log`; the
  fitted `T_dead` and `T_lag` (Proposition 4) are in the summary;
* `--timing-report timing.json` writes the run's timing (below);
* the summary lists every change of the link's state and override with its time
  (`transitions`); `--transitions-log t.jsonl` writes them as they happen, so a script can
  wait for ACTIVE.

Against PX4 v1.17.0 with SIH (`docs/DECISIONS.md`, Z1-Z9), on two x86 cores: PX4 armed 1 s
after `engage()`, spun up and left the ground about 1.8 s after arming, and reached ACTIVE at
1.5 m 7-10 s after arming; a land request had it landed and disarmed in 8-13 s.

Waypoints and obstacle centres are in the stack's world frame: ENU metres relative to PX4's
EKF origin (x east, y north, z up). With `perception.source: known_map` the views and the
shield's obstacle points are rendered from the cylinders in `perception.obstacles_xy` (or
`--obstacles "x,y;x,y"`); they must match the simulator world, and PX4's default world has
none. Gazebo's own camera frames come with a generated world (next section).

### Gazebo's camera in a generated world (Milestone 14, phase B)

`brain-vpa-gz-world` writes the Gazebo world of a scenario: PX4's default world with the
scenario's cylinders, a textured ground and a skyline (the look of renderer 2 for the same
seed), the x500 at the scenario's start with Brain-VPA's RGB-D sensor (160 x 128, 1.5 rad, 50 Hz,
depth to 8 m, fixed to `base_link`) and its compass mount, and a probe camera for oracle views
(`docs/DECISIONS.md`, G1-G4). `sitl_sim.sh` sees the world's `world.env` and binds PX4 to that
x500 by name, and starts the camera bridge (`scripts/gz_bridge.py`, run by `GZ_PYTHON`, a Python
with Gazebo's bindings), which serves the camera, Gazebo's clock and the vehicle's true pose on
the Unix socket `SIM_DIR/I/camera.sock`. `brain-vpa-sitl --gazebo-world` flies the world on
those frames (renderer 3): the camera receiver maps each frame's simulation time onto the
stack's clock, the adapter pairs it with the pose and state of that time, the fast loop decides
only on a new frame, the shield reads the world's cylinders, and the points from depth run in
shadow (G5-G10).

```bash
brain-vpa-gz-world --seed 7 --out ~/brain-vpa-pilot/worlds/7            # --no-cylinders: open
GZ_PYTHON=/usr/bin/python3 scripts/sitl_sim.sh start -i 0 -w ~/brain-vpa-pilot/worlds/7/world.sdf
eval "$(scripts/sitl_sim.sh env -i 0)"                                    # GZ_PARTITION, BVGZ_SOCKET
brain-vpa-sitl --gazebo-world ~/brain-vpa-pilot/worlds/7 --engage --duration 30 --checkpoint ...
scripts/sitl_sim.sh stop -i 0
```

The summary's `camera` block counts the frames (published, dropped before the clock, corrupt),
gives Gazebo's real-time factor, how frames were paired with poses and the decisions missed for
want of a new frame, and the shadow's comparison of the depth points' clearance with the known
map's. The timing report adds the frames' latency from capture, the bridge-to-stack transport,
their period and the conversion. A checkpoint or calibration of another renderer is refused.

### Missions in real time (Milestone 14, phase C)

The mission tools fly PX4 SITL in Gazebo in real time with `--plant px4_gazebo`: each worker
starts its own simulator (`sitl_sim.sh` instance `--sim-instance + k`, so UDP `14540 + I`),
keeps it for all its missions, and stops it at the end (`brain_vpa/eval/realtime.py`,
`docs/DECISIONS.md` U1-U10). Per mission the vehicle is ferried back to the start in an empty
world by a hold writer that keeps the link fed (no HOVER or LAND between missions), the
mission's world is swapped in, a new stack is built on the session's link with its own cortex
worker, and the outcome comes from Gazebo's true pose (a contact is the x500's reach, 0.39 m,
from a cylinder; a contact restarts the simulator). Every flight carries a timing record and a
validity verdict (real-time factor, setpoint gap, decision compute, chunk age, missed decisions,
link fallbacks, the hand-overs), which shard sidecars and reports keep.

```bash
COMMON=(--plant px4_gazebo --px4 ~/PX4-Autopilot --gz-python /usr/bin/python3 --worlds ~/brain-vpa-pilot/worlds)
brain-vpa-collect --out data/dagger --episodes 100 --tiny "${COMMON[@]}" --sim-instance 0
brain-vpa-eval --policy expert --gate geometric --tiny --split dev --seed-base 700000 \
  --episodes 50 --workers 2 --threads 1 "${COMMON[@]}" --out runs/expert-gazebo
brain-vpa-calibrate-wake --checkpoint runs/it0/stage2/best.pt --calibration runs/it0/calibration \
  --flights 50 --workers 2 --threads 1 "${COMMON[@]}"
```

`--simulator fake` replaces PX4 and Gazebo by the fake PX4 and a fake camera bridge (a dry run
of the plumbing; its frames are renderer 2's look). On a world started by hand,
`brain-vpa-sitl --gazebo-world DIR --engage --record OUT` flies that world's mission once and
writes its DAgger shard. `scripts/pilot_sitl.sh` is run 5: run 4's protocol (`pilot.sh`) with
every flight on `SIMS` simulators (run 5's settings below). `scripts/run6_sitl.sh` is run 6
(Milestone 16, `docs/DECISIONS.md` J38 and J41): no collection, run 5's shards linked into its
own data directories, three seeds trained and calibrated, the expert and each seed's learner
evaluated on 200 paired worlds in two arms whose ladder settings it names (`CONTROL_ARGS`,
`D13C_ARGS`), and the registered readings (`python -m brain_vpa.eval.run6`) at its end. An
evaluation under the geometric gate otherwise flies D13 (c) (J42): the ladder's progress in
metres with a 2 s stall budget.

### Real-time behaviour (Milestone 14, phase D)

A flying process runs its threads under one interpreter lock, and its record says how they
fared (`docs/DECISIONS.md` J1-J8): the reflex thread's period and skipped ticks (its lateness is
measured from the newest tick due, so a stall never shows there), the I/O loop's period, the
depth shadow's time per frame, the garbage collector's pauses, every command gap of two ticks
or more with the part of it a collection covers, the box's CPU load, the process's CPU and
memory, where each thread ran, and the bins of the main histograms. The interpreter is a setting
of the plant, on every tool that flies it:

```bash
--gc flight                 # default | freeze (freeze the start-up state) | flight (also no automatic collection in flight)
--switch-interval-us 1000   # the interpreter's switch interval (default 5000)
--affinity-reserve 1        # the last CPU for the command writers; the simulators (SIM_CPUS) and the rest on the others
--shadow-every 5            # the depth shadow on every fifth frame; 0: off
```

A chunk arrives on the X-bus when the fast thread publishes it, so its age includes the
decision's compute (J7). A flight is timing-invalid when its timing could have changed its
outcome (the real-time factor, chunk age against `ell_max`, missed decisions against Eq. (36),
a link fallback, a stale
hand-over, recorder drops); Hypothesis 1's setpoint gap, decision compute and decision age are
reported against their targets. `scripts/timing_sweep.sh OUT_DIR` is block D: the expert on 20
development worlds per cell, one factor at a time, then 1 to 4 simulators (about 1.5 h on the
L4, resumable; `SIMULATOR=fake TINY=1 EPISODES=2` dry-runs it), and
`python -m brain_vpa.eval.timing_sweep OUT_DIR` its summary: per cell the outcomes, the
verdicts, the pooled percentiles, the collector, the CPU load, and `ell_max` re-set from the
pooled chunk age with Eq. (36)'s tolerance and Proposition 4's speed at that age.
`scripts/pilot_sitl.sh` passes `REALTIME_ARGS` to every flying tool.

### The fast loop on the GPU (Milestone 14, E0)

Block D showed the full-size fast loop on the CPU taking 50-320 ms per decision at the 99th
percentile beside the simulators, so every chunk was late (`docs/DECISIONS.md` J9-J14). The
tools that fly take where the models run:

```bash
--device cuda       # cpu (default) | cuda | cuda:N: CUDA in strict FP32 (TF32 off, cuDNN deterministic)
--precision fp16    # fp32 (default) | fp16 (the latent scale stays FP32); run 5 flies fp32
```

The fast loop moves each decision's inputs to its models' device and reads every result back
through `.cpu()`; on the CPU in FP32 it computes exactly as before. A flight's record names the
device and the GPU memory its process held, and any thread found on a reserved CPU besides the
command writers. `brain-vpa-calibrate --device cuda` runs in the same strict FP32, so that the
thresholds come from the numbers the flights compute. On Gazebo the governor's profiles assume a
decision age of at least `ell_max` (Proposition 4's speed; J13).

`python -m brain_vpa.eval.inference_check --data RECORD_DIR` sets CUDA FP32 and FP16 beside the
CPU in FP32 on recorded frames: latent, gate distance against `tau`, class token (and `o_t` with
`--calibration`), dispersion against `sigma_crit`, the primitive and its margin, the chunk, and
each path's time per decision. Block E0 (`m14_phaseE0.sh` on the box) runs it, then
`SWEEP=e0 scripts/timing_sweep.sh OUT_DIR`: CUDA on 1 to 4 simulators, the recorder and FP16 on
3, the CPU on 2 and the 3-simulator cell again, each cell with the locked settings
(`LOCKED="--gc flight --affinity-reserve 1 --shadow-every 1"`) and the GPU's use sampled
(`E0_DEVICE=cpu` dry-runs it without a GPU). Its summary ends with the reading: the most
simulators that hold, and `ell_max` kept at its configured value (45 ms then) or re-set.

### Run 5 (Milestone 14, phase E)

Block E0 found one simulator holding on the L4 with the models on CUDA in FP32 (chunk age 39.9
ms at the 99th percentile in its worst flight, compute 16.4 ms) and two not, so run 5 flies one
with `ell_max` at 45 ms (`docs/DECISIONS.md` J15-J17). These are `scripts/pilot_sitl.sh`'s
defaults:

```bash
SIMS=1                     # simulators flying at once
FLY_DEVICE=cuda            # --device of every tool that flies (cpu | cuda | cuda:N)
FLY_PRECISION=fp32         # --precision: strict FP32 (TF32 off)
REALTIME_ARGS="--gc flight --affinity-reserve 1 --shadow-every 1"
FLIGHT_THREADS=1           # torch threads per flying process
MIN_FREE_GB=100            # free disk, counting what a resumed run holds
COLLECT_CHUNK=50           # flights per collection process: a resume flies again one chunk at most
```

The smoke flights stop the run unless the models ran on `FLY_DEVICE` in `FLY_PRECISION`, with
TF32 off on CUDA. Reports (`real_time.inference`), collection manifests and the wake
calibration's block say where each flight's models ran, and the summary prints it per
evaluation, collection and calibration. A resumed run stays on the commit it started on
(`NEW_COMMIT=1` takes the branch's head). On the NCP box `m14_phaseE.sh` starts, resumes and
stops run 5 in a tmux server of its own, with the first start's settings; about 15 hours.

### The depth shield's A/B (Milestone 14, D3)

```bash
--shield-points depth   # depth (the default from Milestone 15, J22) | known: the world's cylinders, run 5's
```

With `depth` the camera thread hands the shield, after each frame, the depth memory's points
within 1 m of the vehicle's height: of each 0.1 m column the nearest, the 256 nearest of
those (`docs/DECISIONS.md` J18-J21). It needs the depth shadow (`--shadow-every` at least 1).
Flights record what their shield read and the shadow's comparison with the known map, and
reports tally both per arm. `m14_phaseD3.sh` on the box, once run 5 has completed, flies run 5's
round-1 expert and learner evaluations with the geometric gate again with the shield on depth
(about 100 flights, 35 minutes), and `python -m brain_vpa.eval.shield_ab --pair NAME KNOWN_DIR
DEPTH_DIR` pairs each with run 5's on the known map, world by world, refusing a pair that
differs in anything but the shield.

### Results (Milestone 14)

Run 5 and D3 ran on the NCP L4 on 2026-12-23 and 24 (`docs/DECISIONS.md`, "Run 5 and the depth
shield's A/B: results", J22-J26):

- **Safety.** No collision, contact or simulator restart in run 5's 2,050 flights or in D3's.
- **The geometric gate.** The expert flew 50 and 49 of 50 test worlds, the learner 47 and 44
  (rounds 0 and 1), as on the mock plant in run 4. It stays the primary gate (J23).
- **The latent gate.** No arrival power with `P_down`'s goals, 0.017 and 0.105 per decision
  with oracle goals. Near arrival the latent moves with something other than place on Gazebo
  frames; the vehicle's attitude under a body-fixed camera is the first candidate, and a direct
  measurement on the probe camera comes before any change (J24).
- **Timing.** 52 of 950 evaluation flights were timing-invalid, most by 1-2 ms of chunk age
  above the 45 ms of `ell_max`; it is re-set by J14's rule at the next run's setup (J25).
- **The shield on depth.** D3 met its rule for both policies (expert 49 and 49 of 50, learner
  40 against 44, McNemar's exact p = 0.289), so from the next run `--shield-points depth` is the
  default on Gazebo. The depth memory held no point in 8.3 % (expert) and 21.6 % (learner) of
  the frames with an obstacle within 4 m (J22).

### The next run's defaults (Milestone 15, phase B)

- **The shield reads depth on Gazebo** (J22): `GazeboPlantConfig.shield_points` and the
  adapter's Gazebo source (`perception.shield_points: null` in `configs/sitl_px4.yaml` reads
  depth there and the known map elsewhere). It needs the depth shadow, so a run with
  `--shadow-every 0` (or `brain-vpa-sitl --no-depth-shadow`) is refused unless it says
  `--shield-points known`; the timing sweep's `shadow-off` cell does.
- **`ell_max` is 60 ms** (J25, D5: run 5's worst flight's chunk-age 99th percentile, 53.2 ms,
  plus 5 ms, rounded up to 5 ms), in the stack (`chunk.ell_max_us`) and in Stage 2
  (`ell_max_us`), which places `T_tail` from knot 3 (knot 2 at 45 ms). Eq. (36) tolerates 11
  missed decisions (3 required) and Proposition 4 caps the speed at 2.469 m/s at 3.5 m (2.488 at
  45 ms); on Gazebo the governor's decision age follows it (J13).
- **Checkpoints record their tail** (D9): Stage 2 writes `chunk_tail` (`ell_max_us`, `fade_us`,
  the knot spacing, `lambda_swap`, the first knot). One without a record was trained at 45 ms
  (runs 1-5, knot 2). A stack refuses models whose tail starts after its own, where knots it
  executes beyond the cross-fade were never held to K3, and flies one that starts before with a
  note in the run's log, the report (`execution.chunk_tail`) and a collection's manifest. Run
  5's checkpoints therefore fly on the 60 ms stack, with the note.
- **Replays of run 5's arms** pin its settings: `--shield-points known` and
  `--stack-config configs/stack_run5_timing.yaml` (`ell_max` 45 ms). The pairings
  (`shield_ab`, `repeat`) compare each flight's recorded `ell_max_us`, which a report's
  `stack_overrides` does not show, and refuse a pair flown at two values.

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
| `engage()` | hold setpoints for 1 s, OFFBOARD, arm (an unanswered command is retried every 0.5 s, 10 times; one PX4 answers with `TEMPORARILY_REJECTED`, as when arming before its estimator is ready, is repeated every 0.5 s for up to 60 s), offboard climb, ACTIVE |
| ACTIVE | one setpoint per runtime command (the cross-faded reference, sample for sample); keep-alive after 50 ms of silence |
| ACTIVE, no runtime command yet | HOVER ("waiting for the runtime's first command"): the runtime starts once the link is ACTIVE |
| runtime command older than 100 ms | HOVER: zero velocity, faded in over 10 ms (`w`) |
| pose telemetry older than 300 ms | HOVER |
| commands stale 5 s (or none since ACTIVE for 5 s), or telemetry stale 3 s | LAND |
| stack terminal (L4) for 10 s | the plant supervisor requests LAND |
| operator | `request_fallback(HOVER / LAND / NONE)` |
| LAND | PX4 land mode (`MAV_CMD_NAV_LAND`); if refused, offboard descent at 0.5 m/s and disarm on the ground |
| PX4 leaves OFFBOARD or disarms on its own | PREEMPTED: stop streaming, never re-engage |
| OFFBOARD or arming refused (`DENIED`, `FAILED`, ...) or still rejected after 60 s | FAILED: stop streaming; the reason quotes PX4's warnings since the first attempt (`STATUSTEXT`, up to three) |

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

`--timing-report` measures a run instead of a benchmark. Every thread records into fixed-bin
histograms of its own (exact below 64 us, then 32 bins per octave; no lock, no allocation):
lateness, period and compute time of the reflex, fast and slow threads, the age of every
chunk the fast loop publishes (`ell_max` decides which are late), the time between two
setpoints PX4 receives, the I/O thread's wake-up period and work, and `ODOMETRY`'s
inter-arrival, the gaps between its stamps on PX4's clock, and the samples short of the
requested interval. The link also maps PX4's clock onto the stack's: from the `ODOMETRY`
stamps it fits the minimum-delay line under every (PX4 time, arrival) pair, which gives PX4's
clock rate (the real-time factor of a lockstep simulation) and the earliest arrival of a PX4
time, and which delayed packets cannot move. `TIMESYNC` round trips (one a second; PX4's own
requests are answered) check the map: PX4's answer time, placed by the map, should arrive no
earlier than one simulator step before the middle of the round trip.

PX4 in SITL advances its clock in simulator steps (4 ms under SIH and under Gazebo's default
250 Hz physics) and stamps `ODOMETRY` with the estimator's sample time, so stamps requested
every 10 ms come 8 or 16 ms apart (10 ms on average), and the line also holds PX4's own latency
from a sample to its sending. A lockstep clock stalls when the host is busy, which one line
per 10 s window cannot follow: on two cores shared with the stack, the excess delay above the
line reached 76 ms at its 99th percentile, and the map check went down to -61 ms.

## Limits of this release

* Flown against PX4 v1.17.0, with SIH and with the x500 in Gazebo Harmonic (here and on the NCP
  L4 server), and tested against the fake PX4 (virtual time and loopback UDP). The offboard
  descent after a refused land mode and a hard refusal (`DENIED`, `FAILED`) have run on the
  fake only: PX4 gave neither.
* Gazebo's camera runs in generated worlds, and the mission tools fly them in real time. Here
  the cameras rendered in software (real-time factor 0.35-0.42 with one camera, 0.13 during
  missions), so the timing of the camera path and the missions' outcomes are the NCP L4's to
  measure (block C: the expert flew 50 of 50). On the L4 one simulator holds the timing with the
  fast loop on the GPU (block E0); more need the decision launched with less from Python (J17).
* The SITL launcher runs the mock planner in a worker process; the token budget of an LLM
  planner is not yet forwarded to the worker.
* The fake PX4 is a protocol and frame model, not a flight model: no thrust, drag, wind or
  battery, and a vehicle disarmed in the air keeps its altitude.
