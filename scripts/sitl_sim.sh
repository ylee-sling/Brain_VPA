#!/usr/bin/env bash
# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
#
# One PX4 SITL simulator for Brain-VPA (Milestone 14). With -s gz (the default): a Gazebo
# server rendering headless through EGL, and PX4 standalone, bound to the x500 it spawns in
# that world. With -s sih: PX4 alone, flying its built-in SIH quadrotor (airframe 10040; no
# camera, no world). Each instance I has its own Gazebo partition (brainvpa_I), PX4 instance
# number (its MAVLink API link sends to UDP 14540+I and listens on 14580+I), log directory and
# tmux server (brainvpa-sim-I). The tmux server is its own so that Gazebo and PX4 start with this
# shell's groups and environment: a server that already runs would pass on those of the login
# that started it, which may predate a membership of the render group.
#
# A world written by brain-vpa-gz-world (phase B) has a world.env beside its world.sdf. Then
# Gazebo finds the world's models first on its resource path, PX4 binds by name to the x500 the
# world places (PX4_GZ_MODEL_NAME; -p does not apply), and the camera bridge
# (scripts/gz_bridge.py, run by GZ_PYTHON, a Python with Gazebo's bindings) serves the camera on
# the Unix socket SIM_DIR/I/camera.sock. The bridge runs without the user's site-packages
# (PYTHONNOUSERSITE=1): Gazebo's bindings are generated for the system's protobuf, and a newer one
# in ~/.local shadows it ("Descriptors cannot be created directly"). Before Gazebo starts, a world
# with a camera is refused when GZ_PYTHON cannot import the bindings that way.
#
#   scripts/sitl_sim.sh start  [-i I] [-s gz|sih] [-w WORLD.sdf] [-p "x,y,z,r,p,y"] [-a AIRFRAME]
#   scripts/sitl_sim.sh stop   [-i I]
#   scripts/sitl_sim.sh status [-i I]
#   scripts/sitl_sim.sh px4    [-i I] MODULE ARGS...   # PX4's console, e.g. commander mode auto:loiter
#   scripts/sitl_sim.sh env    [-i I]                  # the environment for gz CLI calls and the socket
#
# Settings (environment): PX4 (PX4-Autopilot checkout with a build that has its Gazebo bridge),
# GZ_PYTHON (default python3), SIM_DIR (logs and state; default ~/brain-vpa-pilot/sim), READY_TIMEOUT (seconds to wait until
# PX4 is up, default 120: "Ready for takeoff", or its request for a ground station, which the
# x500's NAV_DLL_ACT 2 puts first), PX4_PARAM_<NAME>=<VALUE> (a PX4 parameter for this start;
# the next start is back at the airframe's own) and SIM_CPUS (a CPU list as taskset -c takes it,
# e.g. 0-6: Gazebo, the camera bridge and PX4 run on these CPUs only, so that the CPUs a flying
# process reserves for its command writers stay free; Milestone 14, phase D). The world's name is
# read from the SDF.
#
# Under Gazebo, PX4 starts with EKF2_GPS_DELAY 0 unless PX4_PARAM_EKF2_GPS_DELAY says otherwise:
# PX4 takes GPS measurements to be 110 ms old by default, Gazebo's have no delay, and with 110 the
# estimate ran 110-130 ms ahead of the vehicle (docs/DECISIONS.md, the Gazebo flights of phase A).
# PX4's own value is PX4_PARAM_EKF2_GPS_DELAY=110. SIH's airframe sets 0 itself.
set -uo pipefail

: "${PX4:=$HOME/PX4-Autopilot}"
: "${SIM_DIR:=$HOME/brain-vpa-pilot/sim}"
: "${READY_TIMEOUT:=120}"
: "${GZ_PYTHON:=python3}"
BUILD="$PX4/build/px4_sitl_default"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

usage() { sed -n '5,/^set /{/^#/s/^# \{0,1\}//p}' "$0"; exit 2; }
die() { echo "sitl_sim: $*" >&2; exit 1; }

command=${1:-}
[ -n "$command" ] || usage
shift
instance=0 sim=gz world="" pose="0,0,0,0,0,0" airframe=""
while [ $# -gt 0 ]; do
  case "$1" in
    -i) instance=$2; shift 2 ;;
    -s) sim=$2; shift 2 ;;
    -w) world=$2; shift 2 ;;
    -p) pose=$2; shift 2 ;;
    -a) airframe=$2; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[[ "$instance" =~ ^[0-9]+$ ]] && [ "$instance" -lt 50 ] || die "instance must be 0..49"
case "$sim" in
  gz) : "${airframe:=4001}" ;;
  sih) : "${airframe:=10040}" ;;
  *) die "simulator must be gz or sih" ;;
esac
session="brainvpa-sim-$instance"
partition="brainvpa_$instance"
dir="$SIM_DIR/$instance"
pin=""  # the CPU set of Gazebo, the bridge and PX4 (SIM_CPUS), as a command prefix
if [ -n "${SIM_CPUS:-}" ]; then
  [[ "$SIM_CPUS" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || die "SIM_CPUS must be a CPU list such as 0-5,7"
  pin="taskset -c $SIM_CPUS "
fi

gz_env() {  # PX4's Gazebo environment (resource and plugin paths), without set -u
  local env_file
  env_file=$(find "$BUILD" -maxdepth 2 -name gz_env.sh 2> /dev/null | head -n 1)
  [ -n "$env_file" ] || die "no gz_env.sh under $BUILD: build PX4 with Gazebo first"
  echo "$env_file"
}
world_name() {  # the name attribute of the first <world> in an SDF
  sed -n 's/.*<world[^>]*name="\([^"]*\)".*/\1/p' "$1" | head -n 1
}
read_world_env() {  # read_world_env FILE: the BVGZ_ settings of a generated world (not sourced)
  local key value
  while IFS='=' read -r key value; do
    case "$key" in
      BVGZ_MODEL) model=$value ;;
      BVGZ_RESOURCES) resources=$value ;;
      BVGZ_CAMERA) camera=$value ;;
    esac
  done < <(grep -E '^BVGZ_[A-Z]+=' "$1")
  [[ "$model" =~ ^[A-Za-z0-9_]+$ ]] || die "$1: BVGZ_MODEL must be letters, digits and underscores"
  [[ "$resources" =~ ^[A-Za-z0-9_-]+$ ]] || die "$1: BVGZ_RESOURCES must be a directory name"
  [[ "$camera" =~ ^[01]$ ]] || die "$1: BVGZ_CAMERA must be 0 or 1"
}
running() { [ -f "$dir/$1.pid" ] && kill -0 "$(cat "$dir/$1.pid")" 2> /dev/null; }
tm() { tmux -L "$session" "$@"; }  # this instance's own tmux server
topic_up() {  # topic_up TOPIC: Gazebo of this instance lists TOPIC
  local topics
  topics=$(GZ_PARTITION=$partition timeout 10 gz topic -l 2> /dev/null)
  grep -qx "$1" <<< "$topics"
}

start_sih() {  # PX4 alone with its SIH quadrotor
  printf 'instance=%s\nsimulator=sih\npartition=none\nmavlink_api=udp:%s\nairframe=%s\ncpus=%s\n' \
    "$instance" "$((14540 + instance))" "$airframe" "${SIM_CPUS:-all}" > "$dir/instance.txt"
  tm new-session -d -s "$session" -n px4 \
    "bash -c 'export PX4_SYS_AUTOSTART=$airframe PX4_SIMULATOR=sihsim; echo \$\$ > \"$dir/px4.pid\"; exec ${pin}\"$BUILD/bin/px4\" -i $instance -d' > \"$dir/px4.log\" 2>&1"
}

start() {
  command -v tmux > /dev/null || die "tmux is not installed"
  [ -x "$BUILD/bin/px4" ] || die "no PX4 build at $BUILD"
  [ -z "$pin" ] || command -v taskset > /dev/null || die "SIM_CPUS needs taskset (util-linux)"
  running gz || running px4 && die "instance $instance is already running (stop it first)"
  mkdir -p "$dir"
  rm -f "$dir"/*.pid "$dir"/gz.log "$dir"/px4.log "$dir"/bridge.log
  tm kill-server 2> /dev/null || true
  # PX4 keeps an instance's parameters between runs: start from the airframe's every time, so that
  # a PX4_PARAM_ of an earlier start does not linger.
  rm -f "$BUILD/rootfs/$instance"/parameters*.bson
  if [ "$sim" = sih ]; then
    start_sih
    wait_ready
    return
  fi
  command -v gz > /dev/null || die "gz is not installed (Phase A, block 1)"
  if getent group render > /dev/null && [ "$(id -u)" -ne 0 ] && ! grep -qw render <<< "$(id -nG)"; then
    echo "sitl_sim: this shell is not in the render group, so Gazebo's cameras may not render:" \
      "log in again (sudo -i -u $(id -un)) after usermod -aG render" >&2
  fi
  local env_file
  env_file=$(gz_env)
  if [ -z "$world" ]; then
    # shellcheck disable=SC1090
    world="$(set +u && . "$env_file" && echo "${PX4_GZ_WORLDS:-$PX4/Tools/simulation/gz/worlds}")/default.sdf"
  fi
  [ -f "$world" ] || die "no world file $world"
  local name world_dir model="" resources="" camera=0
  name=$(world_name "$world")
  [ -n "$name" ] || die "no <world name=...> in $world"
  world_dir=$(cd "$(dirname "$world")" && pwd)
  if [ -f "$world_dir/world.env" ]; then
    read_world_env "$world_dir/world.env"
    [ "$pose" = "0,0,0,0,0,0" ] || echo "sitl_sim: $world places the vehicle itself; -p does not apply" >&2
  fi
  if [ "$camera" = 1 ]; then  # the bridge's Python, as the bridge runs, before anything starts
    local failed
    if ! failed=$(PYTHONNOUSERSITE=1 "$GZ_PYTHON" -c 'import gz.transport13, gz.msgs10' 2>&1); then
      printf '%s\n' "$failed" | tail -n 3 >&2
      die "GZ_PYTHON ($GZ_PYTHON) cannot import gz.transport13 and gz.msgs10 without the user's site-packages (PYTHONNOUSERSITE=1), as the camera bridge runs"
    fi
  fi
  local gps_delay=${PX4_PARAM_EKF2_GPS_DELAY:-0}
  [[ "$gps_delay" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "PX4_PARAM_EKF2_GPS_DELAY must be a number of ms"
  printf 'instance=%s\nsimulator=gz\nworld=%s\nworld_name=%s\npartition=%s\nmavlink_api=udp:%s\npose=%s\nairframe=%s\nekf2_gps_delay_ms=%s\nmodel=%s\ncamera_socket=%s\ncpus=%s\n' \
    "$instance" "$world" "$name" "$partition" "$((14540 + instance))" "$pose" "$airframe" "$gps_delay" \
    "${model:-x500_$instance (spawned by PX4)}" "$([ "$camera" = 1 ] && echo "$dir/camera.sock" || echo none)" \
    "${SIM_CPUS:-all}" > "$dir/instance.txt"
  local gz_env_line="set +u; . \"$env_file\"; export GZ_PARTITION=$partition"
  [ -n "$resources" ] && gz_env_line+="; export GZ_SIM_RESOURCE_PATH=\"$world_dir/$resources:\$GZ_SIM_RESOURCE_PATH\""
  # Gazebo: server only, running, headless rendering through EGL (no X server).
  tm new-session -d -s "$session" -n gz \
    "bash -c '$gz_env_line; echo \$\$ > \"$dir/gz.pid\"; exec ${pin}gz sim -s -r -v 2 --headless-rendering \"$world\"' > \"$dir/gz.log\" 2>&1"
  local i
  for ((i = 0; i < 60; i++)); do topic_up "/world/$name/clock" && break; sleep 1; done
  topic_up "/world/$name/clock" || { tail -n 20 "$dir/gz.log"; die "Gazebo published no clock in 60 s"; }
  if [ "$camera" = 1 ]; then  # the camera bridge, before PX4, so that it sees the first frames
    rm -f "$dir/camera.sock"
    tm new-window -t "$session" -n bridge \
      "bash -c 'export GZ_PARTITION=$partition PYTHONNOUSERSITE=1; echo \$\$ > \"$dir/bridge.pid\"; exec ${pin}\"$GZ_PYTHON\" \"$REPO/scripts/gz_bridge.py\" --world \"$name\" --model \"$model\" --socket \"$dir/camera.sock\"' > \"$dir/bridge.log\" 2>&1"
  fi
  # PX4: standalone (it does not start Gazebo), no shell. In a generated world it binds to the
  # world's x500; otherwise it spawns x500 as x500_<instance>.
  local px4_model="PX4_SIM_MODEL=gz_x500 PX4_GZ_MODEL_POSE=$pose"
  [ -n "$model" ] && px4_model="PX4_GZ_MODEL_NAME=$model"
  tm new-window -t "$session" -n px4 \
    "bash -c 'set +u; . \"$env_file\"; export GZ_PARTITION=$partition PX4_GZ_STANDALONE=1 PX4_SYS_AUTOSTART=$airframe $px4_model PX4_GZ_WORLD=$name PX4_PARAM_EKF2_GPS_DELAY=$gps_delay; echo \$\$ > \"$dir/px4.pid\"; exec ${pin}\"$BUILD/bin/px4\" -i $instance -d' > \"$dir/px4.log\" 2>&1"
  wait_ready
  if [ "$camera" = 1 ]; then
    for ((i = 0; i < 20; i++)); do [ -S "$dir/camera.sock" ] && break; sleep 0.5; done
    running bridge && [ -S "$dir/camera.sock" ] || { tail -n 20 "$dir/bridge.log"; die "the camera bridge is not serving $dir/camera.sock"; }
    echo "  bridge: serving $dir/camera.sock"
  fi
}

wait_ready() {  # PX4 is up: "Ready for takeoff", or (NAV_DLL_ACT > 0) it asks for a ground station
  local i
  for ((i = 0; i < READY_TIMEOUT; i++)); do
    grep -q 'Ready for takeoff' "$dir/px4.log" 2> /dev/null && break
    grep -q 'Preflight Fail: No connection to the GCS' "$dir/px4.log" 2> /dev/null && break
    running px4 || [ "$i" -lt 5 ] || { tail -n 30 "$dir/px4.log"; die "PX4 exited"; }
    sleep 1
  done
  grep -qE 'Ready for takeoff|Preflight Fail: No connection to the GCS' "$dir/px4.log" || {
    tail -n 30 "$dir/px4.log"
    die "PX4 was not up in $READY_TIMEOUT s"
  }
  status
}

stop() {
  local p
  for p in px4 bridge gz; do  # PX4 first: it must not fly on without its simulator
    if running "$p"; then
      kill -TERM "$(cat "$dir/$p.pid")" 2> /dev/null
      for _ in 1 2 3 4 5 6 7 8 9 10; do running "$p" || break; sleep 0.5; done
      running "$p" && kill -KILL "$(cat "$dir/$p.pid")" 2> /dev/null
    fi
    rm -f "$dir/$p.pid"
  done
  tm kill-server 2> /dev/null || true
  echo "instance $instance stopped"
}

status() {
  local p
  [ -f "$dir/instance.txt" ] && sed 's/^/  /' "$dir/instance.txt"
  for p in gz bridge px4; do
    [ "$p" = gz ] && grep -q '^simulator=sih' "$dir/instance.txt" 2> /dev/null && continue
    [ "$p" = bridge ] && ! grep -q '^camera_socket=/' "$dir/instance.txt" 2> /dev/null && continue
    if running "$p"; then echo "  $p: running (pid $(cat "$dir/$p.pid"))"; else echo "  $p: not running"; fi
  done
  if running px4 && grep -q 'Ready for takeoff' "$dir/px4.log" 2> /dev/null; then
    echo "  px4: ready for takeoff"
  elif running px4 && grep -q 'No connection to the GCS' "$dir/px4.log" 2> /dev/null; then
    echo "  px4: up, waiting for a ground station's heartbeat before it arms (NAV_DLL_ACT)"
  fi
  echo "  logs in $dir (tmux -L $session attach)"
}

case "$command" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  px4)
    [ $# -ge 1 ] || die "px4 needs a module, e.g. commander status"
    module=$1
    shift
    exec "$BUILD/bin/px4-$module" --instance "$instance" "$@"
    ;;
  env)
    printf 'export GZ_PARTITION=%s\n' "$partition"
    grep -q '^camera_socket=/' "$dir/instance.txt" 2> /dev/null && printf 'export BVGZ_SOCKET=%s\n' "$dir/camera.sock"
    ;;
  *) usage ;;
esac
