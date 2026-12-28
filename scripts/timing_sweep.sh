#!/usr/bin/env bash
# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
#
# Milestone 14, phase D: the timing sweep on the simulator box. The expert flies the same
# development worlds (seeds SEED_BASE .. SEED_BASE + EPISODES - 1) once per cell, through
# brain-vpa-eval --plant px4_gazebo (full-size untrained models: the fast loop computes as in run
# 5; the expert drives, the geometric gate), changing one factor at a time from a baseline of
# two simulators, the garbage collector and the switch interval as CPython has them, the depth
# shadow on every frame, one torch thread, no CPU affinity:
#
#   base-a, base-b            the baseline twice (base-b after the one-factor cells: D1's
#                             repeatability check, at most 2 of 20 worlds may differ)
#   gc-freeze, gc-flight      the garbage collector frozen after the warm-up; and off in flight
#   switch-1ms, switch-200us  the interpreter's switch interval
#   shadow-5, shadow-off      the depth shadow on every fifth frame; not at all (the shield
#                             then reads the known map: --shield-points known, J22)
#   threads-2, threads-4      torch threads per flying process
#   affinity-1                one CPU reserved for every process's command writers (the reflex
#                             thread, the hold writer, the MAVLink I/O thread); the simulators
#                             and everything else on the other seven
#   recorder                  brain-vpa-collect on the same worlds, two processes (the recorder
#                             keeps the views and writes shards, as run 5's collections do)
#   base-1, base-3, base-4    the baseline on 1, 3 and 4 simulators
#   combined-1 .. combined-4  COMBINED (the settings expected to help) on 1 to 4 simulators
#
# SWEEP=e0 flies E0's cells instead (Milestone 14, E0: the fast loop on the GPU), all with LOCKED
# (the settings phase D locked: the collector off in flight, one reserved CPU, the shadow on every
# frame, one torch thread, the interpreter's switch interval):
#
#   cuda-2, cuda-1, cuda-3, cuda-4   the models on E0_DEVICE (cuda) in FP32 on 1 to 4 simulators
#   cuda-3-rec                       brain-vpa-collect on 3 simulators (the recorder)
#   cuda16-3                         FP16 on 3 simulators (measured, not flown in run 5)
#   cpu-2                            the models on the CPU, 2 simulators: the control
#   cuda-3b                          cuda-3 again, last (repeatability under CUDA)
#
# Where nvidia-smi is installed, each cell samples the GPU's use every second (cells/NAME/gpu.csv).
# Each cell gets cells/NAME/ (cell.env, the tool's output and report or shards); a cell that
# finished is not flown again, so a rerun resumes. Every simulator is stopped before and after a
# cell. At the end: python -m brain_vpa.eval.timing_sweep OUT_DIR (summary.txt, summary.json).
#
#   scripts/timing_sweep.sh OUT_DIR
#
# Settings (environment): VENV (the pilot's venv; default ~/brain-vpa-pilot/.venv), PX4,
# GZ_PYTHON and SIM_DIR (as for sitl_sim.sh; SIM_DIR defaults to OUT_DIR/sim), WORLDS (generated
# worlds, shared by the cells; default OUT_DIR/worlds), SIMULATOR (script, or fake for a dry
# run), EPISODES (20), SEED_BASE (700000), CELLS (names to fly, in order; default all), COMBINED
# (default "--gc flight --switch-interval-us 1000 --affinity-reserve 1"), TINY (1: tiny models,
# for a dry run), CELL_TIMEOUT (seconds a cell may take, default 2400), SWEEP (d, the default, or
# e0), LOCKED (E0's settings, default "--gc flight --affinity-reserve 1 --shadow-every 1") and
# E0_DEVICE (default cuda; cpu for a dry run on a machine without a GPU).
set -uo pipefail

OUT=${1:?usage: timing_sweep.sh OUT_DIR}
: "${VENV:=$HOME/brain-vpa-pilot/.venv}"
: "${PX4:=$HOME/PX4-Autopilot}"
: "${GZ_PYTHON:=/usr/bin/python3}"
: "${SIM_DIR:=$OUT/sim}"
: "${WORLDS:=$OUT/worlds}"
: "${SIMULATOR:=script}"
: "${EPISODES:=20}"
: "${SEED_BASE:=700000}"
: "${COMBINED:=--gc flight --switch-interval-us 1000 --affinity-reserve 1}"
: "${TINY:=0}"
: "${CELL_TIMEOUT:=2400}"
: "${SWEEP:=d}"
: "${LOCKED:=--gc flight --affinity-reserve 1 --shadow-every 1}"
: "${E0_DEVICE:=cuda}"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SIMCTL="$REPO/scripts/sitl_sim.sh"
export PX4 GZ_PYTHON SIM_DIR

D_CELLS=(
  "base-a|2|eval|"
  "gc-freeze|2|eval|--gc freeze"
  "gc-flight|2|eval|--gc flight"
  "switch-1ms|2|eval|--switch-interval-us 1000"
  "switch-200us|2|eval|--switch-interval-us 200"
  "shadow-5|2|eval|--shadow-every 5"
  "shadow-off|2|eval|--shadow-every 0 --shield-points known"
  "threads-2|2|eval|--threads 2"
  "threads-4|2|eval|--threads 4"
  "affinity-1|2|eval|--affinity-reserve 1"
  "recorder|2|collect|"
  "base-b|2|eval|"
  "base-1|1|eval|"
  "base-3|3|eval|"
  "base-4|4|eval|"
  "combined-1|1|eval|$COMBINED"
  "combined-2|2|eval|$COMBINED"
  "combined-3|3|eval|$COMBINED"
  "combined-4|4|eval|$COMBINED"
)
E0_CELLS=(
  "cuda-2|2|eval|$LOCKED --device $E0_DEVICE"
  "cuda-1|1|eval|$LOCKED --device $E0_DEVICE"
  "cuda-3|3|eval|$LOCKED --device $E0_DEVICE"
  "cuda-4|4|eval|$LOCKED --device $E0_DEVICE"
  "cuda-3-rec|3|collect|$LOCKED --device $E0_DEVICE"
  "cuda16-3|3|eval|$LOCKED --device $E0_DEVICE --precision fp16"
  "cpu-2|2|eval|$LOCKED --device cpu"
  "cuda-3b|3|eval|$LOCKED --device $E0_DEVICE"
)
case "$SWEEP" in
  d) ALL_CELLS=("${D_CELLS[@]}") ;;
  e0) ALL_CELLS=("${E0_CELLS[@]}") ;;
  *) printf 'timing_sweep: SWEEP must be d or e0, not %s\n' "$SWEEP" >&2; exit 1 ;;
esac
: "${CELLS:=$(for c in "${ALL_CELLS[@]}"; do printf '%s ' "${c%%|*}"; done)}"

log() { printf '[sweep %s] %s\n' "$(date '+%F %T')" "$*"; }
die() { log "STOP: $*"; exit 1; }
stop_all() {  # every simulator a cell may have started (instances 0..3)
  [ "$SIMULATOR" = script ] || return 0
  local k
  for k in 0 1 2 3; do "$SIMCTL" stop -i "$k" > /dev/null 2>&1; done
}
trap stop_all EXIT

[ -x "$VENV/bin/brain-vpa-eval" ] || die "no brain-vpa-eval in $VENV"
case "$SIMULATOR" in script | fake) ;; *) die "SIMULATOR must be script or fake" ;; esac
[[ "$EPISODES" =~ ^[1-9][0-9]*$ ]] || die "EPISODES must be a positive number"
mkdir -p "$OUT/cells" "$WORLDS" "$SIM_DIR" || die "cannot create $OUT"
TINY_ARGS=()
[ "$TINY" = 1 ] && TINY_ARGS=(--tiny)
PLANT=(--plant px4_gazebo --simulator "$SIMULATOR" --px4 "$PX4" --sim-dir "$SIM_DIR"
  --gz-python "$GZ_PYTHON" --worlds "$WORLDS")

if [ -s "$OUT/env.txt" ]; then  # a resumed sweep: what it resumes with
  echo "resumed $(date '+%F %T'): commit $(git -C "$REPO" log -1 --format='%h' 2> /dev/null), load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/env.txt"
else
  {
    echo "commit: $(git -C "$REPO" log -1 --format='%h %s' 2> /dev/null | cut -c1-80)"
    echo "host: $(nproc) CPUs ($(sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo | head -n 1)), $(free -g | awk '/^Mem:/ {print $2}') GB"
    echo "python: $("$VENV/bin/python" -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__)')"
    echo "simulator: $SIMULATOR; episodes: $EPISODES from seed $SEED_BASE; tiny: $TINY; sweep: $SWEEP"
    if [ "$SWEEP" = e0 ]; then echo "locked: $LOCKED; device: $E0_DEVICE"; else echo "combined: $COMBINED"; fi
    if command -v nvidia-smi > /dev/null; then
      echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2> /dev/null | head -n 1)"
    fi
    echo "load before: $(cut -d' ' -f1-3 /proc/loadavg)"
  } > "$OUT/env.txt"
fi
cat "$OUT/env.txt"

order=()
for name in $CELLS; do
  found=""
  for cell in "${ALL_CELLS[@]}"; do [ "${cell%%|*}" = "$name" ] && found=$cell; done
  [ -n "$found" ] || die "unknown cell $name"
  order+=("$found")
done
printf '%s\n' "${order[@]%%|*}" > "$OUT/cells.txt"

run_cell() {  # run_cell NAME SIMS TOOL ARGS
  local name=$1 sims=$2 tool=$3 args=$4 dir="$OUT/cells/$1" code=0 k per first n
  local -a extra threads=(--threads 1)
  read -r -a extra <<< "$args"
  [[ " $args " == *" --threads "* ]] && threads=()
  rm -rf "$dir"
  mkdir -p "$dir"
  printf 'name=%s\nsims=%s\ntool=%s\nargs=%s\nstarted=%s\n' "$name" "$sims" "$tool" "$args" "$(date +%s)" > "$dir/cell.env"
  stop_all
  log "$name: $tool on $sims simulator(s)${args:+, $args}"
  local sampler=""
  if command -v nvidia-smi > /dev/null; then  # the GPU's use, every second, while the cell flies
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits \
      -l 1 > "$dir/gpu.csv" 2> /dev/null &
    sampler=$!
  fi
  if [ "$tool" = eval ]; then
    timeout "$CELL_TIMEOUT" "$VENV/bin/brain-vpa-eval" --policy expert --gate geometric --allow-untrained \
      --arms A1.surprise --split dev --seed-base "$SEED_BASE" --episodes "$EPISODES" \
      --workers "$sims" "${threads[@]}" "${PLANT[@]}" "${TINY_ARGS[@]}" "${extra[@]}" \
      --out "$dir" > "$dir/out.txt" 2> "$dir/err.txt"
    code=$?
  else  # the worlds split between SIMS collections, one simulator each
    per=$(( (EPISODES + sims - 1) / sims ))
    local -a pids=()
    for ((k = 0; k < sims; k++)); do
      first=$((k * per))
      n=$(( EPISODES - first < per ? EPISODES - first : per ))
      [ "$n" -gt 0 ] || continue
      OMP_NUM_THREADS=1 timeout "$CELL_TIMEOUT" "$VENV/bin/brain-vpa-collect" --out "$dir/data" \
        --episodes "$n" --tag "d$k" --split dev --seed-base $((SEED_BASE + first)) \
        "${threads[@]}" "${PLANT[@]}" --sim-instance "$k" "${TINY_ARGS[@]}" "${extra[@]}" \
        > "$dir/out-$k.txt" 2> "$dir/err-$k.txt" &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || code=$?; done
  fi
  printf 'finished=%s\nexit=%s\n' "$(date +%s)" "$code" >> "$dir/cell.env"
  [ -n "$sampler" ] && { kill "$sampler" 2> /dev/null; wait "$sampler" 2> /dev/null; }
  stop_all
  if [ "$code" -eq 0 ]; then
    touch "$dir/done"
    log "$name: done in $(( $(sed -n 's/^finished=//p' "$dir/cell.env") - $(sed -n 's/^started=//p' "$dir/cell.env") )) s"
  else
    log "$name: exit $code: $(tail -n 2 "$dir"/err*.txt 2> /dev/null | tr '\n' ' ' | cut -c1-300)"
  fi
}

for cell in "${order[@]}"; do
  IFS='|' read -r name sims tool args <<< "$cell"
  if [ -f "$OUT/cells/$name/done" ]; then
    log "$name: flown already"
    continue
  fi
  run_cell "$name" "$sims" "$tool" "$args"
done

log "summary"
"$VENV/bin/python" -m brain_vpa.eval.timing_sweep "$OUT" > "$OUT/summary.txt" 2> "$OUT/summary.err"
code=$?
cat "$OUT/env.txt" "$OUT/summary.txt"
[ "$code" -eq 0 ] || { tail -n 5 "$OUT/summary.err"; exit "$code"; }
log "sweep done: $OUT/summary.txt"
