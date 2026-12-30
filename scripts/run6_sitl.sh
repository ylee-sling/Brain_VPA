#!/usr/bin/env bash
# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
#
# Brain-VPA run 6 (Milestone 16, J38): one round on run 5's 800 training episodes with three seeds,
# on PX4 SITL in Gazebo in real time (renderer 3). No collection: run 5's shards are linked file by
# file into this run's data directories, so its caches are new (format 3) and run 5's are never
# opened. Per seed (0, 1, 2 by default): Stage 1, P_down and Stage 2 (selector_decisions: active,
# D15, with the 60 ms tail, J33), the calibration on run 5's held-out set, and theta_0, tau and
# kappa_stale on held-out flights on the projected route at run 5's settings (one calibration per
# seed serves both arms). Then 200 paired test worlds (run 5's 50 and 150 new): the expert once
# (with seed 0's models and calibration loaded, as run 5's expert flew with its round's), and per
# seed the learner in two arms, run 5's settings (control: the collection's 60 s T_det, latent
# progress) and D13 (c) (progress in metres, the stack's 2 s T_det), with the arm order
# alternating by seed (the first seed control first, the second D13 (c) first, ...). Both arms'
# settings are named (CONTROL_ARGS, which the expert flies too, and D13C_ARGS): since J42 an
# evaluation under the geometric gate flies D13 (c) unless told otherwise. Every flight: the
# geometric gate, P_down's goals with C7's fallback, the depth shield (the default since J22).
# Last, the readings R1-R6, registered before the run in python -m brain_vpa.eval.run6's
# docstring (approved 2026-12-29), which refuses a report that did not fly its arm's settings
# and the depth shield.
#
# The setup (preflight, the clone at a recorded commit, the environment, the test suite, the
# training smoke test and the smoke flights) is pilot_sitl.sh's. Run 6 lives in $WORK_DIR/$RUN_NAME
# (data, configs, runs, worlds, logs, readings) beside run 5. First launch (the script copies itself
# to $WORK_DIR/$RUN_NAME/run6_sitl.sh and runs that copy, so pulling the repository never changes a
# running script):
#
#   tmux new-session -d -s brain-vpa-run6 \
#     "BRANCH=feat/m16-run6 bash ~/brain-vpa-pilot/Brain_VPA/scripts/run6_sitl.sh; exec bash"
#
# To stop it: Ctrl-C in its tmux window, or tmux kill-session -t brain-vpa-run6. A flight in the
# air can take a minute or two to close its simulator, and its last lines do not reach the log.
# Rerunning resumes: finished steps are skipped (markers in $RUN_DIR/.done, checkpoints, calibration
# summaries and reports present; training resumes from its last state), on the commit the run
# started on ($RUN_DIR/commit; NEW_COMMIT=1 takes BRANCH's head). An evaluation stopped part-way
# flies again from its first world (its report is written at its end), as run 5's did.
# SIMULATOR=fake flies the fake PX4 and a fake camera bridge (a dry run of the plumbing), and
# TINY=1 shrinks every model (a dry run; never a result).
: "${WORK_DIR:=$HOME/brain-vpa-pilot}"   # the pilot's clone (Brain_VPA) and venv (.venv) live here
: "${RUN_NAME:=run6}"                    # this run's directory: $WORK_DIR/$RUN_NAME
: "${SOURCE_RUN:=$WORK_DIR/run5}"        # the run whose data/dagger and data/cal shards run 6 trains on
: "${BRANCH:=feat/m16-run6}"
: "${REPO_URL:=https://github.com/ylee-sling/Brain_VPA.git}"
: "${SIMULATOR:=script}"                 # script: sitl_sim.sh (Gazebo and PX4); fake: the dry run's fake
: "${SIMS:=1}"                           # simulators flying in parallel (E0, J15: one holds the timing)
: "${SIM_INSTANCE0:=0}"                  # first sitl_sim.sh instance
: "${PX4:=$HOME/PX4-Autopilot}"          # PX4 v1.17 checkout with its Gazebo build
: "${SIM_DIR:=$WORK_DIR/sim}"            # sitl_sim.sh's state, logs and camera sockets
: "${GZ_PYTHON:=/usr/bin/python3}"       # the Python with Gazebo's bindings, for the camera bridge
: "${FLIGHT_THREADS:=1}"                 # torch threads per flying process
: "${REALTIME_ARGS:=--gc flight --affinity-reserve 1 --shadow-every 1}"  # the flying processes' interpreter (J9)
: "${FLY_DEVICE:=cuda}"                  # where flying processes run the fast loop (J11, J15)
: "${FLY_PRECISION:=fp32}"               # its precision (run 5: strict FP32)
: "${CACHE_DIR:=}"                       # local NVMe for the memory-mapped caches ("" = inside run 6's data dirs)
: "${NUM_WORKERS:=8}"                    # data-loader workers per training run
: "${DEVICE:=cuda}"
: "${SEEDS:=0 1 2}"                      # training seeds (optim.seed), each a full Stage 1, P_down and Stage 2
: "${TRAIN_STEPS:=20000}"                # Stage 1 and Stage 2 steps per seed
: "${PDOWN_STEPS:=$TRAIN_STEPS}"         # P_down steps per seed
: "${WAKE_FLIGHTS:=50}"                  # held-out flights that calibrate theta_0, tau and kappa_stale per seed
: "${EVAL_EPISODES:=200}"                # paired test worlds per evaluation (test seeds 1000000 onward)
: "${D13C_ARGS:=--progress metres --t-det-us 2000000}"  # D13 (c)'s arm, after the geometric gate's settings
: "${CONTROL_ARGS:=--progress latent --t-det-us 60000000}"  # run 5's settings: the control arm and the expert
: "${SETTLE_US:=}"                       # "" = the stack's default (2 s); 0 turns it off
: "${GOAL_SUPPORT:=retrieval}"           # projected goals outside the support: retrieval (C7) or none
: "${GAZEBO_SMOKE:=2}"                   # expert flights on the simulator before training (0 skips)
: "${SMOKE_STEPS:=200}"                  # step-0 training smoke run length
: "${SMOKE_TOL:=0.01}"                   # max relative CPU-vs-GPU difference of the first loss
: "${RUN_TESTS:=1}"                      # 1: run the test suite on the box before the smoke test
: "${MIN_FREE_GB:=60}"                   # free disk: caches ~25 GB, checkpoints ~15 GB
: "${PYTHON:=}"                          # "" = first of python3.13/3.12/3.11/python3 that is >= 3.11
: "${TORCH_INDEX_URL:=}"                 # "" = PyPI's default CUDA build; else the pytorch.org index
: "${STAGE1_CONFIG:=}"                   # "" = configs/train_stage1.yaml of the clone (the seed is set per seed)
: "${PDOWN_CONFIG:=}"                    # "" = configs/train_pdown.yaml of the clone
: "${STAGE2_CONFIG:=}"                   # "" = configs/train_stage2.yaml of the clone (plus selector_decisions: active)
: "${TINY:=0}"                           # 1: tiny models everywhere (a dry run; never a result)
: "${NEW_COMMIT:=0}"                     # 1: resume on BRANCH's head instead of the commit the run started on
: "${RUN_DIR:=$WORK_DIR/$RUN_NAME}"
: "${LOG_FILE:=$RUN_DIR/logs/run6_sitl.log}"

set -Eeuo pipefail
mkdir -p "$RUN_DIR"
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
if [ "$SELF" != "$(readlink -f "$RUN_DIR/run6_sitl.sh" 2>/dev/null || true)" ]; then
  cp "$SELF" "$RUN_DIR/run6_sitl.sh"
  exec bash "$RUN_DIR/run6_sitl.sh" "$@"
fi
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1
trap 'echo "[run6] FAILED at line $LINENO (exit $?). Log: $LOG_FILE. Fix, then rerun: bash $RUN_DIR/run6_sitl.sh"' ERR

REPO="$WORK_DIR/Brain_VPA"; VENV="$WORK_DIR/.venv"
DATA="$RUN_DIR/data"; RUNS="$RUN_DIR/runs"; DONE="$RUN_DIR/.done"; LOGS="$RUN_DIR/logs"
WORLDS="$RUN_DIR/worlds"; CONFIGS="$RUN_DIR/configs"
mkdir -p "$DATA" "$RUNS" "$DONE" "$LOGS" "$WORLDS" "$CONFIGS"
read -r -a SEED_LIST <<< "$SEEDS"
SETTLE_ARGS=()
if [ -n "$SETTLE_US" ]; then SETTLE_ARGS=(--settle-us "$SETTLE_US"); fi
TINY_ARGS=()
if [ "$TINY" = "1" ]; then TINY_ARGS=(--tiny); fi
read -r -a D13C <<< "$D13C_ARGS"
read -r -a CONTROL <<< "$CONTROL_ARGS"
read -r -a REALTIME <<< "$REALTIME_ARGS"
PLANT_ARGS=(--plant px4_gazebo --simulator "$SIMULATOR" --px4 "$PX4" --sim-dir "$SIM_DIR"
  --gz-python "$GZ_PYTHON" --worlds "$WORLDS" "${REALTIME[@]}"
  --device "$FLY_DEVICE" --precision "$FLY_PRECISION")
BUSY='/bin/brain-vpa-(collect|eval|calibrate-wake|sitl|train-[a-z0-9]+)( |$)|/timing_sweep\.sh( |$)|-m brain_vpa\.eval\.(inference_check|hold_study|camera_study|pdown_study|stall_audit)( |$)|/pilot_sitl\.sh( |$)'

# Each step logs its start; the next log line (or the end) logs how long it took.
RUN_T0=$(date +%s); STEP_NAME=""; STEP_T0=$RUN_T0; STEP_TIMES=()
hms() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
end_step() {
  local now; now=$(date +%s)
  if [ -n "$STEP_NAME" ]; then
    printf '[run6] %s took %s\n' "$STEP_NAME" "$(hms $((now - STEP_T0)))"
    STEP_TIMES+=("$(hms $((now - STEP_T0)))  $STEP_NAME")
  fi
  STEP_NAME=""; STEP_T0=$now
}
log() { end_step; STEP_NAME="$*"; printf '\n[run6 %s] ===== %s\n' "$(date '+%F %T')" "$*"; }
cache_args() {  # sets CACHE_ARGS for the data set named $1 (shared by the seeds)
  if [ -n "$CACHE_DIR" ]; then CACHE_ARGS=(--cache-dir "$CACHE_DIR/$RUN_NAME/$1"); else CACHE_ARGS=(); fi
}
best_or_last() {  # dir: best.pt, else (no validation step reached a milestone) models.pt
  if [ -s "$1/best.pt" ]; then echo "$1/best.pt"; return 0; fi
  echo "[run6] $1 wrote no best.pt: its last weights (models.pt) are used" >&2
  echo "$1/models.pt"
}
stop_simulators() {  # no simulator of this run outlives it (the tools stop theirs; this is the net)
  [ "$SIMULATOR" = "script" ] && [ -f "$REPO/scripts/sitl_sim.sh" ] || return 0
  local k
  for ((k = 0; k < SIMS; k++)); do
    PX4="$PX4" SIM_DIR="$SIM_DIR" bash "$REPO/scripts/sitl_sim.sh" stop -i $((SIM_INSTANCE0 + k)) \
      > /dev/null 2>&1 || true
  done
}
trap stop_simulators EXIT

log "preflight"
case "$SIMULATOR" in script|fake) ;; *) echo "SIMULATOR must be script or fake"; exit 1 ;; esac
case "$GOAL_SUPPORT" in retrieval|none) ;; *) echo "GOAL_SUPPORT must be retrieval or none"; exit 1 ;; esac
[[ "$SIMS" =~ ^[1-9][0-9]*$ ]] || { echo "SIMS must be a positive number"; exit 1; }
[[ "$EVAL_EPISODES" =~ ^[1-9][0-9]*$ ]] || { echo "EVAL_EPISODES must be a positive number"; exit 1; }
[[ "$WAKE_FLIGHTS" =~ ^[1-9][0-9]*$ ]] || { echo "WAKE_FLIGHTS must be a positive number"; exit 1; }
[ "${#SEED_LIST[@]}" -ge 1 ] || { echo "SEEDS must name at least one seed"; exit 1; }
for s in "${SEED_LIST[@]}"; do [[ "$s" =~ ^[0-9]+$ ]] || { echo "SEEDS must be non-negative integers, got '$s'"; exit 1; }; done
[ "$(printf '%s\n' "${SEED_LIST[@]}" | sort -u | wc -l)" -eq "${#SEED_LIST[@]}" ] || { echo "SEEDS must be distinct"; exit 1; }
[[ "$FLY_DEVICE" =~ ^(cpu|cuda(:[0-9]+)?)$ ]] || { echo "FLY_DEVICE must be cpu, cuda or cuda:N"; exit 1; }
case "$FLY_PRECISION" in fp32|fp16) ;; *) echo "FLY_PRECISION must be fp32 or fp16"; exit 1 ;; esac
[[ "$SIM_INSTANCE0" =~ ^[0-9]+$ ]] && [ $((SIM_INSTANCE0 + SIMS)) -le 50 ] \
  || { echo "SIM_INSTANCE0 + SIMS must stay within sitl_sim.sh's instances 0..49"; exit 1; }
if pgrep -af "$BUSY"; then
  echo "flights, training or a study are running (listed above): start run 6 after they end"; exit 1
fi
for set in dagger cal; do
  n=$(find "$SOURCE_RUN/data/$set" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || { echo "no shards in $SOURCE_RUN/data/$set (set SOURCE_RUN)"; exit 1; }
done
NEEDS_GPU=0
if [ "$DEVICE" = "cuda" ] || [ "$FLY_DEVICE" != "cpu" ]; then NEEDS_GPU=1; fi
if [ "$NEEDS_GPU" = "1" ]; then
  command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi not found: no NVIDIA driver"; exit 1; }
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
fi
echo "CPUs: $(nproc); seeds: ${SEED_LIST[*]}; simulators: $SIMS ($SIMULATOR, instances $SIM_INSTANCE0..$((SIM_INSTANCE0 + SIMS - 1))); torch threads per flight: $FLIGHT_THREADS; interpreter: ${REALTIME_ARGS:-defaults}; fast loop: $FLY_DEVICE $FLY_PRECISION; training: $DEVICE; control: $CONTROL_ARGS; D13 (c): $D13C_ARGS; data from $SOURCE_RUN"
if [ $((SIMS * 2 + 1)) -gt "$(nproc)" ]; then
  echo "warning: $SIMS simulators need about $((SIMS * 2 + 1)) CPUs (each flight takes about two); timing may fail"
fi
if [ "$TINY" = "1" ]; then echo "warning: TINY=1: tiny models, a dry run, never a result"; fi
if [ "$SIMULATOR" = "script" ]; then
  [ -x "$PX4/build/px4_sitl_default/bin/px4" ] || { echo "no PX4 build at $PX4/build/px4_sitl_default (set PX4)"; exit 1; }
  command -v gz >/dev/null 2>&1 || { echo "gz not found: install Gazebo Harmonic (milestone 14, block A1)"; exit 1; }
  command -v tmux >/dev/null 2>&1 || { echo "tmux not found (sitl_sim.sh runs each simulator in its own tmux server)"; exit 1; }
  gz sim --versions | head -n 1 | sed 's/^/gz sim /'
  PYTHONNOUSERSITE=1 "$GZ_PYTHON" -c 'import gz.transport13, gz.msgs10' \
    || { echo "$GZ_PYTHON cannot import gz.transport13 and gz.msgs10 without the user's site-packages, as the camera bridge runs (set GZ_PYTHON)"; exit 1; }
  if getent group render >/dev/null && [ "$(id -u)" -ne 0 ] && ! grep -qw render <<< "$(id -nG)"; then
    echo "this shell is not in the render group: Gazebo's cameras would not render (log in again: sudo -i -u $(id -un))"
    exit 1
  fi
fi
PY=""
for c in ${PYTHON:-python3.13 python3.12 python3.11 python3}; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    PY="$c"; break
  fi
done
[ -n "$PY" ] || { echo "need Python >= 3.11 (e.g. sudo apt-get install -y python3.11 python3.11-venv) and set PYTHON"; exit 1; }
echo "python: $PY ($("$PY" --version))"
DISK_DIR="${CACHE_DIR:-$WORK_DIR}"; mkdir -p "$DISK_DIR"
FREE_GB=$(( $(df -Pk "$DISK_DIR" | awk 'NR==2 {print $4}') / 1024 / 1024 ))
# A resumed run already holds part of what it needs there: it counts with the free space.
HELD_DIR="$RUN_DIR"; if [ -n "$CACHE_DIR" ]; then HELD_DIR="$CACHE_DIR/$RUN_NAME"; fi
HELD_KB=$(du -sk "$HELD_DIR" 2>/dev/null | awk '{print $1}') || true
HELD_GB=$(( ${HELD_KB:-0} / 1024 / 1024 ))
echo "free disk under $DISK_DIR: ${FREE_GB} GB; this run holds ${HELD_GB} GB there"
[ $((FREE_GB + HELD_GB)) -ge "$MIN_FREE_GB" ] \
  || { echo "need at least $MIN_FREE_GB GB for this run under $DISK_DIR (free, with what it holds)"; exit 1; }

log "repository ($BRANCH)"
RUN_COMMIT=""
if [ -s "$RUN_DIR/commit" ]; then RUN_COMMIT=$(cat "$RUN_DIR/commit"); fi
if [ -n "$RUN_COMMIT" ] && [ "$NEW_COMMIT" != "1" ]; then
  # A resumed run goes on with the commit it started on (NEW_COMMIT=1 resumes on BRANCH's head).
  git -C "$REPO" checkout -q --detach "$RUN_COMMIT" \
    || { echo "cannot check out $RUN_COMMIT, the commit this run started on"; exit 1; }
  echo "resuming on the commit this run started on (NEW_COMMIT=1 would take $BRANCH's head)"
else
  if [ -d "$REPO/.git" ]; then
    git -C "$REPO" fetch origin
    git -C "$REPO" checkout "$BRANCH"
    git -C "$REPO" pull --ff-only origin "$BRANCH"
  else
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO"
  fi
  if [ -n "$RUN_COMMIT" ]; then echo "NEW_COMMIT=1: resuming on $BRANCH's head, not on $RUN_COMMIT"; fi
  git -C "$REPO" rev-parse HEAD > "$RUN_DIR/commit"
fi
echo "$(date '+%F %T') $(git -C "$REPO" rev-parse --short HEAD)" >> "$RUN_DIR/commits"
git -C "$REPO" log -1 --format='commit %h %s'
if ! cmp -s "$REPO/scripts/run6_sitl.sh" "$RUN_DIR/run6_sitl.sh"; then
  echo "note: $REPO/scripts/run6_sitl.sh differs from the copy this run uses (the copy it started with)"
fi
S1_BASE="${STAGE1_CONFIG:-$REPO/configs/train_stage1.yaml}"
PD_BASE="${PDOWN_CONFIG:-$REPO/configs/train_pdown.yaml}"
S2_BASE="${STAGE2_CONFIG:-$REPO/configs/train_stage2.yaml}"
stop_simulators  # nothing of an earlier, interrupted run still flies on these instances

log "python environment"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV" || { echo "venv failed: install the venv package of $PY (e.g. python3.11-venv)"; exit 1; }
fi
export PATH="$VENV/bin:$PATH"
python -m pip install --upgrade pip
if ! python -c 'import torch' 2>/dev/null; then
  python -m pip install torch ${TORCH_INDEX_URL:+--index-url "$TORCH_INDEX_URL"}
fi
python -m pip install -e "${REPO}[dev]"
python -c 'import pathlib, sys, brain_vpa; sys.exit(pathlib.Path(brain_vpa.__file__).resolve().parents[1] != pathlib.Path(sys.argv[1]).resolve())' "$REPO" \
  || { echo "the venv's brain_vpa is not the clone at $REPO"; exit 1; }
python -c 'import sys; from brain_vpa.training.common import Stage2Config; from brain_vpa.runtime.fast_loop import PROGRESS_SPACES; from brain_vpa.eval import run6; sys.exit("selector_decisions" not in Stage2Config.__dataclass_fields__ or "metres" not in PROGRESS_SPACES)' \
  || { echo "this commit has no D15, D13 (c) or run 6's readings: run 6 needs feat/m16-run6"; exit 1; }
if [ "$NEEDS_GPU" = "1" ]; then
  python - <<'PY' || { echo "PyTorch cannot use the GPU. Driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1). Pick the pytorch.org index for this driver, set TORCH_INDEX_URL, rm -rf $VENV, and rerun."; exit 1; }
import sys
import torch
print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}, GPU available {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit(1)
x = torch.randn(1024, 1024, device="cuda")
print(f"GPU {torch.cuda.get_device_name(0)}: matmul ok ({float((x @ x).abs().sum()):.3e})")
PY
fi

if [ "$RUN_TESTS" = "1" ] && [ ! -e "$DONE/tests" ]; then
  log "test suite"
  (cd "$REPO" && python -m pytest -q -p no:cacheprovider -x)
  touch "$DONE/tests"
fi

log "per-seed configurations"
for s in "${SEED_LIST[@]}"; do
  mkdir -p "$CONFIGS/seed$s"
  python - "$s" "$S1_BASE" "$PD_BASE" "$S2_BASE" "$CONFIGS/seed$s" <<'PY'
import sys
from pathlib import Path

import yaml

from brain_vpa.config import from_mapping, load_yaml, to_mapping
from brain_vpa.training.common import PdownConfig, Stage1Config, Stage2Config

seed, out = int(sys.argv[1]), Path(sys.argv[5])
for name, base, cls in (
    ("train_stage1.yaml", sys.argv[2], Stage1Config),
    ("train_pdown.yaml", sys.argv[3], PdownConfig),
    ("train_stage2.yaml", sys.argv[4], Stage2Config),
):
    data = load_yaml(base) or {}
    data.setdefault("optim", {})["seed"] = seed
    if cls is Stage2Config:
        data["selector_decisions"] = "active"  # D15 (J39: adopt)
    cfg = from_mapping(cls, data)
    if cls is Stage2Config and cfg.ell_max_us != 60_000:
        sys.exit(f"{base}: Stage 2's ell_max_us is {cfg.ell_max_us}, not the 60 ms tail (J33)")
    target = out / name
    text = yaml.safe_dump(to_mapping(cfg), sort_keys=True)
    if target.is_file() and target.read_text() != text:
        sys.exit(f"{target} exists with other settings: a resumed run keeps its configurations")
    target.write_text(text)
print(f"  seed {seed}: optim.seed {seed}; Stage 2 selector_decisions active, ell_max_us 60000 ({out})")
PY
done

if [ ! -e "$DONE/smoke" ]; then
  log "step 0: training smoke test on $DEVICE (aborts the run on any failure)"
  SMOKE="$RUNS/smoke"; rm -rf "$SMOKE"; mkdir -p "$SMOKE"
  RESUMED_STEPS=$(( SMOKE_STEPS + SMOKE_STEPS / 2 ))
  brain-vpa-train-stage1 --synthetic --tiny --max-steps "$SMOKE_STEPS" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --out "$SMOKE/stage1"
  brain-vpa-train-stage1 --synthetic --tiny --max-steps "$RESUMED_STEPS" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --resume auto --out "$SMOKE/stage1"
  python - "$SMOKE/stage1" "$SMOKE_STEPS" "$RESUMED_STEPS" <<'PY'
import json, sys
from pathlib import Path
run, first, total = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
lines = [json.loads(x) for x in (run / "train.jsonl").read_text().splitlines() if x.strip()]
resumes = [r for r in lines if r.get("event") == "resume"]
steps = [r["step"] for r in lines if "total" in r]
assert resumes and resumes[-1]["at_step"] == first, f"no resume at step {first}: {resumes}"
assert steps and steps[-1] == total - 1, f"last logged step {steps[-1] if steps else None} != {total - 1}"
assert (run / "best.pt").exists() and (run / "stage1.pt").exists(), "missing best.pt or stage1.pt"
print(f"resume ok: continued at step {first}, finished at {total}; best.pt written")
PY
  brain-vpa-train-pdown --synthetic --tiny --max-steps "$SMOKE_STEPS" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --stage1 "$SMOKE/stage1/best.pt" --out "$SMOKE/pdown"
  # Stage 2 as every seed trains it (D15): synthetic episodes carry milestone_active.
  brain-vpa-train-stage2 --synthetic --tiny --config "$CONFIGS/seed${SEED_LIST[0]}/train_stage2.yaml" \
    --max-steps "$SMOKE_STEPS" --device "$DEVICE" --num-workers "$NUM_WORKERS" \
    --stage1 "$SMOKE/pdown/models.pt" --out "$SMOKE/stage2" | tee "$SMOKE/stage2.log"
  grep -q "selector goal: the run-time goal of the frozen P_down" "$SMOKE/stage2.log"
  grep -q "^selector decisions: active, " "$SMOKE/stage2.log"
  brain-vpa-calibrate --synthetic --tiny --checkpoint "$(best_or_last "$SMOKE/stage2")" --device "$DEVICE" \
    --out "$SMOKE/calibration"
  test -s "$SMOKE/calibration/calibration.yaml" && test -s "$SMOKE/calibration/calibration.npz"
  python -c 'import json, sys; sys.exit("support" not in json.load(open(sys.argv[1])))' \
    "$SMOKE/calibration/summary.json"
  if [ "$DEVICE" != "cpu" ]; then
    brain-vpa-train-stage1 --synthetic --tiny --max-steps 2 --device cpu --num-workers 0 --out "$SMOKE/first-cpu"
    brain-vpa-train-stage1 --synthetic --tiny --max-steps 2 --device "$DEVICE" --num-workers 0 --out "$SMOKE/first-dev"
    python - "$SMOKE/first-cpu/train.jsonl" "$SMOKE/first-dev/train.jsonl" "$SMOKE_TOL" <<'PY'
import json, sys
def first(path):
    return next(json.loads(x) for x in open(path) if '"total"' in x)
cpu, dev, tol = first(sys.argv[1]), first(sys.argv[2]), float(sys.argv[3])
for key in ("pred", "variance", "covariance", "total"):
    a, b = cpu[key], dev[key]
    print(f"  step-0 {key:>10}: cpu {a:.6f}  device {b:.6f}  rel diff {abs(a - b) / max(abs(a), 1e-12):.2e}")
rel = abs(cpu["total"] - dev["total"]) / max(abs(cpu["total"]), 1e-12)
assert rel <= tol, f"first loss differs by {rel:.2e} > {tol} between CPU and device"
print("CPU-vs-device first loss ok")
PY
  fi
  touch "$DONE/smoke"
  echo "[run6] step 0 passed"
fi

if [ "$GAZEBO_SMOKE" -gt 0 ] && [ ! -e "$DONE/smoke-sim" ]; then
  log "step 0b: $GAZEBO_SMOKE expert flights on simulator $SIM_INSTANCE0 ($SIMULATOR; aborts the run on any failure)"
  SIM_SMOKE="$RUNS/smoke/sim"; rm -rf "$SIM_SMOKE"
  OMP_NUM_THREADS=$FLIGHT_THREADS MKL_NUM_THREADS=$FLIGHT_THREADS brain-vpa-collect --tiny \
    --out "$SIM_SMOKE" --episodes "$GAZEBO_SMOKE" --split dev --seed-base 900000 --tag smoke \
    --threads "$FLIGHT_THREADS" "${PLANT_ARGS[@]}" --sim-instance "$SIM_INSTANCE0" 2>&1 | tee "$LOGS/smoke-sim.log"
  python - "$SIM_SMOKE" "$GAZEBO_SMOKE" "$FLY_DEVICE" "$FLY_PRECISION" <<'PY'
import json, sys
from pathlib import Path
out, wanted = Path(sys.argv[1]), int(sys.argv[2])
want = (sys.argv[3].split(":")[0], {"fp32": "float32", "fp16": "float16"}[sys.argv[4]])
sidecars = [json.loads(p.read_text()) for p in sorted(out.glob("dagger-*.json"))]
assert len(sidecars) == wanted, f"{len(sidecars)} of {wanted} smoke flights written"
for s in sidecars:
    rt, t = s["real_time"], s["real_time"]["timing"]
    inference = (t.get("process") or {}).get("inference") or {}
    where = (str(inference.get("device", "?")).split(":")[0], inference.get("dtype"))
    assert where == want, f"the models ran on {where[0]} {where[1]}, not {want[0]} {want[1]}"
    if where == ("cuda", "float32"):  # strict FP32 (E0): TF32 off for matmuls and convolutions
        flags = inference.get("fp32")
        assert flags == {"matmul": "ieee", "conv": "ieee"}, f"TF32 in a CUDA FP32 flight: {flags}"
    print(f"  world {s['scenario']['seed']}: {s['outcome']} in {s['duration_s']:.1f} s; timing "
          f"{'valid' if rt['timing_valid'] else 'INVALID: ' + '; '.join(rt['timing_reasons'])}; "
          f"shield points {(rt.get('shield') or {}).get('points', '?')}; models on {where[0]} {where[1]}")
    assert s["outcome"] == "success" and not rt["contact"] and not rt["restarted"], s["outcome"]
print(f"simulator smoke ok: the expert flew every smoke world, the models on {want[0]} {want[1]}")
PY
  touch "$DONE/smoke-sim"
fi

link_shards() {  # source destination: link every shard and its sidecar, file by file
  local src=$1 dst=$2 shard side n=0
  mkdir -p "$dst"
  for shard in "$src"/*.npz; do
    ln -sfn "$shard" "$dst/${shard##*/}"
    side="${shard%.npz}.json"
    if [ -f "$side" ]; then ln -sfn "$side" "$dst/${side##*/}"; fi
    n=$((n + 1))
  done
  echo "  $n shards of $src linked into $dst"
}
log "data: run 5's shards, linked file by file (new caches; run 5's are never opened)"
link_shards "$SOURCE_RUN/data/dagger" "$DATA/dagger"
link_shards "$SOURCE_RUN/data/cal" "$DATA/cal"
# Gazebo's frames (renderer 3) only, and every training shard carries what D15 needs.
python - "$DATA/dagger" "$DATA/cal" <<'PY'
import sys
from pathlib import Path

import numpy as np

from brain_vpa.embodiments.rendering import GAZEBO_RENDERER
from brain_vpa.training.data import dataset_renderer

for directory in sys.argv[1:]:
    paths = sorted(Path(directory).glob("*.npz"))
    found = dataset_renderer(paths)
    if found not in (None, GAZEBO_RENDERER):
        sys.exit(f"{directory} holds renderer-{found} shards, not Gazebo's (renderer {GAZEBO_RENDERER})")
    lacking = []
    for path in paths:
        with np.load(path) as z:
            if "milestone_active" not in z.files and "x_hold" not in z.files:
                lacking.append(path.name)
    if lacking:
        sys.exit(f"{directory}: {len(lacking)} shards have neither milestone_active nor x_hold (D15)")
    print(f"  {directory}: {len(paths)} shards, renderer {found}, D15's flag available in every one")
PY

train_seed() {  # seed: Stage 1, P_down, Stage 2, the calibration and the wake calibration
  local s=$1 out="$RUNS/seed$1" cfg="$CONFIGS/seed$1"
  cache_args dagger
  log "seed $s: stage 1 ($TRAIN_STEPS steps on $DEVICE)"
  brain-vpa-train-stage1 --config "$cfg/train_stage1.yaml" --data "$DATA/dagger" "${CACHE_ARGS[@]}" \
    --out "$out/stage1" --device "$DEVICE" --num-workers "$NUM_WORKERS" \
    --max-steps "$TRAIN_STEPS" --resume auto "${TINY_ARGS[@]}"
  log "seed $s: P_down ($PDOWN_STEPS steps on $DEVICE)"
  brain-vpa-train-pdown --config "$cfg/train_pdown.yaml" --data "$DATA/dagger" "${CACHE_ARGS[@]}" \
    --stage1 "$(best_or_last "$out/stage1")" --out "$out/pdown" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --max-steps "$PDOWN_STEPS" --resume auto "${TINY_ARGS[@]}"
  log "seed $s: stage 2 on P_down's goal, selector on active decisions ($TRAIN_STEPS steps on $DEVICE)"
  brain-vpa-train-stage2 --config "$cfg/train_stage2.yaml" --data "$DATA/dagger" "${CACHE_ARGS[@]}" \
    --stage1 "$(best_or_last "$out/pdown")" --out "$out/stage2" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --max-steps "$TRAIN_STEPS" --resume auto "${TINY_ARGS[@]}"
  if [ ! -s "$out/calibration/calibration.yaml" ]; then
    log "seed $s: calibration on the held-out set (every episode)"
    cache_args cal
    brain-vpa-calibrate --checkpoint "$(best_or_last "$out/stage2")" --data "$DATA/cal" \
      "${CACHE_ARGS[@]}" --device "$DEVICE" --out "$out/calibration" "${TINY_ARGS[@]}"
  fi
  if python -c 'import json, sys; sys.exit("gate" not in json.load(open(sys.argv[1])))' \
      "$out/calibration/summary.json" 2>/dev/null; then return 0; fi
  log "seed $s: theta_0, tau and kappa_stale on $WAKE_FLIGHTS held-out flights (projected goals, run 5's settings) on $SIMS simulators"
  brain-vpa-calibrate-wake --checkpoint "$(best_or_last "$out/stage2")" --calibration "$out/calibration" \
    --flights "$WAKE_FLIGHTS" --workers "$SIMS" --threads "$FLIGHT_THREADS" "${PLANT_ARGS[@]}" \
    --sim-instance "$SIM_INSTANCE0" "${SETTLE_ARGS[@]}" "${TINY_ARGS[@]}" \
    --goal-support "$GOAL_SUPPORT" > "$LOGS/wake-seed$s.log"
  grep -E "^(theta_0|tau|kappa_stale) = |^warning" "$LOGS/wake-seed$s.log" || true
}

evaluate() {  # name policy seed [extra brain-vpa-eval args...]: one evaluation at EVAL_EPISODES worlds
  local name=$1 policy=$2 s=$3; shift 3
  local out="$RUNS/$name"
  if [ -s "$out/report.json" ]; then end_step; echo "  $name: already evaluated"; return 0; fi
  log "$name: $EVAL_EPISODES-mission evaluation ($policy drives, seed $s's models; geometric gate${*:+, $*}) on $SIMS simulators"
  brain-vpa-eval --policy "$policy" --checkpoint "$(best_or_last "$RUNS/seed$s/stage2")" \
    --calibration "$RUNS/seed$s/calibration" --gate geometric --goal projected \
    --goal-support "$GOAL_SUPPORT" --arms A1.surprise --episodes "$EVAL_EPISODES" \
    --workers "$SIMS" --threads "$FLIGHT_THREADS" "${PLANT_ARGS[@]}" --sim-instance "$SIM_INSTANCE0" \
    "${SETTLE_ARGS[@]}" "${TINY_ARGS[@]}" "$@" --out "$out"
}

for s in "${SEED_LIST[@]}"; do train_seed "$s"; done

evaluate eval-expert expert "${SEED_LIST[0]}" "${CONTROL[@]}"
i=0
for s in "${SEED_LIST[@]}"; do
  # The arm order alternates by seed, so drift over the night does not side with one arm.
  if [ $((i % 2)) -eq 0 ]; then
    evaluate "seed$s/eval-control" learner "$s" "${CONTROL[@]}"
    evaluate "seed$s/eval-d13c" learner "$s" "${D13C[@]}"
  else
    evaluate "seed$s/eval-d13c" learner "$s" "${D13C[@]}"
    evaluate "seed$s/eval-control" learner "$s" "${CONTROL[@]}"
  fi
  i=$((i + 1))
done

log "readings (R1-R6, registered before the run)"
python -m brain_vpa.eval.run6 --runs "$RUNS" --seeds "$(IFS=,; echo "${SEED_LIST[*]}")" \
  --out "$RUN_DIR/readings"

log "summary"
python - "$RUNS" <<'PY'
import json, sys
from pathlib import Path


def num(value, spec=".4g"):
    return "-" if value is None or value != value else format(value, spec)


runs = Path(sys.argv[1])
for path in sorted(runs.glob("seed*/calibration/summary.json")):
    summary = json.loads(path.read_text())
    name = path.parent.parent.name
    wake, gate, stale = summary.get("wake"), summary.get("gate"), summary.get("stale")
    support, sustain = summary.get("support"), summary.get("uncertainty")
    parts = []
    if gate:
        parts.append(f"tau {num(gate['tau'])} (arrival power {num(gate['arrival_power'], '.3f')} per decision)")
    if wake:
        parts.append(f"theta_0 {num(wake['theta0'], '.4f')}")
    if stale:
        parts.append(f"kappa_stale {num(stale['kappa_stale'])}")
    if support:
        parts.append(f"P_down support fallback {support['fallback']:.1%} of held-out goals")
    if sustain:
        parts.append(f"UNCERTAINTY sustain {sustain.get('clamped_sustain', sustain['conformal_sustain'])}")
    print(f"{name}: " + "; ".join(parts))
for path in sorted(runs.glob("**/eval-*/report.json")):
    report = json.loads(path.read_text())
    arm = report["arms"]["A1.surprise"]
    s, rt = arm["success"], arm.get("real_time") or {}
    print(f"{path.parent.relative_to(runs)}: success {s['k']}/{arm['n']} = {s['rate']:.1%} "
          f"(95% CI {s['lower']:.1%}-{s['upper']:.1%}); collisions {arm['collision']['k']}, timeouts "
          f"{arm['timeout']['k']}; timing-invalid {rt.get('timing_invalid', '-')} of {rt.get('flights', '-')}; "
          f"{report.get('execution', {}).get('wall_s', '?')} s")
PY
end_step
echo "[run6] wall time per step:"
printf '  %s\n' "${STEP_TIMES[@]}"
echo "[run6] total $(hms $(( $(date +%s) - RUN_T0 ))) since this start"
echo "[run6] starts (time, commit): $(paste -sd ';' "$RUN_DIR/commits" | sed 's/;/; /g')"
echo "[run6] RUN 6 COMPLETE. Readings: $RUN_DIR/readings/readings.txt  Reports: $RUNS/**/eval-*/report.md  Log: $LOG_FILE"
