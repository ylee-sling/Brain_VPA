#!/usr/bin/env bash
# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
#
# Brain-VPA run 5 (Milestone 14): run 4's protocol (scripts/pilot.sh) on PX4 SITL in Gazebo, in
# real time on the Gazebo camera's frames (renderer 3), from scratch. DAgger round 0 (expert
# drives) and round 1 (learner drives, expert labels); per round Stage 1, P_down, Stage 2, the
# calibration, and theta_0, tau and kappa_stale on held-out Gazebo flights on two goal routes;
# evaluations on 50 paired test worlds: the learner and the expert on the geometric, latent,
# combined and oracle arms, and the UNCERTAINTY sustain control at 5.
#
# Every flight (collection, wake calibration, evaluation) runs on one of SIMS simulators
# (scripts/sitl_sim.sh instances SIM_INSTANCE0 .. SIM_INSTANCE0 + SIMS - 1: Gazebo rendering
# headless, the camera bridge and PX4), started and stopped by the tools themselves
# (brain_vpa.eval.realtime): one simulator per collection process and per evaluation worker. A
# mission's world is swapped in while the vehicle is ferried back to the start, so the link never
# falls back to HOVER or LAND between missions; a contact restarts that simulator. Every flight
# carries a timing-validity record (real-time factor, setpoint gap, decision compute, chunk age,
# missed decisions, link fallbacks, the hand-overs), which the summary counts, and says where its
# models ran. By default run 5 flies one simulator with the fast loop on the GPU in strict FP32
# and J9's interpreter settings (block E0's reading: docs/DECISIONS.md J15-J16); the smoke flights
# stop the run if the models ran elsewhere or with TF32 on. The depth-shield A/B of D3 runs after
# this script, as its own block on this run's checkpoints.
#
# This script follows the code's defaults, which have moved on since run 5 flew (the depth shield
# and the 60 ms tail, J33; Stage 2's selector_decisions: active and D13 (c) in the evaluations
# under the geometric gate, J42). Run 5 itself is replayed from the commit it recorded
# ($RUN_DIR/commit), with the copy of this script in its directory.
#
# Run 5 lives in $WORK_DIR/$RUN_NAME (data, runs, worlds, logs), beside run 4; the clone
# ($WORK_DIR/Brain_VPA, on BRANCH) and the venv ($WORK_DIR/.venv) are the pilot's. First launch
# (the script copies itself to $WORK_DIR/$RUN_NAME/pilot_sitl.sh and runs that copy, so pulling
# the repository never changes a running script):
#
#   tmux new-session -d -s brain-vpa-run5 \
#     "BRANCH=feat/m14c-gazebo-camera bash ~/brain-vpa-pilot/Brain_VPA/scripts/pilot_sitl.sh; exec bash"
#
# Rerunning resumes: finished steps are skipped (markers in $RUN_DIR/.done, manifests and
# reports present; a collection is flown in chunks of COLLECT_CHUNK flights, so only an unfinished
# chunk is flown again), on the commit the run started on ($RUN_DIR/commit; NEW_COMMIT=1 takes
# BRANCH's head), with its free-disk check counting what the run already holds. SIMULATOR=fake
# flies the fake PX4 and a fake camera bridge instead of Gazebo (a dry run of the plumbing, without
# PX4 or Gazebo; its frames are not Gazebo's), and TINY=1 shrinks every model (a dry run; never a
# result).

: "${WORK_DIR:=$HOME/brain-vpa-pilot}"   # the pilot's clone (Brain_VPA) and venv (.venv) live here
: "${RUN_NAME:=run5}"                    # this run's data, runs, worlds and logs: $WORK_DIR/$RUN_NAME
: "${BRANCH:=main}"                      # the branch to run (feat/m14c-gazebo-camera until it is merged)
: "${REPO_URL:=https://github.com/ylee-sling/Brain_VPA.git}"
: "${SIMULATOR:=script}"                 # script: sitl_sim.sh (Gazebo and PX4); fake: the dry run's fake
: "${SIMS:=1}"                           # simulators flying in parallel (E0, J15: one holds the timing)
: "${SIM_INSTANCE0:=0}"                  # first sitl_sim.sh instance (UDP 14540 + I, Gazebo partition brainvpa_I)
: "${PX4:=$HOME/PX4-Autopilot}"          # PX4 v1.17 checkout with its Gazebo build
: "${SIM_DIR:=$WORK_DIR/sim}"            # sitl_sim.sh's state, logs and camera sockets
: "${GZ_PYTHON:=/usr/bin/python3}"       # the Python with Gazebo's bindings (gz.transport13), for the bridge
: "${FLIGHT_THREADS:=1}"                 # torch threads per flying process (phase D's choice)
: "${REALTIME_ARGS:=--gc flight --affinity-reserve 1 --shadow-every 1}"  # the flying processes' interpreter (J9)
: "${FLY_DEVICE:=cuda}"                  # where flying processes run the fast loop (J11, J15): cuda, cuda:N or cpu
: "${FLY_PRECISION:=fp32}"               # its precision: fp32 (run 5; strict on CUDA, TF32 off) or fp16
: "${CACHE_DIR:=}"                       # local NVMe for the memory-mapped cache ("" = inside the data dirs)
: "${NUM_WORKERS:=8}"                    # data-loader workers per training run
: "${DEVICE:=cuda}"
: "${TRAIN_STEPS:=20000}"                # per stage, per round
: "${EPISODES:=400}"                     # collected per round, split between the simulators
: "${CAL_EPISODES:=100}"                 # held-out calibration set: 50 form the NOVEL bank, 50 calibrate
: "${WAKE_FLIGHTS:=50}"                  # held-out flights that calibrate theta_0, tau and kappa_stale
: "${EVAL_EPISODES:=50}"                 # paired test missions per evaluation
: "${COLLECT_CHUNK:=50}"                 # flights per brain-vpa-collect process (a resume repeats at most one chunk)
: "${SETTLE_US:=}"                       # "" = the stack's default (2 s); 0 turns it off
: "${PDOWN_STEPS:=$TRAIN_STEPS}"          # P_down steps per round
: "${PDOWN_CONFIG:=}"                    # "" = configs/train_pdown.yaml of the clone
: "${GOAL_SUPPORT:=retrieval}"           # projected goals outside the support: retrieval or none
: "${ORACLE:=1}"                         # 1: also calibrate and evaluate the oracle goal route (Gazebo's probe camera)
: "${SUSTAIN_CONTROL:=1}"                # 1: geometric gate again at the stack's UNCERTAINTY sustain (5), the control
: "${EXPERT_GATES:=1}"                   # 1: the latent, combined (and oracle) gates also with the expert driving
: "${GAZEBO_SMOKE:=2}"                   # expert flights on the simulator before anything is collected (0 skips)
: "${SMOKE_STEPS:=200}"                  # step-0 training smoke run length
: "${SMOKE_TOL:=0.01}"                   # max relative CPU-vs-GPU difference of the first loss
: "${RUN_TESTS:=1}"                      # 1: run the test suite on the box before the smoke test
: "${MIN_FREE_GB:=100}"                  # free disk under CACHE_DIR (or WORK_DIR): ~900 flights' shards ~17 GB, cache ~45 GB
: "${PYTHON:=}"                          # "" = first of python3.13/3.12/3.11/python3 that is >= 3.11
: "${TORCH_INDEX_URL:=}"                 # "" = PyPI's default CUDA build; else the pytorch.org index
: "${STAGE1_CONFIG:=}"                   # "" = configs/train_stage1.yaml of the clone
: "${STAGE2_CONFIG:=}"                   # "" = configs/train_stage2.yaml of the clone
: "${ROUND1_GATE:=geometric}"            # milestone gate while the learner collects round 1
: "${TINY:=0}"                           # 1: tiny models everywhere (a dry run of the script; never a result)
: "${NEW_COMMIT:=0}"                     # 1: resume on BRANCH's head instead of the commit the run started on
: "${RUN_DIR:=$WORK_DIR/$RUN_NAME}"
: "${LOG_FILE:=$RUN_DIR/logs/pilot_sitl.log}"

set -Eeuo pipefail
mkdir -p "$RUN_DIR"
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
if [ "$SELF" != "$(readlink -f "$RUN_DIR/pilot_sitl.sh" 2>/dev/null || true)" ]; then
  cp "$SELF" "$RUN_DIR/pilot_sitl.sh"
  exec bash "$RUN_DIR/pilot_sitl.sh" "$@"
fi
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1
trap 'echo "[run5] FAILED at line $LINENO (exit $?). Log: $LOG_FILE. Fix, then rerun: bash $RUN_DIR/pilot_sitl.sh"' ERR

REPO="$WORK_DIR/Brain_VPA"; VENV="$WORK_DIR/.venv"
DATA="$RUN_DIR/data"; RUNS="$RUN_DIR/runs"; DONE="$RUN_DIR/.done"; LOGS="$RUN_DIR/logs"
WORLDS="$RUN_DIR/worlds"
mkdir -p "$DATA" "$RUNS" "$DONE" "$LOGS" "$WORLDS"
SETTLE_ARGS=()
if [ -n "$SETTLE_US" ]; then SETTLE_ARGS=(--settle-us "$SETTLE_US"); fi
TINY_ARGS=()
if [ "$TINY" = "1" ]; then TINY_ARGS=(--tiny); fi
# The px4_gazebo plant of brain-vpa-collect, -eval and -calibrate-wake (renderer 3 follows), the
# flying processes' interpreter settings (phase D: --gc, --switch-interval-us, --affinity-reserve,
# --shadow-every) and where they run the fast loop (E0: --device, --precision).
read -r -a REALTIME <<< "$REALTIME_ARGS"
PLANT_ARGS=(--plant px4_gazebo --simulator "$SIMULATOR" --px4 "$PX4" --sim-dir "$SIM_DIR"
  --gz-python "$GZ_PYTHON" --worlds "$WORLDS" "${REALTIME[@]}"
  --device "$FLY_DEVICE" --precision "$FLY_PRECISION")

# Each step logs its start; the next log line (or the end) logs how long it took.
PILOT_T0=$(date +%s); STEP_NAME=""; STEP_T0=$PILOT_T0; STEP_TIMES=()
hms() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
end_step() {
  local now; now=$(date +%s)
  if [ -n "$STEP_NAME" ]; then
    printf '[run5] %s took %s\n' "$STEP_NAME" "$(hms $((now - STEP_T0)))"
    STEP_TIMES+=("$(hms $((now - STEP_T0)))  $STEP_NAME")
  fi
  STEP_NAME=""; STEP_T0=$now
}
log() { end_step; STEP_NAME="$*"; printf '\n[run5 %s] ===== %s\n' "$(date '+%F %T')" "$*"; }
cache_args() {  # sets CACHE_ARGS for the data set named $1
  if [ -n "$CACHE_DIR" ]; then CACHE_ARGS=(--cache-dir "$CACHE_DIR/$RUN_NAME/$1"); else CACHE_ARGS=(); fi
}
best_or_last() {  # dir: best.pt, else (no validation step reached a milestone) models.pt
  if [ -s "$1/best.pt" ]; then echo "$1/best.pt"; return 0; fi
  echo "[run5] $1 wrote no best.pt: its last weights (models.pt) are used" >&2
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
case "$ROUND1_GATE" in latent|geometric) ;; *) echo "ROUND1_GATE must be latent or geometric"; exit 1 ;; esac
case "$GOAL_SUPPORT" in retrieval|none) ;; *) echo "GOAL_SUPPORT must be retrieval or none"; exit 1 ;; esac
[[ "$SIMS" =~ ^[1-9][0-9]*$ ]] || { echo "SIMS must be a positive number"; exit 1; }
[[ "$COLLECT_CHUNK" =~ ^[1-9][0-9]*$ ]] || { echo "COLLECT_CHUNK must be a positive number"; exit 1; }
[[ "$FLY_DEVICE" =~ ^(cpu|cuda(:[0-9]+)?)$ ]] || { echo "FLY_DEVICE must be cpu, cuda or cuda:N"; exit 1; }
case "$FLY_PRECISION" in fp32|fp16) ;; *) echo "FLY_PRECISION must be fp32 or fp16"; exit 1 ;; esac
NEEDS_GPU=0
if [ "$DEVICE" = "cuda" ] || [ "$FLY_DEVICE" != "cpu" ]; then NEEDS_GPU=1; fi
[[ "$SIM_INSTANCE0" =~ ^[0-9]+$ ]] && [ $((SIM_INSTANCE0 + SIMS)) -le 50 ] \
  || { echo "SIM_INSTANCE0 + SIMS must stay within sitl_sim.sh's instances 0..49"; exit 1; }
if [ "$NEEDS_GPU" = "1" ]; then
  command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi not found: no NVIDIA driver"; exit 1; }
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
fi
echo "CPUs: $(nproc); simulators: $SIMS ($SIMULATOR, instances $SIM_INSTANCE0..$((SIM_INSTANCE0 + SIMS - 1))); torch threads per flight: $FLIGHT_THREADS; interpreter: ${REALTIME_ARGS:-defaults}; fast loop: $FLY_DEVICE $FLY_PRECISION; training: $DEVICE; stop-then-snapshot: ${SETTLE_US:-2000000 us (default)}"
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
  # A resumed run goes on with the commit it started on: what was pushed to BRANCH since does not
  # reach its later steps (NEW_COMMIT=1 resumes on BRANCH's head).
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
if ! cmp -s "$REPO/scripts/pilot_sitl.sh" "$RUN_DIR/pilot_sitl.sh"; then
  echo "note: $REPO/scripts/pilot_sitl.sh changed with this pull; this run uses the copy it started with"
fi
S1_CFG="${STAGE1_CONFIG:-$REPO/configs/train_stage1.yaml}"
S2_CFG="${STAGE2_CONFIG:-$REPO/configs/train_stage2.yaml}"
PD_CFG="${PDOWN_CONFIG:-$REPO/configs/train_pdown.yaml}"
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
  # Synthetic validation episodes may reach no milestone (no best.pt): the last weights.
  brain-vpa-train-stage2 --synthetic --tiny --max-steps "$SMOKE_STEPS" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --stage1 "$SMOKE/pdown/models.pt" --out "$SMOKE/stage2" \
    | tee "$SMOKE/stage2.log"
  grep -q "selector goal: the run-time goal of the frozen P_down" "$SMOKE/stage2.log"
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
  echo "[run5] step 0 passed"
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
    print(f"  world {s['scenario']['seed']}: models on {inference.get('device')} "
          f"{inference.get('dtype')}, FP32 flags {inference.get('fp32', '-')}")
    assert where == want, f"the models ran on {where[0]} {where[1]}, not {want[0]} {want[1]}"
    if where == ("cuda", "float32"):  # strict FP32 (E0): TF32 off for matmuls and convolutions
        flags = inference.get("fp32")
        assert flags == {"matmul": "ieee", "conv": "ieee"}, f"TF32 in a CUDA FP32 flight: {flags}"
    print(f"  world {s['scenario']['seed']}: {s['outcome']} in {s['duration_s']:.1f} s; timing "
          f"{'valid' if rt['timing_valid'] else 'INVALID: ' + '; '.join(rt['timing_reasons'])}; "
          f"rtf {t['real_time_factor']}, compute p99 {t['decision_compute_us']['p99_us']} us, "
          f"chunk age p99 {t['chunk_age_us']['p99_us']} us, longest setpoint gap "
          f"{t['command_gap_us']['max_us']} us, hand-overs {t['handover_in_us']}/{t['handover_out_us']} us, "
          f"camera latency p99 {t['camera_latency_us']['p99_us']} us")
    assert s["outcome"] == "success" and not rt["contact"] and not rt["restarted"], s["outcome"]
print(f"simulator smoke ok: the expert flew every smoke world, the models on {want[0]} {want[1]}")
PY
  touch "$DONE/smoke-sim"
fi

collect_share() {  # prefix out k first n [brain-vpa-collect args...]: simulator k's seeds
  # first..first+n-1 in chunks of COLLECT_CHUNK, one after another (a manifest marks a chunk done)
  local prefix=$1 out=$2 k=$3 first=$4 n=$5; shift 5
  local done_n count tag c=0
  for ((done_n = 0; done_n < n; done_n += COLLECT_CHUNK, c++)); do
    count=$((n - done_n)); if [ "$count" -gt "$COLLECT_CHUNK" ]; then count=$COLLECT_CHUNK; fi
    tag="$prefix-$k-$c"
    if [ -e "$out/manifest-$tag.json" ]; then echo "  $tag: already collected"; continue; fi
    echo "  $tag: seeds $((first + done_n))..$((first + done_n + count - 1)) on simulator $((SIM_INSTANCE0 + k)), log $LOGS/collect-$tag.log"
    OMP_NUM_THREADS=$FLIGHT_THREADS MKL_NUM_THREADS=$FLIGHT_THREADS brain-vpa-collect --out "$out" \
      --episodes "$count" --seed-base "$((first + done_n))" --tag "$tag" --threads "$FLIGHT_THREADS" \
      "${PLANT_ARGS[@]}" --sim-instance $((SIM_INSTANCE0 + k)) "${TINY_ARGS[@]}" "$@" \
      > "$LOGS/collect-$tag.log" 2>&1 || { echo "  $tag failed: see $LOGS/collect-$tag.log"; return 1; }
  done
}

collect_round() {  # prefix out seed0 total [brain-vpa-collect args...]: total split between the
  # simulators, each simulator's share in chunks (a resumed run collects again only the chunk it
  # was in: at most COLLECT_CHUNK flights)
  local prefix=$1 out=$2 seed0=$3 total=$4; shift 4
  local per=$(( (total + SIMS - 1) / SIMS )) pids=() k n first fail=0
  for ((k = 0; k < SIMS; k++)); do
    first=$((seed0 + per * k)); n=$((total - per * k))
    if [ "$n" -gt "$per" ]; then n=$per; fi
    if [ "$n" -le 0 ]; then continue; fi
    collect_share "$prefix" "$out" "$k" "$first" "$n" "$@" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ "$fail" -eq 0 ] || { echo "collection failed: see $LOGS/collect-$prefix-*.log"; return 1; }
  echo "  shards in $out: $(find "$out" -maxdepth 1 -name '*.npz' | wc -l)"
  python - "$out" "$prefix" <<'PY'
import json, sys
from pathlib import Path
manifests = sorted(Path(sys.argv[1]).glob(f"manifest-{sys.argv[2]}-*.json"))
outcomes, invalid, written, where = {}, 0, 0, set()
for path in manifests:
    m = json.loads(path.read_text())
    written += len(m["episodes"])
    invalid += int(m.get("timing_invalid", 0))
    for k, v in m["outcomes"].items():
        outcomes[k] = outcomes.get(k, 0) + v
    i = m.get("inference") or {}
    where.add(f"{i.get('device', '?')} {i.get('dtype', '?')} (FP32 {i.get('fp32', '-')})")
print(f"  {sys.argv[2]}: {written} episodes written, outcomes {outcomes}, timing-invalid flights "
      f"{invalid}; models on {', '.join(sorted(where)) or '-'}")
PY
}

train_round() {  # round
  local round=$1
  cache_args dagger
  log "$round: stage 1 ($TRAIN_STEPS steps on $DEVICE)"
  brain-vpa-train-stage1 --config "$S1_CFG" --data "$DATA/dagger" "${CACHE_ARGS[@]}" \
    --out "$RUNS/$round/stage1" --device "$DEVICE" --num-workers "$NUM_WORKERS" \
    --max-steps "$TRAIN_STEPS" --resume auto "${TINY_ARGS[@]}"
  log "$round: P_down ($PDOWN_STEPS steps on $DEVICE)"
  brain-vpa-train-pdown --config "$PD_CFG" --data "$DATA/dagger" "${CACHE_ARGS[@]}" \
    --stage1 "$(best_or_last "$RUNS/$round/stage1")" --out "$RUNS/$round/pdown" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --max-steps "$PDOWN_STEPS" --resume auto "${TINY_ARGS[@]}"
  log "$round: stage 2 on P_down's goal ($TRAIN_STEPS steps on $DEVICE)"
  brain-vpa-train-stage2 --config "$S2_CFG" --data "$DATA/dagger" "${CACHE_ARGS[@]}" \
    --stage1 "$(best_or_last "$RUNS/$round/pdown")" --out "$RUNS/$round/stage2" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --max-steps "$TRAIN_STEPS" --resume auto "${TINY_ARGS[@]}"
  CHECKPOINT=$(best_or_last "$RUNS/$round/stage2")
  if [ ! -s "$RUNS/$round/calibration/calibration.yaml" ]; then
    log "$round: calibration on the held-out set (every episode)"
    cache_args cal
    brain-vpa-calibrate --checkpoint "$CHECKPOINT" --data "$DATA/cal" \
      "${CACHE_ARGS[@]}" --device "$DEVICE" --out "$RUNS/$round/calibration" "${TINY_ARGS[@]}"
    # The oracle route gets its own tau (and theta_0, kappa_stale) from its own flights:
    # start it from this calibration (the files are overwritten, never merged).
    mkdir -p "$RUNS/$round/calibration-oracle"
    cp "$RUNS/$round/calibration"/calibration.yaml "$RUNS/$round/calibration"/calibration.npz \
      "$RUNS/$round/calibration"/summary.json "$RUNS/$round/calibration-oracle/"
  fi
  wake_calibration "$round" calibration projected --goal-support "$GOAL_SUPPORT"
  if [ "$ORACLE" = "1" ]; then wake_calibration "$round" calibration-oracle oracle --goal oracle; fi
}

wake_calibration() {  # round directory route [brain-vpa-calibrate-wake args...]
  local round=$1 dir="$RUNS/$1/$2" route=$3; shift 3
  if python -c 'import json, sys; sys.exit("gate" not in json.load(open(sys.argv[1])))' \
      "$dir/summary.json" 2>/dev/null; then return 0; fi
  log "$round: theta_0, tau and kappa_stale on $WAKE_FLIGHTS held-out flights ($route goals) on $SIMS simulators"
  brain-vpa-calibrate-wake --checkpoint "$(best_or_last "$RUNS/$round/stage2")" --calibration "$dir" \
    --flights "$WAKE_FLIGHTS" --workers "$SIMS" --threads "$FLIGHT_THREADS" "${PLANT_ARGS[@]}" \
    --sim-instance "$SIM_INSTANCE0" "${SETTLE_ARGS[@]}" "${TINY_ARGS[@]}" "$@" \
    > "$LOGS/wake-$round-$route.log"
  grep -E "^(theta_0|tau|kappa_stale) = |^warning" "$LOGS/wake-$round-$route.log" || true
}

evaluate() {  # round policy gate [goal [sustain]]: gate geometric|latent|combined,
  # goal projected|oracle, sustain "" (the calibration's: the per-flight UNCERTAINTY sustain
  # since Milestone 14) or a number of decisions (5: the stack's own, the control arm)
  local round=$1 policy=$2 gate=$3 goal=${4:-projected} sustain=${5:-}
  local name="$policy-$gate" calibration="$RUNS/$1/calibration" what="$gate gate, $goal goals"
  local args=(--gate "$gate" --goal "$goal")
  if [ "$goal" = "oracle" ]; then
    name="$policy-oracle"; calibration="$RUNS/$1/calibration-oracle"
  else
    args+=(--goal-support "$GOAL_SUPPORT")
  fi
  if [ -n "$sustain" ]; then
    name="$name-sustain$sustain"; what="$what, UNCERTAINTY sustain $sustain"
    args+=(--uncertainty-sustain "$sustain")
  fi
  local out="$RUNS/$round/eval-$name"
  if [ -s "$out/report.json" ]; then echo "  $round $name: already evaluated"; return 0; fi
  log "$round: $EVAL_EPISODES-mission evaluation ($policy drives, $what) on $SIMS simulators"
  brain-vpa-eval --policy "$policy" --checkpoint "$(best_or_last "$RUNS/$round/stage2")" \
    --calibration "$calibration" "${args[@]}" --arms A1.surprise \
    --episodes "$EVAL_EPISODES" --workers "$SIMS" --threads "$FLIGHT_THREADS" "${PLANT_ARGS[@]}" \
    --sim-instance "$SIM_INSTANCE0" "${SETTLE_ARGS[@]}" "${TINY_ARGS[@]}" --out "$out"
}

gate_flag() {  # the collection's gate while the learner drives (brain-vpa-collect)
  case "$1" in latent) echo --no-bootstrap ;; geometric) echo --bootstrap ;;
    *) echo "unknown gate '$1' (latent or geometric)" >&2; return 1 ;; esac
}

# Run 5 trains on Gazebo's frames (renderer 3) only: shards of any other renderer are refused.
for dir in "$DATA/dagger" "$DATA/cal"; do
  python - "$dir" <<'PY'
import sys
from pathlib import Path
from brain_vpa.embodiments.rendering import GAZEBO_RENDERER
from brain_vpa.training.data import dataset_renderer
found = dataset_renderer(sorted(Path(sys.argv[1]).glob("*.npz")))
if found not in (None, GAZEBO_RENDERER):
    sys.exit(f"{sys.argv[1]} holds renderer-{found} shards, not Gazebo's (renderer {GAZEBO_RENDERER}): "
             "start this run in a new RUN_NAME (or move those shards away)")
PY
done

log "round 0: collection on $SIMS simulators (expert drives, tiny random learner)"
collect_round it0 "$DATA/dagger" 0 "$EPISODES" --tiny
collect_round cal "$DATA/cal" 500000 "$CAL_EPISODES" --tiny
train_round it0
evaluate it0 learner latent
evaluate it0 learner geometric
evaluate it0 learner combined
if [ "$ORACLE" = "1" ]; then evaluate it0 learner latent oracle; fi
evaluate it0 expert geometric
if [ "$EXPERT_GATES" = "1" ]; then
  evaluate it0 expert latent
  evaluate it0 expert combined
  if [ "$ORACLE" = "1" ]; then evaluate it0 expert latent oracle; fi
fi
if [ "$SUSTAIN_CONTROL" = "1" ]; then
  evaluate it0 learner geometric projected 5
  evaluate it0 expert geometric projected 5
fi

log "DAgger round 1: collection on $SIMS simulators (learner drives, expert labels)"
collect_round it1 "$DATA/dagger" 100000 "$EPISODES" \
  --beta 0 "$(gate_flag "$ROUND1_GATE")" --checkpoint "$(best_or_last "$RUNS/it0/stage2")" \
  --calibration "$RUNS/it0/calibration"
train_round it1
evaluate it1 learner latent
evaluate it1 learner geometric
evaluate it1 learner combined
if [ "$ORACLE" = "1" ]; then evaluate it1 learner latent oracle; fi
if [ "$EXPERT_GATES" = "1" ]; then
  evaluate it1 expert geometric
  evaluate it1 expert latent
  evaluate it1 expert combined
  if [ "$ORACLE" = "1" ]; then evaluate it1 expert latent oracle; fi
fi
if [ "$SUSTAIN_CONTROL" = "1" ]; then evaluate it1 learner geometric projected 5; fi

log "summary"
python - "$RUNS" "$DATA" <<'PY'
import json, re, sys
from pathlib import Path
from brain_vpa.eval.report import inference_text
runs, data = Path(sys.argv[1]), Path(sys.argv[2])


def outcomes(report):
    return {e["seed"]: e["success"] for e in report["episodes"] if e["arm"] == "A1.surprise"}


def num(value, spec=".4g"):
    return "-" if value is None or value != value else format(value, spec)


for path in sorted(runs.glob("it*/eval-*/report.json")):
    report = json.loads(path.read_text())
    arm = report["arms"]["A1.surprise"]
    s = arm["success"]
    policy = path.parent.name.split("-")[1]
    base = path.parent.parent / f"eval-{policy}-geometric" / "report.json"
    paired = ""
    if path.parent != base.parent and base.is_file():
        a, b = outcomes(report), outcomes(json.loads(base.read_text()))
        if a.keys() == b.keys():
            won = sum(a[k] and not b[k] for k in a)
            lost = sum(b[k] and not a[k] for k in a)
            paired = f" (+{won}/-{lost} on the same worlds against {policy}-geometric)"
    rest = ", ".join(f"{m} {arm[m]['k']}" for m in ("collision", "timeout", "terminal"))
    kinds = arm.get("interrupts_by_kind", {})
    alarms = arm.get("alarms", {})
    wakes = alarms.get("gate", {}).get("rate")
    hard = alarms.get("hard:UNCERTAINTY", {}).get("rate")
    goals = arm.get("goals", {})
    name = f"{path.parent.parent.name}/{path.parent.name}"
    print(f"{name:26s} success {s['k']}/{arm['n']} = {s['rate']:.1%} "
          f"(95% CI {s['lower']:.1%}-{s['upper']:.1%}){paired}; {rest}; interrupts/mission "
          + (", ".join(f"{k} {v:.2f}" for k, v in kinds.items() if v) or "none")
          + (f"; flights woken by the gate {wakes:.0%}, by hard UNCERTAINTY {hard:.0%}"
             if wakes is not None and hard is not None else "")
          + (f"; goals {goals['composed']}, fallback {goals['retrieved']}, gate firings "
             f"{goals['gate_firings']}, false passes {goals['false_passes']}"
             if goals.get("composed") else "")
          + (f"; pose arrivals {goals['pose_arrivals']}, firing delay median "
             f"{num(goals['firing_delay_ms']['median'], '.0f')} ms"
             if "pose_arrivals" in goals else "")
          + f"; {report.get('execution', {}).get('wall_s', '?')} s")
    rt = arm.get("real_time")
    if rt:
        print(f"{'':26s} real time: {rt['timing_invalid']} of {rt['flights']} flights timing-invalid "
              f"({', '.join(f'{k} {v}' for k, v in rt['invalid_by_reason'].items()) or 'none'}); "
              f"contacts {rt['contacts']}, restarts {rt['restarts']}; median over flights: "
              f"decision compute p99 {num(rt['decision_compute_p99_ms']['median'], '.1f')} ms, "
              f"chunk age p99 {num(rt['chunk_age_p99_ms']['median'], '.1f')} ms, camera latency "
              f"p99 {num(rt['camera_latency_p99_ms']['median'], '.1f')} ms; longest setpoint gap "
              f"{num(rt['command_gap_max_ms']['max'], '.1f')} ms; real-time factor "
              f"{num(rt['real_time_factor']['min'], '.3f')}-{num(rt['real_time_factor']['max'], '.3f')}; "
              f"late chunks {num(rt['late_chunk_share'], '.2%')}")
        print(f"{'':26s} models: {inference_text(rt.get('inference'))}")


rounds = {}  # a round's collection: its chunks' manifests (tags prefix-simulator-chunk)
for path in sorted(data.glob("*/manifest-*.json")):
    m = json.loads(path.read_text())
    rounds.setdefault(f"{path.parent.name}/{re.sub(r'(-[0-9]+)+$', '', m['tag'])}", []).append(m)
for name, ms in rounds.items():
    outcomes, where, gpu = {}, set(), []
    for m in ms:
        for k, v in m["outcomes"].items():
            outcomes[k] = outcomes.get(k, 0) + v
        i = m.get("inference") or {}
        where.add(f"{i.get('device', '-')} {i.get('dtype', '')} (FP32 {i.get('fp32', '-')})")
        if i.get("max_allocated_mb") is not None:
            gpu.append(float(i["max_allocated_mb"]))
    print(f"collection {name}: {sum(len(m['episodes']) for m in ms)} episodes in {len(ms)} "
          f"processes, outcomes {outcomes}, timing-invalid "
          f"{sum(int(m.get('timing_invalid', 0)) for m in ms)}; models on "
          f"{', '.join(sorted(where))}" + (f", GPU memory at most {max(gpu):.1f} MB" if gpu else ""))


for path in sorted(runs.glob("it*/calibration*/summary.json")):
    summary = json.loads(path.read_text())
    name = f"{path.parent.parent.name}/{path.parent.name}"
    wake, gate, stale = summary.get("wake"), summary.get("gate"), summary.get("stale")
    support, sustain = summary.get("support"), summary.get("uncertainty")
    if sustain:
        clamped = sustain.get("clamped_sustain", sustain["conformal_sustain"])
        print(f"{name}: per-flight UNCERTAINTY sustain {num(sustain['conformal_sustain'], 'd')} "
              f"decisions (level {num(sustain['level'], '.3f')}), {num(clamped, 'd')} within "
              f"{sustain.get('sustain_bounds', '-')} "
              f"({'written' if sustain['applied'] else 'reported only'}); the stack's "
              f"{sustain['sustain']} alarms {sustain['episodes_alarmed_at_sustain']} of "
              f"{sustain['episodes']} held-out episodes")
    if support:
        print(f"{name}: P_down support scale {num(support['scale'])}, fallback "
              f"{support['fallback']:.1%} of held-out goals (level {num(support['level'], '.3f')})")
    if wake:
        print(f"{name}: theta_0 = {num(wake['theta0'], '.4f')} (level {num(wake['level'], '.3f')}; "
              f"{num(wake['theta0_before'], 'g')} woke {wake['flights_waking_before']} of "
              f"{wake['flights']} held-out flights)")
        flown = (wake.get("execution") or {}).get("flights_inference")
        if flown:
            print(f"{name}: wake flights' models: {inference_text(flown)}")
    if gate:
        print(f"{name}: tau = {num(gate['tau'])} on the {gate['route']} route (false-pass level "
              f"{num(gate['segment_level'], '.3f')} per milestone segment, {gate['segment_k']} of "
              f"{gate['segments']}, debounce {gate['n_dw']}; {num(gate['level'], '.3f')} per "
              f"decision, {num(gate['decision_pass_rate'], '.4f')} pass at tau); arrival power "
              f"(pose test, yaw within {num(gate.get('arrival_yaw_deg'), '.0f')} deg) "
              f"{num(gate['arrival_power'], '.3f')} per decision, "
              f"{num(gate['segment_arrival_power'], '.3f')} per segment; replay tau "
              f"{num(gate['tau_before'])}" + (f"; {'; '.join(gate['warnings'])}" if gate['warnings'] else ""))
    if stale:
        print(f"{name}: kappa_stale = {num(stale['kappa_stale'])} (was {num(stale['kappa_stale_before'])}: "
              f"refused {stale['refused_before']} of {stale['packets']} judged packets, now "
              f"{stale['refused_after']}; written: {'yes' if stale['written'] else 'no'})"
              + (f"; {'; '.join(stale['warnings'])}" if stale['warnings'] else ""))
PY
end_step
echo "[run5] wall time per step:"
printf '  %s\n' "${STEP_TIMES[@]}"
echo "[run5] total $(hms $(( $(date +%s) - PILOT_T0 ))) since this start"
echo "[run5] starts (time, commit): $(paste -sd ';' "$RUN_DIR/commits" | sed 's/;/; /g')"
echo "[run5] RUN 5 COMPLETE. Reports: $RUNS/*/eval-*/report.md  Logs: $LOG_FILE"
