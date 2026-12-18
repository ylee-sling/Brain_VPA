#!/usr/bin/env bash
# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
#
# Brain-VPA one-day pilot on a GPU box: DAgger round 0 (expert drives) and round 1 (learner
# drives, expert labels), each trained, calibrated and evaluated on 50 paired test worlds.
#
# Every setting below can be overridden from the environment. First launch (the clone is made
# here, the script then copies itself to $WORK_DIR/pilot.sh and runs that copy, so pulling the
# repository never changes a running script):
#
#   mkdir -p ~/brain-vpa-pilot && git clone https://github.com/ylee-sling/Brain_VPA.git \
#     ~/brain-vpa-pilot/Brain_VPA
#   tmux new-session -d -s brain-vpa-pilot \
#     "CACHE_DIR=/mnt/nvme/brain-vpa-cache bash ~/brain-vpa-pilot/Brain_VPA/scripts/pilot.sh; exec bash"
#
# Rerunning resumes: finished steps are skipped (markers in $WORK_DIR/.done, reports present).
# Milestone 12: the calibration set is 2 x 50 episodes and is read whole; theta_0 of the LC-NE
# gate is calibrated on 50 held-out flights (brain-vpa-calibrate-wake); evaluations fly in
# $EVAL_WORKERS processes; every step logs its wall time. SETTLE_US=2000000 turns on the
# stop-then-snapshot at L3 in the wake calibration and every evaluation (off by default).

: "${WORK_DIR:=$HOME/brain-vpa-pilot}"   # clone, venv, data, runs and logs live here
: "${CACHE_DIR:=}"                       # local NVMe for the memory-mapped cache ("" = inside the data dirs)
: "${NUM_WORKERS:=8}"                    # data-loader workers per training run
: "${LOG_FILE:=$WORK_DIR/logs/pilot.log}"
: "${REPO_URL:=https://github.com/ylee-sling/Brain_VPA.git}"
: "${DEVICE:=cuda}"
: "${TRAIN_STEPS:=20000}"                # per stage, per round
: "${COLLECT_PROCS:=8}"                  # parallel collection processes (about one per vCPU)
: "${EPISODES_PER_PROC:=50}"             # 8 x 50 = 400 episodes (about 150k frames) per round
: "${CAL_PROCS:=2}"                      # held-out calibration set: CAL_PROCS x CAL_EPISODES
: "${CAL_EPISODES:=50}"                  # 2 x 50 = 100: 50 form the NOVEL bank, 50 calibrate
: "${WAKE_FLIGHTS:=50}"                  # held-out flights that calibrate theta_0 (Eq. 27)
: "${EVAL_EPISODES:=50}"                 # paired test missions per evaluation
: "${EVAL_WORKERS:=$(nproc)}"            # processes per evaluation (one torch thread each)
: "${SETTLE_US:=}"                       # "" = off; e.g. 2000000 for the stop-then-snapshot
: "${SMOKE_STEPS:=200}"                  # step-0 smoke run length
: "${SMOKE_TOL:=0.01}"                   # max relative CPU-vs-GPU difference of the first loss
: "${RUN_TESTS:=1}"                      # 1: run the test suite on the box before the smoke test
: "${MIN_FREE_GB:=40}"                   # free disk required under CACHE_DIR (or WORK_DIR)
: "${PYTHON:=}"                          # "" = first of python3.13/3.12/3.11/python3 that is >= 3.11
: "${TORCH_INDEX_URL:=}"                 # "" = PyPI's default CUDA build; else the pytorch.org index
: "${STAGE1_CONFIG:=}"                   # "" = configs/train_stage1.yaml of the clone
: "${STAGE2_CONFIG:=}"                   # "" = configs/train_stage2.yaml of the clone
: "${ROUND1_GATE:=geometric}"            # milestone gate while the learner collects round 1

set -Eeuo pipefail
mkdir -p "$WORK_DIR"
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
if [ "$SELF" != "$(readlink -f "$WORK_DIR/pilot.sh" 2>/dev/null || true)" ]; then
  cp "$SELF" "$WORK_DIR/pilot.sh"
  exec bash "$WORK_DIR/pilot.sh" "$@"
fi
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1
trap 'echo "[pilot] FAILED at line $LINENO (exit $?). Log: $LOG_FILE. Fix, then rerun: bash $WORK_DIR/pilot.sh"' ERR

REPO="$WORK_DIR/Brain_VPA"; VENV="$WORK_DIR/.venv"; DATA="$WORK_DIR/data"; RUNS="$WORK_DIR/runs"
DONE="$WORK_DIR/.done"; LOGS="$WORK_DIR/logs"
mkdir -p "$DATA" "$RUNS" "$DONE" "$LOGS"
SETTLE_ARGS=()
if [ -n "$SETTLE_US" ]; then SETTLE_ARGS=(--settle-us "$SETTLE_US"); fi

# Each step logs its start; the next log line (or the end) logs how long it took.
PILOT_T0=$(date +%s); STEP_NAME=""; STEP_T0=$PILOT_T0; STEP_TIMES=()
hms() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
end_step() {
  local now; now=$(date +%s)
  if [ -n "$STEP_NAME" ]; then
    printf '[pilot] %s took %s\n' "$STEP_NAME" "$(hms $((now - STEP_T0)))"
    STEP_TIMES+=("$(hms $((now - STEP_T0)))  $STEP_NAME")
  fi
  STEP_NAME=""; STEP_T0=$now
}
log() { end_step; STEP_NAME="$*"; printf '\n[pilot %s] ===== %s\n' "$(date '+%F %T')" "$*"; }
cache_args() {  # sets CACHE_ARGS for the data set named $1
  if [ -n "$CACHE_DIR" ]; then CACHE_ARGS=(--cache-dir "$CACHE_DIR/$1"); else CACHE_ARGS=(); fi
}

log "preflight"
if [ "$DEVICE" = "cuda" ]; then
  command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi not found: no NVIDIA driver"; exit 1; }
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
fi
echo "CPUs: $(nproc); evaluation workers: $EVAL_WORKERS; stop-then-snapshot: ${SETTLE_US:-off}"
PY=""
for c in ${PYTHON:-python3.13 python3.12 python3.11 python3}; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    PY="$c"; break
  fi
done
[ -n "$PY" ] || { echo "need Python >= 3.11 (e.g. sudo apt-get install -y python3.11 python3.11-venv) and set PYTHON"; exit 1; }
echo "python: $PY ($("$PY" --version))"
case "$ROUND1_GATE" in latent|geometric) ;; *) echo "ROUND1_GATE must be latent or geometric"; exit 1 ;; esac
DISK_DIR="${CACHE_DIR:-$WORK_DIR}"; mkdir -p "$DISK_DIR"
FREE_GB=$(( $(df -Pk "$DISK_DIR" | awk 'NR==2 {print $4}') / 1024 / 1024 ))
echo "free disk under $DISK_DIR: ${FREE_GB} GB"
[ "$FREE_GB" -ge "$MIN_FREE_GB" ] || { echo "need at least $MIN_FREE_GB GB free under $DISK_DIR"; exit 1; }

log "repository"
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" fetch origin
  git -C "$REPO" checkout main
  git -C "$REPO" pull --ff-only origin main
else
  git clone "$REPO_URL" "$REPO"
fi
git -C "$REPO" log -1 --format='commit %h %s'
if ! cmp -s "$REPO/scripts/pilot.sh" "$WORK_DIR/pilot.sh"; then
  echo "note: $REPO/scripts/pilot.sh changed with this pull; this run uses the copy it started with"
fi
S1_CFG="${STAGE1_CONFIG:-$REPO/configs/train_stage1.yaml}"
S2_CFG="${STAGE2_CONFIG:-$REPO/configs/train_stage2.yaml}"

log "python environment"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV" || { echo "venv failed: install the venv package of $PY (e.g. python3.11-venv)"; exit 1; }
fi
export PATH="$VENV/bin:$PATH"
python -m pip install --upgrade pip
if ! python -c 'import torch' 2>/dev/null; then
  python -m pip install torch ${TORCH_INDEX_URL:+--index-url "$TORCH_INDEX_URL"}
fi
python -m pip install -e "$REPO[dev]"
if [ "$DEVICE" = "cuda" ]; then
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
  log "step 0: smoke test on $DEVICE (aborts the pilot on any failure)"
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
  brain-vpa-train-stage2 --synthetic --tiny --max-steps "$SMOKE_STEPS" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --stage1 "$SMOKE/stage1/best.pt" --out "$SMOKE/stage2"
  brain-vpa-calibrate --synthetic --tiny --checkpoint "$SMOKE/stage2/best.pt" --device "$DEVICE" \
    --out "$SMOKE/calibration"
  test -s "$SMOKE/calibration/calibration.yaml" && test -s "$SMOKE/calibration/calibration.npz"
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
  touch "$DONE/smoke"
  echo "[pilot] step 0 passed"
fi

collect_round() {  # prefix out seed0 procs episodes [brain-vpa-collect args...]
  local prefix=$1 out=$2 seed0=$3 procs=$4 episodes=$5; shift 5
  local pids=() k tag fail=0
  for ((k = 0; k < procs; k++)); do
    tag="$prefix-$k"
    if [ -e "$out/manifest-$tag.json" ]; then echo "  $tag: already collected"; continue; fi
    echo "  $tag: seeds $((seed0 + episodes * k))..$((seed0 + episodes * (k + 1) - 1)), log $LOGS/collect-$tag.log"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 brain-vpa-collect --out "$out" --episodes "$episodes" \
      --seed-base $((seed0 + episodes * k)) --tag "$tag" "$@" > "$LOGS/collect-$tag.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ "$fail" -eq 0 ] || { echo "collection failed: see $LOGS/collect-$prefix-*.log"; return 1; }
  ls "$out"/*.npz | wc -l | xargs echo "  shards in $out:"
}

train_round() {  # round
  local round=$1
  cache_args dagger
  log "$round: stage 1 ($TRAIN_STEPS steps on $DEVICE)"
  brain-vpa-train-stage1 --config "$S1_CFG" --data "$DATA/dagger" "${CACHE_ARGS[@]}" \
    --out "$RUNS/$round/stage1" --device "$DEVICE" --num-workers "$NUM_WORKERS" \
    --max-steps "$TRAIN_STEPS" --resume auto
  log "$round: stage 2 ($TRAIN_STEPS steps on $DEVICE)"
  brain-vpa-train-stage2 --config "$S2_CFG" --data "$DATA/dagger" "${CACHE_ARGS[@]}" \
    --stage1 "$RUNS/$round/stage1/best.pt" --out "$RUNS/$round/stage2" --device "$DEVICE" \
    --num-workers "$NUM_WORKERS" --max-steps "$TRAIN_STEPS" --resume auto
  if [ ! -s "$RUNS/$round/calibration/calibration.yaml" ]; then
    log "$round: calibration on the held-out set (every episode)"
    cache_args cal
    brain-vpa-calibrate --checkpoint "$RUNS/$round/stage2/best.pt" --data "$DATA/cal" \
      "${CACHE_ARGS[@]}" --device "$DEVICE" --out "$RUNS/$round/calibration"
  fi
  # The synthetic renderer draws one identical frame whenever no obstacle is in view, so the
  # conformal tau can be 0; brain-vpa-calibrate then leaves it out (the gate uses tau*).
  python - "$RUNS/$round/calibration" <<'PY'
import sys
from pathlib import Path
import yaml
data = yaml.safe_load((Path(sys.argv[1]) / "calibration.yaml").read_text())
tau = data.get("fast", {}).get("gate_threshold")
print(f"conformal gate threshold tau = {tau}" if tau is not None else
      "WARNING: no conformal tau (held-out frames identical to their milestone's view); the gate uses tau*")
PY
  if ! python -c 'import json, sys; sys.exit("wake" not in json.load(open(sys.argv[1])))' \
      "$RUNS/$round/calibration/summary.json" 2>/dev/null; then
    log "$round: theta_0 of the LC-NE gate on $WAKE_FLIGHTS held-out flights"
    brain-vpa-calibrate-wake --checkpoint "$RUNS/$round/stage2/best.pt" \
      --calibration "$RUNS/$round/calibration" --flights "$WAKE_FLIGHTS" \
      --workers "$EVAL_WORKERS" "${SETTLE_ARGS[@]}" > "$LOGS/wake-$round.log"
    tail -n 1 "$LOGS/wake-$round.log"
  fi
}

gate_flag() {  # latent: the calibrated latent gate; geometric: waypoint within 0.5 m (--bootstrap)
  case "$1" in latent) echo --no-bootstrap ;; geometric) echo --bootstrap ;;
    *) echo "unknown gate '$1' (latent or geometric)" >&2; return 1 ;; esac
}

evaluate() {  # round policy gate
  local round=$1 policy=$2 gate=$3 out="$RUNS/$1/eval-$2-$3" flag
  flag=$(gate_flag "$gate")
  if [ -s "$out/report.json" ]; then echo "  $round $policy $gate: already evaluated"; return 0; fi
  log "$round: $EVAL_EPISODES-mission evaluation ($policy drives, $gate milestone gate)"
  brain-vpa-eval --policy "$policy" --checkpoint "$RUNS/$round/stage2/best.pt" \
    --calibration "$RUNS/$round/calibration" "$flag" --arms A1.surprise \
    --episodes "$EVAL_EPISODES" --workers "$EVAL_WORKERS" "${SETTLE_ARGS[@]}" --out "$out"
}

log "round 0: collection (expert drives, tiny random learner)"
collect_round it0 "$DATA/dagger" 0 "$COLLECT_PROCS" "$EPISODES_PER_PROC" --tiny
collect_round cal "$DATA/cal" 500000 "$CAL_PROCS" "$CAL_EPISODES" --tiny
train_round it0
evaluate it0 learner latent
evaluate it0 learner geometric
evaluate it0 expert geometric

log "DAgger round 1: collection (learner drives, expert labels)"
collect_round it1 "$DATA/dagger" 100000 "$COLLECT_PROCS" "$EPISODES_PER_PROC" \
  --beta 0 "$(gate_flag "$ROUND1_GATE")" --checkpoint "$RUNS/it0/stage2/best.pt" \
  --calibration "$RUNS/it0/calibration"
train_round it1
evaluate it1 learner latent
evaluate it1 learner geometric

log "summary"
python - "$RUNS" <<'PY'
import json, sys
from pathlib import Path
runs = Path(sys.argv[1])
for path in sorted(runs.glob("it*/eval-*/report.json")):
    report = json.loads(path.read_text())
    arm = report["arms"]["A1.surprise"]
    s = arm["success"]
    rest = ", ".join(f"{m} {arm[m]['k']}" for m in ("collision", "timeout", "terminal"))
    kinds = arm.get("interrupts_by_kind", {})
    alarms = arm.get("alarms", {})
    wakes = alarms.get("gate", {}).get("rate")
    hard = alarms.get("hard:UNCERTAINTY", {}).get("rate")
    name = f"{path.parent.parent.name}/{path.parent.name}"
    print(f"{name:26s} success {s['k']}/{arm['n']} = {s['rate']:.1%} "
          f"(95% CI {s['lower']:.1%}-{s['upper']:.1%}); {rest}; interrupts/mission "
          + (", ".join(f"{k} {v:.2f}" for k, v in kinds.items() if v) or "none")
          + (f"; flights woken by the gate {wakes:.0%}, by hard UNCERTAINTY {hard:.0%}"
             if wakes is not None and hard is not None else "")
          + f"; {report.get('execution', {}).get('wall_s', '?')} s")
for path in sorted(runs.glob("it*/calibration/summary.json")):
    wake = json.loads(path.read_text()).get("wake")
    if wake:
        print(f"{path.parent.parent.name}: theta_0 = {wake['theta0']:.4f} (level {wake['level']:.3f}; "
              f"{wake['theta0_before']:g} woke {wake['flights_waking_before']} of {wake['flights']} "
              "held-out flights)")
PY
end_step
echo "[pilot] wall time per step:"
printf '  %s\n' "${STEP_TIMES[@]}"
echo "[pilot] total $(hms $(( $(date +%s) - PILOT_T0 )))"
echo "[pilot] PILOT COMPLETE. Reports: $RUNS/*/eval-*/report.md  Logs: $LOG_FILE"
