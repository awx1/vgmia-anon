#!/usr/bin/env bash
# Phase A launcher: ε ∈ {1, 8, 16}, in that order.
#
# Sequential by design — only one fine-tune at a time on the A100. Each
# fine-tune is followed by its per-run validator. If any fine-tune OR
# validator fails, the launcher halts and does NOT start the next ε.
# This implements the "Phase A gated" behaviour from
# docs/p5_specification.md §1.1.
#
# Prerequisites (run once on the instance before this script):
#   1. python scripts/p5_opacus_patch.py --apply
#   2. python scripts/p5_verify_embedding_patch.py   (4.5a gate)
#   3. python scripts/p5_verify_bmm_noise.py          (4.5b gate)
# Both gates must print verdict=PASS. The launcher does NOT re-run the
# gates (they're slow and idempotent); it just confirms the patch is
# present and bails otherwise.
#
# Usage (on instance 2, repo root, venv activated):
#
#   bash scripts/p5_phase_a_launch.sh
#
# The script SELF-DETACHES. The first invocation re-execs itself via
# `setsid nohup` so the sweep survives the caller exiting (MCP
# run_command shell, SSH session, etc.). The detached child writes to
# artifacts/p5_calibration/launcher.log; the original bash returns
# immediately after printing the launcher PID and log path. Set
# `P5_NO_DETACH=1` to opt out (e.g., for foreground debugging).
#
# Logs: artifacts/p5_calibration/launcher.log (top-level)
#       artifacts/p5_calibration/eps{N}/{finetune,validate}.log (per ε)
# Status: reports/p5_phase_a_progress.md (rewritten as runs complete;
# auto-pushed to the current branch after every ε completes)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# ---- Self-detach guard ----
# First invocation: re-exec under setsid+nohup, redirected, in the
# background, then exit. Detached child sees P5_DETACHED=1 and falls
# through to the actual sweep logic.
LAUNCHER_LOG="${REPO_ROOT}/artifacts/p5_calibration/launcher.log"
mkdir -p "$(dirname "${LAUNCHER_LOG}")"
if [[ "${P5_DETACHED:-0}" != "1" && "${P5_NO_DETACH:-0}" != "1" ]]; then
    P5_DETACHED=1 setsid nohup bash "${BASH_SOURCE[0]}" "$@" \
        > "${LAUNCHER_LOG}" 2>&1 < /dev/null &
    detached_pid=$!
    disown 2>/dev/null || true
    detached_pgid="$(ps -o pgid= -p "${detached_pid}" 2>/dev/null | tr -d ' ' || echo unknown)"
    echo "[detach] launcher pid=${detached_pid} pgid=${detached_pgid}"
    echo "[detach] log:   ${LAUNCHER_LOG}"
    echo "[detach] tail:  tail -f ${LAUNCHER_LOG}"
    echo "[detach] kill:  kill -- -${detached_pgid}   # whole group"
    exit 0
fi
# Past this point, P5_DETACHED=1 (or P5_NO_DETACH=1) — actual work runs.

# ---- Activate the python environment ----
# A non-interactive bash spawned by setsid+nohup does NOT source .bashrc
# or any default venv. We must activate the project venv ourselves so
# `python` resolves to the one with opacus, transformers, etc. installed.
# Override the path via P5_VENV if needed; the default targets instance 2.
PY_VENV="${P5_VENV:-/ephemeral/venv}"
if [[ -f "${PY_VENV}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${PY_VENV}/bin/activate"
    echo "[venv] activated ${PY_VENV} (python: $(which python))"
else
    echo "[venv] WARNING: ${PY_VENV}/bin/activate missing; using system python"
fi

CALIB_DIR="artifacts/p5_calibration"
PROGRESS="reports/p5_phase_a_progress.md"
mkdir -p "${CALIB_DIR}" reports

# ---- Pre-flight: patch must be applied ----
echo "[preflight] checking opacus patch state"
patch_state="$(python scripts/p5_opacus_patch.py --status 2>&1)"
echo "${patch_state}"
if echo "${patch_state}" | grep -qE 'UNPATCHED|UNKNOWN'; then
    echo "[preflight] FAIL: opacus is not fully patched. Run:"
    echo "    python scripts/p5_opacus_patch.py --apply"
    echo "    python scripts/p5_verify_embedding_patch.py"
    echo "    python scripts/p5_verify_bmm_noise.py"
    exit 2
fi

# Phase A target ε's. Order matters: anchor ε=1 first (smallest signal,
# fastest signal of pipeline failure), then ε=8 (middle), then ε=16
# (high-signal sanity). Override via env var `P5_EPSILONS_OVERRIDE`
# (space-separated) to run a subset, e.g. for a single-point tiebreaker
# before committing to the full sweep:
#   P5_EPSILONS_OVERRIDE="8" bash scripts/p5_phase_a_launch.sh
EPSILONS=(1 8 16)
if [[ -n "${P5_EPSILONS_OVERRIDE:-}" ]]; then
    # shellcheck disable=SC2206
    EPSILONS=( ${P5_EPSILONS_OVERRIDE} )
    echo "[config] EPSILONS overridden via P5_EPSILONS_OVERRIDE: ${EPSILONS[*]}"
fi

# Production config (validated 2026-04-30). See
# docs/p5_specification.md §2 step 3.
LOGICAL_BATCH=8
PHYSICAL_BATCH=2
SEQ_LEN=1024
N_CANARY=200
N_CONTROL=200
N_DISTRACTOR=491
EPOCHS=1
LR=5e-5
# DP accountant N: the *calibration* corpus size, NOT VG's production N.
# Without this override, --n-base-dataset defaults to VG's pretraining N
# (~88M docs) and PLD bisection at sample_rate ≈ 8/88M ≈ 9e-8 hangs
# (>5 min per eps_at() call, 64 iters → unusable). At sample_rate
# 8/691 ≈ 1.2% PLD converges fast.
N_BASE_DATASET=$((N_CANARY + N_DISTRACTOR))

echo "# P5 Phase A progress" > "${PROGRESS}"
echo "" >> "${PROGRESS}"
echo "Started: $(date -Iseconds)" >> "${PROGRESS}"
echo "Order: ε ∈ {${EPSILONS[*]}}" >> "${PROGRESS}"
echo "Config: logical=${LOGICAL_BATCH} physical=${PHYSICAL_BATCH} seq=${SEQ_LEN} autocast=bf16" >> "${PROGRESS}"
echo "" >> "${PROGRESS}"
echo "| ε | finetune | validator | wall (s) | status |" >> "${PROGRESS}"
echo "|---:|:---------|:----------|---------:|:-------|" >> "${PROGRESS}"

# Push progress + small artifacts to the current branch so the local
# clone can `git pull` and inspect mid-sweep. Tolerates failures (a
# transient push error doesn't halt the sweep; subsequent iterations
# retry by virtue of accumulated unpushed commits being included next
# round). Skips logs >256 KB to keep the branch small.
_push_progress() {
    local eps="$1"
    local verdict_token="$2"
    local branch
    branch="$(git symbolic-ref --short HEAD 2>/dev/null || echo HEAD)"
    local files=("${PROGRESS}")
    for f in \
        "${CALIB_DIR}/eps${eps}/validation.json" \
        "${CALIB_DIR}/eps${eps}/results.json" \
        "${CALIB_DIR}/eps${eps}/finetune.log" \
        "${CALIB_DIR}/eps${eps}/validate.log"; do
        if [[ -f "${f}" ]]; then
            local sz
            sz=$(stat -c %s "${f}" 2>/dev/null || echo 0)
            if (( sz <= 262144 )); then files+=("${f}"); fi
        fi
    done
    git add "${files[@]}" 2>/dev/null || true
    if git diff --cached --quiet 2>/dev/null; then
        echo "[push] no staged changes for eps=${eps}"
        return 0
    fi
    if ! git commit -m "P5 Phase A: eps=${eps} ${verdict_token}" 2>&1 | tail -2; then
        echo "[push] commit failed (continuing)"
        return 0
    fi
    git push origin "${branch}" 2>&1 | tail -3 || \
        echo "[push] push failed (will retry next iteration)"
}

for eps in "${EPSILONS[@]}"; do
    eps_dir="${CALIB_DIR}/eps${eps}"
    mkdir -p "${eps_dir}"
    ft_log="${eps_dir}/finetune.log"
    val_log="${eps_dir}/validate.log"

    echo ""
    echo "====================================================="
    echo "[$(date -Iseconds)] ε=${eps}: starting fine-tune"
    echo "====================================================="
    t_start=$(date +%s)

    set +e
    python -m vgmia.canary.finetune \
        --target-eps "${eps}" \
        --canary-dir artifacts/p5_canary \
        --out-dir "${CALIB_DIR}" \
        --batch-size "${LOGICAL_BATCH}" \
        --physical-batch-size "${PHYSICAL_BATCH}" \
        --seq-len "${SEQ_LEN}" \
        --n-canary "${N_CANARY}" \
        --n-control "${N_CONTROL}" \
        --n-distractor "${N_DISTRACTOR}" \
        --n-base-dataset "${N_BASE_DATASET}" \
        --epochs "${EPOCHS}" \
        --learning-rate "${LR}" \
        --autocast-bf16 \
        2>&1 | tee "${ft_log}"
    ft_rc=${PIPESTATUS[0]}
    set -e

    t_ft=$(($(date +%s) - t_start))

    if [[ ${ft_rc} -ne 0 ]]; then
        echo "[$(date -Iseconds)] ε=${eps}: FINE-TUNE FAILED (rc=${ft_rc}) — halting Phase A"
        echo "| ${eps} | FAIL (rc=${ft_rc}) | — | ${t_ft} | HALT |" >> "${PROGRESS}"
        echo "" >> "${PROGRESS}"
        echo "Halted at $(date -Iseconds): see ${ft_log}" >> "${PROGRESS}"
        _push_progress "${eps}" "HALT_finetune_rc${ft_rc}"
        exit 1
    fi

    echo "[$(date -Iseconds)] ε=${eps}: fine-tune OK (${t_ft}s); running validator"
    set +e
    python -m vgmia.canary.validate_finetune \
        --eps-dir "${eps_dir}" \
        2>&1 | tee "${val_log}"
    val_rc=${PIPESTATUS[0]}
    set -e

    t_total=$(($(date +%s) - t_start))

    if [[ ${val_rc} -ne 0 ]]; then
        echo "[$(date -Iseconds)] ε=${eps}: VALIDATOR FAILED (rc=${val_rc}) — halting Phase A"
        echo "| ${eps} | OK | FAIL (rc=${val_rc}) | ${t_total} | HALT |" >> "${PROGRESS}"
        echo "" >> "${PROGRESS}"
        echo "Halted at $(date -Iseconds): see ${val_log} and ${eps_dir}/validation.json" >> "${PROGRESS}"
        _push_progress "${eps}" "HALT_validator_rc${val_rc}"
        exit 1
    fi

    echo "[$(date -Iseconds)] ε=${eps}: PASS (${t_total}s total)"
    echo "| ${eps} | OK | OK | ${t_total} | PASS |" >> "${PROGRESS}"
    _push_progress "${eps}" "PASS"
done

echo ""
echo "====================================================="
echo "[$(date -Iseconds)] Phase A complete. Run mid-run check:"
echo "    python scripts/p5_midrun_check.py"
echo "====================================================="
echo "" >> "${PROGRESS}"
echo "Phase A complete: $(date -Iseconds)" >> "${PROGRESS}"
echo "Next: \`python scripts/p5_midrun_check.py\` to gate Phase B." >> "${PROGRESS}"
