#!/bin/bash
#SBATCH --partition=caslake
#SBATCH --account=pi-tokmakoff
#SBATCH --job-name=eqv2
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#
# Equilibration-v2 validation run: ONE multichain REMD run, chained over several
# 36 h jobs with --checkpoint-every / --max-wall-hours / --resume.
#
# Every job of a chain runs this same script with the same exported settings:
#   * if <prefix>_final_state.npz already records >= N_CYCLES cycles -> nothing to do;
#   * else if <prefix>_checkpoint.npz exists -> --resume (bit-identical continuation);
#   * else -> fresh start.
# The sampler checkpoints every CKPT_EVERY cycles and stops cleanly (checkpoint,
# exit code 3) after 35 h, so a job never loses more than CKPT_EVERY cycles even if
# it is killed.  If a job makes no progress, the rest of its chain is cancelled.
#
# Required settings (export, or --export=ALL,...):
#   MODEL     hs | local_coordination_saturation
#   M, L      chains and box (N defaults to 96)
#   INIT      dispersed | aggregated | aggregated-compact | mixed   (mixed needs T_AGG)
#   SEED      base seed
#   N_CYCLES  total cycles of the run (keep it fixed across the chain)
#   TEMPS     comma-separated ladder (a leading "--temps " is stripped), or instead
#   TEMPS_NPZ a ladder file with key "temps" (optimize_ladder.py --out-npz)
# Optional: N (96), CLUSTER_SWEEPS (2), CLUSTER_STEP (1), STRIDE (10), CKPT_EVERY (5000),
#   BURNIN (0.6), WORKERS ($SLURM_CPUS_PER_TASK), MAX_WALL (35 h; keep ~1 h below --time),
#   T_AGG, OUTDIR, CODE, EXTRA (more flags).
#
# Ladder from optimize_ladder.py (Step 0 of EQUILIBRATION_V2.md):
#   python optimize_ladder.py old/hs_M128_s*/run_swap_rates.csv --n-lanes 48 --out-npz ladders/hs_M128.npz | sed -n 's/^--temps //p' > ladders/hs_M128_temps.txt
#
# Submit one run as a chain of 4 jobs (singleton: one job of the name at a time):
#   export MODEL=hs M=128 L=59 INIT=aggregated SEED=1 N_CYCLES=400000
#   export TEMPS="$(cat ladders/hs_M128_temps.txt)"      # or: export TEMPS_NPZ=ladders/hs_M128.npz
#   name="eqv2_${MODEL}_M${M}_${INIT}_s${SEED}"
#   jid=$(sbatch --parsable --job-name="$name" --export=ALL jobs_equil_v2_template.sbatch)
#   for i in 2 3 4; do
#       jid=$(sbatch --parsable --job-name="$name" --dependency="afterany:${jid},singleton" \
#                    --export=ALL jobs_equil_v2_template.sbatch)
#   done
#
# Cores / memory: 8 cores and 32G (the per-core share of a caslake node is 4 GB). Raise
# --cpus-per-task (and --mem in proportion) once the P0 scan of EQUILIBRATION_V2.md shows a
# better worker count.  Memory: ~1.8 KB per lane and recorded cycle at M=128 (~1.0 KB at
# M=64), peak ~1.7x at output time: --mem ~= 1.7 * nT * (N_CYCLES/STRIDE) * 1.8 KB + 4 GB
# (48 lanes, 800k cycles, stride 10 -> ~16 GB).  A resumed job frees the loaded checkpoint
# once the lanes are rebuilt.
set -euo pipefail
source /scratch/midway3/ibenderskii/midway3_common.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

: "${MODEL:?set MODEL (hs | local_coordination_saturation)}"
: "${M:?set M}" "${L:?set L}" "${INIT:?set INIT}" "${SEED:?set SEED}"
: "${N_CYCLES:?set N_CYCLES}"
if [[ -n "${TEMPS_NPZ:-}" ]]; then
    LADDER=(--temps-from-npz "$TEMPS_NPZ")
else
    : "${TEMPS:?set TEMPS (optimize_ladder.py --temps line) or TEMPS_NPZ}"
    TEMPS="${TEMPS#--temps }"
    LADDER=(--temps "$TEMPS")
fi
N="${N:-96}"
CODE="${CODE:-/scratch/midway3/ibenderskii/aggregation/AggregationProject}"
FIT="/scratch/midway3/ibenderskii/pairstat_lc_2026-12/refit/N60/${MODEL}/fit_summary.json"
OUTDIR="${OUTDIR:-/scratch/midway3/ibenderskii/aggregation/equil_v2}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"
PREFIX="${OUTDIR}/${MODEL}_M${M}_${INIT}_s${SEED}/run"
mkdir -p "$(dirname "$PREFIX")"

cancel_chain() {  # drop the still-pending jobs of this chain (same name, this user)
    scancel --user="${USER}" --state=PENDING --name="${SLURM_JOB_NAME:-eqv2}" || true
}
fail() {  # deterministic failure: every later job of the chain would fail the same way
    echo "$*" >&2
    cancel_chain
    exit 1
}
[[ -f "$FIT" ]] || fail "fit summary not found: $FIT"
RG_SCALE="$(python -c 'import json, sys
v = float(json.load(open(sys.argv[1]))["rg_scale"])
assert v > 0
print(repr(v))' "$FIT")" || fail "could not read a positive rg_scale from $FIT"

npz_key() {  # value of KEY in an npz file, or DEFAULT if the file is absent
    python - "$1" "$2" "$3" <<'PY'
import os, sys
import numpy as np
path, key, default = sys.argv[1], sys.argv[2], sys.argv[3]
if not os.path.isfile(path):
    print(default)
else:
    with np.load(path) as z:
        print(z[key][()])
PY
}

INIT_ARGS=(--init-state "$INIT")
if [[ "$INIT" == mixed ]]; then
    INIT_ARGS+=(--init-aggregated-above "${T_AGG:?INIT=mixed needs T_AGG}")
fi
EXTRA_ARGS=()
if [[ -n "${EXTRA:-}" ]]; then
    read -r -a EXTRA_ARGS <<< "$EXTRA"
fi
RUN_ARGS=(--fit-summary-json "$FIT" --rg-scale "$RG_SCALE"
          --n-chains "$M" --N "$N" --box-size "$L" "${LADDER[@]}"
          --n-cycles "$N_CYCLES" --seed "$SEED" --burnin-frac "${BURNIN:-0.6}"
          --kernel numba --n-workers "$WORKERS" --diagnostics --no-plots
          --cluster-sweeps-per-swap "${CLUSTER_SWEEPS:-2}" --cluster-max-step "${CLUSTER_STEP:-1}"
          --observable-stride "${STRIDE:-10}"
          --checkpoint-every "${CKPT_EVERY:-5000}" --max-wall-hours "${MAX_WALL:-35}"
          "${INIT_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} --out-prefix "$PREFIX")

# The files at PREFIX must belong to THESE settings: compare argument fingerprints
# (same M, N, L, ladder, model, sweeps, cluster moves, stride, seed, init, ...).
FP="$(python "$CODE/remd_multichain.py" "${RUN_ARGS[@]}" --print-fingerprint | tail -n 1)" ||
    fail "the sampler rejected these settings (see the error above)"
for f in "${PREFIX}_final_state.npz" "${PREFIX}_checkpoint.npz"; do
    stored="$(npz_key "$f" fingerprint none)"
    if [[ "$stored" != none && "$stored" != "$FP" ]]; then
        fail "${f} belongs to a run with different settings (fingerprint ${stored:0:12}," \
             "these settings ${FP:0:12}); use another OUTDIR/prefix"
    fi
done

DONE="$(npz_key "${PREFIX}_final_state.npz" cycles_done 0)"
if (( DONE >= N_CYCLES )); then
    echo "run ${PREFIX} is complete (${DONE} cycles); nothing to do"
    exit 0
fi
RESUME=()
MODE=fresh
if [[ -f "${PREFIX}_checkpoint.npz" ]]; then
    RESUME=(--resume)
    MODE=resume
fi
BEFORE="$(npz_key "${PREFIX}_checkpoint.npz" next_cycle 0)"

echo "$(date -Is) ${SLURM_JOB_ID:-local} ${PREFIX}: start at cycle ${BEFORE} of ${N_CYCLES}" \
     "(${MODE}), ${WORKERS} workers, fingerprint ${FP:0:12}"
set +e
python "$CODE/remd_multichain.py" "${RUN_ARGS[@]}" ${RESUME[@]+"${RESUME[@]}"}
rc=$?
set -e
AFTER="$(npz_key "${PREFIX}_checkpoint.npz" next_cycle 0)"
case "$rc" in
    0) echo "$(date -Is) complete: ${PREFIX} (${N_CYCLES} cycles)";;
    3) echo "$(date -Is) checkpointed at cycle ${AFTER} of ${N_CYCLES}; the next job resumes";;
    *) echo "$(date -Is) sampler failed (exit ${rc}) at cycle ${AFTER}" >&2;;
esac
if (( rc != 0 )) && [[ "$AFTER" == "$BEFORE" ]]; then
    fail "no progress in this job (still at cycle ${AFTER}); cancelling the rest of the chain"
fi
if (( rc != 0 && rc != 3 )); then
    exit "$rc"
fi
exit 0
