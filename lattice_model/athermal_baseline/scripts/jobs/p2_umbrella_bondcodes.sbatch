#!/bin/bash
#SBATCH --job-name=umb_pairstat
#SBATCH --output=umb_pairstat_%x_%j.out
#SBATCH --error=umb_pairstat_%x_%j.err
#SBATCH --partition=caslake
#SBATCH --account=pi-tokmakoff
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=36:00:00
#
# TEMPLATE -- review before submitting (Appendix A of
# lattice_model/single_chain/scripts/PAIRSTAT_REFIT_PLAN.md).
# Phase 2: rerun an athermal umbrella baseline WITH per-sample bond codes.
#
# Submit from lattice_model/athermal_baseline/scripts (the job runs there):
#   sbatch --export=ALL,N=44 jobs/p2_umbrella_bondcodes.sbatch
#
# UMBRELLA_ARGS must be copied verbatim from the Oct-2026 job that produced
# AthermalBase/umbrella_runs/N${N}/RnBaseline${N}_umbrella.npz (m_max, k, spacing,
# tail_slope, steps_per_window, sample_every, exchange_every, pull_move_weight,
# seeds ...), so the new baseline is directly comparable.  Only --save_bond_codes
# and the NEW output/checkpoint names are added.  Never point --output or
# --checkpoint at an existing baseline.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/midway3/ibenderskii/midway3_common.sh
export PYTHONUNBUFFERED=1
: "${N:?set N (30, 44 or 60)}"
OUT="AthermalBase/pairstat_runs/N${N}"
mkdir -p "$OUT"
if [[ -e "$OUT/RnBaseline${N}_pairstat.npz" ]]; then
    echo "refusing to overwrite $OUT/RnBaseline${N}_pairstat.npz" >&2; exit 1
fi
UMBRELLA_ARGS="${UMBRELLA_ARGS:?copy the exact arguments of the Oct-2026 N=${N} umbrella job}"
CKPT="$OUT/RnBaseline${N}_pairstat_checkpoint.npz"
RESUME=()
[[ -e "$CKPT" ]] && RESUME=(--resume_checkpoint "$CKPT")
python single_chain_umbrella_sampling.py --N "$N" $UMBRELLA_ARGS \
    --save_bond_codes \
    --output "$OUT/RnBaseline${N}_pairstat.npz" --checkpoint "$CKPT" "${RESUME[@]}" \
    --n_processes "$SLURM_CPUS_PER_TASK"
