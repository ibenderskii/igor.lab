#!/bin/bash
#SBATCH --job-name=transfer_pairstat
#SBATCH --output=transfer_pairstat_%A_%a.out
#SBATCH --error=transfer_pairstat_%A_%a.err
#SBATCH --partition=caslake
#SBATCH --account=pi-tokmakoff
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#
# TEMPLATE -- Phase 6, same two-mode structure as run_transfer_44_to_60_umbrella_3models.sbatch:
# Submit from lattice_model/single_chain/scripts (the job runs there); KERNEL must also be exported:
#   jid=$(sbatch --parsable --array=0-9 --export=ALL,EVAL_N=60,TRAIN_N=44,TARGET=../../../guest_data/Bongalonta_REMD/remd_distributions_60mer.npz,DEF=ian_switching jobs/p6_transfer_pairstat.sbatch)
#   sbatch --dependency=afterok:${jid} --cpus-per-task=1 --time=02:00:00 --export=ALL,EVAL_N=60,TRAIN_N=44,TARGET=../../../guest_data/Bongalonta_REMD/remd_distributions_60mer.npz,DEF=ian_switching jobs/p6_transfer_pairstat.sbatch
# For Yagasaki: EVAL_N=96 TARGET=../data/targets_yagasaki/yagasaki_96mer_T280-360_t500-1500ns.npz DEF=yagasaki_step
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/midway3/ibenderskii/midway3_common.sh
export PYTHONUNBUFFERED=1
: "${EVAL_N:?}" "${TRAIN_N:?}" "${TARGET:?}" "${DEF:?}" "${KERNEL:?set KERNEL tables name}"
FITS="refit_pairstat/${KERNEL}/N${TRAIN_N}"
SEEDS=(1 2 3 4 5 6 7 8 9 10)
N_WORKERS=32
OUTDIR="transfer_pairstat/${KERNEL}/N${TRAIN_N}_to_N${EVAL_N}_${DEF}"
COMMON=(--N "$EVAL_N" --fit-summary "HS_N${TRAIN_N}=${FITS}/hs/fit_summary.json"
        --fit-summary "SAT_N${TRAIN_N}=${FITS}/saturating_cooperative_contact/fit_summary.json"
        --fit-summary "LCS_N${TRAIN_N}=${FITS}/local_coordination_saturation/fit_summary.json"
        --target-npz "$TARGET" --target-observable pairstat --target-definition "$DEF"
        --steps-per-swap 2000 --n-cycles 10000 --n-workers "$N_WORKERS" --diagnostics --outdir "$OUTDIR")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    python run_chain_length_transfer.py "${COMMON[@]}" --seeds "${SEEDS[$SLURM_ARRAY_TASK_ID]}" --continue-on-error
else
    python run_chain_length_transfer.py "${COMMON[@]}" --seeds "$(IFS=,; echo "${SEEDS[*]}")" --analyze-only
fi
