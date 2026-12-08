#!/bin/bash
#SBATCH --job-name=refit_pairstat
#SBATCH --output=refit_pairstat_%A_%a.out
#SBATCH --error=refit_pairstat_%A_%a.err
#SBATCH --partition=caslake
#SBATCH --account=pi-tokmakoff
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#
# TEMPLATE -- Phase 5: one (N, model) per array task.
# Submit from lattice_model/single_chain/scripts (the job runs there):
#   sbatch --array=0-20 --export=ALL,KERNEL=ian_switching_ac0.5300_l0.0800_s6 jobs/p5_refit_pairstat.sbatch
# Legacy warm starts are taken from LEGACY_FITS/N${N}/<model>/fit_summary.json when present;
# the LEGACY_FITS directory itself must exist (relative to the submit dir), or the job stops.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/midway3/ibenderskii/midway3_common.sh
export PYTHONUNBUFFERED=1
: "${KERNEL:?set KERNEL to the tables name, e.g. ian_switching_ac0.5300_l0.0800_s6}"
LEGACY_FITS=${LEGACY_FITS:-"mw3_umbrella_runs/legacy_fits"}
if [[ ! -d "$LEGACY_FITS" ]]; then
    echo "ERROR: LEGACY_FITS directory not found: $LEGACY_FITS (cwd $PWD)." >&2
    echo "       Set LEGACY_FITS=<dir with N<N>/<model>/fit_summary.json>; without it the" >&2
    echo "       --init-from-fit-summary warm starts would be dropped silently." >&2
    exit 1
fi
NS=(30 44 60)
MODELS=(hs hs_quadratic poly2 poly3 heat_capacity saturating_cooperative_contact local_coordination_saturation)
i=${SLURM_ARRAY_TASK_ID:?array job}
N=${NS[$(( i / ${#MODELS[@]} ))]}; MODEL=${MODELS[$(( i % ${#MODELS[@]} ))]}
INIT=(); [[ -f "$LEGACY_FITS/N${N}/${MODEL}/fit_summary.json" ]] && INIT=(--init-from-fit-summary "$LEGACY_FITS/N${N}/${MODEL}/fit_summary.json")
python fit_pairstat_contact_model.py --target "../../../guest_data/Bongalonta_REMD/remd_distributions_${N}mer.npz" \
    --tables "pairstat/N${N}_${KERNEL}_tables.npz" --model "$MODEL" --local-term fit \
    --n-restarts 8 "${INIT[@]}" --bootstrap 200 --workers "$SLURM_CPUS_PER_TASK" --splits \
    --rg-weight-scan 0,0.1,0.25,0.5,1,2,4 --hessian --outdir "refit_pairstat/${KERNEL}/N${N}/${MODEL}"
