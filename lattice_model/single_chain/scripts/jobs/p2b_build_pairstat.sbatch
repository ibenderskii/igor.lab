#!/bin/bash
#SBATCH --job-name=build_pairstat
#SBATCH --output=build_pairstat_%j.out
#SBATCH --error=build_pairstat_%j.err
#SBATCH --partition=caslake
#SBATCH --account=pi-tokmakoff
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#
# TEMPLATE -- Phase 2b: pairstat tables from the bond-code umbrella baseline.
# Submit from lattice_model/single_chain/scripts (the job runs there):
#   sbatch --export=ALL,N=44 jobs/p2b_build_pairstat.sbatch
# Inputs come from p2 (run in ../../athermal_baseline/scripts); override with ATHERMAL=<dir>.
# KERNELS: the provisional Phase-0 geometry; rebuild after Phase-3 calibration.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/midway3/ibenderskii/midway3_common.sh
export PYTHONUNBUFFERED=1
: "${N:?set N}"
ATHERMAL=${ATHERMAL:-"../../athermal_baseline/scripts"}
IN="${ATHERMAL}/AthermalBase/pairstat_runs/N${N}"
KERNELS=${KERNELS:-"legacy ian_switching:0.53:0.08:6 yagasaki_step:0.53:0.08:6"}
KARGS=(); for k in $KERNELS; do KARGS+=(--kernel "$k"); done
python build_pairstat_baseline.py --source umbrella \
    --samples "$IN/RnBaseline${N}_pairstat_samples.npz" --baseline "$IN/RnBaseline${N}_pairstat.npz" \
    "${KARGS[@]}" --out "pairstat/N${N}"
