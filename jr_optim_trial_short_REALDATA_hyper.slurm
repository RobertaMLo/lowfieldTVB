#!/bin/bash
#SBATCH --job-name=LFTVB_test
#SBATCH --account=try26_marchett
#SBATCH --partition=g100_usr_interactive
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH -N 1
#SBATCH -o job_%j.out
#SBATCH -e job_%j.err

source /g100_work/EIRI_E_UNIPA2/SW/Environments/load_modules.sh
source /g100_work/try26_marchett/mfm/bin/activate

echo "=============================="
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "CPUs requested: $SLURM_CPUS_ON_NODE"
echo "=============================="

START=$(date +%s)

python3 lf_TVB_JR_EEG_optimization_3_short_REALDATA_hyper.py
#python3 lf_TVB_JR_EEG_optimization_3_short_REALDATA.py

END=$(date +%s)
ELAPSED=$((END - START))

echo "=============================="
echo "Job finished: $(date)"
echo "Elapsed time: ${ELAPSED} seconds ($(( ELAPSED/60 )) min $(( ELAPSED%60 )) sec)"
echo "=============================="
