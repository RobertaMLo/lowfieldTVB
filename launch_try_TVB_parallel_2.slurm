#!/bin/sh
#SBATCH --job-name=LFTPR
#SBATCH --account=try26_marchett
#SBATCH --partition=g100_usr_prod
#SBATCH --time=23:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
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

python try_TVB_parallel_2.py \
    --pathSC /g100_work/try26_marchett/lowfieldTVB/LOWFIELD_TVB/HC01/Connectome/SC_dir_hyper.zip \
    --ngen 2 \
    --npop 8 \
    --ncpu 8 \
    --type_acquisition hyper \
    --data /g100_work/try26_marchett/lowfieldTVB/LOWFIELD_TVB/HC01/EEG/HC01_WB.txt


END=$(date +%s)
ELAPSED=$((END - START))

echo "=============================="
echo "Job finished: $(date)"
echo "Elapsed time: ${ELAPSED} seconds ($(( ELAPSED/60 )) min $(( ELAPSED%60 )) sec)"
echo "=============================="
