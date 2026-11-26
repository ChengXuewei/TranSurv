#!/bin/bash
# CPU workers for run.py; they share the task queue through lock files. Submit from the repository root:
#   sbatch slurm/cpu.sbatch "sim real high reg" --skip n-8000
#   sbatch --mem=12G --cpus-per-task=6 --array=0-19 slurm/cpu.sbatch sim --only n-8000   # RSF on 8000 subjects
# Add the --partition and --account options of your cluster.
#SBATCH --job-name=transurv
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=10:00:00
#SBATCH --array=0-179
#SBATCH --output=results/logs/cpu-%a.log
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
EXP=$1; shift
python run.py $EXP "$@"
