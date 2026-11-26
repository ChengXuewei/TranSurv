#!/bin/bash
# Twelve run.py workers sharing one GPU; they share the task queue through lock files. Submit from the repository root:
#   sbatch slurm/gpu.sbatch "sim real high reg"
# Add the --partition and --account options of your cluster.
#SBATCH --job-name=transurv-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/gpu-%j.log
cd "$SLURM_SUBMIT_DIR"
EXP=$1; shift
for i in $(seq 1 12); do
  python run.py $EXP "$@" > results/logs/gpu-w$i.log 2>&1 &
done
wait
