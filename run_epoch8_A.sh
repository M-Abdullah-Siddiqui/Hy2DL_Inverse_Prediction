#!/bin/bash
#SBATCH --job-name=hy2dl_runs
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=04:30:00
#SBATCH --mem=150000MB
#SBATCH --mail-type=ALL
#SBATCH --mail-user=yh2352@partner.kit.edu
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.err
# Test-period evaluation of the epoch-8 checkpoints of the normal (non-MF) runs,
# so they can be compared fairly with the 8-epoch MF runs. No training, nothing overwritten.
# Submit (after the maintenance):
#   sbatch --partition=gpu_h100,gpu_h100_il,gpu_a100_il --gres=gpu:1 --time=03:00:00 \
#          --job-name=epoch8_eval --output=logs/epoch8_eval_%j.out run_epoch8_eval.sh

source /etc/profile
module load jupyter/ai/2026-03-06
module unload devel/cuda/12.8
cd ~/Hy2DL-Testing/examples

RUNS=""
for exp in LSTM_CAMELS_DE_1h_Q_F48; do
  for s in 100 200 300; do RUNS="$RUNS ${exp}_seed_${s}"; done
done

python3 eval_epoch.py --runs $RUNS --epochs 8
