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
# Test-period evaluation of saved checkpoints (no training, nothing overwritten).
# Usage: sbatch run_epoch_eval.sh
# (the #SBATCH resource lines are copied from run_configs.sh, see instructions)

source /etc/profile
module load jupyter/ai/2026-03-06
module unload devel/cuda/12.8

cd ~/Hy2DL-Testing/examples

echo "=== MF test (A + multi-frequency), seed 100 ==="
python3 eval_epoch.py --run LSTM_CAMELS_DE_1h_Q_F48_MF_seed_100 --epochs 4 6

echo "=== Normal A (no MF), seed 100, same epochs ==="
python3 eval_epoch.py --run LSTM_CAMELS_DE_1h_Q_F48_seed_100 --epochs 4 6
