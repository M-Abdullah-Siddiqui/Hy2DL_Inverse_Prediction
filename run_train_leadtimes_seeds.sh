#!/bin/bash
#SBATCH --job-name=lstm_lead_seeds
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --mem=150000MB
#SBATCH --mail-type=ALL
#SBATCH --mail-user=yh2352@partner.kit.edu
#SBATCH --output=logs/lead%a_%A.out
#SBATCH --error=logs/lead%a_%A.err
#SBATCH --array=0-7

# 4 lead times x 2 new seeds = 8 jobs
#   index 0,1 -> 12h (seed 200, 300)
#   index 2,3 -> 24h
#   index 4,5 -> 36h
#   index 6,7 -> 48h

ROOT=/pfs/data6/home/ka/ka_iwu/ka_yh2352/Hy2DL-Testing
RESULTS_DIR=${ROOT}/results          # <-- check this is where your run folders appear

LEAD_HOURS=(12 24 36 48)
SEEDS=(200 300)

LEAD=${LEAD_HOURS[$((SLURM_ARRAY_TASK_ID / 2))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 2))]}
CONFIG=${ROOT}/examples/configs/camels_de_1h_lead${LEAD}_seed${SEED}.yml
RUN_DIR=${RESULTS_DIR}/LSTM_CAMELS_DE_1h_lead${LEAD}_seed_${SEED}

echo "Lead: ${LEAD}h | Seed: ${SEED} | Config: ${CONFIG}"

# --- Guards: never overwrite, never run a missing config ---------------------
if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: config not found: ${CONFIG} (run generate_lead_configs.py first)"
    exit 1
fi
if [ -d "${RUN_DIR}" ]; then
    echo "SKIP: ${RUN_DIR} already exists - not overwriting."
    exit 0
fi

# --- Environment -------------------------------------------------------------
module purge
module load jupyter/ai/2026-03-06
module unload devel/cuda/12.8

nvidia-smi
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| cuDNN:', torch.backends.cudnn.version())"

python3 ${ROOT}/examples/lstm_rainfall_runoff.py --config "${CONFIG}"
