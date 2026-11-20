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

# Generic runner: one array task per config file matching a name pattern.
#   sbatch --array=0-2 run_configs.sh noQ          -> camels_de_1h_noQ_seed{100,200,300}.yml
#   sbatch --array=0-2 run_configs.sh bilstm_Q      (later, for the BiLSTM runs)
# Array index = position in the alphabetically sorted list (seed100, seed200, seed300).

ROOT=/pfs/data6/home/ka/ka_iwu/ka_yh2352/Hy2DL-Testing
RESULTS_DIR=${ROOT}/results
PATTERN=$1

if [ -z "${PATTERN}" ]; then
    echo "ERROR: give a config pattern, e.g.  sbatch --array=0-2 run_configs.sh noQ"
    exit 1
fi

CONFIGS=($(ls ${ROOT}/examples/configs/camels_de_1h_${PATTERN}_seed*.yml 2>/dev/null | sort))
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
if [ -z "${CONFIG}" ]; then
    echo "ERROR: no config for pattern '${PATTERN}' at index ${SLURM_ARRAY_TASK_ID}"
    exit 1
fi

EXP=$(grep -E "^experiment_name:" "${CONFIG}" | awk '{print $2}')
SEED=$(grep -E "^random_seed:" "${CONFIG}" | awk '{print $2}')
RUN_DIR=${RESULTS_DIR}/${EXP}_seed_${SEED}
echo "Config: ${CONFIG} | Experiment: ${EXP} | Seed: ${SEED}"

if [ -d "${RUN_DIR}" ]; then
    echo "SKIP: ${RUN_DIR} already exists - not overwriting."
    exit 0
fi

module purge
module load jupyter/ai/2026-03-06
module unload devel/cuda/12.8

nvidia-smi
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

python3 ${ROOT}/examples/lstm_rainfall_runoff.py --config "${CONFIG}"
