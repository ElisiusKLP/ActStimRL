#!/bin/bash
#SBATCH --job-name=indv_RL_medSess
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/scratch/projects/7TPD/slurm/RLModel_AvCv/%x_%j.out
#SBATCH --error=/mnt/scratch/projects/7TPD/slurm/RLModel_AvCv/%x_%j.err
##SBATCH --partition=<your_partition>

set -euo pipefail

REPO=/mnt/projects/7TPD/code/DAfMRI/RLModel_AVCVWeighting/ActStimRL   # read-only from the node
WORK=/mnt/scratch/projects/7TPD/slurm/RLModel_AvCv                    # everything writable goes here

# per-job working dir on scratch -- httpstan writes its build/ folder here
JOBDIR="$WORK/work/${SLURM_JOB_ID}"
mkdir -p "$JOBDIR" "$WORK/.cache/matplotlib" "$WORK/tmp"
cd "$JOBDIR"

export XDG_CACHE_HOME="$WORK/.cache"            # httpstan compiled-model cache
export MPLCONFIGDIR="$WORK/.cache/matplotlib"
export TMPDIR="$WORK/tmp"                       # httpstan writes the generated .cpp here
export PYTHONDONTWRITEBYTECODE=1

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

# call the venv's python directly: no uv project lookup, nothing written to the repo
"$REPO/.venv/bin/python" "$REPO/model_fit/model_obs_data/indv_RL_model_medSess.py"

# compile leftovers aren't needed after the run
rm -rf "$JOBDIR"