#!/bin/bash
#SBATCH --job-name=tm_afqmc_dz
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:4   # typed gres is required on resnick (nvidia_h200, nvidia_l40s, h100, v100, p100)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_afqmc.out
#SBATCH --error=slurm_afqmc.err

# ---------------------------------------------------------------------------
# UCISD-guided AFQMC/pt2CCSD (sfX2C-1e / cc-pVDZ-DK) on the UHF solutions of
# ./results_newton with the UCCSD amplitudes of ./ccsd (see run_afqmc.py; the
# SCF and the CCSD are read from disk, not rerun).
# Output: ./afqmc/<stem>/<stem>.uhf.afqmc.{json,h5}, trot output in logs/<stem>.afqmc.out
# One worker per GPU; each takes the next system (largest first) when it is free.
# Finished calculations (json with an energy) are skipped, so the job can simply
# be resubmitted if it hits the time limit.
#
#   sbatch submit_afqmc_resnick.sbatch
# ---------------------------------------------------------------------------
EXTRA=${EXTRA:-""}     # options for run_afqmc.py, e.g. "--n-walkers 400 --n-blocks 1000"
TROT=${TROT:-/resnick/groups/sharmagroup/yichi/trot}     # folder that contains the trot package

CONDA_SH=/resnick/groups/sharmagroup/yichi/miniconda3/etc/profile.d/conda.sh
if [ -f "$CONDA_SH" ]; then source "$CONDA_SH"; conda activate pyscf; fi
export PYTHONPATH=/resnick/groups/sharmagroup/yichi/pyscf:$TROT:$PYTHONPATH
export PYSCF_EXT_PATH=/resnick/groups/sharmagroup/yichi/pyscf-forge
# module load cuda/12.0      # only if the jax of the conda env does not ship its own CUDA libraries

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs afqmc
NCPU=${SLURM_CPUS_PER_TASK:-$(nproc)}
MEM=${SLURM_MEM_PER_NODE:-16000}
echo "Running on $(hostname) with $NCPU cores, ${MEM}MB RAM"

# --- the GPUs of this job: one worker each ---
IFS=', ' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ ${#GPUS[@]} -eq 0 ] && IDX=$(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null); then
  mapfile -t GPUS <<< "$IDX"
fi
if [ ${#GPUS[@]} -gt 0 ]; then
  NW=${#GPUS[@]}
  nvidia-smi -L
else
  NW=${NW_CPU:-1}
  export JAX_PLATFORM_NAME=cpu
  echo "WARNING: no GPU visible, running $NW worker(s) on the CPU (slow)"
fi
export GPU_LIST="${GPUS[*]}" EXTRA

NT=$(( NCPU / NW )); [ "$NT" -lt 1 ] && NT=1
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMEXPR_NUM_THREADS=$NT
export MEM_MB=$(( MEM / NW * 8 / 10 ))

# --- stop here if trot or its jax backend is not usable (trot raises if a GPU is
#     visible but jax has no CUDA backend) ---
CUDA_VISIBLE_DEVICES=${GPUS[0]:-} python - <<'EOF' || { echo "trot / jax check failed: fix TROT or the conda env"; exit 1; }
import jax, trot
from trot.afqmc import AfqmcMixed
print('trot:', trot.__path__[0], '  jax', jax.__version__, jax.devices())
EOF

# largest systems first
mapfile -t FILES < <(OMP_NUM_THREADS=1 python run_scf.py --sizes | awk '{print $2}')
echo "${#FILES[@]} systems, $NW at a time, $NT threads and $MEM_MB MB each   start: $(date)"
# xargs numbers its running workers 0..NW-1 in SLOT; worker i owns the i-th GPU
printf '%s\n' "${FILES[@]}" | xargs -P "$NW" --process-slot-var=SLOT -I{} bash -c '
    gpus=($GPU_LIST)
    [ ${#gpus[@]} -gt 0 ] && export CUDA_VISIBLE_DEVICES=${gpus[$SLOT]}
    python run_afqmc.py --memory "$MEM_MB" $EXTRA "$1" > "logs/$(basename "$1" .xyz).afqmc.out" 2>&1' _ {}

echo "== skipped:"
grep -h '^skip (' logs/*.afqmc.out | grep -v '^skip (done)' || echo "none"
python run_afqmc.py --summary $EXTRA
echo "done: $(date)"
