#!/bin/bash
#SBATCH --job-name=tm_afqmc_dz
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=32
#SBATCH --gpu-bind=closest
#SBATCH --mem=350G
#SBATCH --no-requeue
#SBATCH --time=48:00:00
#SBATCH -e slurm_afqmc.err
#SBATCH -o slurm_afqmc.out

module purge

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

source /resnick/groups/sharmagroup/yichi/miniconda3/etc/profile.d/conda.sh
conda activate pyscf

# --- PATH ---
export TMPDIR=/resnick/scratch/$USER/tmp
export PYSCF_TMPDIR=/resnick/scratch/$USER/pyscf

mkdir -p "$TMPDIR" "$PYSCF_TMPDIR"

export PYTHONPATH=/resnick/groups/sharmagroup/yichi/pyscf:/resnick/groups/sharmagroup/yichi/trot:$PYTHONPATH
export PYSCF_EXT_PATH=/resnick/groups/sharmagroup/yichi/pyscf-forge
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=True
# without this the UCISD guide energy was nan on the H200 (XLA: "gemm_fusion_autotuner: Results do not
# match the reference"); it sends those matrix products to cuBLAS
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
unset LD_LIBRARY_PATH

nvidia-smi
echo "CPUs: $SLURM_CPUS_PER_TASK   Mem(MB): $SLURM_MEM_PER_NODE"

# all systems, one after the other; finished ones are skipped, so the job can be resubmitted
python -u run_afqmc.py
python run_afqmc.py --summary
