#!/bin/bash
#SBATCH --job-name=tm_afqmc_diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_afqmc_diag.out
#SBATCH --error=slurm_afqmc_diag.out

# ---------------------------------------------------------------------------
# Why did every AFQMC run end with "No finite component blocks"?  A few minutes
# on one GPU; everything goes to slurm_afqmc_diag.out (tracked by git, unlike logs/).
#   1. the head of one log of the failed production job (if it is still there)
#   2. jax linear algebra on the GPU against numpy
#   3. one small system, short runs: GPU default / GPU without XLA's Triton GEMM
#      fusion / UHF guide / double precision / other matmul settings / CPU
#
#   sbatch diag_afqmc_resnick.sbatch            (SYS=<stem> to choose the system)
# ---------------------------------------------------------------------------
TROT=${TROT:-/resnick/groups/sharmagroup/yichi/trot}
SHORT=${SHORT:-"--n-walkers 50 --n-blocks 20 --n-eql-blocks 4"}

CONDA_SH=/resnick/groups/sharmagroup/yichi/miniconda3/etc/profile.d/conda.sh
if [ -f "$CONDA_SH" ]; then source "$CONDA_SH"; conda activate pyscf; fi
export PYTHONPATH=/resnick/groups/sharmagroup/yichi/pyscf:$TROT:$PYTHONPATH
export PYSCF_EXT_PATH=/resnick/groups/sharmagroup/yichi/pyscf-forge
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

KEYS='^E_HF|nchol_chunk|n_chunks  |memory_|^\[eql|^\[blk|^Rejected|Error|^RESULT|device'
SYS=${SYS:-$(OMP_NUM_THREADS=1 python run_scf.py --sizes | tail -1 | awk '{print $2}')}
STEM=$(basename "$SYS" .xyz)
echo "host $(hostname)   system $STEM   $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2> /dev/null
echo "trot: $(git -C "$TROT" log -1 --format='%h %ad %s' --date=short 2> /dev/null) [$(git -C "$TROT" rev-parse --abbrev-ref HEAD 2> /dev/null)]"
pip list 2> /dev/null | grep -i -E '^(jax|jaxlib|jax-cuda|nvidia-|numpy|scipy|pyscf) ' | tr '\n' ';'; echo

echo; echo "######## 1. log of the production job: logs/$STEM.afqmc.out"
if [ -f "logs/$STEM.afqmc.out" ]; then
  grep -v -E '^(W0|E0|I0)' "logs/$STEM.afqmc.out" > afqmc_diag.tmp
  grep -E "$KEYS" afqmc_diag.tmp | head -60; echo "  ..."; tail -25 afqmc_diag.tmp; rm -f afqmc_diag.tmp
else
  echo "(not found)"
fi

echo; echo "######## 2. jax linear algebra on this device against numpy"
python - <<'EOF'
import numpy as np
import trot.afqmc                       # configures jax the way the runs do
import jax, jax.numpy as jnp
print('jax', jax.__version__, jax.devices(), ' x64:', jax.config.jax_enable_x64)
rng = np.random.default_rng(0)
bad = 0
for dt in (np.complex128, np.complex64, np.float64, np.float32):
    cplx = np.issubdtype(dt, np.complexfloating)
    def rand(*s):
        return (rng.standard_normal(s) + (1j * rng.standard_normal(s) if cplx else 0)).astype(dt)
    sq, tall, vec = rand(300, 12, 12), rand(300, 60, 12), rand(300, 12, 3)
    q, r = jax.vmap(jnp.linalg.qr)(jnp.asarray(tall))
    sign, logdet = jax.vmap(jnp.linalg.slogdet)(jnp.asarray(sq))
    nsign, nlogdet = np.linalg.slogdet(sq)
    res = {'det': (jax.vmap(jnp.linalg.det)(jnp.asarray(sq)), np.linalg.det(sq)),
           'slogdet': (sign * jnp.exp(logdet - nlogdet), nsign),
           'inv': (jax.vmap(jnp.linalg.inv)(jnp.asarray(sq)), np.linalg.inv(sq)),
           'solve': (jax.vmap(jnp.linalg.solve)(jnp.asarray(sq), jnp.asarray(vec)), np.linalg.solve(sq, vec)),
           'qr (q r)': (q @ r, tall),
           'matmul': (jnp.asarray(tall) @ jnp.asarray(sq), tall @ sq),
           'einsum': (jnp.einsum('wpi,wqi->pq', jnp.asarray(tall), jnp.asarray(tall).conj()),
                      np.einsum('wpi,wqi->pq', tall, tall.conj()))}
    tol = 1e-9 if dt in (np.complex128, np.float64) else 2e-3
    for name, (got, ref) in res.items():
        got = np.asarray(got)
        err = np.abs(got - ref).max() / np.abs(ref).max() if np.isfinite(got).all() else np.nan
        flag = '' if err < tol else '   <-- WRONG'
        bad += bool(flag)
        print('  %-11s %-9s max rel. error %.1e%s' % (np.dtype(dt).name, name, err, flag))
print('linear algebra:', 'ALL FINE' if not bad else '%d checks WRONG' % bad)
EOF

run() {  # name, then environment assignments / run_afqmc.py options
  local name=$1; shift
  local env=(); while [[ "$1" == *=* ]]; do env+=("$1"); shift; done
  echo; echo "######## 3. $name:  ${env[*]} run_afqmc.py $SHORT $*"
  env "${env[@]}" python run_afqmc.py --force --outdir "afqmc_diag/$name" $SHORT "$@" "$STEM" > "afqmc_diag/$name.out" 2>&1
  echo "  XLA autotuner mismatches: $(grep -c 'Results do not match the reference' "afqmc_diag/$name.out")"
  grep -v -E '^(W0|E0|I0)' "afqmc_diag/$name.out" | grep -E "$KEYS"
  SUMMARY+=$(printf '\n  %-22s %s' "$name" "$(grep -E '^RESULT|Error' "afqmc_diag/$name.out" | tail -1)")
}
mkdir -p afqmc_diag
# the production log: the UCISD guide energy is nan from tau = 0 on the GPU (estimator fine), after
# XLA's gemm_fusion_autotuner reported "Results do not match the reference" -> first suspect is
# the Triton GEMM fusion of XLA; the flag below sends those products to cuBLAS instead
run gpu_default
run gpu_no_triton_gemm XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
run gpu_uhf_guide --guide uhf
run gpu_double --mixed-precision off
run gpu_matmul_highest JAX_DEFAULT_MATMUL_PRECISION=highest
run gpu_no_tf32 NVIDIA_TF32_OVERRIDE=0
run cpu JAX_PLATFORM_NAME=cpu CUDA_VISIBLE_DEVICES=

echo; echo "######## summary$SUMMARY"
echo "done: $(date)"
