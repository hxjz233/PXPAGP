#!/bin/bash
#SBATCH --job-name=gamma-fine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=log/gamma-fine-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
study=research/surace_gamma_i_obc
python=/scratch/user/zw.zhang/.conda/envs/quspin/bin/python
mkl=/sw/eb/sw/imkl/2025.2.0
export AGP_MKL_RT="$mkl/mkl/latest/lib/libmkl_rt.so.2"
export LD_LIBRARY_PATH="$mkl/mkl/latest/lib:$mkl/compiler/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/log/gamma-runtime/matplotlib"
export XDG_CACHE_HOME="$PWD/log/gamma-runtime/cache"
mkdir -p "$MPLCONFIGDIR"
if [[ $1 == collect ]]; then
    shift
    exec "$python" "$study/fine_grid.py" collect "$@"
fi
size=$1
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    "$python" "$study/fine_grid.py" pilot "$size" "${2:?Supply the successful pilot job ID}"
fi
grid=$("$python" "$study/fine_grid.py" grid "$size")
mapfile -t points <<< "$grid"
index=${SLURM_ARRAY_TASK_ID:-0}
exec "$python" -u "$study/run_extension.py" projected --size "$size" --couplings "${points[$index]:?Invalid fine-grid task index}"
