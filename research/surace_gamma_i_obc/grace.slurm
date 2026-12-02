#!/usr/bin/env bash
#SBATCH --job-name=gamma-i
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=log/gamma-i-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
study=research/surace_gamma_i_obc
threads=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=1

if [[ ${1:-} == preflight ]]; then
    conda run --no-capture-output -n quspin python -c \
        'import sys, quspin, numpy, scipy, matplotlib; print(sys.executable, sys.version); print(quspin.__version__, numpy.__version__, scipy.__version__, matplotlib.__version__)'
    conda run --no-capture-output -n quspin python -m pytest -q "$study"
    exec conda run --no-capture-output -n quspin python -u "$study/run_extension.py" poles --size 22
fi

if [[ ${1:-} == projected-grid ]]; then
    mapfile -t grid < "$study/grace_grid.dat"
    index=${SLURM_ARRAY_TASK_ID:?Use a Slurm array with projected-grid}
    coupling=${grid[$index]:?Array index is outside the coupling grid}
    set -- projected --size "${2:?Provide L}" --couplings "$coupling"
fi

exec conda run --no-capture-output -n quspin python -u "$study/run_extension.py" "$@"
