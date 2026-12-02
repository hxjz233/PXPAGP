# OBC Gamma_I on Grace

This study extends the fixed-anchor pole search and the instantaneous zero-mode projection in the raw PXPZ coupling \(\lambda\). Use one CPU process with eight threads per job. The pole search uses one sparse Cholesky factor; the projected sweep uses one factor per coupling. L=26 has even inversion and D=159,094. L=28 has odd inversion and D=415,715.

## Pull and validate

From Grace, use a scratch checkout with GitHub SSH access. If the checkout already exists, run `git fetch origin` then `git switch --track origin/codex/gamma-i-grace` the first time. Use `git pull --ff-only` thereafter.

```bash
cd "$SCRATCH"
git clone --branch codex/gamma-i-grace git@github.com:hxjz233/PXPAGP.git PXPAGP-gamma-i
cd PXPAGP-gamma-i
```

Use an existing Linux `quspin` Conda environment with NumPy, SciPy, Matplotlib, pytest and oneMKL. For a fresh environment, load the Conda module or distribution you use on Grace and install the dependencies. The top-level `environment.yml` is a Windows export. [QuSpin installation](https://quspin.github.io/QuSpin/installation/installation.html)

```bash
conda create -n quspin -c conda-forge python=3.12 mkl numpy scipy matplotlib pytest pip
conda run -n quspin python -m pip install 'quspin==1.0.0'
```

The solver looks in the environment's `lib/` directory for `libmkl_rt.so.2` or `libmkl_rt.so`. When using a module-provided oneMKL runtime, set `AGP_MKL_RT` to its full library path before submission. The solver uses Intel's `pardiso_64` entry point. [Intel PARDISO 64-bit interface](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/pardiso-64.html)

Run from the repo root. Select the applicable account and partition for your Grace allocation if the defaults require an override. [Grace batch guide](https://hprc.tamu.edu/kb/User-Guides/Grace/Batch/)

```bash
mkdir -p log
job=research/surace_gamma_i_obc/grace.slurm
sbatch --mem=8G --time=00:15:00 "$job" preflight
```

The preflight runs the tests and the known L=22 pole search. Require D=23,256 and a real pole near `-0.003741205246074` within `1e-9` in absolute coupling. Check `residue_norm` is about `1.49e-6` and both residuals are below `1e-8`. The workstation's test results use QuSpin 0.3.7. The Grace software combination needs the preflight.

## Pilots and extension

The commands request resource headroom above the [workstation estimates](../../docs/reviews/2026-12-02-surace-gamma-i-pole-cost.md). Begin at L=26, check wall time and MaxRSS, then adjust the remaining requests if needed. The full projected sweep includes the 45 signed L=24 reference couplings through \(|\lambda|=0.49\). The two sample arrays cap concurrent tasks at two. The projected pilot at 0.16 is grid index 32, which the array can omit once that pilot is validated.

```bash
sbatch --mem=32G --time=00:30:00 "$job" poles --size 26
sbatch --mem=32G --time=00:30:00 "$job" projected --size 26 --couplings 0.16

# Submit following a successful preflight and pilot review.
sbatch --mem=128G --time=04:00:00 "$job" poles --size 28
sbatch --mem=32G --time=00:30:00 --array='0-31,33-44%2' "$job" projected-grid 26
sbatch --mem=128G --time=04:00:00 --array='0-44%2' "$job" projected-grid 28
```

Use `sacct -j JOB_ID --format=JobID,State,Elapsed,MaxRSS,ReqMem,ExitCode` with the actual job ID. Read each job's `log/runs/<run-id>/summary.json` and the recorded `res/surace_gamma_i_obc/<run-id>/` result path. Results report `complete=true` on success. Each projected task writes its own JSON with the signed coupling and the projection residuals. Check that all 45 unique couplings are present before fitting. For the pole search, confirm both eigenvector residuals and a nonzero source residue. Repeat with a larger `--count` when needed to test stability. A small finite-size pole by itself does not establish a thermodynamic scaling law.

Update [the chat handoff](../../.agent/HANDOFF.md) with job and result identifiers before the next push. Keep large generated files on scratch or research storage and transfer selected artifacts directly.
