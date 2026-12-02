# Grace handoff validation

The handoff isolates the existing OBC PXP plus raw PXPZ \(\Gamma_I\) study from other workstation changes. It adds a Linux oneMKL loader, a sparse Cholesky pole entry point, and an independent projected-state driver that reuses the existing entropy, tangent, and reference implementation. The sector is \(I=-(-1)^{L/2}\), arithmetic is CPU float64, and entropy is measured in nats.

- Local environment `quspin`, Python 3.12.7. Imported versions were QuSpin 0.3.7, NumPy 2.0.1, SciPy 1.16.0, and Matplotlib 3.10.0. The workstation has overlapping package metadata for QuSpin and SciPy. Treat the explicitly printed import versions as the versions used and capture the Grace preflight's own printed versions.
- `python -m pytest -q research/surace_gamma_i_obc` passed nine checks. `smooth_response.py --check` independently compared the projected state, its finite-difference tangent, and the Eq. (12) metric at L=12. Maximum reported errors were `4.36e-15`, `7.28e-10`, and `8.89e-16`.
- `run_extension.py poles --size 22 --count 20` completed in 5.85 s without warnings (`20261202T100930.082431Z-83428-a0f506`). D=23,256 and the closest pole was `-0.003741205246073885`, with source residue norm `1.4880e-6`, right kernel residual `6.12e-12`, and left eigenvector residual `2.66e-11`.
- `run_extension.py projected --size 12 --couplings 0 -0.04 0.04` completed in 0.22 s without warnings (`20261202T100939.296430Z-87592-16b2ad`). D=182 and the maximum kernel residual was `1.49e-15`.
- Bash syntax and argument dispatch passed with a stub executable on `PATH`. The test mapped task index 32 to `+0.16` and forwarded the Slurm CPU count. An earlier dispatch test started a local L=26 point after the mock failed to intercept Conda. That process was stopped before writing a result (`20261202T101129.980179Z-88616-25c10e`). No Grace run applies.

Disposition is accept for transfer with a Grace preflight pending. The Linux library load, Slurm environment, and L=26/L=28 numerical resource use remain to be verified on Grace.
