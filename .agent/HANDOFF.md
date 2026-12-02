# Current task on Grace

The requested handoff covers the L=26 and L=28 extension of the OBC \(\Gamma_I\) convergence-radius and projected-entropy studies. The workstation completed the study through L=24. No Grace jobs have been submitted. The workstation checks reproduced the L=22 pole and validated the projected L=12 path. See [scientific context](CONTEXT.md), [decisions](DECISIONS.md), and the [handoff validation](../docs/reviews/2026-12-02-surace-gamma-i-grace-handoff.md).

1. Pull the handoff branch into a scratch checkout and read the [Grace runbook](../research/surace_gamma_i_obc/README.md).
2. Run the Slurm preflight with the Grace `quspin` environment. Match the known L=22 pole within the documented tolerance before using the Linux backend for larger sizes.
3. Pilot L=26 with one pole job and one projected-entropy point. Use `sacct` and the structured summaries to record elapsed time, MaxRSS, basis dimension, eigenpair and kernel residuals, and output IDs. Use those measurements when sizing L=28 and the signed array jobs.
4. After a Grace milestone, record the commit, Slurm job IDs, completed couplings, data locations, checks, and any blockers here. Commit the status update, push the handoff branch, and use `git pull --ff-only` from the other machine.
