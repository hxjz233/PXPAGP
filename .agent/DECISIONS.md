# Handoff decisions

- Work from the existing GitHub default-branch tip on a dedicated handoff branch. Carry the isolated research code, run configuration, checks, and short review reports.
- Use one 64-bit sparse Cholesky factorization at \(\lambda=0\) per size for the left and right Arnoldi pole searches. Check source residue and both residuals before interpreting the closest pole. Repeat with a larger Arnoldi count if the result is ambiguous.
- Projected entropy uses an independent task per coupling with the same signed 45-point grid and reference seeds as L=24. Each job measures the projected state and eight reference vectors using the same factorization. Initial runs use the target L values as independent CPU jobs.
- Sync this portable Markdown checkpoint at milestones. Keep Codex runtime state and authentication machine-local. Transfer generated data, logs, and plots through scratch or research storage, with targeted `rsync` when needed.
