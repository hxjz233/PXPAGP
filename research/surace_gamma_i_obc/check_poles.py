"""Independently check the near-origin poles and their coupling to Gamma_I."""

from argparse import ArgumentParser
import json
from pathlib import Path

from spike_study import RunLogger, ZeroModeBranch, active_poles, np
from scipy.sparse.linalg import LinearOperator, eigs


def pole_checks(model, data, count, *, factor=None):
    base, slope = model.M0, model.M1
    if factor is None:
        factor = model.pencil.factor(0.)
    drive = factor.solve(model.drive)
    operator = LinearOperator(base.shape, dtype=float,
                              matvec=lambda v: factor.solve(slope @ v),
                              rmatvec=lambda v: slope.T @ factor.solve(v))
    rng = np.random.default_rng(model.dimension)
    roots, vectors = eigs(operator, k=count, which="LM", tol=5.e-12,
                          v0=rng.standard_normal(operator.shape[0]))
    left_roots, left_vectors = eigs(operator.T, k=count, which="LM", tol=5.e-12,
                                    v0=rng.standard_normal(operator.shape[0]))
    records = []
    for j in np.argsort(np.abs(1. / roots)):
        value = roots[j]
        pole = complex(-1. / value)
        if any(abs(pole-p) < 1.e-10 for p in (complex(r["real"], r["imag"]) for r in records)):
            continue
        k = int(np.argmin(abs(left_roots - value.conjugate())))
        left_error = abs(left_roots[k] / value.conjugate() - 1.)
        if left_error > 1.e-7:
            continue
        left, right = left_vectors[:, k], vectors[:, j]
        residue = pole**2 * (model.AT @ right) * (np.vdot(left, drive) / np.vdot(left, right))
        direction = (model.AT @ right) / np.linalg.norm(model.AT @ right)
        residual = np.linalg.norm(model.A @ direction + pole * (model.B @ direction))
        left_action = operator.T @ left.real + 1j * (operator.T @ left.imag)
        records.append(dict(real=pole.real, imag=pole.imag, modulus=abs(pole),
                            residue_norm=float(np.linalg.norm(residue)),
                            right_kernel_residual=float(residual),
                            left_relative_eigenvalue_difference=float(left_error),
                            left_eigenvector_residual=float(np.linalg.norm(left_action - left_roots[k] * left)),
                            anchor_overlap=float(abs(model.anchor @ direction)),
                            direction=direction))
    checks = {}
    for side, outcome in data["sides"].items():
        peak = outcome["verified_peak"]
        if not peak:
            continue
        coupling = peak["coupling"]
        closest = min(records, key=lambda row: abs(complex(row["real"], row["imag"]) - coupling))
        state, _, _, _ = model.state(coupling, derivative=False)
        width = peak.get("hwhm_left") or peak["scale_inverse_sqrt_chi"]
        distance = abs(complex(closest["real"], closest["imag"]) - coupling)
        checks[side] = dict(pole_real=closest["real"], pole_imag=closest["imag"], distance=float(distance),
                            distance_over_width=float(distance / width),
                            peak_state_overlap_with_pole_direction=float(abs(np.vdot(closest["direction"], state))**2),
                            nonzero_gap_lower_bound_at_real_pole=float(max(
                                0., peak["comparison"]["nonzero_gap"] - 2. * (data["L"] - 2) * distance))
                            if closest["imag"] == 0. else None)
    dense_error = None
    if data["L"] <= 16:
        dense_rows = active_poles(base.toarray(), slope.toarray(), model.drive)
        dense_error = max(min(abs(complex(row["real"], row["imag"]) - p["pole"]) for p in dense_rows)
                          for row in records[:min(len(records), 8)])
        assert dense_error < 2.e-8
    for row in records:
        row.pop("direction")
    return dict(L=data["L"], D=data["D"], poles=records, checks=checks,
                dense_pole_error=dense_error, requested_count=count)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    data = [row for row in json.loads(args.data.read_text(encoding="utf8"))["sizes"]
            if args.sizes is None or row["L"] in args.sizes]
    run = RunLogger(args)
    run.set_context(model="PXP + lambda V2", observable="Eq. (12) pole checks",
                    operator="raw OBC V2", system_sizes=[row["L"] for row in data], sector=None,
                    boundary="OBC", backend="cpu")
    print("SUMMARY", run.summary_path, flush=True)
    results = []
    try:
        for row in data:
            model = ZeroModeBranch(row["L"], "pardiso")
            try:
                run.event("basis_ready", system_size=row["L"], basis_dim=model.dimension,
                          inversion=model.parity, nullity=model.nullity)
                result = pole_checks(model, row, args.count)
            finally:
                model.pencil.close()
            results.append(result)
            print(f"L={row['L']} closest pole {result['poles'][0]['real']}"
                  f" + {result['poles'][0]['imag']} i, peak comparison {result['checks']}", flush=True)
        path = args.data.parent / f"pole_checks_{run.run_id}.json"
        path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8")
        run.artifact("cache", path, "save")
        print("DATA", path, flush=True)
    except BaseException as error:
        run.finish(error)
        raise
    run.finish()


if __name__ == "__main__":
    main()
