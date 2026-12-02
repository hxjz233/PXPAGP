"""Sample the two OBC Gamma_I continuations and a matched zero-mode reference."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

from spike_study import ROOT, PardisoPencil, RunLogger, ZeroModeBranch, np
from audit_surace_contributors import exact_scars, operators
from sparse_solver import PositiveFactor
from scipy.linalg import svd, svdvals
from scipy.sparse.linalg import LinearOperator, eigsh


DISTANCES = np.array([.001, .002, .003, .004, .005, .006, .008, .01, .0125,
                      .015, .02, .025, .03, .04, .05, .06, .075, .09, .11,
                      .135, .16, .19, .22, .25, .28, .31, .34, .37, .4, .43,
                      .46, .49])
THERMAL_PROBES = 8
STUDY = "surace_gamma_i_obc"


def normalized_tangent(vector, derivative):
    norm = np.linalg.norm(vector)
    state = vector / norm
    return state, (derivative - state * (state @ derivative)) / norm


def projected_state_and_tangent(block, slope, anchor, solve):
    """Differentiate the orthogonal zero-space projection before normalizing."""
    dual = solve(block @ anchor)
    vector = anchor - block.T @ dual
    rotated_row_space = slope.T @ dual
    derivative = -rotated_row_space - block.T @ solve(
        slope @ vector - block @ rotated_row_space
    )
    return normalized_tangent(vector, derivative)


def measure(state, tangent, model):
    return dict(entropy=model.entropy(state), chi=float(tangent @ tangent),
                fidelity=float((model.anchor @ state)**2))


def eq12_vector(block, transpose, factor, anchor, drive, coupling):
    vector = anchor + transpose @ factor.solve(-coupling * drive)
    for _ in range(3):
        residual = block @ vector
        if np.linalg.norm(residual) <= 5.e-11 * np.linalg.norm(vector):
            break
        vector -= transpose @ factor.solve(residual)
    return vector


def eq12_sample(model, coupling):
    block = model.A + coupling * model.B
    factor = model.pencil.factor(coupling)
    vector = eq12_vector(block, model.AT, factor, model.anchor, model.drive, coupling)
    state = vector / np.linalg.norm(vector)
    drive = model.B @ state
    tangent = -model.AT @ factor.solve(drive)
    for _ in range(3):
        residual = block @ tangent + drive
        if np.linalg.norm(residual) <= 5.e-10 * max(1., np.linalg.norm(tangent)):
            break
        tangent -= model.AT @ factor.solve(residual)
    tangent -= state * (state @ tangent)
    residual = float(np.linalg.norm(block @ state))
    tangent_residual = float(np.linalg.norm(block @ tangent + drive))
    if residual > 2.e-9 or tangent_residual > 2.e-8 * max(1., np.linalg.norm(tangent)):
        raise ArithmeticError(f"Eq. (12) residual at {coupling}: {residual}, {tangent_residual}")
    return dict(measure(state, tangent, model), residual=residual, tangent_residual=tangent_residual)


def projected_sample(model, coupling, probes):
    block = model.A + coupling * model.B
    factor = PositiveFactor((block @ block.T).tocsc())
    try:
        factor.factor(0.)
        state, tangent = projected_state_and_tangent(
            block, model.B, model.anchor, factor.solve
        )
        residual = float(np.linalg.norm(block @ state))
        tangent_residual = float(np.linalg.norm(block @ tangent + model.B @ state))
        if residual > 2.e-8 or tangent_residual > 2.e-8 * max(1., np.linalg.norm(tangent)):
            raise ArithmeticError(f"Projection residual at {coupling}: {residual}, {tangent_residual}")
        result = measure(state, tangent, model)
        references = probes - block.T @ factor.solve(block @ probes)
        references /= np.linalg.norm(references, axis=0)
        if np.max(np.linalg.norm(block @ references, axis=0)) > 2.e-8:
            raise ArithmeticError(f"Zero-energy reference residual at {coupling}")
        # This response is invariant under the choice of within-kernel tangent.
        vectors = np.column_stack((state, references))
        outside = block.T @ factor.solve(model.B @ vectors)
        weights = np.sum(outside**2, axis=0)
        result.update(residual=residual, tangent_residual=tangent_residual,
                      chi_outside=float(weights[0]),
                      ref_entropy=[model.entropy(v) for v in references.T],
                      ref_chi_outside=weights[1:].tolist())
    finally:
        factor.close()
    return result


def independent_check():
    model = ZeroModeBranch(12)
    errors = []
    coupling = .123
    step = 1.e-6
    anchor = model.anchor

    def dense_reference(value):
        block = (model.A + value * model.B).toarray()
        _, _, right = svd(block, full_matrices=True)
        kernel = right[len(block):]
        vector = kernel.T @ (kernel @ anchor)
        return vector / np.linalg.norm(vector)

    block = model.A + coupling * model.B
    factor = PositiveFactor((block @ block.T).tocsc())
    try:
        factor.factor(0.)
        state, tangent = projected_state_and_tangent(block, model.B, anchor, factor.solve)
        state_error = np.linalg.norm(state - dense_reference(coupling))
        finite_difference = (dense_reference(coupling + step) - dense_reference(coupling - step)) / (2 * step)
        tangent_error = np.linalg.norm(tangent - finite_difference) / np.linalg.norm(tangent)
        assert state_error < 1.e-10 and tangent_error < 1.e-7
        errors.extend((float(state_error), float(tangent_error)))
    finally:
        factor.close()
    reference = model.sample(coupling)
    model.pencil = PardisoPencil(model.M0, model.M1)
    try:
        refined = eq12_sample(model, coupling)
        eq12_error = abs(refined["chi"] / reference["chi"] - 1.)
        assert eq12_error < 1.e-8
        errors.append(float(eq12_error))
    finally:
        model.pencil.close()
    return errors


def sample_size(length, grid, run, checks, path, previous=None):
    model = ZeroModeBranch(length, "pardiso")
    run.event("basis_ready", system_size=length, basis_dim=model.dimension,
              inversion=model.parity, nullity=model.nullity)
    rng = np.random.default_rng(61201 + length)
    probes = rng.normal(size=(len(model.anchor), THERMAL_PROBES))
    prior_rows = {}
    if previous:
        saved = json.loads(previous.read_text(encoding="utf8"))
        if (saved["L"], saved["D"], saved["parity"]) != (length, model.dimension, model.parity):
            raise ValueError(f"Resume input has a different basis: {previous}")
        prior_rows = {row["coupling"]: row for row in saved["rows"]}
    rows = [prior_rows.get(float(coupling), dict(coupling=float(coupling))) for coupling in grid]
    result = dict(L=length, D=model.dimension, parity=model.parity, nullity=model.nullity,
                  checks=checks, rows=rows)
    start = perf_counter()
    try:
        for row in rows:
            if "eq12" not in row:
                row["eq12"] = eq12_sample(model, row["coupling"])
    except ArithmeticError:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        raise
    finally:
        model.pencil.close()
        model.pencil = None
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"L={length} Eq. (12) complete in {perf_counter()-start:.1f}s", flush=True)
    run.event("eq12_complete", system_size=length, points=len(rows))

    try:
        for row in rows:
            if "projected" not in row:
                row["projected"] = projected_sample(model, row["coupling"], probes)
    except ArithmeticError:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        raise
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    run.artifact("cache", path, "save")
    run.event("size_complete", system_size=length, points=len(rows))
    print(f"L={length} both paths complete, D={model.dimension}, wall={perf_counter()-start:.1f}s", flush=True)


def benchmark_states(base, slope, anchor, grid, length, run):
    drive = slope @ anchor
    transpose = base.T.tocsr()
    pencil = PardisoPencil((base @ transpose).tocsc(), (slope @ transpose).tocsc())
    eq12_states = []
    try:
        for coupling in grid:
            block = base + coupling * slope
            vector = eq12_vector(block, transpose, pencil.factor(coupling), anchor, drive, coupling)
            state = vector / np.linalg.norm(vector)
            residual = np.linalg.norm(block @ state)
            if residual > 2.e-9:
                run.warning(f"Omit Eq. (12) spectral metric at L={length}, lambda={coupling}: residual {residual:.3g}")
            eq12_states.append(state if residual <= 2.e-9 else None)
    finally:
        pencil.close()
    return eq12_states


def bulk_reference(length, grid, run, path, entropy_only=False):
    states, projection, _, _, h, v, chirality, parity = operators(length)
    large = np.flatnonzero(chirality == parity)
    small = np.flatnonzero(chirality != parity)
    base, slope = [matrix[small][:, large].tocsr() for matrix in (h, v)]
    _, left_index = np.unique(states >> (length // 2), return_inverse=True)
    _, right_index = np.unique(states & ((1 << (length // 2)) - 1), return_inverse=True)
    run.event("basis_ready", system_size=length, basis_dim=h.shape[0], inversion=parity)
    eq12_states = [None] * len(grid)
    if not entropy_only:
        anchor = exact_scars(length, states, projection)[large, 0]
        eq12_states = benchmark_states(base, slope, anchor, grid, length, run)
    rows = []
    for coupling, state in zip(grid, eq12_states):
        block = base + coupling * slope
        normal = (block @ block.T).tocsc()
        factor = PositiveFactor(normal)
        try:
            factor.factor(0.)
            chi_outside = None
            if state is not None:
                outside = block.T @ factor.solve(slope @ state)
                chi_outside = float(outside @ outside)
            inverse = LinearOperator(normal.shape, matvec=factor.solve, dtype=float)
            _, left = eigsh(normal, k=8, sigma=0., OPinv=inverse, which="LM",
                            tol=1.e-9, v0=np.random.default_rng(length).normal(size=len(small)))
        finally:
            factor.close()
        right = block.T @ left
        energies = np.linalg.norm(right, axis=0)
        right /= energies
        residual = float(np.max(np.linalg.norm(block @ right - left * energies, axis=0)))
        if residual > 2.e-8:
            raise ArithmeticError(f"Bulk eigenstate residual at {coupling}: {residual}")
        basis = np.empty((h.shape[0], len(energies)))
        basis[small] = left / np.sqrt(2.)
        basis[large] = right / np.sqrt(2.)
        entropies = []
        for eigenstate in (projection @ basis).T:
            cut = np.zeros((left_index.max() + 1, right_index.max() + 1))
            cut[left_index, right_index] = eigenstate
            probabilities = svdvals(cut, check_finite=False)**2
            probabilities = probabilities[probabilities > 1.e-28]
            np.testing.assert_allclose(probabilities.sum(), 1., atol=1.e-10)
            entropies.append(float(-probabilities @ np.log(probabilities)))
        rows.append(dict(coupling=float(coupling), energies=energies.tolist(),
                         entropy=entropies, eq12_chi_outside=chi_outside, residual=residual))
    path.write_text(json.dumps(dict(L=length, D=h.shape[0], rows=rows), indent=2) + "\n", encoding="utf8")
    run.artifact("cache", path, "save")
    print(f"L={length} bulk entropy reference complete", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[14, 16, 18, 20, 22, 24])
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--signs", type=int, nargs="+", choices=(-1, 1), default=[1, -1])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--bulk-reference", action="store_true")
    parser.add_argument("--bulk-points", type=float, nargs="+", default=[.06, .11, .16, .25, .4, .49])
    parser.add_argument("--bulk-entropy-only", action="store_true")
    parser.add_argument("--midpoint-grid", action="store_true",
                        help="Run an independent grid halfway between the base couplings.")
    parser.add_argument("--dense-crossover", action="store_true",
                        help="With a coarser stride, retain all base couplings from 0.02 to 0.16.")
    parser.add_argument("--limit", type=float, default=.49)
    parser.add_argument("--reuse", type=Path, help="Read verified points in this earlier run directory.")
    args = parser.parse_args()
    checks = independent_check()
    print(f"Independent L=12 projected state/tangent and Eq. (12) metric errors {checks}", flush=True)
    if args.check:
        return
    distances = np.unique(np.r_[DISTANCES[::args.stride], DISTANCES[-1]])
    if args.dense_crossover:
        distances = np.unique(np.r_[distances, DISTANCES[(DISTANCES >= .02) & (DISTANCES <= .16)]])
    if args.midpoint_grid:
        distances = (distances[:-1] + distances[1:]) / 2.
    distances = distances[distances <= args.limit]
    grid = np.unique(np.r_[0., *(sign * distances for sign in args.signs)])
    grid = grid[np.argsort(abs(grid), kind="stable")]
    run = RunLogger(args)
    observable = "near-zero bulk entropy" if args.bulk_reference else "Gamma_I smooth entropy and susceptibility"
    run.set_context(model="PXP + lambda V2", observable=observable,
                    operator="raw OBC V2", system_sizes=args.sizes, sector=None,
                    boundary="OBC", backend="cpu")
    print("SUMMARY", run.summary_path, flush=True)
    directory = ROOT / "res" / STUDY / run.run_id
    directory.mkdir(parents=True)
    try:
        for length in args.sizes:
            if args.bulk_reference:
                points = np.asarray(args.bulk_points)
                grid = np.unique(np.r_[0., *(sign * points for sign in args.signs)])
                bulk_reference(length, grid, run, directory / f"bulk_L{length}.json",
                               entropy_only=args.bulk_entropy_only)
            else:
                filename = f"smooth_L{length}.json"
                previous = args.reuse / filename if args.reuse else None
                sample_size(length, grid, run, checks, directory / filename, previous=previous)
    except BaseException as error:
        run.finish(error)
        raise
    run.finish()


if __name__ == "__main__":
    main()
