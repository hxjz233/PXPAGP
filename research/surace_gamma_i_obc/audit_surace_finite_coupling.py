"""Follow the OBC Gamma_I branch of Surace Eq. (12) at finite coupling."""
from argparse import ArgumentParser
import ctypes as ct
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from audit_surace_contributors import ROOT, RunLogger, exact_scars, np, operators, plt
from scipy.linalg import eigh, svd, svdvals
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import splu


PRIOR = ROOT / 'res/surace_contributors_20261129T030338.994547Z-77984-54f713.json'
MAX_COUPLING = 0.06


class PardisoPencil:
    """Reuse oneMKL's sparse symbolic factorization for M0 + lambda M1."""
    def __init__(self, base, slope):
        override = os.environ.get("AGP_MKL_RT")
        if override:
            runtime = Path(override).expanduser().resolve(strict=True)
        elif sys.platform == "win32":
            runtime = Path(sys.prefix) / "Library" / "bin" / "mkl_rt.2.dll"
        else:
            library = Path(sys.prefix) / "lib"
            candidates = (library / "libmkl_rt.so.2", library / "libmkl_rt.so")
            runtime = next((path for path in candidates if path.is_file()), candidates[0])
        self.dll_directory = os.add_dll_directory(str(runtime.parent)) if sys.platform == "win32" else None
        try:
            self.mkl = ct.CDLL(str(runtime))
        except OSError as error:
            if self.dll_directory is not None:
                self.dll_directory.close()
            raise OSError(f"Could not load {runtime}. Install oneMKL or set AGP_MKL_RT.") from error
        self.pardiso = self.mkl.pardiso_64
        self.pardiso.argtypes = [ct.c_void_p] * 16
        self.pardiso.restype = None
        self.handle = (ct.c_void_p * 64)()
        self.iparm = np.zeros(64, dtype=np.int64)
        pattern = (abs(base) + abs(slope)).tocsr()
        pattern.sort_indices()
        rows = np.repeat(np.arange(pattern.shape[0]), np.diff(pattern.indptr))
        self.base = np.asarray(base.tocsr()[rows, pattern.indices]).ravel()
        self.slope = np.asarray(slope.tocsr()[rows, pattern.indices]).ravel()
        self.indptr = pattern.indptr.astype(np.int64) + 1
        self.indices = pattern.indices.astype(np.int64) + 1
        self.n = pattern.shape[0]
        self.permutation = np.zeros(self.n, dtype=np.int64)
        self.data = self.base.copy()
        self.call(11, np.empty(self.n))

    def call(self, phase, rhs):
        error = ct.c_int64(0)
        out = np.empty_like(rhs)
        scalar = [ct.c_int64(v) for v in (1, 1, 11, phase, self.n)]
        nrhs = ct.c_int64(1 if rhs.ndim == 1 else rhs.shape[1])
        message = ct.c_int64(0)
        pointers = [a.ctypes.data for a in (self.data, self.indptr, self.indices, self.permutation)]
        self.pardiso(self.handle, *(ct.byref(v) for v in scalar), *pointers, ct.byref(nrhs),
                     self.iparm.ctypes.data, ct.byref(message), rhs.ctypes.data, out.ctypes.data,
                     ct.byref(error))
        if error.value:
            raise ArithmeticError(f'PARDISO phase {phase} failed with error {error.value}')
        return out

    def factor(self, coupling):
        self.data[:] = self.base + coupling * self.slope
        self.call(22, np.empty(self.n))
        return self

    def solve(self, rhs):
        return self.call(33, np.asarray(rhs, dtype=np.float64, order='F'))

    def close(self):
        try:
            self.call(-1, np.empty(self.n))
        finally:
            if self.dll_directory is not None:
                self.dll_directory.close()


class ZeroModeBranch:
    def __init__(self, length, solver='superlu'):
        states, projection, _, _, h, v, chirality, parity = operators(length)
        self.states = states
        self.dimension = h.shape[0]
        self.parity = parity
        large = np.flatnonzero(chirality == parity)
        small = np.flatnonzero(chirality != parity)
        self.nullity = len(large) - len(small)
        self.source = exact_scars(length, states, projection)[:, 0]
        self.anchor = self.source[large]
        assert np.linalg.norm(self.source[small]) < 1e-13
        self.h, self.v = h, v
        self.A = h[small][:, large].tocsr()
        self.B = v[small][:, large].tocsr()
        self.AT = self.A.T.tocsr()
        self.M0 = (self.A @ self.AT).tocsc()
        self.M1 = (self.B @ self.AT).tocsc()
        self.solver = solver
        self.pencil = PardisoPencil(self.M0, self.M1) if solver == 'pardiso' else None
        self.drive = self.B @ self.anchor
        self.large = large
        self.projection = projection[:, large].tocsr()
        half = length // 2
        _, self.left_index = np.unique(states >> half, return_inverse=True)
        _, self.right_index = np.unique(states & ((1 << half) - 1), return_inverse=True)
        self.cut_shape = (int(self.left_index.max()) + 1, int(self.right_index.max()) + 1)

    def state(self, coupling, *, derivative=True):
        factor = (self.pencil.factor(coupling) if self.pencil else
                  splu(self.M0 + coupling * self.M1, permc_spec='MMD_AT_PLUS_A'))
        x = self.anchor + self.AT @ factor.solve(-coupling * self.drive)
        norm = np.linalg.norm(x)
        state = x / norm
        block = self.A + coupling * self.B
        residual = np.linalg.norm(block @ state)
        if residual >= 2e-9:
            raise ArithmeticError(f'Large eigenstate residual at lambda={coupling}: {residual}')
        if not derivative:
            return state, None, float(residual), None
        dx = self.AT @ factor.solve(-(self.B @ x))
        tangent = (dx - state * np.dot(state, dx)) / norm
        tangent_error = np.linalg.norm(block @ tangent + self.B @ state)
        if tangent_error / max(1., np.linalg.norm(tangent)) >= 2e-8:
            raise ArithmeticError(f'Large tangent residual at lambda={coupling}: {tangent_error}')
        return state, tangent, float(residual), float(tangent_error)

    def entropy(self, state):
        cut = np.zeros(self.cut_shape)
        cut[self.left_index, self.right_index] = self.projection @ state
        probs = svdvals(cut, check_finite=False)**2
        probs = probs[probs > 1e-28]
        assert abs(probs.sum() - 1.) < 1e-10
        return float(-probs @ np.log(probs))

    def sample(self, coupling):
        state, tangent, residual, tangent_error = self.state(coupling)
        return dict(coupling=float(coupling), chi=float(tangent @ tangent),
                    fidelity=float((self.anchor @ state)**2), entropy=self.entropy(state),
                    residual=residual, tangent_residual=tangent_error)

    def projector_check(self, coupling):
        """Compare the prescribed branch with the best anchor overlap in the kernel."""
        state, tangent, _, _ = self.state(coupling)
        block = self.A + coupling * self.B
        rhs = np.column_stack((block @ self.anchor, block @ tangent))
        normal = (block @ block.T).tocsc()
        if self.pencil:
            factor = PardisoPencil(normal, normal * 0.)
            try:
                outside = block.T @ factor.factor(0.).solve(rhs)
            finally:
                factor.close()
        else:
            outside = block.T @ splu(normal, permc_spec='MMD_AT_PLUS_A').solve(rhs)
        best = self.anchor - outside[:, 0]
        norm = np.linalg.norm(best)
        return dict(coupling=coupling, maximum_zero_mode_fidelity=float(norm**2),
                    projected_entropy=self.entropy(best / norm),
                    chi_outside_zero_space=float(outside[:, 1] @ outside[:, 1]),
                    chi_branch=float(tangent @ tangent))


def independent_checks(solver):
    model = ZeroModeBranch(12, solver)
    e, u = eigh(model.h.toarray())
    nonzero = np.abs(e) > 1e-10
    inverse = (u[:, nonzero] / e[nonzero]) @ u[:, nonzero].T
    errors = []
    for coupling in (0., 0.017, 0.053):
        state, tangent, *_ = model.state(coupling)
        exact = np.linalg.solve(np.eye(model.dimension) + coupling * (inverse @ model.v), model.source)
        exact /= np.linalg.norm(exact)
        state_error = np.linalg.norm(state - exact[model.large])
        step = 1e-6
        minus = model.state(coupling - step, derivative=False)[0]
        plus = model.state(coupling + step, derivative=False)[0]
        finite_diff = (plus - minus) / (2. * step)
        derivative_error = np.linalg.norm(finite_diff-tangent) / np.linalg.norm(tangent)
        assert state_error < 1e-9 and derivative_error < 1e-6
        spectrum, basis = eigh((model.h + coupling * model.v).toarray())
        outside = basis[:, np.abs(spectrum) > 1e-10]
        projected_tangent = outside[model.large].T @ tangent
        projected_source = outside.T @ model.source
        projector = model.projector_check(coupling)
        np.testing.assert_allclose(projector['chi_outside_zero_space'], projected_tangent @ projected_tangent,
                                   rtol=1e-8)
        np.testing.assert_allclose(projector['maximum_zero_mode_fidelity'],
                                   1. - projected_source @ projected_source, atol=1e-10)
        errors.append(dict(coupling=coupling, state_error=float(state_error),
                           derivative_relative_error=float(derivative_error)))
    if model.pencil:
        model.pencil.close()
    return errors


def peak(rows, evaluation, key, minimum):
    for left, center, right in zip(rows, rows[1:], rows[2:]):
        if center[key] >= max(left[key], right[key], minimum) and center[key] > left[key]:
            result = minimize_scalar(lambda g: -evaluation(g)[key],
                                     bounds=(left['coupling'], right['coupling']),
                                     method='bounded', options={'xatol': 5e-7, 'maxiter': 22})
            return evaluation(float(result.x))
    return None


def plot(results, path):
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True, layout='constrained')
    for result in results:
        rows = result['rows']
        x = [r['coupling'] for r in rows]
        line, = axes[0].semilogy(x, [r['chi'] for r in rows], marker='.', ms=3,
                                 label=f"L = {result['L']}")
        color = line.get_color()
        axes[1].plot(x, [r['entropy']-rows[0]['entropy'] for r in rows], color=color, marker='.', ms=3)
        axes[2].plot(x, [r['fidelity'] for r in rows], color=color, marker='.', ms=3)
        if result.get('peak_validation'):
            check = result['peak_validation']['zero_mode_projection']
            for ax, y in zip(axes, (check['chi_outside_zero_space'],
                                    check['projected_entropy']-rows[0]['entropy'],
                                    check['maximum_zero_mode_fidelity'])):
                ax.plot(check['coupling'], y, 'o', mfc='white', mec=color, ms=6, mew=1.5)
    for ax, label in zip(axes, (r'Fidelity susceptibility $\chi_F$',
                                r'Half-chain entropy change $S_A(\lambda)-S_A(0)$',
                                r'Anchor overlap $|\langle\Gamma_I(0)|\Gamma_I(\lambda)\rangle|^2$')):
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=0.25)
    axes[2].set(xlabel=r'PXPZ coupling $\lambda$', xlim=(0, MAX_COUPLING), ylim=(-0.04, 1.04))
    axes[0].legend()
    fig.suptitle(r'OBC PXP scar $\Gamma_I$ under finite PXPZ perturbation')
    if any(result.get('peak_validation') for result in results):
        fig.supxlabel('Open markers show the response outside the zero-mode space (top)\n'
                      'and the zero mode with greatest anchor overlap (middle, bottom).', fontsize=9)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def refine(results, solver):
    for result in results:
        peak_row = result['first_chi']
        if peak_row is None:
            continue
        model = ZeroModeBranch(result['L'], solver)
        try:
            center = peak_row['coupling']
            state, tangent, _, _ = model.state(center)
            scale = 1. / np.linalg.norm(tangent)
            step = 0.001 * scale
            differences = []
            for coupling in (center-step, center+step):
                adjacent = model.state(coupling, derivative=False)[0]
                differences.append(adjacent * np.sign(state @ adjacent))
            finite_difference = (differences[1] - differences[0]) / (2. * step)
            relative_error = np.linalg.norm(tangent-finite_difference) / np.linalg.norm(tangent)
            assert relative_error < 0.002
            checks = min(result['projector_checks'], key=lambda row: abs(row['coupling']-center))
            assert checks['coupling'] == center
            result['peak_validation'] = dict(finite_difference_step=float(step),
                                             derivative_relative_error=float(relative_error),
                                             zero_mode_projection=checks)
            if model.dimension <= 4000:
                block = (model.A + center * model.B).toarray()
                _, singular, right = svd(block, full_matrices=False, check_finite=False)
                outside_tangent = right @ tangent
                outside_anchor = right @ model.anchor
                chi_error = abs((outside_tangent @ outside_tangent) / checks['chi_outside_zero_space'] - 1.)
                fidelity_error = abs(1.-outside_anchor @ outside_anchor-checks['maximum_zero_mode_fidelity'])
                assert chi_error < 1e-7 and fidelity_error < 1e-9
                result['peak_validation'].update(svd_minimum_nonzero_energy=float(singular[-1]),
                                                 svd_subspace_metric_relative_error=float(chi_error),
                                                 svd_fidelity_error=float(fidelity_error))
            rows = {row['coupling']: row for row in result['rows']}
            for width in (0.5, 1., 2., 5., 10., 30.):
                for sign in (-1, 1):
                    coupling = float(center + sign * width * scale)
                    if 0. < coupling < MAX_COUPLING and coupling not in rows:
                        rows[coupling] = model.sample(coupling)
            result['rows'] = sorted(rows.values(), key=lambda row: row['coupling'])
            print(f"L={result['L']} peak derivative relative error {relative_error:.3g}", flush=True)
        finally:
            if model.pencil:
                model.pencil.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', type=int, nargs='+', default=[18, 20, 22])
    parser.add_argument('--points', type=int, default=61)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--solver', choices=('superlu', 'pardiso'), default='superlu')
    parser.add_argument('--refine-data', type=Path)
    args = parser.parse_args()
    if args.benchmark:
        for length in args.sizes:
            model = ZeroModeBranch(length, args.solver)
            for coupling in (0., 0.02, 0.04):
                start = perf_counter()
                data = model.sample(coupling)
                print(length, coupling, perf_counter()-start, data, flush=True)
            if model.pencil:
                model.pencil.close()
        return
    run = RunLogger(args)
    run.set_context(model='PXP + lambda V2', observable='branch metric, entropy, overlap',
                    operator='raw OBC V2', system_sizes=args.sizes, sector=None, boundary='OBC', backend='cpu')
    print('SUMMARY', run.summary_path, flush=True)
    results = []
    try:
        if args.refine_data:
            source = json.loads(args.refine_data.read_text(encoding='utf8'))
            results = source['sizes']
            for result in results:
                run.event('basis_ready', system_size=result['L'], basis_dim=result['D'])
            refine(results, args.solver)
            checks = source['independent_checks']
        else:
            results, checks = sweep(args, run)
        stem = 'surace_finite_coupling_' + run.run_id
        figure = ROOT / 'fig' / (stem + '.png')
        metadata = ROOT / 'res' / (stem + '.json')
        plot(results, figure)
        metadata.write_text(json.dumps(dict(sizes=results, independent_checks=checks), indent=2,
                                       allow_nan=False) + '\n', encoding='utf8')
        run.artifact('figure', figure, 'save')
        run.artifact('cache', metadata, 'save')
        print('FIGURE', figure, flush=True)
    except BaseException as error:
        run.finish(error)
        raise
    run.finish()


def sweep(args, run):
    results = []
    checks = independent_checks(args.solver)
    prior = json.loads(PRIOR.read_text(encoding='utf8'))['rows']
    for length in args.sizes:
        model = ZeroModeBranch(length, args.solver)
        try:
            run.event('basis_ready', system_size=length, basis_dim=model.dimension,
                      inversion=model.parity, nullity=model.nullity)
            sampled = {}

            def evaluation(coupling):
                if coupling not in sampled:
                    sampled[coupling] = model.sample(coupling)
                return sampled[coupling]

            rows = [evaluation(float(coupling)) for coupling in np.linspace(0., MAX_COUPLING, args.points)]
            old = next(row['chi'] for row in prior if row['L'] == length and row['source'] == 'Gamma_I')
            error = abs(rows[0]['chi'] / old - 1.)
            assert error < 1e-7
            first_chi = peak(rows, evaluation, 'chi', 10. * rows[0]['chi'])
            first_entropy = peak(rows, evaluation, 'entropy', rows[0]['entropy'] + 0.2)
            diagnostic = []
            for coupling in sorted({row['coupling'] for row in (first_chi, first_entropy) if row is not None}):
                diagnostic.append(model.projector_check(coupling))
            result = dict(L=length, D=model.dimension, inversion=model.parity, zero_modes=model.nullity,
                          rows=sorted(sampled.values(), key=lambda row: row['coupling']),
                          first_chi=first_chi, first_entropy=first_entropy, projector_checks=diagnostic,
                          anchor_metric_rel_error=error)
            results.append(result)
            run.event('size_completed', system_size=length, first_chi=first_chi, first_entropy=first_entropy)
            print(f'L={length}, first metric and entropy peaks:', first_chi, first_entropy, flush=True)
        finally:
            if model.pencil:
                model.pencil.close()
    return results, checks


if __name__ == '__main__':
    main()
