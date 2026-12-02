"""Check gap closure and dimer-order recovery at the resolved Gamma_I peaks."""
import json

from audit_surace_finite_coupling import PardisoPencil, ZeroModeBranch
from audit_surace_contributors import ROOT, RunLogger, np
from argparse import Namespace
from scipy.sparse.linalg import LinearOperator, eigsh


SOURCE = ROOT / 'res/surace_finite_coupling_20261130T223553.698554Z-46004-a4a609.json'


def dimer_probe(model, length):
    # This is D_(m,m+1) - D_(m+1,m+2) with one-based m=L/2.
    states = model.states
    lookup = np.full(1 << length, -1, dtype=np.int32)
    lookup[states] = np.arange(len(states))
    reflected = np.array([int(f'{state:0{length}b}'[::-1], 2) for state in states])
    edges = []
    for site in (length // 2 - 1, length // 2):
        shift = length - 2 - site
        bond = (states >> shift) & 3
        origins = np.flatnonzero((bond == 1) | (bond == 2))
        flipped = states[origins] ^ (3 << shift)
        targets = lookup[flipped]
        valid = targets >= 0
        edges.append((origins[valid], targets[valid]))
    reflected_counts = [np.count_nonzero(states[t] == reflected[s]) for s, t in edges]
    infinite_t = model.parity * (reflected_counts[0] - reflected_counts[1]) / (2. * model.dimension)

    def order(state):
        amplitudes = model.projection @ state
        bonds = [float(amplitudes[s] @ amplitudes[t]) for s, t in edges]
        return bonds[0] - bonds[1]

    return order, infinite_t


def verify_peak(model, result):
    length = result['L']
    peak = result['first_chi']
    coupling = peak['coupling']
    block = model.A + coupling * model.B
    normal = (block @ block.T).tocsc()
    factor = PardisoPencil(normal, normal * 0.)
    order, thermal = dimer_probe(model, length)
    try:
        factor.factor(0.)
        inverse = LinearOperator(normal.shape, matvec=factor.solve, dtype=float)
        squares, vectors = eigsh(normal, k=3, sigma=0., which='LM', OPinv=inverse, tol=1e-11,
                                 v0=np.random.default_rng(length).normal(size=normal.shape[0]))
        gaps = np.linalg.norm(block.T @ vectors, axis=0)
        error = np.max(np.abs(gaps**2-squares))
        residual = np.max(np.linalg.norm(normal @ vectors - vectors * squares, axis=0))
        assert np.all(squares > 0.) and error < 1e-11 and residual < 1e-9
        best = model.anchor - block.T @ factor.solve(block @ model.anchor)
        assert np.linalg.norm(block @ best) < 1e-9
        fidelity = float(np.dot(best, best))
        expected = result['peak_validation']['zero_mode_projection']['maximum_zero_mode_fidelity']
        assert abs(fidelity-expected) < 1e-9
    finally:
        factor.close()
    if 'svd_minimum_nonzero_energy' in result['peak_validation']:
        reference = result['peak_validation']['svd_minimum_nonzero_energy']
        assert abs(gaps[0] / reference - 1.) < 1e-8

    # Weyl's inequality with ||B|| <= 2(L-2) excludes a closure in this interval.
    guaranteed_radius = float(0.5 * gaps[0] / (2 * (length-2)))
    width = 30. / np.sqrt(peak['chi'])
    samples = []
    for name, g in (('anchor', 0.), ('before', coupling-width),
                    ('peak', coupling), ('after', coupling+width)):
        state = model.state(g, derivative=False)[0]
        samples.append(dict(point=name, coupling=float(g), fidelity=float((state @ model.anchor)**2),
                            entropy=model.entropy(state), dimer_order=order(state)))
    return dict(L=length, D=model.dimension, peak_coupling=coupling, gaps=gaps.tolist(),
                eigensolver_residual=float(residual), guaranteed_radius=guaranteed_radius,
                width_scale=float(1. / np.sqrt(peak['chi'])), samples=samples,
                best_zero_mode=dict(fidelity=fidelity, dimer_order=order(best/np.sqrt(fidelity))),
                infinite_temperature_dimer_order=float(thermal))


def main():
    cases = json.loads(SOURCE.read_text(encoding='utf8'))['sizes']
    sizes = [case['L'] for case in cases]
    run = RunLogger(Namespace(sizes=sizes, backend='cpu', coupling_source=str(SOURCE)))
    run.set_context(model='PXP + lambda V2', observable='near-zero gap and dimer order',
                    operator='raw OBC V2', system_sizes=sizes, sector=None,
                    boundary='OBC', backend='cpu')
    print('SUMMARY', run.summary_path, flush=True)
    results = []
    try:
        for case in cases:
            model = ZeroModeBranch(case['L'], 'pardiso')
            try:
                run.event('basis_ready', system_size=case['L'], basis_dim=model.dimension)
                result = verify_peak(model, case)
                results.append(result)
                print(json.dumps(result), flush=True)
            finally:
                model.pencil.close()
        path = ROOT / 'res' / ('surace_peak_crossing_' + run.run_id + '.json')
        path.write_text(json.dumps(dict(results=results, source=str(SOURCE)), indent=2,
                                  allow_nan=False) + '\n', encoding='utf8')
        run.artifact('cache', path, 'save')
        print('DATA', path, flush=True)
    except BaseException as error:
        run.finish(error)
        raise
    run.finish()


if __name__ == '__main__':
    main()
