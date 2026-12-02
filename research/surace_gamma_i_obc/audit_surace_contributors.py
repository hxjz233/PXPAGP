"""Resolve the transition counts and weights behind Surace et al. Figs. 1–2."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '8')
os.environ['MPLBACKEND'] = 'Agg'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix

from pxp_agp_common import GetBasis, build_hxz_operator_dense, build_model_hamiltonian_dense, make_gen_dict
from pxp_agp_logging import RunLogger


GAP_TOL = 1e-10
SOURCE_NAMES = ('Gamma_I', 'Gamma_21', 'thermal_reference')
WINDOWS = (0.01, 0.1, 1.)


def operators(length):
    """Enumerate the constrained basis and project onto I = -(-1)^(L/2)."""
    states = [0]
    for site in range(length):
        bit = 1 << site
        states.extend([state | bit for state in states if not state & (bit >> 1)])
    states = np.array(states, dtype=np.int32)
    inverse = np.array([int(f'{state:0{length}b}'[::-1], 2) for state in states])
    parity = -(-1)**(length // 2)
    representatives = np.flatnonzero((states < inverse) | ((states == inverse) & (parity == 1)))
    partners = inverse[representatives]
    paired = states[representatives] != partners
    norms = np.where(paired, 1. / np.sqrt(2.), 1.)
    lookup = np.full(1 << length, -1, dtype=np.int32)
    lookup[states] = np.arange(len(states))
    dim = len(representatives)
    projection = coo_matrix(
        (np.r_[norms, parity * norms[paired]],
         (np.r_[representatives, lookup[partners[paired]]],
          np.r_[np.arange(dim), np.flatnonzero(paired)])), shape=(len(states), dim)
    ).tocsr()

    rows, cols, weights = [], [], []
    for site in range(length):
        bit = 1 << site
        allowed = np.flatnonzero((states & ((bit >> 1) | (bit << 1))) == 0)
        chosen = states[allowed]
        weights.append(sum(2. * ((chosen >> offset) & 1) - 1.
                           for offset in (site - 2, site + 2) if 0 <= offset < length))
        rows.append(lookup[chosen ^ bit])
        cols.append(allowed)
    edges = (np.concatenate(rows), np.concatenate(cols))
    shape = (len(states), len(states))
    h_full = coo_matrix((np.ones(len(edges[0])), edges), shape=shape).tocsr()
    v_full = coo_matrix((np.concatenate(weights), edges), shape=shape).tocsr()
    h, v = (projection.T @ m @ projection for m in (h_full, v_full))
    h.eliminate_zeros()
    v.eliminate_zeros()
    assert len(states) == len(set(states)) and (h - h.T).nnz == (v - v.T).nnz == 0
    chirality = np.array([(-1)**int(s).bit_count() for s in states[representatives]])
    return states, projection, h_full, v_full, h, v, chirality, parity


def exact_scars(length, states, projection):
    """Contract Surace Eqs. (5)–(6) with the two open-boundary vectors."""
    root = np.sqrt(2.)
    tensors = np.array([[[0., -1.], [1., 0.]],
                        [[root, 0.], [0., 0.]],
                        [[0., 0.], [0., -root]]])
    products = np.broadcast_to(np.eye(2), (len(states), 2, 2))
    for shift in range(length - 2, -1, -2):
        products = products @ tensors[(states >> shift) & 3]
    a, b = np.array([1., 1.]), np.array([1., -1.])
    gamma_i = a @ products @ a - b @ products @ b
    gamma_21 = b @ products @ a
    full = np.stack([gamma_i, gamma_21], axis=1)
    projected = projection.T @ full
    np.testing.assert_allclose(np.linalg.norm(projected, axis=0), np.linalg.norm(full, axis=0), rtol=1e-13)
    return projected / np.linalg.norm(projected, axis=0)


def chiral_spectrum(h, v, chirality, parity, scars):
    """Compute both signs from H = [[0,A],[A.T,0]] and group the zero eigenspace."""
    small, large = np.flatnonzero(chirality != parity), np.flatnonzero(chirality == parity)
    for operator in (h, v):
        assert operator[small][:, small].nnz == operator[large][:, large].nnz == 0
    block = h[small][:, large]
    squares, left = eigh((block @ block.T).toarray(order='F'), overwrite_a=True, check_finite=False,
                         driver='evd')
    assert np.all(squares > 0.) and len(large) > len(small)
    singular = np.sqrt(squares)
    # Re-evaluate the softest singular values as norms to avoid absolute errors in E².
    soft = singular < 0.1
    singular[soft] = np.linalg.norm(block.T @ left[:, soft], axis=0)
    assert np.all(np.diff(singular) > GAP_TOL)
    minus = -singular[::-1]
    scar_id = int(np.argmin(np.abs(minus + np.sqrt(2.))))
    assert abs(minus[scar_id] + np.sqrt(2.)) < GAP_TOL
    th_id = scar_id + 3
    assert th_id < len(minus)
    index = len(minus) - 1 - th_id
    thermal = np.empty(h.shape[0])
    thermal[small] = left[:, index] / np.sqrt(2.)
    thermal[large] = -(block.T @ left[:, index]) / (np.sqrt(2.) * singular[index])
    energy = np.array([0., -np.sqrt(2.), minus[th_id]])
    sources = np.column_stack((scars, thermal))
    residual = float(np.max(np.linalg.norm(h @ sources - sources * energy, axis=0)))
    assert residual < GAP_TOL
    np.testing.assert_allclose(sources.T @ sources, np.eye(3), atol=GAP_TOL)

    applied = v @ sources
    a = left.T @ applied[small]
    b = (left.T @ (block @ applied[large])) / singular[:, None]
    zero_norm = np.sum(applied[large]**2, axis=0) - np.sum(b**2, axis=0)
    assert np.all(zero_norm > -GAP_TOL)
    zero_norm = zero_norm.clip(min=0.)
    assert zero_norm[0] < GAP_TOL
    weights = np.vstack(((a-b)[::-1]**2 / 2., zero_norm, (a+b)**2 / 2.))
    np.testing.assert_allclose(weights.sum(axis=0), np.sum(applied**2, axis=0), rtol=GAP_TOL)
    return np.r_[minus, 0., singular], energy, weights, sources, residual


def summarize(energies, source_energy, weights, zero_dim):
    gap = energies - source_energy
    keep = np.abs(gap) > GAP_TOL
    multiplicities = np.where(energies == 0., zero_dim, 1)[keep]
    gap = gap[keep]
    weights = weights[keep]
    terms = weights / gap**2
    order = np.argsort(-terms, kind='stable')
    cumulative = np.cumsum(terms[order])
    chi = float(cumulative[-1])
    n50 = int(np.searchsorted(cumulative, 0.5 * chi) + 1)
    top50 = float(cumulative[n50 - 1])
    closest = np.argsort(np.abs(gap), kind='stable')
    windows = {}
    for width in WINDOWS:
        inside = np.abs(gap) < width
        count = int(multiplicities[inside].sum())
        partial = float(terms[inside].sum())
        windows[str(width)] = dict(states=count, chi=partial, fraction=partial/chi,
                                   mean_term=partial/count if count else None)
    zero = np.abs(gap + source_energy) <= GAP_TOL
    row = dict(chi=chi, n50=n50, top50_mean=top50/n50, top50_fraction=top50/chi,
               n90=int(np.searchsorted(cumulative, 0.9 * chi) + 1),
               effective_count=float(chi**2 / np.sum(terms**2)),
               top_weight=float(terms[order[0]]), top_gap=float(gap[order[0]]),
               top_fraction=float(terms[order[0]] / chi),
               nearest_gap=float(gap[closest[0]]), nearest5_fraction=float(terms[closest[:5]].sum()/chi),
               zero_block_fraction=float(terms[zero].sum()/chi), windows=windows)
    return row, (gap, weights, terms)


def validate(length, states, h_full, v_full, projected_h, projected_v, energy, weights, sources, zero_dim):
    """QuSpin operator check and direct full-sector eigensolver reference."""
    symmetry = (False, False)
    basis = GetBasis(make_gen_dict(length, 0., symmetry, 'OBC'))
    idx = np.searchsorted(states, basis.states)
    np.testing.assert_array_equal(states[idx], basis.states)
    qs_h = build_model_hamiltonian_dense(basis, length, 'OBC', 'pxpz', 0., symmetry)
    qs_v = build_hxz_operator_dense(basis, length, 'OBC')
    np.testing.assert_allclose(qs_h, h_full[idx][:, idx].toarray(), atol=1e-14)
    np.testing.assert_allclose(qs_v, v_full[idx][:, idx].toarray(), atol=1e-14)
    e, q = eigh(projected_h.toarray(), driver='evd')
    zeros = np.abs(e) <= GAP_TOL
    assert int(zeros.sum()) == zero_dim
    e_grouped = np.r_[e[e < -GAP_TOL], 0., e[e > GAP_TOL]]
    np.testing.assert_allclose(e_grouped, energy, atol=GAP_TOL)
    amplitudes = (q.T @ (projected_v @ sources))**2
    grouped = np.vstack((amplitudes[e < -GAP_TOL], amplitudes[zeros].sum(axis=0),
                         amplitudes[e > GAP_TOL]))
    np.testing.assert_allclose(grouped, weights, rtol=1e-7, atol=GAP_TOL)
    return dict(max_energy_error=float(np.max(np.abs(e_grouped-energy))),
                max_weight_error=float(np.max(np.abs(grouped-weights))))


def render(rows, figure):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout='constrained')
    series = zip(SOURCE_NAMES, [r'$\Gamma_I$', r'$\Gamma_{21}$', 'Thermal reference'],
                 ['#24618c', '#a94e2c', '#414247'], ['o', 's', '^'])
    for name, label, color, marker in series:
        group = [row for row in rows if row['source'] == name]
        sizes = [row['L'] for row in group]
        for ax, key in zip(axes.flat, ('chi', 'n50', 'top50_mean', 'nearest5_fraction')):
            ax.plot(sizes, [row[key] for row in group], color=color, marker=marker, label=label)
    for ax, label in zip(axes.flat, (r'Total $\chi_F$', r'Transitions for half of $\chi_F$',
                                   'Mean weight of those transitions', 'Fraction from 5 closest energies')):
        ax.set(xlabel='$L$', ylabel=label, xticks=sizes)
        ax.grid(axis='y', alpha=0.25)
    for ax in list(axes.flat)[:3]:
        ax.set_yscale('log')
    axes[1, 1].set_ylim(-0.03, 1.03)
    axes[0, 0].legend()
    fig.suptitle('Surace et al. PXP scars under PXPZ • OBC, symmetry-resolved')
    fig.savefig(figure, dpi=190)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', type=int, nargs='+', default=[10, 12, 14, 16, 18, 20, 22])
    args = parser.parse_args()
    sizes = sorted(set(args.sizes))
    if any(length < 10 or length % 2 for length in sizes):
        parser.error('Sizes must be even and at least 10.')
    args.backend = 'cpu'
    args.boundary = 'OBC'
    args.operator = 'PXPZ V2'
    args.gap_tol = GAP_TOL
    args.symmetry = 'I = -(-1)^(L/2)'
    run = RunLogger(args)
    run.set_context(model='PXP', observable='unregularized susceptibility contributions',
                    operator=args.operator, system_sizes=sizes, sector=None,
                    boundary=args.boundary, backend=args.backend)
    print('SUMMARY', run.summary_path, flush=True)
    rows, data, checks = [], {}, {}
    try:
        for length in sizes:
            states, projection, h_full, v_full, h, v, chirality, parity = operators(length)
            dimension = h.shape[0]
            nzero = abs(2*np.count_nonzero(chirality == parity)-dimension)
            run.event('basis_ready', system_size=length, basis_dim=dimension, inversion=parity,
                      zero_modes=nzero)
            scars = exact_scars(length, states, projection)
            e, source_e, weights, sources, residual = chiral_spectrum(h, v, chirality, parity, scars)
            checks[str(length)] = dict(source_max_residual=residual)
            if length <= 14:
                checks[str(length)].update(validate(length, states, h_full, v_full, h, v, e, weights,
                                                     sources, nzero))
            for j, name in enumerate(SOURCE_NAMES):
                row, arrays = summarize(e, source_e[j], weights[:, j], nzero)
                row.update(L=length, D=dimension, inversion=parity, zero_modes=nzero,
                           source=name, source_energy=float(source_e[j]))
                rows.append(row)
                run.event('sample', **row)
                for key, array in zip(('gap', 'matrix_squared', 'term'), arrays):
                    data[f'L{length}_{name}_{key}'] = array
                print(f'L={length:2d} {name:17s} chi={row["chi"]:.7g} '
                      f'N50={row["n50"]:4d} top={row["top_fraction"]:.4f} '
                      f'closest5={row["nearest5_fraction"]:.4f}', flush=True)
        stem = 'surace_contributors_' + run.run_id
        cache, metadata = ROOT / 'res' / (stem + '.npz'), ROOT / 'res' / (stem + '.json')
        figure = ROOT / 'fig' / (stem + '.png')
        np.savez_compressed(cache, **data)
        metadata.write_text(json.dumps(dict(rows=rows, checks=checks, cache=str(cache),
                                            summary=str(run.summary_path)),
                                       indent=2, allow_nan=False) + '\n', encoding='utf8')
        render(rows, figure)
        for kind, path in (('cache', cache), ('cache', metadata), ('figure', figure)):
            run.artifact(kind, path, 'save')
        print('FIGURE', figure, flush=True)
    except BaseException as error:
        run.finish(error)
        raise
    run.finish()


if __name__ == '__main__':
    main()
