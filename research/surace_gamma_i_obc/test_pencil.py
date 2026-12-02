"""Small deterministic checks for the restricted Eq. (12) pencil."""
import numpy as np

from spike_study import (
    ReducedBranch, ZeroModeBranch, active_poles, arnoldi, locate_candidates, refinement_grid,
    state_difference_peak,
)
from scipy.sparse.linalg import splu
from sparse_solver import PositiveFactor


def test_pole_locations_and_source_selection():
    base = np.eye(4)
    slope = np.array([[10., 0., 0., 0.], [0., -7., 0., 0.],
                      [0., 0., 0., -8.], [0., 0., 8., 0.]])
    # The negative pole is closest to zero but the source cannot excite it.
    rows = active_poles(base, slope, np.array([0., 1., 1., 0.]))
    active = [row["pole"] for row in rows if row["source_active"]]
    assert len(active) == 3
    np.testing.assert_allclose(np.sort_complex(active),
                               np.sort_complex([1 / 7, -0.125j, 0.125j]))


def test_dyadic_resolution_includes_origin_and_endpoint():
    grids = refinement_grid(0.0073, 0.001, 4)
    assert len(grids) == 5
    for left, right in zip(grids, grids[1:]):
        np.testing.assert_array_equal(left, right[::2])
    assert grids[-1][0] == 0
    assert grids[-1][-1] == 0.0073
    assert np.max(np.diff(grids[-1])) <= 0.001 / 16


def test_reduced_susceptibility_and_overlap_on_both_sides():
    model = ZeroModeBranch(12, "pardiso")
    try:
        vectors, pencil, drive_norm = arnoldi(model, 60)
        reduced = ReducedBranch(model, vectors, pencil, drive_norm, vectors.shape[1])
        for coupling in (-.053, -.017, 0., .017, .053):
            direct = model.sample(coupling)
            chi, fidelity, _ = reduced.metrics([coupling])[0]
            np.testing.assert_allclose([chi, fidelity], [direct["chi"], direct["fidelity"]], rtol=1.e-9)
    finally:
        model.pencil.close()


def test_pole_candidates_catch_a_spike_between_grid_points():
    class NarrowResponse:
        def metrics(self, couplings):
            scaled = (np.asarray(couplings) - .003321) / 1.e-7
            chi = 1. + 20. / (1. + scaled**2)**2
            return np.c_[chi, np.zeros((len(couplings), 2))]

    found, history, _ = locate_candidates(NarrowResponse(), 1, .005, refinement_grid(.005, .001, 3),
                                           [dict(real=.003321, imag=0., source_active=True)])
    assert all(row["first_grid_peak"] is None for row in history)
    np.testing.assert_allclose(found[0]["distance"], .003321, atol=2.e-10)


def test_projection_cholesky_matches_sparse_lu():
    model = ZeroModeBranch(12)
    for coupling in (0., -.039, .051):
        block = model.A + coupling * model.B
        matrix = (block @ block.T).tocsc()
        drive = block @ model.anchor
        reference = splu(matrix).solve(drive)
        factor = PositiveFactor(matrix)
        try:
            np.testing.assert_allclose(factor.factor(0.).solve(drive), reference, atol=1.e-10, rtol=2.e-10)
        finally:
            factor.close()


def test_normalized_state_difference_at_a_real_pole_peak():
    model = ZeroModeBranch(18, "pardiso")
    try:
        vectors, pencil, drive_norm = arnoldi(model, 65)
        reduced = ReducedBranch(model, vectors, pencil, drive_norm, vectors.shape[1])
        coupling = .01706062633
        direct = model.sample(coupling)
        result = state_difference_peak(model, lambda state: 0., reduced, coupling, {})
        np.testing.assert_allclose(result["chi"], direct["chi"], rtol=3.e-6)
        assert result["tangent_fd_relative_error"] < 1.e-4
        assert result["finite_difference_step_consistency"] < 1.e-4
    finally:
        model.pencil.close()
