"""Focused checks for an independent pole or projected-state job."""

from pathlib import Path

import numpy as np

from audit_surace_finite_coupling import ZeroModeBranch
from run_extension import nearest_poles, projected_rows
from smooth_response import DISTANCES


def test_pole_search_needs_no_spike_cache_or_lu():
    model = ZeroModeBranch(12)
    result = nearest_poles(model, 12, 8)
    assert model.pencil is None
    assert result["dense_pole_error"] < 2e-8
    assert result["poles"][0]["right_kernel_residual"] < 1e-10
    assert result["poles"][0]["residue_norm"] > 1e-12


def test_projected_jobs_reproduce_combined_driver_projection():
    model = ZeroModeBranch(12)
    rows = list(projected_rows(model, 12, [0., -.04, .04]))
    one = list(projected_rows(model, 12, [-.04]))[0]
    assert rows[1] == one
    assert model.pencil is None
    assert rows[0]["projected"]["fidelity"] > 1. - 1e-12
    assert rows[1]["projected"]["residual"] < 1e-10
    assert len(rows[1]["projected"]["ref_entropy"]) == 8
    assert rows[1]["projected"]["entropy"] > 0.


def test_grace_grid_matches_l24_reference():
    signed = np.loadtxt(Path(__file__).with_name("grace_grid.dat"))
    crossover = DISTANCES[(DISTANCES >= .02) & (DISTANCES <= .16)]
    distances = np.unique(np.r_[DISTANCES[::2], crossover, DISTANCES[-1]])
    assert len(signed) == 45
    np.testing.assert_array_equal(np.sort(signed), np.sort(np.r_[0., -distances, distances]))
