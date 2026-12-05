
import numpy as np

from mtb import cw


def test_cw_matrices_shapes():
    n = 1e-6
    times = np.array([5.0, 9.0, 14.0]) * 86400

    A, B = cw.matrices(n, times)

    assert A.shape == (3, 3, 3)
    assert B.shape == (3, 3, 3)


def test_cw_matrices_are_finite():
    n = 1e-6
    times = np.array([5.0, 9.0, 14.0]) * 86400

    A, B = cw.matrices(n, times)

    assert np.all(np.isfinite(A))
    assert np.all(np.isfinite(B))


def test_cw_time_grid():
    assert len(cw.CW_T_DAYS) > 0
    assert np.all(cw.CW_T_DAYS > 0)
    assert np.all(np.diff(cw.CW_T_DAYS) > 0)
