import numpy as np
import pytest
from mtb import search


def test_weighted_water_filling_balances_low_material():
    materials = np.array([[1.0, 2.0, 3.0]])
    value = search.projected(materials, np.array([1.0]), (1.0, 1.0, 1.0))
    assert value[0] == pytest.approx(2.0)


def test_water_filling_handles_multiple_candidates():
    materials = np.array([[1.0, 1.0, 1.0], [0.0, 2.0, 2.0]])
    projected = search.projected(materials, np.array([3.0, 1.0]), (1.0, 1.0, 1.0))
    np.testing.assert_allclose(projected, [2.0, 1.0])


def test_tree_path_and_visited():
    tree = search.Tree()
    start = tree.add(-1, 5, 0.0, 0.0)
    second = tree.add(start, 9, 12.0, 18.0)
    third = tree.add(second, 11, 42.0, 9.0)
    assert tree.path(third) == [(5, 0.0, 0.0), (9, 12.0, 18.0), (11, 42.0, 9.0)]
    assert set(tree.visited(third)) == {5, 9, 11}


def test_invalid_fuel_or_mission_time_is_not_selected(monkeypatch):
    from mtb import physics as ph

    class FakeBelt:
        type = np.array([ph.GOLD, ph.PLATINUM])
        mass = np.array([1.0, 0.6])
        def eph(self, ids, days):
            n = len(np.atleast_1d(ids))
            return np.ones((n, 3)), np.zeros((n, 3))

    def fake_lambert(r1, r2, tof_s, iters=48):
        n = len(tof_s)
        return np.zeros((n, 3)), np.zeros((n, 3)), np.ones(n, bool)

    monkeypatch.setattr(ph, "lambert", fake_lambert)
    params = dict(search.DEFAULTS)
    inputs = dict(belt=FakeBelt(), prm=params, r1=np.ones((1, 3)),
                  v1=np.zeros((1, 3)), t0=np.array([1826.0]),
                  f0=np.array([1.0]), m0=np.zeros((1, 3)), tgt=np.array([1]))
    result = search.evaluate(**inputs, T=np.array([[2.0]]))
    assert result["V"][0, 0] == -np.inf
