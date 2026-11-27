import numpy as np
from mtb import neighbors, physics as ph


class FakeBelt:
    size = 7
    h = np.array([[0.0, 0.0, 1.0]] * 7)
    a = np.array([1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06]) * 1e11
    v_circ = np.full(7, 10000.0)
    mass = np.array([0.5, 0.7, 0.2, 0.9, 0.7, 0.7, 0.5])
    type = np.array([ph.GOLD, ph.PLATINUM, ph.NICKEL, ph.PROPELLANT,
                     ph.GOLD, ph.PLATINUM, ph.NICKEL])


def test_neighbor_list_has_no_self_or_duplicates():
    belt = FakeBelt()
    result = neighbors.build(belt, k_all=2, k_pt=1, k_prop=1, chunk=3)
    assert result.shape == (belt.size, 4)
    for idx, row in enumerate(result):
        ids = [int(x) for x in row if x >= 0]
        assert idx not in ids
        assert len(ids) == len(set(ids))
        assert all(0 <= x < belt.size for x in ids)


def test_filter_excludes_asteroids_below_min_mass():
    belt = FakeBelt()
    result = neighbors.build(belt, k_all=2, k_pt=1, k_prop=1, chunk=3)
    assert not np.any(result == 2)  # nickel mass 0.2, below threshold 0.4


def test_load_or_build_creates_reusable_cache(tmp_path):
    cache = tmp_path / "neighbors_cache.npy"
    first = neighbors.load_or_build(FakeBelt(), str(cache), k_all=2, k_pt=1, k_prop=1)
    assert cache.exists()
    second = neighbors.load_or_build(FakeBelt(), str(cache), k_all=2, k_pt=1, k_prop=1)
    np.testing.assert_array_equal(first, second)
