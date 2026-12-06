"""Fast consistency checks for the saved ESA route (not a substitute for ESA validation)."""
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "best-10.71.json"


@pytest.fixture(scope="module")
def saved_result():
    if not RESULT.is_file():
        pytest.skip("results/best-10.71.json is not present in this checkout")
    return json.loads(RESULT.read_text(encoding="utf-8"))


def test_route_lengths_and_unique_asteroids(saved_result):
    r = saved_result
    ids, arrival, mine = r["asteroids"], r["arrival_days"], r["mining_days"]
    assert len(ids) == len(arrival) == len(mine) > 1
    assert len(set(ids)) == len(ids)
    assert all(isinstance(i, int) and 0 <= i < 10000 for i in ids)


def test_route_time_and_mining_limits(saved_result):
    r = saved_result
    arrivals, mining = r["arrival_days"], r["mining_days"]
    assert arrivals[0] == 0.0 and mining[0] == 0.0
    assert all(0.0 <= x <= 60.0 for x in mining)
    assert all(arrivals[i] >= arrivals[i - 1] + mining[i - 1] + 0.1 - 1e-8
               for i in range(1, len(arrivals)))
    assert arrivals[-1] + mining[-1] <= 1827.0 + 1e-8
    assert r["last_day"] == pytest.approx(arrivals[-1] + mining[-1])


def test_stored_score_is_minimum_of_three_materials(saved_result):
    r = saved_result
    assert len(r["materials"]) == 3
    assert r["score"] == pytest.approx(min(r["materials"]))
    assert 0.0 <= r["fuel_fraction"] <= 1.0
