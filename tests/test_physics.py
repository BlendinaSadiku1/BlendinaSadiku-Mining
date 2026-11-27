import numpy as np
import pytest
from mtb import physics as ph


class FakeBelt:
    mass = np.array([0.0, 0.6, 0.8, 0.5], dtype=float)
    type = np.array([ph.GOLD, ph.PLATINUM, ph.NICKEL, ph.PROPELLANT])


def test_mining_rate_and_score(monkeypatch):
    # All transfers cost 1000 m/s, i.e. 10% of the tank.
    monkeypatch.setattr(ph, "leg_dv", lambda *args, **kwargs: np.array([1000.0]))
    result = ph.replay(FakeBelt(), [0, 1, 2], [0.0, 10.0, 40.0], [0.0, 18.0, 24.0])
    assert result["valid"]
    assert result["materials"] == pytest.approx([0.0, 0.6, 0.8])
    assert result["score"] == 0.0  # gold is the limiting material
    assert result["end_day"] == 64.0
    assert result["fuel"] == pytest.approx(0.8)


def test_mining_amount_is_capped_by_asteroid_mass(monkeypatch):
    monkeypatch.setattr(ph, "leg_dv", lambda *args, **kwargs: np.array([0.0]))
    result = ph.replay(FakeBelt(), [0, 1], [0.0, 5.0], [0.0, 60.0])
    assert result["valid"]
    assert result["materials"][ph.PLATINUM] == pytest.approx(0.6)


def test_propellant_refuels_but_cannot_exceed_full_tank(monkeypatch):
    monkeypatch.setattr(ph, "leg_dv", lambda *args, **kwargs: np.array([2000.0]))
    result = ph.replay(FakeBelt(), [0, 3], [0.0, 10.0], [0.0, 15.0])
    assert result["valid"]
    assert result["fuel"] == pytest.approx(1.0)
    assert result["materials"] == [0.0, 0.0, 0.0]


def test_duplicate_asteroid_is_rejected(monkeypatch):
    monkeypatch.setattr(ph, "leg_dv", lambda *args, **kwargs: np.array([0.0]))
    result = ph.replay(FakeBelt(), [0, 1, 1], [0.0, 5.0, 12.0], [0.0, 1.0, 1.0])
    assert not result["valid"]


def test_mission_cannot_exceed_1827_days(monkeypatch):
    monkeypatch.setattr(ph, "leg_dv", lambda *args, **kwargs: np.array([0.0]))
    result = ph.replay(FakeBelt(), [0, 1], [0.0, 1820.0], [0.0, 10.0])
    assert not result["valid"]
    assert "after day" in result["reason"]


def test_more_than_60_mining_days_is_rejected(monkeypatch):
    monkeypatch.setattr(ph, "leg_dv", lambda *args, **kwargs: np.array([0.0]))
    result = ph.replay(FakeBelt(), [0, 1], [0.0, 5.0], [0.0, 61.0])
    assert not result["valid"]
    assert "mining days" in result["reason"]


def test_not_enough_fuel_is_rejected(monkeypatch):
    monkeypatch.setattr(ph, "leg_dv", lambda *args, **kwargs: np.array([11000.0]))
    result = ph.replay(FakeBelt(), [0, 1], [0.0, 10.0], [0.0, 18.0])
    assert not result["valid"]
    assert "fuel" in result["reason"]
