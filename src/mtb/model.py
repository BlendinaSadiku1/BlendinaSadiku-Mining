from dataclasses import dataclass
from typing import Tuple

@dataclass(frozen=True)
class Asteroid:
    asteroid_id: int
    orbit: Tuple[float, ...]
    mass: float
    material: int

@dataclass(frozen=True)
class Visit:
    asteroid_id: int
    arrival: float
    mining_days: float

@dataclass(frozen=True)
class State:
    visits: Tuple[Visit, ...]
    time: float
    fuel: float
    materials: Tuple[float, float, float]
    visited: frozenset
    heuristic: float = 0.0

    @property
    def score(self):
        return min(self.materials)
