
import math
import numpy as np


class Shortlist:
    def __init__(self, asteroids):
        self.asteroids = asteroids
        self.features = {}
        self.groups = {i: [] for i in range(4)}
        for key, ast in asteroids.items():
            o = ast.orbit
            self.features[key] = (math.log(max(o[0], 1.)), o[1], o[2], o[3], o[4])
            self.groups[ast.material].append(key)
        self.scaling = (1., 1.3, 1.3, .25, .25)
        self._scaling = np.asarray(self.scaling, dtype=np.float64)
        self._ids = np.fromiter(asteroids, dtype=np.int64, count=len(asteroids))
        self._features = np.asarray([self.features[int(k)] for k in self._ids], dtype=np.float64)
        self._mats = np.asarray([asteroids[int(k)].material for k in self._ids], dtype=np.int8)
        # V15: asteroid mass. Material 1 is scarce (~3% of the catalogue), so
        # spending a visit on a low-mass body wastes the score bottleneck.
        self._masses = np.asarray([asteroids[int(k)].mass for k in self._ids], dtype=np.float64)
        self._positions = {int(k): i for i, k in enumerate(self._ids)}
        self._group_indices = {m: np.flatnonzero(self._mats == m) for m in range(4)}
        self._cache = {}

    def _rank(self, origin, material, limit, needs):
        indices = (self._group_indices[material] if material is not None
                   else np.arange(len(self._ids)))
        if not len(indices):
            return []
        a = self._features[indices]
        base = self._features[self._positions[origin]]
        diff = np.abs(a - base)
        # V6 uses the shortest circular difference for orbital angles.
        diff[:, 3:5] = np.minimum(diff[:, 3:5], 2 * math.pi - diff[:, 3:5])
        distances = np.sum((diff * self._scaling) ** 2, axis=1)
        # V15: prefer heavier bodies among similarly close ones (search proxy only;
        # Lambert feasibility is still checked exactly by the simulator).
        distances = distances / (0.2 + self._masses[indices])
        if needs is not None:
            bonus = np.array([bool(needs[int(m)]) for m in self._mats[indices]])
            distances[bonus] *= .77
        k = min(int(limit), len(indices))
        # Include all boundary ties to preserve stable V6 ranking.
        if k < len(indices):
            partition = np.argpartition(distances, k - 1)
            threshold = distances[partition[k - 1]]
            chosen = np.flatnonzero(distances <= threshold)
        else:
            chosen = np.arange(len(indices))
        # Sorting by original insertion position on ties matches heapq.nsmallest.
        order = np.lexsort((chosen, distances[chosen]))
        return self._ids[indices[chosen[order[:k]]]].tolist()

    def nearby(self, origin, excluded, count, needs=None, material=None):
        if count <= 0:
            return []
        total = len(self._group_indices[material]) if material is not None else len(self._ids)
        if total == 0:
            return []
        key = (origin, material)
        needed = min(total, max(96, count + len(excluded) + 8))
        # A 'needs' dependent rank MUST NOT reuse a material-only cache.
        cached = self._cache.get(key) if needs is None else None
        if cached is None or len(cached) < needed:
            cached = self._rank(origin, material, needed, needs)
            if needs is None:
                if len(self._cache) > 400:
                    self._cache.clear()
                self._cache[key] = cached
        result = [k for k in cached if k not in excluded][:count]
        # If excluded items exhausted the shortlist, expand to the full group.
        if len(result) < count and len(cached) < total:
            cached = self._rank(origin, material, total, needs)
            if needs is None:
                self._cache[key] = cached
            result = [k for k in cached if k not in excluded][:count]
        return result
