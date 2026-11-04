"""Bounded local improvement of an ESA-feasible route.

Move types: replace one asteroid with a nearby unvisited asteroid of the
same resource type; change a leg's TOF; change a stop's mining duration.
Every proposed route is replayed with real Lambert physics and accepted only
if the complete path is feasible and improves the max-min score.
"""
import random
from .model import Visit
from .simulator import replay
from .selection import Shortlist
from .constants import MISSION_DAYS


def make_visits(ids, tofs, mining):
    visits = [Visit(ids[0], 0.0, 0.0)]
    day = 0.0
    for i in range(1, len(ids)):
        arrival = day + tofs[i]
        visits.append(Visit(ids[i], round(arrival, 8), round(mining[i], 8)))
        day = arrival + mining[i]
    return tuple(visits)


def improve_route(state, db, physics, *, budget=900, rounds=3, neighbors=12,
                  seed=42, on_improve=None):
    """Return best feasible state. Budget counts full-route replay attempts.

    No global optimality claim. A reproducible randomized first-improvement
    local search; does not modify incoming state or the saved best file.
    """
    if budget < 0 or rounds < 0 or neighbors < 0:
        raise ValueError('budget, rounds and neighbors must be nonnegative')
    if len(state.visits) < 2 or budget == 0 or rounds == 0:
        return state, 0
    shortlist = Shortlist(db)
    rng = random.Random(seed)
    best = replay(state.visits, db, physics)
    attempts = 0
    for _ in range(rounds):
        improved = False
        ids = [v.asteroid_id for v in best.visits]
        mining = [v.mining_days for v in best.visits]
        tofs = [0.0] + [best.visits[i].arrival -
                          (best.visits[i-1].arrival + best.visits[i-1].mining_days)
                          for i in range(1, len(ids))]
        # Prioritize changes of the material limiting the final score.
        limiting = min(range(3), key=lambda m: best.materials[m])
        indices = list(range(1, len(ids)))
        rng.shuffle(indices)
        indices.sort(key=lambda i: db[ids[i]].material != limiting)
        for i in indices:
            if attempts >= budget:
                return best, attempts
            material = db[ids[i]].material
            excluded = frozenset(ids)
            # Neighborhood around original location; also sample around its
            # predecessor, allowing moves to different orbital regions.
            replacements = shortlist.nearby(ids[i], excluded, neighbors, material=material)
            replacements += shortlist.nearby(ids[i-1], excluded, max(2, neighbors//2), material=material)
            candidates = list(dict.fromkeys(replacements))
            rng.shuffle(candidates)
            variations = []
            for target in candidates:
                changed = ids.copy()
                changed[i] = target
                variations.append((changed, tofs, mining))
            # Fine-tune the flight time to an existing target, with subsequent
            # arrivals recomputed from the same relative flight durations.
            for delta in (-8., -3., -1., 1., 3., 8.):
                new_tofs = tofs.copy()
                new_tofs[i] += delta
                if new_tofs[i] >= 0.1:
                    variations.append((ids, new_tofs, mining))
            # The weak material benefits from longer mining, provided there is
            # available asteroid mass and mission time.
            for delta in (-8., -3., 3., 8.):
                new_mining = mining.copy()
                new_mining[i] += delta
                if 1 <= new_mining[i] <= 60:
                    variations.append((ids, tofs, new_mining))
            for ids2, tofs2, mining2 in variations:
                if attempts >= budget:
                    return best, attempts
                attempts += 1
                if sum(tofs2[1:]) + sum(mining2[1:]) > MISSION_DAYS + 1e-8:
                    continue
                try:
                    candidate = replay(make_visits(ids2, tofs2, mining2), db, physics)
                except ValueError:
                    continue
                if (candidate.score > best.score + 1e-9 or
                    (abs(candidate.score-best.score) <= 1e-9 and
                     candidate.time < best.time - 1e-6)):
                    best = candidate
                    improved = True
                    if on_improve:
                        on_improve(best, attempts)
                    break
            if improved:
                break  # Restart neighborhood on new best trajectory.
        if not improved:
            break
    return best, attempts
