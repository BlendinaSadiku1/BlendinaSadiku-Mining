"""V10: budgeted full-route middle-neighborhood search.

All changed routes are replayed, so changed Lambert departure epochs, tank levels
and the entire downstream suffix are checked again. Never claim global optimality.
"""
import random
from .selection import Shortlist
from .local_search import make_visits
from .simulator import replay
from .constants import MISSION_DAYS


def middle_search(prior, db, physics, *, budget=1200, neighbors=24,
                  rounds=3, seed=42, on_improve=None):
    if budget < 0 or neighbors < 1 or rounds < 0:
        raise ValueError('Invalid V10 middle search parameters')
    best = replay(prior.visits, db, physics)
    if budget == 0 or rounds == 0 or len(best.visits) < 3:
        return best, 0
    rng = random.Random(seed)
    near = Shortlist(db)
    attempts = 0
    for iteration in range(rounds):
        improved = False
        visits = best.visits
        ids = [v.asteroid_id for v in visits]
        mining = [v.mining_days for v in visits]
        tof = [0.0] + [visits[k].arrival - (visits[k-1].arrival + visits[k-1].mining_days)
                       for k in range(1,len(visits))]
        limiting = min(range(3), key=lambda x: best.materials[x])
        # Act on the middle of the itinerary as well as its final quarter.
        positions = list(range(1,len(ids)))
        rng.shuffle(positions)
        positions.sort(key=lambda k: (db[ids[k]].material != limiting, k > 3*len(ids)//4))
        for i in positions:
            if attempts >= budget:
                return best, attempts
            excluded = frozenset(ids)
            # Include weak mineral and fuel, not just the original asteroid type.
            proposals = []
            for material in (limiting, 3, db[ids[i]].material):
                for origin in (ids[i-1],ids[i]):
                    proposals.extend(near.nearby(origin,excluded,max(2,neighbors//4),material=material))
            proposals = list(dict.fromkeys(proposals))
            rng.shuffle(proposals)
            trials = []
            for target in proposals[:neighbors]:
                new_ids = ids.copy()
                new_ids[i] = target
                new_mine = mining.copy()
                # Limit mined material to the actual capacity of the new body.
                new_mine[i] = min(new_mine[i],max(1.0,min(60.0,db[target].mass*30.0)))
                trials.append((new_ids,tof,new_mine))
                # Permit bounded TOF adjustment; all downstream arrivals shift.
                for d in (-8.0,8.0):
                    ts=tof.copy()
                    ts[i] += d
                    if ts[i]>=0.1:
                        trials.append((new_ids,ts,new_mine))
            # Reorder two existing visits (also changes the subsequent transfer).
            if i+1<len(ids):
                changed=ids.copy()
                changed[i],changed[i+1]=changed[i+1],changed[i]
                mines=mining.copy()
                mines[i],mines[i+1]=mines[i+1],mines[i]
                trials.append((changed,tof,mines))
            for ids2,tofs2,mines2 in trials:
                if attempts >= budget:
                    return best, attempts
                attempts += 1
                if sum(tofs2[1:])+sum(mines2[1:]) > MISSION_DAYS+1e-8:
                    continue
                try:
                    candidate = replay(make_visits(ids2,tofs2,mines2),db,physics)
                except ValueError:
                    continue
                if candidate.score > best.score + 1e-8:
                    best = candidate
                    improved = True
                    if on_improve:
                        on_improve(best,attempts)
                    break
            if improved:
                break
        if not improved:
            break
    return best,attempts
