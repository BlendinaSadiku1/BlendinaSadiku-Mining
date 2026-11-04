"""V11: bounded beam of feasible neutral route edits, with diagnostics.

This is not an optimality guarantee. Full route replays check every downstream
Lambert arc. Keep the incumbent separately from exploratory states.
"""
import random
from collections import Counter
from .selection import Shortlist
from .local_search import make_visits
from .simulator import replay
from .constants import MISSION_DAYS


def search_plateau(prior, db, physics, *, budget=1500, width=5, rounds=3,
                   neighbors=16, seed=42, slack=0.05, on_improve=None):
    if budget < 0 or width < 1 or rounds < 0 or neighbors < 1 or slack < 0:
        raise ValueError('Invalid plateau-search parameters')
    incumbent = replay(prior.visits, db, physics)
    counts = Counter()
    if budget == 0 or rounds == 0 or len(incumbent.visits) < 3:
        return incumbent, dict(counts)
    shortlist = Shortlist(db)
    rng = random.Random(seed)
    frontier = [incumbent]
    seen = {tuple((v.asteroid_id, round(v.arrival, 5), round(v.mining_days, 5))
                  for v in incumbent.visits)}
    for r in range(rounds):
        if counts['attempted'] >= budget:
            break
        pool = []
        for parent in frontier:
            if counts['attempted'] >= budget:
                break
            visits = parent.visits
            ids = [v.asteroid_id for v in visits]
            mine = [v.mining_days for v in visits]
            tof = [0.] + [visits[i].arrival - (visits[i-1].arrival + visits[i-1].mining_days)
                           for i in range(1, len(visits))]
            limiter = min(range(3), key=lambda i: parent.materials[i])
            positions = list(range(1, len(ids)))
            rng.shuffle(positions)
            # Prioritize edits before endgame and involving weak material.
            positions.sort(key=lambda i: (db[ids[i]].material != limiter, i >= 3*len(ids)//4))
            for i in positions:
                if counts['attempted'] >= budget:
                    break
                excluded = frozenset(ids)
                choices=[]
                for mat in dict.fromkeys((limiter, 3, db[ids[i]].material)):
                    choices += shortlist.nearby(ids[i-1], excluded, max(2, neighbors//3), material=mat)
                    choices += shortlist.nearby(ids[i], excluded, max(2, neighbors//3), material=mat)
                choices = list(dict.fromkeys(choices))
                rng.shuffle(choices)
                proposals=[]
                for target in choices[:neighbors]:
                    changed = ids.copy(); changed[i] = target
                    durations = mine.copy()
                    durations[i] = min(durations[i], max(1., min(60., 30.*db[target].mass)))
                    proposals.append((changed,tof,durations))
                    # Vary time of flight around changed legs.
                    for delta in (-6., 6.):
                        t = tof.copy(); t[i] += delta
                        if t[i] >= 0.1:
                            proposals.append((changed,t,durations))
                # Neutral time and mining changes can unlock better next edits.
                for delta in (-6., 6.):
                    t=tof.copy();t[i]+=delta
                    if t[i]>=0.1:
                        proposals.append((ids,t,mine))
                    m=mine.copy();m[i]+=delta
                    if 1 <= m[i] <= 60:
                        proposals.append((ids,tof,m))
                for ids2,t2,m2 in proposals:
                    if counts['attempted'] >= budget:
                        break
                    counts['attempted'] += 1
                    if sum(t2[1:])+sum(m2[1:]) > MISSION_DAYS+1e-8:
                        counts['over_time'] += 1
                        continue
                    route=make_visits(ids2,t2,m2)
                    signature = tuple((v.asteroid_id, round(v.arrival, 5), round(v.mining_days, 5)) for v in route)
                    if signature in seen:
                        counts['duplicate'] += 1
                        continue
                    seen.add(signature)
                    try:
                        state = replay(route, db, physics)
                    except ValueError:
                        counts['infeasible_transfer_or_fuel'] += 1
                        continue
                    counts['feasible'] += 1
                    if state.score > incumbent.score + 1e-8:
                        incumbent=state
                        counts['improvements'] += 1
                        if on_improve:
                            on_improve(incumbent,counts['attempted'])
                    # Retain slightly worse/neutral intermediate solutions for next round.
                    if state.score + slack >= incumbent.score:
                        counts['eligible'] += 1
                        pool.append(state)
                    else:
                        counts['below_score_band'] += 1
        if not pool:
            counts['empty_rounds'] += 1
            break
        # Encourage both strong material balance and useful fuel/time reserves.
        pool.sort(key=lambda s: (s.score, sum(s.materials), s.fuel, -s.time),reverse=True)
        next_frontier=[]
        used=set()
        for state in pool:
            # Diversity by asteroid-ID sequence, not merely a timing variation.
            fingerprint=tuple(v.asteroid_id for v in state.visits)
            if fingerprint in used:
                continue
            used.add(fingerprint)
            next_frontier.append(state)
            if len(next_frontier) >= width:
                break
        frontier=next_frontier or pool[:width]
        counts['rounds_completed'] += 1
    return incumbent, dict(counts)
