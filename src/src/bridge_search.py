
from collections import Counter
import math
import random
from .constants import MAX_DELTA_V, MISSION_DAYS
from .selection import Shortlist
from .simulator import replay
from .local_search import make_visits


def bridge_search(prior, db, physics, *, budget=3000, neighbors=48, rounds=3,
                  beam=6, seed=42, shifts=(-15., -8., -4., 0., 4., 8., 15.),
                  on_improve=None):
    if budget < 0 or neighbors < 1 or rounds < 0 or beam < 1:
        raise ValueError('Invalid bridge-search parameters')
    best = replay(prior.visits, db, physics)
    stats = Counter()
    if budget == 0 or rounds == 0 or len(best.visits) < 4:
        return best, dict(stats)
    near = Shortlist(db)
    rng = random.Random(seed)
    frontier = [best]
    seen = {tuple((v.asteroid_id,round(v.arrival,5),round(v.mining_days,5)) for v in best.visits)}

    for rnd in range(rounds):
        pool = []
        for parent in frontier:
            if stats['attempted'] >= budget:
                break
            vv = parent.visits
            ids = [v.asteroid_id for v in vv]
            mines = [v.mining_days for v in vv]
            tofs = [0.] + [vv[j].arrival-(vv[j-1].arrival+vv[j-1].mining_days)
                           for j in range(1,len(vv))]
            weakest = min(range(3),key=lambda k:parent.materials[k])
            positions = list(range(1,len(ids)-1))
            rng.shuffle(positions)
            positions.sort(key=lambda j:(db[ids[j]].material != weakest,j >= len(ids)*3//4))
            excluded = frozenset(ids)
            for i in positions:
                if stats['attempted'] >= budget:
                    break
                old_type = db[ids[i]].material
                # Fuel at the preceding asteroid is known exactly from prefix.
                prefix = replay(vv[:i], db, physics)
                targets = []
                # Retain same-type options; explore gold/weak type and fuel bridges.
                for typ in dict.fromkeys((weakest,old_type,3)):
                    targets.extend(near.nearby(ids[i-1],excluded,max(3,neighbors//4),material=typ))
                    targets.extend(near.nearby(ids[i+1],excluded,max(3,neighbors//4),material=typ))
                targets = list(dict.fromkeys(targets))[:neighbors]
                # Seek high-yield alternatives before using Lambert on two legs.
                targets.sort(key=lambda k:(db[k].material==weakest,
                              db[k].mass), reverse=True)
                for target in targets:
                    if stats['attempted'] >= budget:
                        break
                    # Keep mining time unless the target is depleted sooner.
                    mineday = min(mines[i], max(1.,min(60.,30.*db[target].mass)))
                    if mineday < 1.: continue
                    # Shift changed stop's arrival, preserve successor's arrival
                    # by counter-adjusting the following leg and mining stay.
                    for shift in shifts:
                        if stats['attempted'] >= budget:
                            break
                        stats['attempted'] += 1
                        t1 = tofs[i]+shift
                        t2 = tofs[i+1]-shift+(mines[i]-mineday)
                        if t1 < .1 or t2 < .1:
                            stats['invalid_tof'] += 1
                            continue
                        arrival = vv[i-1].arrival+vv[i-1].mining_days+t1
                        departure = arrival+mineday
                        dv1 = physics.delta_v(ids[i-1],target,
                                              round(vv[i-1].arrival+vv[i-1].mining_days,8),
                                              round(t1,8))
                        if not math.isfinite(dv1) or dv1 > MAX_DELTA_V*prefix.fuel + 1e-7:
                            stats['inbound_expensive'] += 1
                            continue
                        dv2 = physics.delta_v(target,ids[i+1],round(departure,8),round(t2,8))
                        postfuel = prefix.fuel-dv1/MAX_DELTA_V
                        if db[target].material == 3:
                            postfuel = min(1.,postfuel+min(db[target].mass,mineday/30.))
                        if not math.isfinite(dv2) or dv2 > MAX_DELTA_V*postfuel+1e-7:
                            stats['outbound_expensive'] += 1
                            continue
                        # Passing two arcs individually does not guarantee enough
                        # fuel. Only authoritative replay can decide feasibility.
                        newids = ids.copy(); newids[i]=target
                        newmines = mines.copy();newmines[i]=mineday
                        newtofs = tofs.copy();newtofs[i]=t1;newtofs[i+1]=t2
                        if sum(newtofs[1:])+sum(newmines[1:]) > MISSION_DAYS+1e-7:
                            stats['over_time'] += 1
                            continue
                        visits=make_visits(newids,newtofs,newmines)
                        signature=tuple((v.asteroid_id,round(v.arrival,5),round(v.mining_days,5)) for v in visits)
                        if signature in seen:
                            stats['duplicate'] += 1
                            continue
                        seen.add(signature)
                        try:
                            state=replay(visits,db,physics)
                        except ValueError:
                            stats['failed_replay'] += 1
                            continue
                        stats['feasible'] += 1
                        if state.score > best.score + 1e-5:
                            best=state
                            stats['meaningful_improvements']+=1
                            if on_improve: on_improve(best,stats['attempted'])
                        # allow neutral steps if fuel or shorter flight enables
                        # later editing; protect benchmark best independently.
                        if state.score >= best.score-0.20:
                            pool.append(state)
                            stats['eligible'] += 1
        if not pool:
            stats['empty_rounds']+=1
            break
        # Preserve material mass, fuel, and timing diversity across branches.
        pool.sort(key=lambda s:(s.score,sum(s.materials),s.fuel,-s.time),reverse=True)
        picks=[]; locations=set()
        for s in pool:
            seq=tuple(v.asteroid_id for v in s.visits)
            if seq in locations:continue
            locations.add(seq);picks.append(s)
            if len(picks)>=beam:break
        frontier=picks
        stats['rounds_completed']+=1
    return best,dict(stats)
