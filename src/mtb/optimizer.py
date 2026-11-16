
from dataclasses import dataclass
import math
import random
from .constants import MISSION_DAYS, MAX_DELTA_V
from .simulator import start_state, extend
from .selection import Shortlist

@dataclass
class Config:
    beam_width: int = 10
    neighbor_count: int = 60
    branch_factor: int = 7
    steps: int = 120
    restarts: int = 2
    seed: int = 42
    tof_options: tuple = (3., 7., 12., 20., 35., 55., 80., 110.)
    mine_options: tuple = (5., 12., 20., 30.)
    fuel_reserve: float = 0.18
    fuel_slots: float = 0.35
    elite_width: int = 4
    retain_per_target: int = 2
    target_fuel_levels: tuple = (0.32, 0.6, 0.9, 1.0)
    adaptive_tof: bool = True
    # V4: diversify each search layer instead of keeping only the top global states.
    diversity_fraction: float = 0.35
    fuel_guard: float = 0.12
    fuel_escape_candidates: int = 8
    fuel_escape_tofs: tuple = (7., 20., 35., 55., 80., 110., 145.)
    # V5 dynamic branching: extend low-fuel opportunities and short-horizon options.
    horizon_bonus: bool = True
    exploration_fraction: float = 0.18
    random_candidates_per_type: int = 0
    global_random_candidates: int = 0


def search_score(state):
    """Lower-material progress + tank and remaining mission potential."""
    a, b, c = sorted(state.materials)
    # Ranking sorted amounts keeps low resource as priority without flattening
    # all positive future states to zero when an element is still missing.
    balanced = 2.8*a + 0.85*b + 0.20*c
    # A propellant stop has no immediate objective, so score fuel as the ability
    # to access more destinations, especially when tank is critically low.
    fuel = state.fuel
    fuel_benefit = 0.34 * fuel + 0.95 * min(fuel, 0.48)
    critical = max(0.0, 0.25-fuel)
    risk = 1.25 * critical**2
    # Explicitly reward balanced progress per mission day, yet keep routes
    # with usable reserves alive long enough to reach fuel deposits.
    return balanced + fuel_benefit - risk - 0.00022*state.time


def _candidate_ids(state, db, shortlist, cfg, rng):
    """Quota shortlist: fuel and each material can compete every turn."""
    current = state.visits[-1].asteroid_id
    excluded = state.visited
    per_type = max(6, math.ceil(cfg.neighbor_count/4))
    found = []
    # Request neighbors separately for each type; broad pooled neighbors could
    # otherwise exclude reachable fuel asteroids completely.
    for material in (3, 0, 1, 2):
        found.extend(shortlist.nearby(current, excluded, per_type, material=material))
    # V15: bias the general pool toward the material(s) currently at the minimum,
    # since score = min(materials). This uses the previously unused `needs` hook.
    lowest = min(state.materials)
    needs = {m: (m < 3 and state.materials[m] <= lowest + 1e-9) for m in range(4)}
    found.extend(shortlist.nearby(current, excluded, max(8,cfg.neighbor_count//4), needs=needs))
    # Allow non-nearest fuel opportunities to be explored on restarts.
    # Avoid scanning every asteroid at each move: shortlist already partitions IDs.
    fuels = shortlist.groups[3]
    if fuels:
        for _ in range(6):
            k = fuels[rng.randrange(len(fuels))]
            if k not in excluded: found.append(k)
    # V13: sample non-nearest asteroids each step. The original orbit-distance
    # shortlist is a proxy, not a Lambert-optimality guarantee. All sampled
    # moves still pass the exact same physical feasibility checks.
    if cfg.random_candidates_per_type:
        for material in (3, 0, 1, 2):
            group=shortlist.groups[material]
            if not group:continue
            for _ in range(cfg.random_candidates_per_type):
                k=group[rng.randrange(len(group))]
                if k not in excluded:found.append(k)
    if cfg.global_random_candidates:
        ids=list(db)
        for _ in range(cfg.global_random_candidates):
            k=ids[rng.randrange(len(ids))]
            if k not in excluded:found.append(k)
    return list(dict.fromkeys(found))


def _mine_choices(asteroid, state, fuel_after_transfer, cfg):
    full = max(1., min(60., asteroid.mass * 30.))
    choices = list(cfg.mine_options) + [full]
    if asteroid.material == 3:
        # Mining just enough to recover a useful reserve or top off the tank.
        choices += [max(1., 30.*(target-fuel_after_transfer))
                    for target in (cfg.fuel_reserve, .50, .85, 1.)]
    else:
        # Prefer increments that catch the current minimum material.
        target = max(state.materials)
        need = max(1.,30.*(target-state.materials[asteroid.material]))
        choices.append(need)
    # Multiple fuel stopping levels matter: shorter mining avoids wasting days;
    # longer mining can enable a transfer impossible with a smaller fill.
    if asteroid.material == 3:
        choices += [max(1.,30.*(target-fuel_after_transfer)) for target in cfg.target_fuel_levels]
    return sorted({round(max(1.,min(full,d)),6) for d in choices})


def escape_has_fuel(state, db, physics, shortlist, cfg):
    """Check a few nearby *unvisited* propellant targets after a move.

    This is a soft ranking signal, not an ESA feasibility constraint. A low-fuel
    branch without an escape remains eligible for the beam, but is penalized.
    """
    if state.fuel > cfg.fuel_guard:
        return True
    origin = state.visits[-1].asteroid_id
    choices = shortlist.nearby(origin, state.visited,
                               cfg.fuel_escape_candidates, material=3)
    for target in choices:
        for tof in cfg.fuel_escape_tofs:
            if state.time + tof + 1. > MISSION_DAYS:
                continue
            dv = physics.delta_v(origin,target,round(state.time,8),tof)
            if math.isfinite(dv) and dv <= state.fuel * MAX_DELTA_V + 1e-8:
                return True
    return False


def branch_value(state, db, physics, shortlist, cfg):
    score = search_score(state)
    if state.fuel < cfg.fuel_guard and state.time < MISSION_DAYS - 20:
        if not escape_has_fuel(state,db,physics,shortlist,cfg):
            # Protect paths able to refuel after mining, without dropping a
            # valuable complete trajectory merely because it ends nearly empty.
            score -= 0.55
    return score


def diverse_beam(candidate, width, cfg):
    """Keep quality AND several distinct kinds of promising trajectories.

    V13 bug: the reserved diversity slots were filled from the fuel-ranked
    list first, leaving no slots for balance or geographical diversity.
    A round-robin over the three criteria fixes that starvation.
    """
    if not candidate or width <= 0:
        return []
    ranked = sorted(candidate, key=search_score, reverse=True)
    unique = []
    seen = set()
    for state in ranked:
        sig = (state.visits[-1].asteroid_id, int(state.time // 6),
               tuple(int(5*m) for m in state.materials), int(6*state.fuel))
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(state)
    ndiv = min(len(unique), max(0, round(width * cfg.diversity_fraction)))
    nquality = max(0, width - ndiv)
    result, used = [], set()

    def add(state):
        if id(state) in used or len(result) >= width:
            return False
        used.add(id(state))
        result.append(state)
        return True

    for state in unique[:nquality]:
        add(state)

    by_fuel = sorted(unique, key=lambda s: (s.fuel, s.score), reverse=True)
    by_balance = sorted(unique, key=lambda s: (min(s.materials),
                                               sum(s.materials), s.fuel), reverse=True)
    by_location = []
    locations = set()
    for state in unique:
        loc = state.visits[-1].asteroid_id
        if loc not in locations:
            locations.add(loc)
            by_location.append(state)

    # Select one candidate per category per cycle, skipping already-chosen
    # states. Never let the fuel bucket consume all diversity positions.
    buckets = (by_balance, by_location, by_fuel)
    cursors = [0, 0, 0]
    while len(result) < width:
        added = False
        for i, bucket in enumerate(buckets):
            while cursors[i] < len(bucket) and id(bucket[cursors[i]]) in used:
                cursors[i] += 1
            if cursors[i] < len(bucket):
                added |= add(bucket[cursors[i]])
                cursors[i] += 1
            if len(result) >= width:
                break
        if not added:
            break
    for state in unique:
        if len(result) >= width:
            break
        add(state)
    return result


def feasible_moves(state, db, physics, shortlist, cfg, rng):
    output=[]
    origin=state.visits[-1].asteroid_id
    for target in _candidate_ids(state,db,shortlist,cfg,rng):
        asteroid=db[target]
        tofs = cfg.tof_options
        if cfg.adaptive_tof and state.fuel < 0.38:
            # Broader flight times may uncover much cheaper Lambert arcs.
            tofs = tuple(sorted(set(tofs + (15., 45., 70., 145., 190.))))
        if cfg.horizon_bonus and MISSION_DAYS - state.time < 150:
            # Near the deadline, include fast transfers that were absent from
            # the coarse default grid; each remains Lambert-validated.
            tofs = tuple(sorted(set(tofs + (1., 2., 5., 9., 16., 28., 42.))))
        for tof in tofs:
            if state.time + tof + 1 > MISSION_DAYS:
                continue
            dv=physics.delta_v(origin,target,round(state.time,8),tof)
            if not math.isfinite(dv) or dv > MAX_DELTA_V*state.fuel + 1e-8:
                continue
            postfuel=state.fuel - dv/MAX_DELTA_V
            for duration in _mine_choices(asteroid,state,postfuel,cfg):
                if state.time + tof + duration > MISSION_DAYS:
                    continue
                new=extend(state,target,tof,duration,db,physics)
                if new is None:
                    continue
                output.append((search_score(new)+rng.uniform(-0.004,0.004),new))
    output.sort(key=lambda x:x[0],reverse=True)
    # Keep alternative mining durations, and protect fuel routes from being
    # crowded out by instantaneous gold/platinum/nickel improvements.
    selected=[]; counts={}; fuel_count=0
    fuel_paths = [s for _,s in output if db[s.visits[-1].asteroid_id].material == 3]
    if fuel_paths:
        reserve = max(1, min(cfg.branch_factor//3, int(cfg.branch_factor*cfg.fuel_slots)))
        for s in fuel_paths:
            key=s.visits[-1].asteroid_id
            if counts.get(key,0)>=cfg.retain_per_target:continue
            selected.append(s);counts[key]=counts.get(key,0)+1;fuel_count+=1
            if fuel_count>=reserve:break
    for _,s in output:
        key=s.visits[-1].asteroid_id
        if s in selected or counts.get(key,0)>=cfg.retain_per_target:continue
        selected.append(s);counts[key]=counts.get(key,0)+1
        if len(selected)>=cfg.branch_factor:break
    # Re-rank shortlisted branches by post-visit escape feasibility, so that
    # affordable fueling detours can beat dead-ends with identical immediate gain.
    return sorted(selected,key=lambda s:branch_value(s,db,physics,shortlist,cfg),reverse=True)


def optimize(db, physics, start_ids, cfg, on_improve=None, warm_states=()):
    shortlist=Shortlist(db)
    rng=random.Random(cfg.seed)
    best=None
    for start_id in start_ids:
        if start_id not in db: raise ValueError('Unknown start asteroid %s'%start_id)
        for restart in range(cfg.restarts):
            beam=[start_state(start_id)]
            elites=[]
            if best is None:best=beam[0]
            for step in range(cfg.steps):
                candidate=[]
                for s in beam:
                    candidate.extend(feasible_moves(s,db,physics,shortlist,cfg,rng))
                if not candidate:break
                # Elite preservation: do not lose a viable low-score fuel route
                # just because its material payoff needs two more visits.
                candidate.extend(elites)
                beam=diverse_beam(candidate,cfg.beam_width,cfg)
                fuel_states=[s for s in candidate if s.fuel>=cfg.fuel_reserve]
                elites=[]
                elite_keys=set()
                for es in sorted(fuel_states,key=lambda x:(x.fuel,x.score),reverse=True):
                    key=(es.visits[-1].asteroid_id,len(es.visits),int(es.time//15))
                    if key in elite_keys:continue
                    elite_keys.add(key);elites.append(es)
                    if len(elites)>=cfg.elite_width:break
                for s in beam + elites:
                    if (s.score, sum(s.materials),s.fuel) > (best.score,sum(best.materials),best.fuel):
                        best=s
                        if on_improve:on_improve(best)
    # A separate continuation pass on previously saved solutions. This is not
    # a replacement for global search: its job is to spend remaining days or
    # fuel while retaining full ESA physical feasibility.
    for seed_state in warm_states:
        if best is None or seed_state.score > best.score:
            best=seed_state
        beam=[seed_state]
        for step in range(min(cfg.steps, max(1, int((MISSION_DAYS-seed_state.time)/2)))):
            candidate=[]
            for s in beam:
                candidate.extend(feasible_moves(s,db,physics,shortlist,cfg,rng))
            if not candidate:break
            beam=diverse_beam(candidate,cfg.beam_width,cfg)
            for s in beam:
                if (s.score,sum(s.materials),s.fuel)>(best.score,sum(best.materials),best.fuel):
                    best=s
                    if on_improve:on_improve(best)
    return best
