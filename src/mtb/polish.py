
import numpy as np

from . import physics as ph
from . import search


def as_lists(path):
    return [a for a, _, _ in path], [float(x) for _, x, _ in path], [float(x) for _, _, x in path]


def score_of(belt, path, margin=0.0):
    ids, arr, mine = as_lists(path)
    rep = ph.replay(belt, ids, arr, mine, fuel_margin=margin)
    return (rep["score"] if rep["valid"] else -1.0), rep


def prefix_start(belt, path, k):
    ids, arr, mine = as_lists(path[:k + 1])
    rep = ph.replay(belt, ids, arr, mine)
    if not rep["valid"]:
        return None
    return path[:k + 1], rep["fuel"], rep["materials"]


def lns_tails(belt, nb, prm, pool, path, cuts, log=print, rounds=1):
    best, _ = score_of(belt, path)
    for rnd in range(rounds):
        improved = False
        for k in cuts:
            if k < 1 or k >= len(path) - 1:
                continue
            start = prefix_start(belt, path, k)
            if start is None:
                continue
            S, p = search.run(belt, nb, prm, pool, start=start, log=lambda s: None,
                              label="lns k=%d" % k)
            if p is None:
                continue
            real, _ = score_of(belt, p)
            log("  LNS round %d cut %2d: tail score %.6f (best %.6f)" % (rnd + 1, k, real, best))
            if real > best + 1e-9:
                best, path = real, p
                improved = True
                log("  LNS NEW BEST %.9f (%d visits)" % (best, len(path)))
        if not improved:
            break
    return best, path


def simulate(belt, ids, tofs, w0, end_margin=1e-6, fuel_margin=1e-4):
    """Fixed order, fixed policy (material stops mined fully, propellant fills the tank,
    the last stop mines the time left). Returns (score, path) or (-1, None) if infeasible."""
    fuel = 1.0
    mat = [0.0, 0.0, 0.0]
    path = [(ids[0], 0.0, w0)]
    t = w0
    last = len(ids) - 1
    for k in range(1, len(ids)):
        arr = t + tofs[k - 1]
        if tofs[k - 1] < 0.5 or arr > ph.MISSION_DAYS - end_margin:
            return -1.0, None
        dv = float(ph.leg_dv(belt, ids[k - 1], t, ids[k], arr, iters=60)[0])
        fuel -= dv / ph.DV_PER_FUEL
        if not (fuel >= fuel_margin):
            return -1.0, None
        a = ids[k]
        left = ph.MISSION_DAYS - end_margin - arr
        if belt.type[a] == ph.PROPELLANT:
            m = min(ph.MINE_FULL_DAYS * min(belt.mass[a], 1.0 - fuel), left)
            fuel = min(1.0, fuel + m / ph.MINE_FULL_DAYS)
        else:
            m = min(ph.MINE_FULL_DAYS * belt.mass[a], left)
            mat[belt.type[a]] += m / ph.MINE_FULL_DAYS
        if k == last and belt.type[a] != ph.PROPELLANT:
            m = min(ph.MAX_MINING_DAYS, max(m, 0.0))
        m = max(m, 0.0)
        path.append((a, arr, m))
        t = arr + m
    return min(mat), path


def retime(belt, path, log=print, steps=(2.0, 1.0, 0.5, 0.25, 0.1), max_rounds=6):
    """Coordinate search on flight times with the stop order fixed. Accepts a move only if
    the real score goes up (or stays equal while the mission gets shorter)."""
    ids = [a for a, _, _ in path]
    tofs = [path[k][1] - (path[k - 1][1] + path[k - 1][2]) for k in range(1, len(path))]
    w0 = path[0][2]
    best, bpath = simulate(belt, ids, tofs, w0)
    if bpath is None:
        return score_of(belt, path)[0], path
    for rnd in range(max_rounds):
        improved = False
        for st in steps:
            for k in range(len(tofs) - 1, -1, -1):
                for d in (-st, st):
                    trial = list(tofs)
                    trial[k] += d
                    s, p = simulate(belt, ids, trial, w0)
                    if p is not None and s > best + 1e-10:
                        best, bpath, tofs = s, p, trial
                        improved = True
        log("  retime round %d: score %.9f" % (rnd + 1, best))
        if not improved:
            break
    return best, bpath


def finalize(belt, path, end_margin=1e-6, fuel_margin=1e-5):
    """Pull the mission end a hair before day 1827; check fuel margin on every leg."""
    path = [tuple(x) for x in path]
    a, arr, mine = path[-1]
    end = arr + mine
    if end > ph.MISSION_DAYS - end_margin:
        path[-1] = (a, arr, max(0.0, ph.MISSION_DAYS - end_margin - arr))
    sc, rep = score_of(belt, path, margin=fuel_margin)
    return sc, path, rep
