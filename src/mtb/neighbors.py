"""Static candidate lists: for every asteroid, the asteroids whose orbits are
close (orbit plane + size). Phase (where they are on the orbit) changes with
time, so the search still tests every candidate with Lambert at many flight times.

Distance metric (m/s, rough cost of matching the orbit):
    v_circ * sqrt(plane_angle^2 + (0.5 * da / a)^2)
"""
import numpy as np

from .physics import PLATINUM, PROPELLANT


def build(belt, k_all=360, k_pt=60, k_prop=50, min_mass=0.4, min_mass_prop=0.3,
          min_mass_pt=0.3, chunk=400):
    keep = np.where(belt.type == PROPELLANT, belt.mass >= min_mass_prop,
                    np.where(belt.type == PLATINUM, belt.mass >= min_mass_pt, belt.mass >= min_mass))
    pool = np.nonzero(keep)[0]
    is_pt = belt.type[pool] == PLATINUM
    is_pr = belt.type[pool] == PROPELLANT
    kmax = k_all + k_pt + k_prop
    out = np.full((belt.size, kmax), -1, dtype=np.int32)
    hp = belt.h[pool]
    ap = belt.a[pool]
    for s in range(0, belt.size, chunk):
        rows = np.arange(s, min(belt.size, s + chunk))
        ang = np.arccos(np.clip(belt.h[rows] @ hp.T, -1.0, 1.0))
        da = (ap[None, :] - belt.a[rows][:, None]) / belt.a[rows][:, None]
        d = belt.v_circ[rows][:, None] * np.sqrt(ang ** 2 + (0.5 * da) ** 2)
        d[pool[None, :] == rows[:, None]] = np.inf
        for r_i, row in enumerate(rows):
            dr = d[r_i]
            picks = [np.argpartition(dr, k_all)[:k_all]]
            for mask, k in ((is_pt, k_pt), (is_pr, k_prop)):
                sub = np.nonzero(mask)[0]
                kk = min(k, len(sub) - 1)
                picks.append(sub[np.argpartition(dr[sub], kk)[:kk]])
            sel = np.unique(np.concatenate(picks))
            sel = sel[np.isfinite(dr[sel])]
            sel = sel[np.argsort(dr[sel])]          # nearest first
            out[row, :len(sel)] = pool[sel]
    return out


def load_or_build(belt, cache_path, **kw):
    import os
    if os.path.exists(cache_path):
        return np.load(cache_path)
    nb = build(belt, **kw)
    np.save(cache_path, nb)
    return nb
