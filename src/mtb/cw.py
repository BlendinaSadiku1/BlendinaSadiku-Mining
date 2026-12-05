"""Phase-aware candidate prefilter (Clohessy-Wiltshire relative motion).

For a ship sitting on asteroid d, the relative motion of nearby asteroids in d's
rotating frame is close to linear (CW). For a flight time T the two impulses are
    DV1 = |A(T) dr0 + dv0|,   DV2 = |B(T) dr0|
with A = Phi_rv^-1 Phi_rr and B = Phi_vr - Phi_vv A. No iteration, so every
asteroid in the belt can be screened in milliseconds; the exact Lambert grid
then runs on the best few hundred.
"""
import numpy as np

from .physics import DAY, DV_PER_FUEL

CW_T_DAYS = np.array([5.0, 9.0, 14.0, 20.0, 28.0])   # keep n*T < pi (z-block singular at half period)


def matrices(n, T_s):
    nt = n * T_s
    c, s = np.cos(nt), np.sin(nt)
    k = len(T_s)
    Prr = np.zeros((k, 3, 3))
    Prv = np.zeros((k, 3, 3))
    Pvr = np.zeros((k, 3, 3))
    Pvv = np.zeros((k, 3, 3))
    Prr[:, 0, 0] = 4 - 3 * c
    Prr[:, 1, 0] = 6 * (s - nt)
    Prr[:, 1, 1] = 1.0
    Prr[:, 2, 2] = c
    Prv[:, 0, 0] = s / n
    Prv[:, 0, 1] = 2 * (1 - c) / n
    Prv[:, 1, 0] = 2 * (c - 1) / n
    Prv[:, 1, 1] = (4 * s - 3 * nt) / n
    Prv[:, 2, 2] = s / n
    Pvr[:, 0, 0] = 3 * n * s
    Pvr[:, 1, 0] = 6 * n * (c - 1)
    Pvr[:, 2, 2] = -n * s
    Pvv[:, 0, 0] = c
    Pvv[:, 0, 1] = 2 * s
    Pvv[:, 1, 0] = -2 * s
    Pvv[:, 1, 1] = 4 * c - 3
    Pvv[:, 2, 2] = c
    A = np.linalg.solve(Prv, Prr)
    B = Pvr - np.matmul(Pvv, A)
    return A, B


def screen(belt, r_d, v_d, n_d, t0, cand, D, T_days=CW_T_DAYS):
    """Approximate cost in days (T + D * dv / 10,000) of reaching each candidate."""
    rt, vt = belt.eph(cand, np.full(len(cand), t0))
    xh = r_d / np.linalg.norm(r_d)
    zh = np.cross(r_d, v_d)
    zh = zh / np.linalg.norm(zh)
    yh = np.cross(zh, xh)
    R = np.stack([xh, yh, zh])
    dr = (rt - r_d) @ R.T
    dv = (vt - v_d) @ R.T
    dv[:, 0] += n_d * dr[:, 1]
    dv[:, 1] -= n_d * dr[:, 0]
    A, B = matrices(n_d, T_days * DAY)
    Adr = np.einsum("tij,cj->tci", A, dr)
    dv1 = np.linalg.norm(Adr + dv[None], axis=-1)
    dv2 = np.linalg.norm(np.einsum("tij,cj->tci", B, dr), axis=-1)
    cost = T_days[:, None] + D * (dv1 + dv2) / DV_PER_FUEL
    return cost.min(0)
