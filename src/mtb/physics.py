import numpy as np

G = 6.67430e-11
SUN_MASS = 1.989e30
STAR_MASS = 8.98266512e-2 * SUN_MASS
MU = G * STAR_MASS                 # TRAPPIST-1
DAY = 86400.0
DV_PER_FUEL = 10000.0              # 1.0 tank = 10,000 m/s
MINE_FULL_DAYS = 30.0              # 1 unit of mass per 30 days
MISSION_DAYS = 1827.0
MAX_MINING_DAYS = 60.0
GOLD, PLATINUM, NICKEL, PROPELLANT = 0, 1, 2, 3
TYPE_NAMES = ("Gold", "Platinum", "Nickel", "Propellant")


class Belt(object):
    """The 10,000 asteroids of candidates.txt."""

    def __init__(self, path):
        d = np.loadtxt(path)
        d = d[np.argsort(d[:, 0])]
        if not np.all(d[:, 0].astype(int) == np.arange(len(d))):
            raise ValueError("asteroid ids must be 0..N-1")
        self.size = len(d)
        self.a, self.e, self.i = d[:, 1], d[:, 2], d[:, 3]
        self.W, self.w, self.M0 = d[:, 4], d[:, 5], d[:, 6]
        self.mass = d[:, 7].copy()
        self.type = d[:, 8].astype(int)
        self.n = np.sqrt(MU / self.a ** 3)
        self.b = np.sqrt(1.0 - self.e ** 2)
        cW, sW = np.cos(self.W), np.sin(self.W)
        cw, sw = np.cos(self.w), np.sin(self.w)
        ci, si = np.cos(self.i), np.sin(self.i)
        # perifocal (x, y) -> inertial, columns P and Q
        self.P = np.stack([cW * cw - sW * sw * ci, sW * cw + cW * sw * ci, sw * si], -1)
        self.Q = np.stack([-cW * sw - sW * cw * ci, -sW * sw + cW * cw * ci, cw * si], -1)
        self.h = np.stack([si * sW, -si * cW, ci], -1)   # unit orbit normal
        self.v_circ = np.sqrt(MU / self.a)

    def eph(self, idx, days):
        """Position (m) and velocity (m/s) of asteroids idx at mission days.
        idx and days are 1-D arrays of the same length (or scalars)."""
        idx = np.atleast_1d(np.asarray(idx))
        t = np.atleast_1d(np.asarray(days, dtype=float)) * DAY
        a, e, n, b = self.a[idx], self.e[idx], self.n[idx], self.b[idx]
        M = self.M0[idx] + n * t
        E = M + e * np.sin(M)
        for _ in range(4):
            E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        cE, sE = np.cos(E), np.sin(E)
        x, y = a * (cE - e), a * b * sE
        k = n * a / (1.0 - e * cE)
        vx, vy = -k * sE, k * b * cE
        P, Q = self.P[idx], self.Q[idx]
        pos = P * x[:, None] + Q * y[:, None]
        vel = P * vx[:, None] + Q * vy[:, None]
        return pos, vel


def _stumpff(z):
    az = np.abs(z)
    s = np.sqrt(az)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        Cp = (1.0 - np.cos(s)) / az
        Sp = (s - np.sin(s)) / (az * s)
        Cn = (np.cosh(s) - 1.0) / az
        Sn = (np.sinh(s) - s) / (az * s)
    C = np.where(z > 0, Cp, Cn)
    S = np.where(z > 0, Sp, Sn)
    small = az < 1e-2
    if small.any():
        z2 = z * z
        Cs = 0.5 - z / 24.0 + z2 / 720.0 - z2 * z / 40320.0 + z2 * z2 / 3628800.0
        Ss = 1.0 / 6.0 - z / 120.0 + z2 / 5040.0 - z2 * z / 362880.0 + z2 * z2 / 39916800.0
        C = np.where(small, Cs, C)
        S = np.where(small, Ss, S)
    return C, S


Z_LO = -60.0                       # below this: strongly hyperbolic, never a useful leg
Z_HI = 4.0 * np.pi ** 2 - 1e-9     # zero-revolution upper limit


def lambert(r1, r2, tof_s, mu=MU, iters=48):
    """Zero-rev prograde Lambert on flat arrays: r1, r2 (N, 3), tof_s (N,).
    Returns v1 (N, 3), v2 (N, 3), ok (N,)."""
    r1 = np.asarray(r1, float)
    r2 = np.asarray(r2, float)
    tof = np.asarray(tof_s, float)
    n1 = np.sqrt(np.einsum("ij,ij->i", r1, r1))
    n2 = np.sqrt(np.einsum("ij,ij->i", r2, r2))
    cz = r1[:, 0] * r2[:, 1] - r1[:, 1] * r2[:, 0]
    cosd = np.clip(np.einsum("ij,ij->i", r1, r2) / (n1 * n2), -1.0, 1.0)
    dth = np.arccos(cosd)
    dth = np.where(cz < 0, 2.0 * np.pi - dth, dth)          # prograde
    with np.errstate(divide="ignore", invalid="ignore"):
        A = np.sin(dth) * np.sqrt(n1 * n2 / (1.0 - np.cos(dth)))
    sqmu_t = np.sqrt(mu) * tof
    s12 = n1 + n2

    def F(z):
        C, S = _stumpff(z)
        y = s12 + A * (z * S - 1.0) / np.sqrt(C)
        neg = y < 0
        yy = np.where(neg, 0.0, y)
        val = (yy / C) ** 1.5 * S + A * np.sqrt(yy) - sqmu_t
        return np.where(neg, -np.inf, val), yy

    lo = np.full(tof.shape, Z_LO)
    hi = np.full(tof.shape, Z_HI)
    flo, _ = F(lo)
    ok = (flo < 0) & np.isfinite(A)
    with np.errstate(invalid="ignore", over="ignore"):
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            fm, _ = F(mid)
            up = fm < 0
            lo = np.where(up, mid, lo)
            hi = np.where(up, hi, mid)
        z = 0.5 * (lo + hi)
        _, y = F(z)
        f = 1.0 - y / n1
        g = A * np.sqrt(y / mu)
        gd = 1.0 - y / n2
        v1 = (r2 - f[:, None] * r1) / g[:, None]
        v2 = (gd[:, None] * r2 - r1) / g[:, None]
    ok = ok & np.all(np.isfinite(v1), axis=1) & np.all(np.isfinite(v2), axis=1)
    return v1, v2, ok


def leg_dv(belt, i_from, t_dep, i_to, t_arr, iters=60):
    """Delta-v (m/s) of legs (flat arrays or scalars). inf where Lambert fails."""
    i_from = np.atleast_1d(i_from)
    i_to = np.atleast_1d(i_to)
    t_dep = np.atleast_1d(np.asarray(t_dep, float))
    t_arr = np.atleast_1d(np.asarray(t_arr, float))
    p1, v1 = belt.eph(i_from, t_dep)
    p2, v2 = belt.eph(i_to, t_arr)
    l1, l2, ok = lambert(p1, p2, (t_arr - t_dep) * DAY, iters=iters)
    dv = np.linalg.norm(l1 - v1, axis=1) + np.linalg.norm(v2 - l2, axis=1)
    return np.where(ok, dv, np.inf)


def kepler_propagate(r0, v0, dt, mu=MU):
    """Universal-variable two-body propagation of ONE state (for checking Lambert legs)."""
    r0 = np.asarray(r0, float)
    v0 = np.asarray(v0, float)
    nr0 = np.linalg.norm(r0)
    vr0 = np.dot(r0, v0) / nr0
    alpha = 2.0 / nr0 - np.dot(v0, v0) / mu
    sq = np.sqrt(mu)
    x = sq * abs(alpha) * dt
    for _ in range(200):
        z = alpha * x * x
        C, S = _stumpff(np.array([z]))
        C, S = C[0], S[0]
        Fx = (nr0 * vr0 / sq) * x * x * C + (1 - alpha * nr0) * x ** 3 * S + nr0 * x - sq * dt
        dF = (nr0 * vr0 / sq) * x * (1 - alpha * x * x * S) + (1 - alpha * nr0) * x * x * C + nr0
        step = Fx / dF
        x -= step
        if abs(step) < 1e-12 * max(1.0, abs(x)):
            break
    z = alpha * x * x
    C, S = _stumpff(np.array([z]))
    C, S = C[0], S[0]
    f = 1 - x * x / nr0 * C
    g = dt - x ** 3 / sq * S
    r = f * r0 + g * v0
    nr = np.linalg.norm(r)
    fd = sq / (nr * nr0) * (alpha * x ** 3 * S - x)
    gd = 1 - x * x / nr * C
    v = fd * r0 + gd * v0
    return r, v


def replay(belt, ids, arrivals, mining, fuel_margin=0.0):
    """ESA UDP bookkeeping. Returns a dict with materials, score, fuel trace and
    whether every leg is valid (fuel >= margin, arrival <= mission end, unique ids)."""
    ids = [int(x) for x in ids]
    out = {"valid": True, "reason": "", "legs": []}
    if len(set(ids)) != len(ids):
        out["valid"] = False
        out["reason"] = "duplicate asteroid id"
    fuel = 1.0
    mat = [0.0, 0.0, 0.0]
    for k in range(1, len(ids)):
        dep = arrivals[k - 1] + mining[k - 1]
        tof = arrivals[k] - dep
        dv = float(leg_dv(belt, ids[k - 1], dep, ids[k], arrivals[k], iters=80)[0])
        fuel -= dv / DV_PER_FUEL
        leg = {"k": k, "from": ids[k - 1], "to": ids[k], "tof": tof, "dv": dv, "fuel_after_leg": fuel}
        if tof < 0.1 or fuel < fuel_margin or arrivals[k] > MISSION_DAYS or not np.isfinite(dv):
            out["valid"] = False
            out["reason"] = "leg %d: tof=%.4f fuel=%.6f arrival=%.4f" % (k, tof, fuel, arrivals[k])
            out["legs"].append(leg)
            break
        if mining[k] < 0 or mining[k] > MAX_MINING_DAYS:
            out["valid"] = False
            out["reason"] = "leg %d: mining days out of bounds" % k
        got = min(belt.mass[ids[k]], mining[k] / MINE_FULL_DAYS)
        if belt.type[ids[k]] == PROPELLANT:
            fuel = min(1.0, fuel + got)
        else:
            mat[belt.type[ids[k]]] += got
        leg["fuel_after_mining"] = fuel
        out["legs"].append(leg)
    end = arrivals[-1] + mining[-1]
    if end > MISSION_DAYS + 1e-9:
        out["valid"] = False
        out["reason"] = "mission ends after day %.1f" % MISSION_DAYS
    out["materials"] = mat
    out["score"] = min(mat)
    out["fuel"] = fuel
    out["end_day"] = end
    return out
