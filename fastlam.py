
import math
import numpy as np
import numba as nb

G = 6.67430e-11
MU = G * 8.98266512e-2 * 1.989e30
TWO_PI = 2.0 * math.pi


@nb.njit(cache=True)
def kepler_rv(el, dt_days):
    a, e, inc, W, w, M0 = el[0], el[1], el[2], el[3], el[4], el[5]
    n = math.sqrt(MU / (a * a * a))
    M = (M0 + n * dt_days * 86400.0) % TWO_PI
    E = M + e * math.sin(M) if e < 0.8 else math.pi
    for _ in range(30):
        f = E - e * math.sin(E) - M
        d = 1.0 - e * math.cos(E)
        dE = f / d
        E -= dE
        if abs(dE) < 1e-14:
            break
    cE, sE = math.cos(E), math.sin(E)
    sq = math.sqrt(1.0 - e * e)
    d = 1.0 - e * cE
    x = a * (cE - e); y = a * sq * sE
    vx = -a * n * sE / d; vy = a * n * sq * cE / d
    cw_, sw_ = math.cos(w), math.sin(w)
    cW, sW = math.cos(W), math.sin(W)
    ci, si = math.cos(inc), math.sin(inc)
    r = np.empty(3); v = np.empty(3)
    r[0] = x * (cw_ * cW - sw_ * ci * sW) - y * (sw_ * cW + cw_ * ci * sW)
    r[1] = x * (cw_ * sW + sw_ * ci * cW) - y * (sw_ * sW - cw_ * ci * cW)
    r[2] = x * sw_ * si + y * cw_ * si
    v[0] = vx * (cw_ * cW - sw_ * ci * sW) - vy * (sw_ * cW + cw_ * ci * sW)
    v[1] = vx * (cw_ * sW + sw_ * ci * cW) - vy * (sw_ * sW - cw_ * ci * cW)
    v[2] = vx * sw_ * si + vy * cw_ * si
    return r, v


@nb.njit(cache=True)
def _tof_x(x, lam, lam2):
    E = x * x - 1.0
    dist = abs(x - 1.0)
    if dist < 0.01:
        z = math.sqrt(1.0 + lam2 * E)
        eta = z - lam * x
        S1 = 0.5 * (1.0 - lam - x * eta)
        term = 1.0; Q = 1.0
        for j in range(60):
            term *= (3.0 + j) * (1.0 + j) / ((2.5 + j) * (j + 1.0)) * S1
            Q += term
            if abs(term) < 1e-14:
                break
        Q = 4.0 / 3.0 * Q
        return (eta * eta * eta * Q + 4.0 * lam * eta) / 2.0
    rho = abs(E)
    z = math.sqrt(1.0 + lam2 * E)
    y = math.sqrt(rho)
    g = x * z - lam * E
    if E < 0.0:
        gg = min(1.0, max(-1.0, g))
        d = math.acos(gg)
    else:
        f = y * (z - lam * x)
        d = math.log(f + g)
    return (x - lam * z - d / y) / E


@nb.njit(cache=True)
def lambert(r1, r2, tof_s):
    """Returns (ok, v1[3], v2[3]) for prograde (cw=False), zero revolutions."""
    v1 = np.zeros(3); v2 = np.zeros(3)
    r1n = math.sqrt(r1[0]**2 + r1[1]**2 + r1[2]**2)
    r2n = math.sqrt(r2[0]**2 + r2[1]**2 + r2[2]**2)
    c0 = r2[0]-r1[0]; c1 = r2[1]-r1[1]; c2 = r2[2]-r1[2]
    c = math.sqrt(c0*c0 + c1*c1 + c2*c2)
    s = 0.5 * (c + r1n + r2n)
    ir1 = r1 / r1n; ir2 = r2 / r2n
    ih = np.empty(3)
    ih[0] = ir1[1]*ir2[2] - ir1[2]*ir2[1]
    ih[1] = ir1[2]*ir2[0] - ir1[0]*ir2[2]
    ih[2] = ir1[0]*ir2[1] - ir1[1]*ir2[0]
    nh = math.sqrt(ih[0]**2 + ih[1]**2 + ih[2]**2)
    if nh == 0.0:
        return False, v1, v2
    ih /= nh
    lam2 = 1.0 - c / s
    if lam2 < 0.0:
        lam2 = 0.0
    lam = math.sqrt(lam2)
    it1 = np.empty(3); it2 = np.empty(3)
    if ih[2] < 0.0:
        lam = -lam
        it1[0] = ir1[1]*ih[2] - ir1[2]*ih[1]; it1[1] = ir1[2]*ih[0] - ir1[0]*ih[2]; it1[2] = ir1[0]*ih[1] - ir1[1]*ih[0]
        it2[0] = ir2[1]*ih[2] - ir2[2]*ih[1]; it2[1] = ir2[2]*ih[0] - ir2[0]*ih[2]; it2[2] = ir2[0]*ih[1] - ir2[1]*ih[0]
    else:
        it1[0] = ih[1]*ir1[2] - ih[2]*ir1[1]; it1[1] = ih[2]*ir1[0] - ih[0]*ir1[2]; it1[2] = ih[0]*ir1[1] - ih[1]*ir1[0]
        it2[0] = ih[1]*ir2[2] - ih[2]*ir2[1]; it2[1] = ih[2]*ir2[0] - ih[0]*ir2[2]; it2[2] = ih[0]*ir2[1] - ih[1]*ir2[0]
    it1 /= math.sqrt(it1[0]**2 + it1[1]**2 + it1[2]**2)
    it2 /= math.sqrt(it2[0]**2 + it2[1]**2 + it2[2]**2)
    lam3 = lam * lam2
    T = math.sqrt(2.0 * MU / (s * s * s)) * tof_s
    # initial guess
    T00 = math.acos(max(-1.0, min(1.0, lam))) + lam * math.sqrt(max(0.0, 1.0 - lam2))
    T1 = 2.0 / 3.0 * (1.0 - lam3)
    if T >= T00:
        x = -(T - T00) / (T - T00 + 4.0)
    elif T <= T1:
        x = T1 * (T1 - T) / (0.4 * (1.0 - lam2 * lam3) * T) + 1.0
    else:
        x = (T / T00) ** (0.69314718056 / math.log(T1 / T00)) - 1.0
    ok = False
    for _ in range(60):
        tx = _tof_x(x, lam, lam2)
        umx2 = 1.0 - x * x
        if abs(umx2) < 1e-12:
            break
        y = math.sqrt(max(1e-300, 1.0 - lam2 * umx2))
        y2 = y * y; y3 = y2 * y
        DT = (3.0 * tx * x - 2.0 + 2.0 * lam3 * x / y) / umx2
        DDT = (3.0 * tx + 5.0 * x * DT + 2.0 * (1.0 - lam2) * lam3 / y3) / umx2
        DDDT = (7.0 * x * DDT + 8.0 * DT - 6.0 * (1.0 - lam2) * lam2 * lam3 * x / (y3 * y2)) / umx2
        delta = tx - T
        num = DT * DT - delta * DDT / 2.0
        den = DT * (DT * DT - delta * DDT) + DDDT * delta * delta / 6.0
        if den == 0.0:
            break
        xn = x - delta * num / den
        if xn <= -1.0:
            xn = -0.999999999
        if abs(xn - x) < 1e-12:
            x = xn; ok = True
            break
        x = xn
    if not ok:
        return False, v1, v2
    gamma = math.sqrt(MU * s / 2.0)
    rho = (r1n - r2n) / c
    sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
    y = math.sqrt(1.0 - lam2 + lam2 * x * x)
    vr1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / r1n
    vr2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / r2n
    vt = gamma * sigma * (y + lam * x)
    vt1 = vt / r1n; vt2 = vt / r2n
    for k in range(3):
        v1[k] = vr1 * ir1[k] + vt1 * it1[k]
        v2[k] = vr2 * ir2[k] + vt2 * it2[k]
    return True, v1, v2


@nb.njit(cache=True)
def dv_one(el_o, el_t, t_dep, tof):
    r1, v1 = kepler_rv(el_o, t_dep)
    r2, v2 = kepler_rv(el_t, t_dep + tof)
    ok, l1, l2 = lambert(r1, r2, tof * 86400.0)
    if not ok:
        return np.inf
    d1 = math.sqrt((v1[0]-l1[0])**2 + (v1[1]-l1[1])**2 + (v1[2]-l1[2])**2)
    d2 = math.sqrt((v2[0]-l2[0])**2 + (v2[1]-l2[1])**2 + (v2[2]-l2[2])**2)
    v = d1 + d2
    if not math.isfinite(v):
        return np.inf
    return v


@nb.njit(cache=True)
def batch_dv(el_o, t_dep, els, tofs):
    """dv[i, j] from origin (departing at t_dep) to asteroid i with flight time tofs[j]."""
    n = els.shape[0]; k = tofs.shape[0]
    out = np.full((n, k), np.inf)
    r1, v1 = kepler_rv(el_o, t_dep)
    for i in range(n):
        for j in range(k):
            r2, v2 = kepler_rv(els[i], t_dep + tofs[j])
            ok, l1, l2 = lambert(r1, r2, tofs[j] * 86400.0)
            if not ok:
                continue
            d1 = math.sqrt((v1[0]-l1[0])**2 + (v1[1]-l1[1])**2 + (v1[2]-l1[2])**2)
            d2 = math.sqrt((v2[0]-l2[0])**2 + (v2[1]-l2[1])**2 + (v2[2]-l2[2])**2)
            v = d1 + d2
            if math.isfinite(v):
                out[i, j] = v
    return out


def load_elements(path):
    d = np.loadtxt(path)
    return d[:, 1:7].copy(), d[:, 7].copy(), d[:, 8].astype(np.int64), d[:, 0].astype(np.int64)
