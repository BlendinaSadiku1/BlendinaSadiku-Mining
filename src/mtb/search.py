
import time

import numpy as np

from . import cw
from . import physics as ph

DEFAULTS = dict(
    beam=2000,
    per_parent=6,
    per_ast=4,
    T_grid=(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 25, 28, 32, 37, 45, 55),
    rho=0.0164,          # material per remaining day (a ~10-score mission)
    D=65.0,              # days one full tank is worth
    c=(1.0, 1.5, 1.2),   # how hard each material is to add (Gold, Platinum, Nickel)
    fcap0=0.10,          # fuel beyond what the remaining days can use is worth nothing
    fcap_rate=1.0 / 180.0,
    margin=1e-4,         # never let the tank go below this: 1 m/s spare (pykep vs numpy safety)
    iters=48,
    k_cw=260,            # candidates kept per state after the CW screen
    q_pt=30,             # ... plus the cheapest Platinum ones
    q_prop=25,           # ... plus the cheapest propellant ones
    k_cw_start=40,       # candidates per start asteroid at depth 0
    group=12,            # states per worker task
    max_depth=90,
    refine=True,
    partial=False,       # experimental: mine a surplus material only up to projected level + slack
    partial_slack=0.3,
    min_mass=0.4,        # Gold / Nickel asteroids lighter than this are never visited
    min_mass_pt=0.3,
    min_mass_prop=0.3,
)

_W = {}


def make_pool(belt, prm):
    keep = np.where(belt.type == ph.PROPELLANT, belt.mass >= prm["min_mass_prop"],
                    np.where(belt.type == ph.PLATINUM, belt.mass >= prm["min_mass_pt"],
                             belt.mass >= prm["min_mass"]))
    return np.nonzero(keep)[0]


def init_worker(data_path):
    _W["belt"] = ph.Belt(data_path)


def projected(M, X, c):
    """Weighted water-filling. M (..., 3) materials, X (...) budget >= 0.
    Returns the level L of the lowest materials after spending X, where raising
    material k by 1 costs c[k]."""
    cw_ = np.asarray(c, float)
    order = np.argsort(M, axis=-1)
    m = np.take_along_axis(M, order, -1)
    w = cw_[order]
    m1, m2, m3 = m[..., 0], m[..., 1], m[..., 2]
    c1, c2, c3 = w[..., 0], w[..., 1], w[..., 2]
    X1 = c1 * (m2 - m1)
    X2 = c1 * (m3 - m1) + c2 * (m3 - m2)
    L1 = m1 + X / c1
    L2 = (X + c1 * m1 + c2 * m2) / (c1 + c2)
    L3 = (X + c1 * m1 + c2 * m2 + c3 * m3) / (c1 + c2 + c3)
    return np.where(X <= X1, L1, np.where(X <= X2, L2, L3))


def state_level(prm, t, fuel, mat):
    """Projected final level of states (used to cap surplus mining near the end)."""
    R = ph.MISSION_DAYS - t
    fcap = np.minimum(1.0, prm["fcap0"] + R * prm["fcap_rate"])
    X = prm["rho"] * (R + prm["D"] * np.clip(np.minimum(fuel, fcap), 0.0, None))
    return projected(mat, X, prm["c"])


def _children(prm, typ, mass, m0, arr, fuel_arr, mdays, feas):
    is_prop = (typ == ph.PROPELLANT)[:, None]
    gain = mdays / ph.MINE_FULL_DAYS
    fuel_new = np.where(is_prop, fuel_arr + gain, fuel_arr)
    t_new = arr + mdays
    R = ph.MISSION_DAYS - t_new
    nT = arr.shape[1]
    M = np.repeat(m0[:, None, :], nT, axis=1).copy()
    for k in range(3):
        sel = typ == k
        if sel.any():
            M[sel, :, k] += gain[sel]
    fcap = np.minimum(1.0, prm["fcap0"] + R * prm["fcap_rate"])
    X = prm["rho"] * (R + prm["D"] * np.clip(np.minimum(fuel_new, fcap), 0.0, None))
    V = np.where(feas, projected(M, X, prm["c"]), -np.inf)
    return V, M, fuel_new, t_new


def evaluate(belt, prm, r1, v1, t0, f0, m0, tgt, T, Lp=None):
    """Children of P (state, target) pairs at flight times T (P, nT).
    Lp (P,): the parent's projected final level. When given, a material stop may also
    be mined only up to that level (partial mining of a surplus material); the better
    of full / partial (by projected score) is kept."""
    P, nT = T.shape
    arr = t0[:, None] + T
    r2, v2 = belt.eph(np.repeat(tgt, nT), arr.ravel())
    l1, l2, ok = ph.lambert(np.repeat(r1, nT, 0), r2, T.ravel() * ph.DAY, iters=prm["iters"])
    dv = np.linalg.norm(l1 - np.repeat(v1, nT, 0), axis=1) + np.linalg.norm(v2 - l2, axis=1)
    dv = np.where(ok, dv, np.inf).reshape(P, nT)
    fuel_arr = f0[:, None] - dv / ph.DV_PER_FUEL
    left = ph.MISSION_DAYS - arr
    feas = (fuel_arr >= prm["margin"]) & (left >= 0) & (T >= 0.1)
    typ = belt.type[tgt]
    mass = belt.mass[tgt]
    is_prop = (typ == ph.PROPELLANT)[:, None]
    need = np.clip(1.0 - fuel_arr, 0.0, 1.0)
    want = np.where(is_prop, np.minimum(mass[:, None], need), mass[:, None]) * ph.MINE_FULL_DAYS
    mdays = np.clip(np.minimum(want, left), 0.0, None)
    V, M, fuel_new, t_new = _children(prm, typ, mass, m0, arr, fuel_arr, mdays, feas)
    S = np.where(feas, M.min(-1), -np.inf)
    if Lp is not None and prm.get("partial", False):
        mk = np.where(typ < 3, m0[np.arange(P), np.minimum(typ, 2)], np.inf)
        cap = ph.MINE_FULL_DAYS * np.clip(Lp + prm.get("partial_slack", 0.3) - mk, 0.0, None)
        part = np.minimum(mdays, cap[:, None])
        use = (~is_prop) & (part < mdays - 0.5) & (part >= 2.0)
        if use.any():
            V2, M2, f2, t2 = _children(prm, typ, mass, m0, arr, fuel_arr, np.where(use, part, mdays), feas)
            better = use & (V2 > V)
            if better.any():
                V = np.where(better, V2, V)
                M = np.where(better[..., None], M2, M)
                fuel_new = np.where(better, f2, fuel_new)
                t_new = np.where(better, t2, t_new)
                mdays = np.where(better, part, mdays)
    return {"V": V, "S": S, "dv": dv, "arr": arr, "mdays": mdays, "fuel": fuel_new,
            "t_new": t_new, "M": M}


def expand_task(task):
    """Expand a group of states: CW screen of the whole belt, then the exact Lambert grid."""
    cur, t0, f0, m0, visited, k_cw, prm = task
    belt = _W["belt"]
    if "pool" not in _W:
        _W["pool"] = make_pool(belt, prm)
    pool = _W["pool"]
    ptype = belt.type[pool]
    r1, v1 = belt.eph(cur, t0)
    T = np.asarray(prm["T_grid"], float)
    Lp_all = state_level(prm, t0, f0, m0)
    out = [[], [], [], [], [], []]
    for g in range(len(cur)):
        mask = np.ones(len(pool), bool)
        bad = np.isin(pool, visited[g])
        mask &= ~bad
        cand = pool[mask]
        ctype = ptype[mask]
        est = cw.screen(belt, r1[g], v1[g], belt.n[cur[g]], t0[g], cand, prm["D"])
        if len(est) > k_cw:
            sel = np.argpartition(est, k_cw)[:k_cw]
        else:
            sel = np.arange(len(est))
        for typ, q in ((ph.PLATINUM, prm["q_pt"]), (ph.PROPELLANT, prm["q_prop"])):
            idx = np.nonzero(ctype == typ)[0]
            if len(idx) > q:
                idx = idx[np.argpartition(est[idx], q)[:q]]
            sel = np.union1d(sel, idx)
        tg = cand[sel]
        P = len(tg)
        if P == 0:
            continue
        ev = evaluate(belt, prm, np.repeat(r1[g:g + 1], P, 0), np.repeat(v1[g:g + 1], P, 0),
                      np.full(P, t0[g]), np.full(P, f0[g]), np.repeat(m0[g:g + 1], P, 0), tg,
                      np.tile(T, (P, 1)), Lp=np.full(P, Lp_all[g]))
        rows = np.arange(P)
        bi = ev["V"].argmax(1)
        si = ev["S"].argmax(1)
        out[0].append(np.full(P, g))
        out[1].append(tg)
        out[2].append(ev["V"][rows, bi])
        out[3].append(T[bi])
        out[4].append(ev["S"][rows, si])
        out[5].append(T[si])
    if not out[0]:
        e = np.zeros(0)
        return e.astype(int), e.astype(int), e, e, e, e
    return tuple(np.concatenate(o) for o in out)


class Tree(object):
    """Append-only store of route nodes: parent, asteroid, arrival, mining days."""

    def __init__(self):
        self.parent, self.ast, self.arr, self.mine = [], [], [], []

    def add(self, parent, ast, arr, mine):
        self.parent.append(int(parent))
        self.ast.append(int(ast))
        self.arr.append(float(arr))
        self.mine.append(float(mine))
        return len(self.ast) - 1

    def path(self, node):
        out = []
        while node >= 0:
            out.append((self.ast[node], self.arr[node], self.mine[node]))
            node = self.parent[node]
        return out[::-1]

    def visited(self, node):
        out = []
        while node >= 0:
            out.append(self.ast[node])
            node = self.parent[node]
        return out


def refine_T(belt, prm, r1, v1, t0, f0, m0, tgt, T0, grid, Lp=None):
    """Local continuous refinement of each selected child's flight time."""
    g = np.asarray(grid, float)
    idx = np.searchsorted(g, T0)
    lo_gap = np.where(idx > 0, T0 - g[np.clip(idx - 1, 0, len(g) - 1)], 1.0)
    hi_gap = np.where(idx < len(g) - 1, g[np.clip(idx + 1, 0, len(g) - 1)] - T0, 2.0)
    lo_gap = np.where(lo_gap > 0, lo_gap, 1.0)
    hi_gap = np.where(hi_gap > 0, hi_gap, 1.0)
    best_T = T0.copy()
    for scale in (1.0, 0.3, 0.1):
        offs = np.array([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
        T = best_T[:, None] + np.where(offs[None, :] < 0, offs[None, :] * lo_gap[:, None],
                                       offs[None, :] * hi_gap[:, None]) * scale
        T = np.maximum(T, 1.0)
        ev = evaluate(belt, prm, r1, v1, t0, f0, m0, tgt, T, Lp=Lp)
        j = ev["V"].argmax(1)
        best_T = T[np.arange(len(tgt)), j]
    return best_T


def run(belt, nb, prm, pool, start=None, log=print, label="", time_limit=None):
    """Beam search. start=None: every asteroid is a possible (unmined) start at day 0.
    start=(path list of (ast, arr, mine), fuel, mat): continue from a route prefix.
    Returns (best_score, best_path)."""
    p = dict(DEFAULTS)
    p.update(prm)
    small = {k: p[k] for k in ("rho", "D", "c", "fcap0", "fcap_rate", "margin", "iters", "T_grid",
                               "q_pt", "q_prop", "min_mass", "min_mass_pt", "min_mass_prop", "partial",
                               "partial_slack")}
    tree = Tree()
    if start is None:
        cur = np.arange(belt.size)
        t = np.zeros(belt.size)
        fuel = np.ones(belt.size)
        mat = np.zeros((belt.size, 3))
        node = np.array([tree.add(-1, a, 0.0, 0.0) for a in cur])
        k_now = p["k_cw_start"]
    else:
        path, f0, m0 = start
        par = -1
        for a, ar, mi in path:
            par = tree.add(par, a, ar, mi)
        cur = np.array([path[-1][0]])
        t = np.array([path[-1][1] + path[-1][2]])
        fuel = np.array([f0])
        mat = np.array([m0], float)
        node = np.array([par])
        k_now = p["k_cw"]
    grid = np.asarray(p["T_grid"], float)
    best_S, best_path = -1.0, None
    t_start = time.time()
    for depth in range(p["max_depth"]):
        B = len(cur)
        if B == 0:
            break
        if time_limit is not None and time.time() - t_start > time_limit:
            log("%s time limit reached at depth %d" % (label, depth))
            break
        tasks = []
        for a0 in range(0, B, p["group"]):
            sl = slice(a0, a0 + p["group"])
            vis = [np.array(tree.visited(nd)) for nd in node[sl]]
            tasks.append((cur[sl], t[sl], fuel[sl], mat[sl], vis, k_now, small))
        res = pool.map(expand_task, tasks)
        k_now = p["k_cw"]
        offs = np.arange(0, B, p["group"])
        ps = np.concatenate([r[0] + o for r, o in zip(res, offs)]).astype(np.int64)
        pj = np.concatenate([r[1] for r in res]).astype(np.int64)
        Vb = np.concatenate([r[2] for r in res])
        Tb = np.concatenate([r[3] for r in res])
        Sb = np.concatenate([r[4] for r in res])
        TSb = np.concatenate([r[5] for r in res])
        if len(ps) == 0:
            break
        r1s, v1s = belt.eph(cur, t)
        # global best (actual score)
        i = int(np.argmax(Sb))
        if Sb[i] > best_S + 1e-12:
            s = ps[i]
            ev1 = evaluate(belt, small, r1s[s:s + 1], v1s[s:s + 1], t[s:s + 1], fuel[s:s + 1],
                           mat[s:s + 1], pj[i:i + 1], np.array([[TSb[i]]]))
            if np.isfinite(ev1["S"][0, 0]):
                best_S = float(ev1["S"][0, 0])
                best_path = tree.path(node[s]) + [(int(pj[i]), float(ev1["arr"][0, 0]),
                                                   float(ev1["mdays"][0, 0]))]
        # select the next beam
        order = np.argsort(-Vb)
        take = []
        n_par = {}
        n_ast = {}
        for q in order:
            if not np.isfinite(Vb[q]):
                break
            s = ps[q]
            j = pj[q]
            if n_par.get(s, 0) >= p["per_parent"] or n_ast.get(j, 0) >= p["per_ast"]:
                continue
            n_par[s] = n_par.get(s, 0) + 1
            n_ast[j] = n_ast.get(j, 0) + 1
            take.append(q)
            if len(take) >= p["beam"]:
                break
        if not take:
            break
        take = np.array(take)
        s_sel = ps[take]
        j_sel = pj[take]
        T_sel = Tb[take]
        Lp_sel = state_level(small, t[s_sel], fuel[s_sel], mat[s_sel])
        if p["refine"]:
            T_sel = refine_T(belt, small, r1s[s_sel], v1s[s_sel], t[s_sel], fuel[s_sel],
                             mat[s_sel], j_sel, T_sel, grid, Lp=Lp_sel)
        ev = evaluate(belt, small, r1s[s_sel], v1s[s_sel], t[s_sel], fuel[s_sel], mat[s_sel],
                      j_sel, T_sel[:, None], Lp=Lp_sel)
        okk = np.isfinite(ev["V"][:, 0])
        new_cur, new_t, new_f, new_m, new_node, new_V = [], [], [], [], [], []
        for n_i in np.nonzero(okk)[0]:
            Sval = ev["M"][n_i, 0].min()
            nd = tree.add(node[s_sel[n_i]], j_sel[n_i], ev["arr"][n_i, 0], ev["mdays"][n_i, 0])
            if Sval > best_S + 1e-12:
                best_S = float(Sval)
                best_path = tree.path(nd)
            if ev["t_new"][n_i, 0] > ph.MISSION_DAYS - 3.0:
                continue
            new_cur.append(j_sel[n_i])
            new_t.append(ev["t_new"][n_i, 0])
            new_f.append(ev["fuel"][n_i, 0])
            new_m.append(ev["M"][n_i, 0])
            new_node.append(nd)
            new_V.append(ev["V"][n_i, 0])
        cur = np.array(new_cur, dtype=np.int64)
        t = np.array(new_t)
        fuel = np.array(new_f)
        mat = np.array(new_m).reshape(-1, 3)
        node = np.array(new_node, dtype=np.int64)
        if len(cur):
            top = int(np.argmax(new_V))
            log("%s depth %2d | beam %4d | pairs %7d | best %.4f | top: proj %.3f day %6.1f mat %s fuel %.2f | %4.0fs" % (
                label, depth + 1, len(cur), len(ps), best_S, new_V[top], t[top],
                np.round(mat[top], 2).tolist(), fuel[top], time.time() - t_start))
    return best_S, best_path
