
import time

import numpy as np

from . import physics as ph

DEFAULTS = dict(
    beam=100,
    per_parent=6,
    per_ast=4,
    T_grid=(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 25, 28, 32, 37, 43, 50, 58),
    rho=0.0164,          # material per remaining day
    D=65.0,              # days one full tank is worth
    c=(1.0, 1.5, 1.2),   # how hard each material is to add (Gold, Platinum, Nickel)
    fcap0=0.10,          # fuel beyond what the remaining days can use is worth nothing
    fcap_rate=1.0 / 180.0,
    margin=2e-5,         # never let the tank go below this (pykep vs numpy safety)
    iters=48,
    chunk_pairs=6000,
    k_start=60,          # candidates per start asteroid at depth 0
    max_depth=90,
    refine=True,
)

_W = {}


def init_worker(data_path):
    _W["belt"] = ph.Belt(data_path)


def projected(M, X, c):
    cw = np.asarray(c, float)
    order = np.argsort(M, axis=-1)
    m = np.take_along_axis(M, order, -1)
    w = cw[order]
    m1, m2, m3 = m[..., 0], m[..., 1], m[..., 2]
    c1, c2, c3 = w[..., 0], w[..., 1], w[..., 2]
    X1 = c1 * (m2 - m1)
    X2 = c1 * (m3 - m1) + c2 * (m3 - m2)
    L1 = m1 + X / c1
    L2 = (X + c1 * m1 + c2 * m2) / (c1 + c2)
    L3 = (X + c1 * m1 + c2 * m2 + c3 * m3) / (c1 + c2 + c3)
    return np.where(X <= X1, L1, np.where(X <= X2, L2, L3))


def evaluate(belt, prm, r1, v1, t0, f0, m0, tgt, T):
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
    gain = mdays / ph.MINE_FULL_DAYS
    fuel_new = np.where(is_prop, fuel_arr + gain, fuel_arr)
    t_new = arr + mdays
    R = ph.MISSION_DAYS - t_new
    M = np.repeat(m0[:, None, :], nT, axis=1).copy()
    for k in range(3):
        sel = typ == k
        if sel.any():
            M[sel, :, k] += gain[sel]
    fcap = np.minimum(1.0, prm["fcap0"] + R * prm["fcap_rate"])
    X = prm["rho"] * (R + prm["D"] * np.clip(np.minimum(fuel_new, fcap), 0.0, None))
    V = np.where(feas, projected(M, X, prm["c"]), -np.inf)
    S = np.where(feas, M.min(-1), -np.inf)
    return {"V": V, "S": S, "dv": dv, "arr": arr, "mdays": mdays, "fuel": fuel_new,
            "t_new": t_new, "M": M}


def expand_task(task):
    r1, v1, t0, f0, m0, tgt, T_grid, prm = task
    belt = _W["belt"]
    T = np.tile(np.asarray(T_grid, float), (len(tgt), 1))
    ev = evaluate(belt, prm, r1, v1, t0, f0, m0, tgt, T)
    rows = np.arange(len(tgt))
    bi = ev["V"].argmax(1)
    si = ev["S"].argmax(1)
    return ev["V"][rows, bi], T[rows, bi], ev["S"][rows, si], T[rows, si]


class Tree(object):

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


def _single(belt, prm, r1, v1, t0, f0, m0, tgt, T):
    ev = evaluate(belt, prm, r1[None], v1[None], np.array([t0]), np.array([f0]), m0[None],
                  np.array([tgt]), np.array([[T]], float))
    return {k: v[0, 0] for k, v in ev.items()}


def refine_T(belt, prm, r1, v1, t0, f0, m0, tgt, T0, grid):
    g = np.asarray(grid, float)
    idx = np.searchsorted(g, T0)
    lo_gap = np.where(idx > 0, T0 - g[np.clip(idx - 1, 0, len(g) - 1)], 1.0)
    hi_gap = np.where(idx < len(g) - 1, g[np.clip(idx + 1, 0, len(g) - 1)] - T0, 2.0)
    best_T = T0.copy()
    best_V = None
    for scale in (1.0, 0.25):
        offs = np.array([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
        T = best_T[:, None] + np.where(offs[None, :] < 0, offs[None, :] * lo_gap[:, None],
                                       offs[None, :] * hi_gap[:, None]) * scale
        T = np.maximum(T, 1.0)
        ev = evaluate(belt, prm, r1, v1, t0, f0, m0, tgt, T)
        j = ev["V"].argmax(1)
        rows = np.arange(len(tgt))
        best_T = T[rows, j]
        best_V = ev["V"][rows, j]
    return best_T, best_V


def run(belt, nb, prm, pool, start=None, log=print, label=""):
    p = dict(DEFAULTS)
    p.update(prm)
    small = {k: p[k] for k in ("rho", "D", "c", "fcap0", "fcap_rate", "margin", "iters")}
    tree = Tree()
    if start is None:
        cur = np.arange(belt.size)
        t = np.zeros(belt.size)
        fuel = np.ones(belt.size)
        mat = np.zeros((belt.size, 3))
        node = np.array([tree.add(-1, a, 0.0, 0.0) for a in cur])
        k_lim = p["k_start"]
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
        k_lim = None
    grid = np.asarray(p["T_grid"], float)
    best_S, best_path = -1.0, None
    t_start = time.time()
    for depth in range(p["max_depth"]):
        B = len(cur)
        if B == 0:
            break
        r1s, v1s = belt.eph(cur, t)
        ps, pj = [], []
        for s in range(B):
            cand = nb[cur[s]]
            cand = cand[cand >= 0]
            if k_lim is not None:
                cand = cand[:k_lim]
            vis = tree.visited(node[s])
            cand = cand[~np.isin(cand, vis)]
            ps.append(np.full(len(cand), s, np.int64))
            pj.append(cand.astype(np.int64))
        ps = np.concatenate(ps)
        pj = np.concatenate(pj)
        k_lim = None
        tasks = []
        for a0 in range(0, len(ps), p["chunk_pairs"]):
            s_idx = ps[a0:a0 + p["chunk_pairs"]]
            tasks.append((r1s[s_idx], v1s[s_idx], t[s_idx], fuel[s_idx], mat[s_idx],
                          pj[a0:a0 + p["chunk_pairs"]], grid, small))
        res = pool.map(expand_task, tasks)
        Vb = np.concatenate([r[0] for r in res])
        Tb = np.concatenate([r[1] for r in res])
        Sb = np.concatenate([r[2] for r in res])
        TSb = np.concatenate([r[3] for r in res])
        # global best (actual score)
        i = int(np.argmax(Sb))
        if Sb[i] > best_S + 1e-12:
            s = ps[i]
            c = _single(belt, small, r1s[s], v1s[s], t[s], fuel[s], mat[s], pj[i], TSb[i])
            best_S = float(c["S"])
            best_path = tree.path(node[s]) + [(int(pj[i]), float(c["arr"]), float(c["mdays"]))]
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
        T_sel = Tb[take]
        if p["refine"]:
            T_sel, _ = refine_T(belt, small, r1s[s_sel], v1s[s_sel], t[s_sel], fuel[s_sel],
                                mat[s_sel], pj[take], T_sel, grid)
        ev = evaluate(belt, small, r1s[s_sel], v1s[s_sel], t[s_sel], fuel[s_sel], mat[s_sel],
                      pj[take], T_sel[:, None])
        okk = np.isfinite(ev["V"][:, 0])
        new_cur, new_t, new_f, new_m, new_node, new_V = [], [], [], [], [], []
        for n_i in np.nonzero(okk)[0]:
            Sval = ev["S"][n_i, 0]
            nd = tree.add(node[s_sel[n_i]], pj[take][n_i], ev["arr"][n_i, 0], ev["mdays"][n_i, 0])
            if Sval > best_S + 1e-12:
                best_S = float(Sval)
                best_path = tree.path(nd)
            if ev["t_new"][n_i, 0] > ph.MISSION_DAYS - 3.0:
                continue
            new_cur.append(pj[take][n_i])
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
