
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import fastlam as fl

MISSION = 1827.0
DVF = 10000.0


class Node:
    __slots__ = ('parent', 'aid', 'arrival', 'mining', 'time', 'fuel', 'mats')

    def __init__(self, parent, aid, arrival, mining, time_, fuel, mats):
        self.parent, self.aid, self.arrival, self.mining = parent, aid, arrival, mining
        self.time, self.fuel, self.mats = time_, fuel, mats

    def path(self):
        out, n = [], self
        while n is not None:
            out.append(n); n = n.parent
        return out[::-1]


def potential_vec(M, fuel, t, wf, wb, wc):
    S = np.sort(M, axis=1)
    rem = np.maximum(0.0, MISSION - t) / MISSION
    return 3.0 * S[:, 0] + wb * S[:, 1] + wc * S[:, 2] + wf * rem * np.minimum(fuel, 0.65) - 0.0015 * t / 10.0


def run(args):
    els, mass, mat, ids = fl.load_elements(args.data)
    N = len(els)
    thr = np.array([args.thr0, args.thr1, args.thr2, args.thrf])
    heavy = np.flatnonzero(mass >= thr[mat])
    H_els = np.ascontiguousarray(els[heavy]); H_mass = mass[heavy]; H_mat = mat[heavy]
    full_m = np.clip(H_mass * 30.0, 1.0, 60.0)
    tofs = np.array([float(x) for x in args.tofs.split(',')])
    rng = random.Random(args.seed)
    print(f'heavy candidates: {len(heavy)}  tof grid: {len(tofs)}', flush=True)

    # start nodes: random asteroids (start gives no material, fuel=1, time=0)
    starts = rng.sample(range(N), args.starts)
    buckets = {}
    def put(node):
        buckets.setdefault(int(node.time // args.bucket), []).append(node)
    for s in starts:
        put(Node(None, int(s), 0.0, 0.0, 0.0, 1.0, (0.0, 0.0, 0.0)))
    best = None; best_key = (-1, -1)
    t0 = time.time(); expanded = 0
    for b in range(int(MISSION // args.bucket) + 2):
        nodes = buckets.pop(b, [])
        if not nodes: continue
        M = np.array([n.mats for n in nodes]); F = np.array([n.fuel for n in nodes]); T = np.array([n.time for n in nodes])
        pot = potential_vec(M, F, T, args.wf, args.wb, args.wc)
        order = np.argsort(-pot)
        seen = set(); keep = []
        for i in order:
            n = nodes[i]
            sig = (n.aid, int(n.time // 3), tuple(int(8 * x) for x in n.mats), int(10 * n.fuel))
            if sig in seen: continue
            seen.add(sig); keep.append(n)
            if len(keep) >= args.width: break
        for n in keep:
            key = (min(n.mats), sum(n.mats))
            if key > best_key: best_key, best = key, n
        for n in keep:
            expanded += 1
            used = {p.aid for p in n.path()}
            dv = fl.batch_dv(els[n.aid], n.time, H_els, tofs)          # (n_heavy, K)
            cap = DVF * n.fuel - 0.5
            ok = dv <= cap
            for u in used:
                pass
            ok &= (n.time + tofs[None, :] + 1.0 <= MISSION)
            ii, jj = np.nonzero(ok)
            if len(ii) == 0: continue
            keep_mask = np.fromiter((heavy[i] not in used for i in ii), dtype=bool, count=len(ii)) if len(used) < 64 else None
            ii, jj = ii[keep_mask], jj[keep_mask]
            if len(ii) == 0: continue
            dvv = dv[ii, jj]; tof = tofs[jj]
            fa = n.fuel - dvv / DVF
            m = full_m[ii].copy()
            # optional second mining option: fuel top-off or window-limited last stop
            rem = MISSION - (n.time + tof)
            m = np.minimum(m, rem)
            valid = m >= 1.0
            ii, jj, dvv, tof, fa, m = ii[valid], jj[valid], dvv[valid], tof[valid], fa[valid], m[valid]
            if len(ii) == 0: continue
            mined = np.minimum(H_mass[ii], m / 30.0)
            mt = H_mat[ii]
            newM = np.tile(np.array(n.mats), (len(ii), 1))
            nf = mt == 3
            for k in range(3):
                sel = mt == k
                newM[sel, k] += mined[sel]
            newF = np.where(nf, np.minimum(1.0, fa + mined), fa)
            newT = n.time + tof + m
            # fuel stops: also offer a shorter top-off stay (saves days)
            if nf.any():
                need = 30.0 * np.maximum(0.0, 1.0 - fa)
                m2 = np.clip(need + 0.5, 1.0, m)
                useful = nf & (m2 < m - 0.75)
                if useful.any():
                    sidx = np.flatnonzero(useful)
                    mined2 = np.minimum(H_mass[ii[sidx]], m2[sidx] / 30.0)
                    ii = np.concatenate([ii, ii[sidx]]); jj = np.concatenate([jj, jj[sidx]])
                    tof = np.concatenate([tof, tof[sidx]]); fa = np.concatenate([fa, fa[sidx]])
                    m = np.concatenate([m, m2[sidx]]); mt = np.concatenate([mt, mt[sidx]])
                    newM = np.concatenate([newM, newM[sidx]])
                    newF = np.concatenate([newF, np.minimum(1.0, fa[sidx] + mined2)])
                    newT = np.concatenate([newT, n.time + tof[sidx] + m2[sidx]])
                    mined = np.concatenate([mined, mined2])
            cp = potential_vec(newM, newF, newT, args.wf, args.wb, args.wc)
            top = np.argsort(-cp)
            # per target at most 2 variants, at most per_state children
            cnt = {}; taken = 0
            for q in top:
                tid = int(heavy[ii[q]])
                if cnt.get(tid, 0) >= 2: continue
                cnt[tid] = cnt.get(tid, 0) + 1
                child = Node(n, tid, float(n.time + tof[q]), float(round(m[q], 6)), float(newT[q]), float(newF[q]),
                             (float(newM[q, 0]), float(newM[q, 1]), float(newM[q, 2])))
                put(child)
                taken += 1
                if taken >= args.per_state: break
        if b % 10 == 0:
            print(f'bucket {b:3d} t<{(b+1)*args.bucket:6.0f}d kept={len(keep):3d} expanded={expanded} '
                  f'best_min={best_key[0]:.4f} elapsed={time.time()-t0:.0f}s', flush=True)
    # reconstruct best
    path = best.path()
    route = {'asteroids': [int(ids[p.aid]) for p in path], 'arrival_days': [p.arrival for p in path],
             'mining_days': [p.mining for p in path], 'materials': list(best.mats), 'score': min(best.mats),
             'fuel_fraction': best.fuel, 'last_day': best.time}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(route, indent=2))
    print(f'DONE best min material = {min(best.mats):.6f}  mats={[round(x,4) for x in best.mats]} '
          f'visits={len(path)} elapsed={time.time()-t0:.0f}s -> {args.out}', flush=True)
    return route


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/candidates.txt')
    ap.add_argument('--out', default='results/v45_route.json')
    ap.add_argument('--width', type=int, default=30)
    ap.add_argument('--per-state', type=int, default=25)
    ap.add_argument('--bucket', type=float, default=15.0)
    ap.add_argument('--starts', type=int, default=30)
    ap.add_argument('--seed', type=int, default=45001)
    ap.add_argument('--tofs', default='4,8,14,22,32,45,60,80,105,135')
    ap.add_argument('--thr0', type=float, default=0.82)
    ap.add_argument('--thr1', type=float, default=0.65)
    ap.add_argument('--thr2', type=float, default=0.82)
    ap.add_argument('--thrf', type=float, default=0.70)
    ap.add_argument('--wf', type=float, default=1.2, help='value of spare fuel (scaled by remaining time)')
    ap.add_argument('--wb', type=float, default=1.0)
    ap.add_argument('--wc', type=float, default=0.35)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
