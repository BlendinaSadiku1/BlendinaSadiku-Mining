
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from mtb import cw, physics as ph  # noqa: E402

D = 65.0
GRID = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 25, 28, 32, 37, 45, 55], float)


def main():
    belt = ph.Belt(os.path.join(HERE, "data", "candidates.txt"))
    cache = os.path.join(HERE, "data", "neighbors_cache.npy")
    nb = np.load(cache) if os.path.exists(cache) else None
    keep = np.where(belt.type == 3, belt.mass >= 0.3, np.where(belt.type == 1, belt.mass >= 0.3, belt.mass >= 0.4))
    pool = np.nonzero(keep)[0]
    r = json.load(open(sys.argv[1]))
    ids, arr, mine = r["asteroids"], r["arrival_days"], r["mining_days"]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rec = {"cw300": [], "cw500": [], "static": []}
    for k in range(1, len(ids), step):
        d = ids[k - 1]
        t0 = arr[k - 1] + mine[k - 1]
        cand = pool[pool != d]
        r1, v1 = belt.eph([d], [t0])
        true = np.full(len(cand), np.inf)
        for T in GRID:
            r2, v2 = belt.eph(cand, np.full(len(cand), t0 + T))
            l1, l2, ok = ph.lambert(np.repeat(r1, len(cand), 0), r2, np.full(len(cand), T * ph.DAY))
            dv = np.linalg.norm(l1 - v1, axis=1) + np.linalg.norm(v2 - l2, axis=1)
            true = np.minimum(true, np.where(ok, T + D * dv / 1e4, np.inf))
        est = cw.screen(belt, r1[0], v1[0], belt.n[d], t0, cand, D)
        top_true = set(cand[np.argsort(true)[:30]].tolist())
        cw300 = set(cand[np.argsort(est)[:300]].tolist())
        cw500 = set(cand[np.argsort(est)[:500]].tolist())
        rec["cw300"].append(len(top_true & cw300) / 30)
        rec["cw500"].append(len(top_true & cw500) / 30)
        line = "leg %2d: 5 cheapest true costs (days) %s | true top-30 found by CW300 %.2f, CW500 %.2f" % (
            k, np.round(np.sort(true)[:5], 1).tolist(), rec["cw300"][-1], rec["cw500"][-1])
        if nb is not None:
            stat = set(nb[d][nb[d] >= 0].tolist())
            rec["static"].append(len(top_true & stat) / 30)
            line += ", static list %.2f" % rec["static"][-1]
        print(line, flush=True)
    out = "MEAN share of the true 30 cheapest: CW300 %.3f | CW500 %.3f" % (np.mean(rec["cw300"]), np.mean(rec["cw500"]))
    if rec["static"]:
        out += " | static list %.3f" % np.mean(rec["static"])
    print(out)


if __name__ == "__main__":
    main()
