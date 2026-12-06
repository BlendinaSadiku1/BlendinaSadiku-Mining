
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from mtb import physics as ph, polish, search  # noqa: E402
from run_search import add_search_args, route_json, search_params  # noqa: E402


def parse_cuts(spec, n):
    if spec == "none":
        return []
    if spec == "auto":
        return list(range(max(1, n - 22), n - 1))[::-1]
    lo, hi = spec.split("-")
    return list(range(int(lo), min(int(hi), n - 2) + 1))[::-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("route")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default=os.path.join(HERE, "data", "candidates.txt"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--cuts", default="auto")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--no-retime", action="store_true")
    add_search_args(p)
    a = p.parse_args()
    belt = ph.Belt(a.data)
    r = json.load(open(a.route))
    path = list(zip(r["asteroids"], r["arrival_days"], r["mining_days"]))
    start_score, _ = polish.score_of(belt, path)
    print("start score %.9f (%d visits)" % (start_score, len(path)), flush=True)
    prm = search_params(a)
    t0 = time.time()
    cuts = parse_cuts(a.cuts, len(path))
    if cuts and a.cuts != "none":
        with mp.Pool(a.workers, initializer=search.init_worker, initargs=(a.data,)) as pool:
            best, path = polish.lns_tails(belt, None, prm, pool, path, cuts,
                                          log=lambda s: print(s, flush=True), rounds=a.rounds)
    if not a.no_retime:
        before, _ = polish.score_of(belt, path)
        rt, rpath = polish.retime(belt, path, log=lambda s: print(s, flush=True))
        after, _ = polish.score_of(belt, rpath)
        if after > before + 1e-10:
            print("retime: %.9f -> %.9f" % (before, after), flush=True)
            path = rpath
        else:
            print("retime: no gain (%.9f)" % before, flush=True)
    sc, path, rep = polish.finalize(belt, path)
    data, rep = route_json(belt, path)
    data["search_params"] = dict({k: (list(v) if isinstance(v, tuple) else v) for k, v in prm.items()},
                                 stage="lns", cuts=a.cuts, source=os.path.basename(a.route))
    with open(a.out, "w") as f:
        json.dump(data, f, indent=2)
    print("FINAL score %.9f valid=%s visits=%d end=%.6f fuel=%.5f time=%.0fs -> %s" % (
        rep["score"], rep["valid"], len(path), rep["end_day"], rep["fuel"], time.time() - t0, a.out),
        flush=True)


if __name__ == "__main__":
    main()
