
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from mtb import physics as ph, search  # noqa: E402


def route_json(belt, path):
    ids = [int(a) for a, _, _ in path]
    arr = [float(x) for _, x, _ in path]
    mine = [float(x) for _, _, x in path]
    rep = ph.replay(belt, ids, arr, mine)
    return {
        "asteroids": ids,
        "arrival_days": arr,
        "mining_days": mine,
        "materials": [float(x) for x in rep["materials"]],
        "fuel_fraction": float(rep["fuel"]),
        "score": float(rep["score"]),
        "last_day": float(rep["end_day"]),
        "valid_numpy_replay": bool(rep["valid"]),
    }, rep


def add_search_args(p):
    d = search.DEFAULTS
    p.add_argument("--beam", type=int, default=d["beam"])
    p.add_argument("--per-parent", type=int, default=d["per_parent"])
    p.add_argument("--per-ast", type=int, default=d["per_ast"])
    p.add_argument("--rho", type=float, default=d["rho"])
    p.add_argument("--D", type=float, default=d["D"])
    p.add_argument("--c", type=float, nargs=3, default=list(d["c"]))
    p.add_argument("--k-cw", type=int, default=d["k_cw"])
    p.add_argument("--k-cw-start", type=int, default=d["k_cw_start"])
    p.add_argument("--q-pt", type=int, default=d["q_pt"])
    p.add_argument("--q-prop", type=int, default=d["q_prop"])
    p.add_argument("--max-depth", type=int, default=d["max_depth"])


def search_params(a):
    return {"beam": a.beam, "per_parent": a.per_parent, "per_ast": a.per_ast, "rho": a.rho,
            "D": a.D, "c": tuple(a.c), "k_cw": a.k_cw, "k_cw_start": a.k_cw_start,
            "q_pt": a.q_pt, "q_prop": a.q_prop, "max_depth": a.max_depth}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(HERE, "data", "candidates.txt"))
    p.add_argument("--out", default=os.path.join(HERE, "results", "v40_run.json"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--label", default="")
    add_search_args(p)
    a = p.parse_args(argv)
    belt = ph.Belt(a.data)
    prm = search_params(a)
    print("params:", prm, "workers:", a.workers, flush=True)
    t0 = time.time()
    with mp.Pool(a.workers, initializer=search.init_worker, initargs=(a.data,)) as pool:
        score, path = search.run(belt, None, prm, pool, log=lambda s: print(s, flush=True), label=a.label)
    data, rep = route_json(belt, path)
    data["search_params"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in prm.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(data, f, indent=2)
    print("FINAL score %.9f valid=%s visits=%d end=%.2f fuel=%.4f materials=%s time=%.0fs -> %s" % (
        rep["score"], rep["valid"], len(path), rep["end_day"], rep["fuel"],
        [round(float(x), 4) for x in rep["materials"]], time.time() - t0, a.out), flush=True)


if __name__ == "__main__":
    main()
