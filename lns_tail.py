
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from mtb import neighbors, physics as ph, search


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cut", type=int, default=38)
    parser.add_argument("--beam", type=int, default=150)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--base",
        default=os.path.join(HERE, "results", "best-9.81.json")
    )
    parser.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "tail_candidate.json")
    )
    args = parser.parse_args()

    data_path = os.path.join(HERE, "data", "candidates.txt")
    belt = ph.Belt(data_path)

    cache_path = os.path.join(HERE, "data", "neighbors_cache.npy")
    nb = neighbors.load_or_build(belt, cache_path)

    with open(args.base, encoding="utf-8") as f:
        route = json.load(f)

    if not 1 <= args.cut <= len(route["asteroids"]):
        raise ValueError("Invalid cut point")

    ids = route["asteroids"][:args.cut]
    arr = route["arrival_days"][:args.cut]
    mine = route["mining_days"][:args.cut]

    rep = ph.replay(belt, ids, arr, mine)
    if not rep["valid"]:
        raise ValueError("Invalid starting prefix: " + rep["reason"])

    path = list(zip(ids, arr, mine))
    start = (path, rep["fuel"], np.array(rep["materials"]))

    params = {
        "beam": args.beam,
        "per_parent": 8,
        "per_ast": 6,
        "max_depth": 60
    }

    print("Starting tail optimization at visit", args.cut)
    t0 = time.time()

    with mp.Pool(
        args.workers,
        initializer=search.init_worker,
        initargs=(data_path,)
    ) as pool:
        score, best_path = search.run(
            belt, nb, params, pool,
            start=start,
            log=lambda s: print(s, flush=True),
            label="tail"
        )

    from run_search import route_json
    result, replay = route_json(belt, best_path)
    result["search_params"] = params
    result["source"] = os.path.basename(args.base)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Score:", replay["score"])
    print("Valid:", replay["valid"])
    print("Fuel:", replay["fuel"])
    print("Elapsed:", round(time.time() - t0, 2), "seconds")
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
