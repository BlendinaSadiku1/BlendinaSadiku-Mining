
import argparse
import json
import os
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("route")
    p.add_argument("--esa-dir", default=os.getcwd(),
                   help="folder that contains esa_evaluation.py (default: current folder)")
    args = p.parse_args()
    route_path = os.path.abspath(args.route)
    sys.path.insert(0, os.path.abspath(args.esa_dir))
    os.chdir(os.path.abspath(args.esa_dir))      # esa_evaluation reads ./data/... relative paths
    import esa_evaluation as esa

    with open(route_path) as f:
        r = json.load(f)
    ids = [int(a) for a in r["asteroids"]]
    arr = [float(t) for t in r["arrival_days"]]
    mine = [float(m) for m in r["mining_days"]]
    if not (len(ids) == len(arr) == len(mine) and ids):
        raise SystemExit("bad route arrays")
    x = esa.convert_to_chromosome(arr + mine + ids)
    f = esa.udp.fitness(x)
    with open("results/ESA_OBJECTIVE.txt", "w") as file:
         file.write(f"ESA objective = {float(f[0]):.12f}\n")
    score = -float(f[0])
    print("ESA objective  = %.12f" % float(f[0]))
    print("Material score = %.12f" % score) 
    constraints = np.asarray(f[1:], dtype=float)
    stored = float(r.get("score", score))
    good = (len(constraints) > 0 and abs(score - stored) < 1e-7
            and abs(constraints[0]) < 1e-9 and np.all(constraints[1:] <= 1e-8))
    print("ESA score      = %.12f" % score)
    print("stored score   = %.12f" % stored)
    print("constraints    = %s" % constraints.tolist())
    print("visits         = %d" % len(ids))
    print("ESA PASS       = %s" % bool(good))
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
