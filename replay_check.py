
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from mtb import physics as ph  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("route")
    p.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "candidates.txt"))
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    belt = ph.Belt(args.data)
    r = json.load(open(args.route))
    ids, arr, mine = r["asteroids"], r["arrival_days"], r["mining_days"]
    out = ph.replay(belt, ids, arr, mine)
    worst_pos = 0.0
    worst_vel = 0.0
    prograde = True
    for leg in out["legs"]:
        k = leg["k"]
        dep = arr[k - 1] + mine[k - 1]
        r1, v1 = belt.eph([ids[k - 1]], [dep])
        r2, v2 = belt.eph([ids[k]], [arr[k]])
        l1, l2, ok = ph.lambert(r1, r2, np.array([(arr[k] - dep) * ph.DAY]), iters=80)
        rr, vv = ph.kepler_propagate(r1[0], l1[0], (arr[k] - dep) * ph.DAY)
        worst_pos = max(worst_pos, float(np.linalg.norm(rr - r2[0])))
        worst_vel = max(worst_vel, float(np.linalg.norm(vv - l2[0])))
        if np.cross(r1[0], l1[0])[2] <= 0:
            prograde = False
        if not args.quiet:
            print("leg %2d  %4d -> %4d  %-10s mass %.3f  tof %6.2f d  dv %7.1f m/s  fuel %.4f" % (
                k, ids[k - 1], ids[k], ph.TYPE_NAMES[belt.type[ids[k]]], belt.mass[ids[k]],
                leg["tof"], leg["dv"], leg.get("fuel_after_mining", leg["fuel_after_leg"])))
    print("VALID=%s %s" % (out["valid"], out["reason"]))
    print("materials Gold/Platinum/Nickel = %.9f / %.9f / %.9f" % tuple(out["materials"]))
    print("SCORE = %.9f   visits = %d   end day = %.3f   fuel left = %.6f" % (
        out["score"], len(ids), out["end_day"], out["fuel"]))
    print("Lambert check: worst landing error %.3f m, worst velocity error %.2e m/s, all prograde = %s" % (
        worst_pos, worst_vel, prograde))
    if "score" in r:
        print("score stored in file: %.9f (difference %.2e)" % (r["score"], abs(r["score"] - out["score"])))


if __name__ == "__main__":
    main()
