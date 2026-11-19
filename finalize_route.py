"""Apply safety margins to a route and save it: the mission ends a hair before
day 1827 and the tank never goes below the margin on any leg.

  python finalize_route.py results/v39_run.json results/BEST_V39.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mtb import physics as ph  # noqa: E402
from run_search import route_json  # noqa: E402

END_MARGIN = 1e-6     # days
FUEL_MARGIN = 1e-5    # 0.1 m/s


def main():
    src, dst = sys.argv[1], sys.argv[2]
    belt = ph.Belt(os.path.join(HERE, "data", "candidates.txt"))
    r = json.load(open(src))
    path = [list(x) for x in zip(r["asteroids"], r["arrival_days"], r["mining_days"])]
    a, arr, mine = path[-1]
    if arr + mine > ph.MISSION_DAYS - END_MARGIN:
        path[-1][2] = max(0.0, ph.MISSION_DAYS - END_MARGIN - arr)
    ids = [p[0] for p in path]
    rep = ph.replay(belt, ids, [p[1] for p in path], [p[2] for p in path], fuel_margin=FUEL_MARGIN)
    if not rep["valid"]:
        raise SystemExit("route fails the margins: " + rep["reason"])
    data, rep = route_json(belt, [tuple(p) for p in path])
    data["search_params"] = r.get("search_params", {})
    data["source"] = os.path.basename(src)
    with open(dst, "w") as f:
        json.dump(data, f, indent=2)
    print("saved %s: score %.9f valid=%s visits=%d end=%.7f fuel=%.6f" % (
        dst, rep["score"], rep["valid"], len(path), rep["end_day"], rep["fuel"]))


if __name__ == "__main__":
    main()
