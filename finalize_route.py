
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from mtb import physics as ph, polish  # noqa: E402
from run_search import route_json  # noqa: E402


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data_path = os.path.join(HERE, "data", "candidates.txt")
    belt = ph.Belt(data_path)
    r = json.load(open(src))
    path = list(zip(r["asteroids"], r["arrival_days"], r["mining_days"]))
    sc, path, rep = polish.finalize(belt, path)
    if not rep["valid"]:
        raise SystemExit("route fails the margins: " + rep["reason"])
    data, rep = route_json(belt, path)
    data["search_params"] = r.get("search_params", {})
    data["source"] = os.path.basename(src)
    with open(dst, "w") as f:
        json.dump(data, f, indent=2)
    print("saved %s: score %.9f valid=%s visits=%d end=%.7f fuel=%.6f" % (
        dst, rep["score"], rep["valid"], len(path), rep["end_day"], rep["fuel"]))


if __name__ == "__main__":
    main()
