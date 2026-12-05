
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from mtb import physics as ph  # noqa: E402

belt = ph.Belt(os.path.join(HERE, "data", "candidates.txt"))
r = json.load(open(sys.argv[1]))
rep = ph.replay(belt, r["asteroids"], r["arrival_days"], r["mining_days"])
low = min(rep["legs"], key=lambda L: L["fuel_after_leg"])
print("valid %s | score %.9f" % (rep["valid"], rep["score"]))
print("lowest fuel after a leg: %.6f (= %.1f m/s spare) at leg %d" % (
    low["fuel_after_leg"], low["fuel_after_leg"] * 1e4, low["k"]))
print("shortest leg %.3f d | longest leg %.3f d" % (
    min(L["tof"] for L in rep["legs"]), max(L["tof"] for L in rep["legs"])))
print("last arrival %.6f | mission end %.7f | max mining %.3f d" % (
    r["arrival_days"][-1], rep["end_day"], max(r["mining_days"])))
print("mean leg dv %.0f m/s | total dv %.0f m/s" % (
    sum(L["dv"] for L in rep["legs"]) / len(rep["legs"]), sum(L["dv"] for L in rep["legs"])))
