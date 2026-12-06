"""Run several search settings back-to-back in one worker pool; save every result.

  python sweep.py configs.json --prefix results/sweep

configs.json = [{"label": "base", "beam": 1000}, {"label": "D50", "beam": 1000, "D": 50}, ...]
Any key of search.DEFAULTS can be set per config.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src")) 

from mtb import physics as ph, search  # noqa: E402
from run_search import route_json  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configs")
    p.add_argument("--prefix", default=os.path.join(HERE, "results", "sweep"))
    p.add_argument("--data", default=os.path.join(HERE, "data", "candidates.txt"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = p.parse_args()
    belt = ph.Belt(a.data)
    configs = json.load(open(a.configs))
    summary = []
    with mp.Pool(a.workers, initializer=search.init_worker, initargs=(a.data,)) as pool:
        for cfg in configs:
            cfg = dict(cfg)
            label = cfg.pop("label")
            if "c" in cfg:
                cfg["c"] = tuple(cfg["c"])
            if "T_grid" in cfg:
                cfg["T_grid"] = tuple(cfg["T_grid"])
            t0 = time.time()
            S, path = search.run(belt, None, cfg, pool, log=lambda s: None, label=label)
            data, rep = route_json(belt, path)
            data["search_params"] = dict({k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                                         label=label)
            out = "%s_%s.json" % (a.prefix, label)
            with open(out, "w") as f:
                json.dump(data, f, indent=2)
            summary.append((rep["score"], label, len(path), time.time() - t0))
            print("SWEEP %-14s score %.6f valid=%s visits=%d materials=%s fuel=%.3f %.0fs" % (
                label, rep["score"], rep["valid"], len(path), [round(float(x), 3) for x in rep["materials"]],
                rep["fuel"], time.time() - t0), flush=True)
    print("SWEEP DONE")
    for s, label, n, dt in sorted(summary, reverse=True):
        print("  %.6f  %-14s visits %d  %.0fs" % (s, label, n, dt))


if __name__ == "__main__":
    main()
