"""V9: bounded destroy/rebuild search for an already feasible ESA trajectory.

Rather than changing a single asteroid, replay a prefix and grow a different
suffix using the same Lambert-validated beam moves as the global optimizer.
No unverified solution is accepted; original route is always an incumbent.
"""
import random
from .optimizer import Config, feasible_moves, diverse_beam, search_score
from .selection import Shortlist
from .simulator import replay


def repair_route(prior, db, physics, *, cuts=(5, 9, 13, 17), beam=8,
                 neighbors=48, steps=24, rounds=2, seed=42,
                 max_expansions=2200, on_improve=None):
    if beam < 1 or neighbors < 1 or steps < 1 or rounds < 1 or max_expansions < 0:
        raise ValueError('Invalid repair search parameters')
    incumbent = replay(prior.visits, db, physics)
    if max_expansions == 0 or len(incumbent.visits) < 3:
        return incumbent, 0
    short = Shortlist(db)
    rng = random.Random(seed)
    expansions = 0
    for r in range(rounds):
        improved = False
        # A bigger cut allows changing earlier fuel/mineral choices.
        for removed in cuts:
            if removed < 1 or removed >= len(incumbent.visits):
                continue
            prefix = replay(incumbent.visits[:-removed], db, physics)
            cfg = Config(beam_width=beam, neighbor_count=neighbors,
                         steps=steps, restarts=1, seed=seed+r*101+removed,
                         diversity_fraction=.55, fuel_guard=.18)
            frontier = [prefix]
            best_for_cut = prefix
            for _ in range(steps):
                candidates = []
                for state in frontier:
                    if expansions >= max_expansions:
                        return incumbent, expansions
                    expansions += 1
                    candidates.extend(feasible_moves(state, db, physics, short, cfg, rng))
                if not candidates:
                    break
                for s in candidates:
                    # Strict score improvement only: avoid misleading logs about ties.
                    if s.score > incumbent.score + 1e-8:
                        verified = replay(s.visits, db, physics)
                        if verified.score > incumbent.score + 1e-8:
                            incumbent = verified
                            improved = True
                            if on_improve:
                                on_improve(incumbent, expansions)
                    if (s.score, search_score(s)) > (best_for_cut.score, search_score(best_for_cut)):
                        best_for_cut = s
                frontier = diverse_beam(candidates, beam, cfg)
            # continue exploring other cuts even if current cut failed
        if not improved:
            break
    return incumbent, expansions
