"""Coordinate-search refinement of TOF and mining days, keeping asteroid order.
Accept improvements only if all visits remain feasible when replayed.
"""
from .simulator import replay
from .model import Visit
from .constants import MISSION_DAYS

def refine(state, asteroids, physics, rounds=2):
    best=state
    for _ in range(rounds):
        improved=False
        for index in range(1,len(best.visits)):
            for delta_t in (-5.,-2.,2.,5.):
                for delta_m in (-5.,0.,5.):
                    original=list(best.visits)
                    original[index]=Visit(original[index].asteroid_id,
                                          original[index].arrival+delta_t,
                                          original[index].mining_days+delta_m)
                    if not 1<=original[index].mining_days<=60:continue
                    try: candidate=replay(tuple(original),asteroids,physics)
                    except ValueError:continue
                    if candidate.score>best.score+1e-9 or (abs(candidate.score-best.score)<1e-9 and candidate.time<best.time):
                        best=candidate;improved=True
        if not improved:break
    return best
