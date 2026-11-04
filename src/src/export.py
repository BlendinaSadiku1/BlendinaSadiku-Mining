import json
from pathlib import Path

def save(state, destination):
    path=Path(destination)
    path.parent.mkdir(parents=True,exist_ok=True)
    visits=state.visits
    payload={
        'asteroids':[v.asteroid_id for v in visits],
        'arrival_days':[v.arrival for v in visits],
        'mining_days':[v.mining_days for v in visits],
        'materials':list(state.materials),
        'fuel_fraction':state.fuel,
        'score':state.score,
        'last_day':state.time,
    }
    path.write_text(json.dumps(payload,indent=2))
    # evaluator solution layout: [all arrivals, all mining days, all IDs]
    (path.parent/(path.stem+'_chromosome_input.json')).write_text(json.dumps(
        payload['arrival_days']+payload['mining_days']+payload['asteroids'],indent=2))
    return payload
