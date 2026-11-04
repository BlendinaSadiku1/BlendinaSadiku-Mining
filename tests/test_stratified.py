from src.model import Asteroid
from src.selection import Shortlist
from src.optimizer import Config, _candidate_ids, _mine_choices,search_score
from src.simulator import start_state
import random

def test_each_material_has_candidate():
    db={i:Asteroid(i,(1e11+i*1e8,.01,.01,.01,.01,0.),.7,i%4) for i in range(25)}
    s=start_state(0)
    choices=_candidate_ids(s,db,Shortlist(db),Config(neighbor_count=12),random.Random(42))
    assert set(db[k].material for k in choices)=={0,1,2,3}
    assert 0 not in choices

def test_full_fuel_mining_respects_mass():
    a=Asteroid(5,(1e11,.01,.01,.01,.01,0.),.6,3)
    days=_mine_choices(a,start_state(0),.25,Config())
    assert 18 in days and all(1<=x<=18 for x in days)

def test_fuel_matters_at_same_materials():
    from dataclasses import replace
    low=replace(start_state(0),fuel=.02)
    high=replace(start_state(0),fuel=.8)
    assert search_score(high)>search_score(low)
