import pytest
from src.model import Asteroid
from src.simulator import start_state, extend, replay
from src.plateau_search import search_plateau

class FakePhysics:
    def delta_v(self,a,b,day,tof):
        return 100. if tof >= .1 else float('inf')

def fixture():
    db={i:Asteroid(i,(1e11+i*1e8,.03,.04,.05,.06,.07),1.0,i%4) for i in range(48)}
    state=start_state(0)
    for i in range(1,13):
        state=extend(state,i,15.,22.,db,FakePhysics())
    return db,state

def test_plateau_keeps_valid_best_and_reports_attempts():
    db,s=fixture()
    best,info=search_plateau(s,db,FakePhysics(),budget=100,width=3,rounds=2,neighbors=7)
    assert 0 < info['attempted'] <= 100
    assert best.score + 1e-9 >= s.score
    assert replay(best.visits,db,FakePhysics()).score == best.score
    assert sum(info.get(k,0) for k in ('over_time','duplicate','infeasible_transfer_or_fuel','feasible')) == info['attempted']

def test_invalid_and_zero_budget():
    db,s=fixture()
    assert search_plateau(s,db,FakePhysics(),budget=0)[1] == {}
    with pytest.raises(ValueError):
        search_plateau(s,db,FakePhysics(),width=0)
