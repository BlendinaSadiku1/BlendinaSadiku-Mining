from src.model import Asteroid
from src.simulator import start_state,extend,replay

class MockPhysics:
    def __init__(self, dv): self.dv=dv
    def delta_v(self,*args): return self.dv

DATA={0:Asteroid(0,(1,0,0,0,0,0),0.6,0),
      1:Asteroid(1,(1,0,0,0,0,0),0.6,1),
      2:Asteroid(2,(1,0,0,0,0,0),0.6,3),
      3:Asteroid(3,(1,0,0,0,0,0),1.0,2)}

def test_start_mined_zero():
    s=start_state(0)
    assert s.materials==(0,0,0) and s.visits[0].mining_days==0

def test_mining_06_requires_18_days():
    s=extend(start_state(0),1,10,18,DATA,MockPhysics(1000))
    assert s.materials==(0,0.6,0) and s.time==28

def test_no_double_visit():
    s=extend(start_state(0),1,10,18,DATA,MockPhysics(1000))
    assert extend(s,1,10,18,DATA,MockPhysics(1000)) is None

def test_fuel_cap():
    s=extend(start_state(0),2,3,18,DATA,MockPhysics(3000))
    assert abs(s.fuel-1.0)<1e-9

def test_insufficient_fuel():
    assert extend(start_state(0),1,5,10,DATA,MockPhysics(11000)) is None

def test_time_limit():
    assert extend(start_state(0),1,1820,18,DATA,MockPhysics(0)) is None

def test_replay():
    p=MockPhysics(1000)
    s=extend(start_state(0),1,10,18,DATA,p)
    assert replay(s.visits,DATA,p).score == s.score
