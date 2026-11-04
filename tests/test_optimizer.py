from src.model import Asteroid
from src.optimizer import optimize,Config

class MockPhysics:
    def delta_v(self, origin,target,day,tof):
        return 100.0 if tof>=0.1 else float('inf')

DATA={i:Asteroid(i,(1e11+i*1e7,0,0,0,0,0),0.6,i%4) for i in range(16)}

def test_hybrid_finds_positive_score():
    config=Config(beam_width=3,neighbor_count=12,branch_factor=3,steps=12,restarts=1,seed=5)
    solution=optimize(DATA,MockPhysics(),[0],config)
    assert solution.score>0 and solution.time<=1827
