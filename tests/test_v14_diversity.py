from src.optimizer import diverse_beam, Config, search_score
from src.model import State, Visit


def state(asteroid, fuel, mats):
    return State((Visit(0,0.,0.), Visit(asteroid,50.,10.)),60.,fuel,mats,
                 frozenset((0,asteroid)))


def test_diversity_slots_include_balance_and_location():
    states = [state(i,.95-i*.01,(1.0,1.0,1.0)) for i in range(1,8)]
    # Intentionally high-fuel but poorly balanced alternatives.
    states += [state(i,.99,(.01,.01,.01)) for i in range(8,17)]
    special=state(99,.10,(2.0,2.0,2.0))
    states.append(special)
    picked=diverse_beam(states,6,Config(diversity_fraction=.83))
    assert len(picked)==6
    assert len({id(s) for s in picked})==6
    assert special in picked


def test_dedup_preserves_unique_candidates():
    a=state(4,.5,(.4,.5,.6))
    b=state(4,.5,(.4,.5,.6))
    c=state(5,.2,(.2,.1,.3))
    result=diverse_beam([a,b,c],5,Config())
    assert len(result)==2
