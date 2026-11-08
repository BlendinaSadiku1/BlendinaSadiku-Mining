"""V23: adaptive cut-bandit frontier with persistent elite prefix reservoir.
Requires the existing MiningTheBelt V14/V15 src and official esa_evaluation.py.
Never overwrites its input baseline; ESA-verifies every material improvement.
"""
import argparse
import math
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import time

from src import optimizer as opt
from src.data import load_asteroids
from src.physics import LambertPhysics
from src.simulator import replay
from src.model import Visit
from src.selection import Shortlist
from src.export import save
from src.diverse_search import TOF_PROFILES


def load_state(path, db, physics):
    d=json.loads(Path(path).read_text())
    visits=tuple(Visit(int(a),float(t),float(m)) for a,t,m in zip(d['asteroids'],d['arrival_days'],d['mining_days']))
    if not visits or len(visits)!=len(d['asteroids']):
        raise ValueError('Invalid baseline visit lengths')
    return replay(visits,db,physics)


def esa_score(state):
    import numpy as np
    import esa_evaluation as esa
    v=state.visits
    chromosome=esa.convert_to_chromosome([x.arrival for x in v]+[x.mining_days for x in v]+[x.asteroid_id for x in v])
    values=esa.udp.fitness(chromosome)
    official=-float(values[0])
    cons=np.asarray(values[1:],dtype=float)
    passed=(len(cons)>0 and abs(official-state.score)<=1e-7 and abs(cons[0])<=1e-9 and np.all(cons[1:]<=1e-8))
    return passed,official


def rank(state, phase, target):
    amounts=sorted(state.materials)
    remaining=max(0.,1827-state.time)
    # Reward a balanced material floor, meaningful reserve, and ability to reach more stops.
    weights=((2.4,.9,.25), (3.,.7,.10), (1.8,1.1,.4))[phase%3]
    score=sum(x*y for x,y in zip(weights,amounts))
    fuel_reserve=min(state.fuel,.55)
    score+=(.5 if phase%3!=2 else 1.1)*fuel_reserve
    score-=1.3*max(0.,.15-state.fuel)**2
    score-= (.00026 if phase%3!=1 else .00065)*state.time
    # A modest objective reward for routes with real progress (never replaces ESA score).
    score+=.4*state.score
    return score


def select_frontier(states, width, phase):
    # Non-dominance slots by destination, material floor, remaining fuel and timeline.
    ordered=sorted(states,key=lambda s:rank(s,phase,None),reverse=True)
    chosen=[]; seen=set()
    bins={}
    for s in ordered:
        key=(s.visits[-1].asteroid_id,round(s.time/15),round(s.fuel*6),tuple(round(x*4) for x in s.materials))
        if key in seen: continue
        seen.add(key)
        loc=s.visits[-1].asteroid_id
        b=(int(s.time//150),int(s.fuel*4))
        if bins.get((loc,b),0)>=2:continue
        bins[(loc,b)]=bins.get((loc,b),0)+1
        chosen.append(s)
        if len(chosen)>=width:break
    if len(chosen)<width:
        for s in ordered:
            if s not in chosen:
                chosen.append(s)
                if len(chosen)>=width:break
    return chosen




def signature(s):
    """Coarse state fingerprint for diversity (not a physical equivalence)."""
    return (s.visits[-1].asteroid_id, int(s.time//12),
            int(s.fuel*10), tuple(int(x*8) for x in s.materials))


def update_archive(archive, states, capacity):
    """Keep useful routes to seed future rounds, not just completed records."""
    combined = archive + list(states)
    unique={}
    for s in combined:
        key=signature(s)
        previous=unique.get(key)
        if previous is None or (s.score,s.fuel,-s.time) > (previous.score,previous.fuel,-previous.time):
            unique[key]=s
    pool=list(unique.values())
    if len(pool)<=capacity:
        return pool
    # Reserve slots for each objective; never let a single score ranking fill everything.
    selectors=[
        lambda s: (s.score,s.fuel),
        lambda s: (s.fuel,-s.time),
        lambda s: (min(s.materials)/(s.time+50),s.fuel),
        lambda s: (-s.time,s.fuel),
        lambda s: (sum(s.materials),s.fuel),
    ]
    chosen=[]; seen=set()
    quota=max(1,capacity//len(selectors))
    for fn in selectors:
        n=0
        for s in sorted(pool,key=fn,reverse=True):
            key=signature(s)
            if key in seen: continue
            chosen.append(s);seen.add(key);n+=1
            if n>=quota or len(chosen)>=capacity:break
    for s in sorted(pool,key=lambda x:(x.score,x.fuel),reverse=True):
        if len(chosen)>=capacity:break
        key=signature(s)
        if key not in seen:chosen.append(s);seen.add(key)
    return chosen


def main():
    p=argparse.ArgumentParser(description='V23 adaptive multi-cut frontier search with verified checkpoints')
    p.add_argument('--data',default='data/candidates.txt')
    p.add_argument('--baseline',default='results/v22_best.json')
    p.add_argument('--out',default='results/v23_best.json')
    p.add_argument('--seconds',type=float,default=600.)
    p.add_argument('--cuts',nargs='+',type=int,default=[0,2,4,6,8,10,12,14,16,18,20,22])
    p.add_argument('--beam',type=int,default=16)
    p.add_argument('--neighbors',type=int,default=60)
    p.add_argument('--branch',type=int,default=12)
    p.add_argument('--archive',type=int,default=48)
    p.add_argument('--depth',type=int,default=38)
    p.add_argument('--seed',type=int,default=23026)
    p.add_argument('--explore-every',type=int,default=4,help='periodic full-route restart from an early cut')
    p.add_argument('--goal',type=float,default=7.9)
    p.add_argument('--exploration',type=float,default=.28, help='UCB bonus for underexplored cuts')
    p.add_argument('--refresh',type=int,default=9,help='force wide TOF exploration every N rounds')
    args=p.parse_args()
    if args.seconds<=0 or args.beam<=0 or args.depth<=0 or args.archive<5:p.error('Invalid positive search settings')
    if Path(args.out).resolve()==Path(args.baseline).resolve():p.error('Output must differ from baseline')
    db=load_asteroids(args.data)
    physics=LambertPhysics(db)
    best=load_state(args.baseline,db,physics)
    ok,value=esa_score(best)
    if not ok:raise RuntimeError('BASELINE ESA validation failed')
    print(f'BASELINE ESA={value:.9f} PASS=True visits={len(best.visits)}',flush=True)
    # Preserve a previously better V21 checkpoint if rerunning.
    if Path(args.out).exists():
        try:
            recovered=load_state(args.out,db,physics)
            passed,sv=esa_score(recovered)
            if passed and sv>best.score+1e-6:
                best=recovered
                print(f'RESUMED VERIFIED ESA={sv:.9f}',flush=True)
        except (ValueError,KeyError,TypeError,RuntimeError) as exc:
            print(f'Ignoring invalid old output: {exc}',flush=True)
    save(best,args.out)
    shortlist=Shortlist(db)
    rng=random.Random(args.seed)
    archive=[]
    # Prefixes of the current best seed the archive, and are refreshed when best improves.
    def feed_prefixes(route, archive):
        cuts=[c for c in args.cuts if 0<=c<len(route.visits)-1]
        if not cuts:cuts=[0]
        states=[replay(route.visits[:c+1],db,physics) for c in cuts]
        return update_archive(archive,states,args.archive)
    archive=feed_prefixes(best,archive)
    start=time.monotonic(); deadline=start+args.seconds
    rounds=expanded=improved=checked=0
    arm_count={}  # number of times each prefix depth was sampled
    arm_gain={}   # total ESA-verified score gained from this prefix depth
    stagnant=0
    while time.monotonic()<deadline and best.score<args.goal:
        rounds+=1
        phase=(rounds-1)%len(TOF_PROFILES)
        # A multi-armed bandit chooses promising depths, but continues exploring
        # under-tested cuts. A shallow cut makes a genuinely new continuation.
        validcuts=sorted(set(c for c in list(args.cuts) +
                             [len(best.visits)//4, len(best.visits)//2,
                              (3*len(best.visits))//4, len(best.visits)-2]
                             if 0<=c<len(best.visits)-1))
        if not validcuts:break
        if rounds%3==0 and archive:
            # Stale archive prefixes remain valuable when incumbent gets trapped.
            window=sorted(archive,key=lambda s:(s.score,s.fuel,-s.time),reverse=True)
            chosen=window[rng.randrange(min(len(window),max(12,args.archive//2)))]
            prefix=chosen
            cut=len(prefix.visits)-1
            source=f'archive depth={len(prefix.visits)}'
        elif rounds%max(2,args.refresh)==0:
            cut=rng.choice(validcuts[:max(2,len(validcuts)//2)])
            prefix=replay(best.visits[:cut+1],db,physics)
            source=f'wide exploration cut={cut}'
        else:
            # UCB reward: verified score gain per visit, plus exploration bonus.
            total=max(2,sum(arm_count.values()))
            cut=max(validcuts,key=lambda c:
                    (arm_gain.get(c,0.) / max(1,arm_count.get(c,0))
                     + args.exploration * math.sqrt(math.log(total+1) /
                                                 max(1,arm_count.get(c,0)))
                     + rng.random()*.005))
            prefix=replay(best.visits[:cut+1],db,physics)
            source=f'bandit cut={cut}'
        arm_count[cut]=arm_count.get(cut,0)+1
        previous_best=best.score
        # Change search pressure when stagnating rather than using a fixed setting.
        wide=(stagnant>=10 or rounds%max(2,args.refresh)==0)
        profile=TOF_PROFILES[(phase+(1 if wide else 0))%len(TOF_PROFILES)]
        cfg=opt.Config(beam_width=args.beam,neighbor_count=args.neighbors,
            branch_factor=args.branch,steps=args.depth,restarts=1,
            seed=args.seed+rounds*997,tof_options=profile,
            diversity_fraction=.85 if wide else .65,
            random_candidates_per_type=9 if wide else 5,
            global_random_candidates=16 if wide else 8,
            retain_per_target=3,fuel_slots=.50 if wide else .36)
        beam=[prefix]
        round_candidates=[]
        for depth in range(args.depth):
            if time.monotonic()>=deadline:break
            generated=[]
            for s in beam:
                if time.monotonic()>=deadline:break
                generated.extend(opt.feasible_moves(s,db,physics,shortlist,cfg,rng))
                expanded+=1
            if not generated:break
            for s in generated:
                if s.score>best.score+1e-6:
                    checked+=1
                    pass_esa,new_score=esa_score(s)
                    if pass_esa and new_score>best.score+1e-6:
                        best=s;improved+=1
                        save(best,args.out)
                        archive=feed_prefixes(best,archive)
                        print(f'NEW ESA RECORD={new_score:.9f} day={s.time:.2f} visits={len(s.visits)} fuel={s.fuel:.4f}',flush=True)
            # Keep the next layer by multiple frontiers; do not re-add shallower states
            # to beam, as that would repeatedly re-expand exactly the same nodes.
            beam=select_frontier(generated,args.beam,phase)
            if depth%3==0:
                round_candidates.extend(beam[:max(3,args.beam//2)])
            if depth%8==7:
                print(f'PROGRESS round={rounds} depth={depth+1} expanded={expanded} best={best.score:.9f} archive={len(archive)} stagnation={stagnant} elapsed={time.monotonic()-start:.1f}s',flush=True)
        archive=update_archive(archive,round_candidates,args.archive)
        delta=max(0.,best.score-previous_best)
        arm_gain[cut]=arm_gain.get(cut,0.)+delta
        stagnant=0 if delta>1e-6 else stagnant+1
        print(f'ROUND {rounds} ({source}): best={best.score:.9f} expanded={expanded} archive={len(archive)} stagnation={stagnant} elapsed={time.monotonic()-start:.1f}s',flush=True)
    ok,score=esa_score(best)
    if not ok:raise RuntimeError('Final ESA validation failed')
    save(best,args.out)
    print(f'FINAL ESA={score:.9f} PASS=True rounds={rounds} expanded={expanded} checks={checked} improvements={improved} elapsed={time.monotonic()-start:.1f}s out={args.out}',flush=True)

if __name__=='__main__':main()
