
import argparse, heapq, json, math, random, time
from pathlib import Path
from src import optimizer as opt
from src.data import load_asteroids
from src.physics import LambertPhysics
from src.simulator import replay
from src.model import Visit
from src.selection import Shortlist
from src.export import save
from src.diverse_search import TOF_PROFILES


def load_route(path,db,physics):
    d=json.loads(Path(path).read_text())
    a=d['asteroids']; t=d['arrival_days']; m=d['mining_days']
    if not (len(a)==len(t)==len(m) and a): raise ValueError('Bad route arrays')
    return replay(tuple(Visit(int(x),float(y),float(z)) for x,y,z in zip(a,t,m)),db,physics)


def check(s):
    import numpy as np
    import esa_evaluation as esa
    v=s.visits
    x=esa.convert_to_chromosome([q.arrival for q in v]+[q.mining_days for q in v]+[q.asteroid_id for q in v])
    f=esa.udp.fitness(x)
    constraints=np.asarray(f[1:],dtype=float)
    score=-float(f[0])
    good=(len(constraints)>0 and abs(score-s.score)<1e-7 and abs(constraints[0])<1e-9 and np.all(constraints[1:]<=1e-8))
    return good,score


def signature(s):
    return (s.visits[-1].asteroid_id,int(s.time//22),int(s.fuel*7),tuple(int(x*6) for x in s.materials))


def potential(s,phase):
    v=sorted(s.materials)
    # Different search heads value material balance, remaining mission time and fuel differently.
    w=((3.5,.3,.08), (2.0,1.2,.2), (2.8,.6,.45), (1.8,.9,.7))[phase%4]
    material=sum(a*b for a,b in zip(w,v))
    remaining=max(0,1827-s.time)
    return material + (0.7 if phase%2 else 1.2)*min(s.fuel,.75) + .00045*remaining


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',default='results/v23_best.json')
    p.add_argument('--out',default='results/v25_best.json')
    p.add_argument('--data',default='data/candidates.txt')
    p.add_argument('--seconds',type=float,default=600)
    p.add_argument('--seed',type=int,default=25027)
    p.add_argument('--neighbors',type=int,default=64)
    p.add_argument('--branch',type=int,default=12)
    p.add_argument('--pool',type=int,default=240)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--goal',type=float,default=7.9)
    args=p.parse_args()
    if Path(args.baseline).resolve()==Path(args.out).resolve():p.error('output must differ from baseline')
    if min(args.seconds,args.neighbors,args.branch,args.pool,args.batch)<=0:p.error('positive settings required')
    db=load_asteroids(args.data);physics=LambertPhysics(db);shortlist=Shortlist(db)
    best=load_route(args.baseline,db,physics)
    good,score=check(best)
    if not good:raise RuntimeError('Baseline ESA verification failed')
    print(f'BASELINE ESA={score:.9f} PASS=True visits={len(best.visits)}',flush=True)
    if Path(args.out).exists():
        try:
            previous=load_route(args.out,db,physics)
            valid,old=check(previous)
            if valid and old>best.score+1e-7:
                best=previous
                print(f'RESUMED ESA={old:.9f}',flush=True)
        except Exception as exc:
            print(f'Existing output not reused: {str(exc)[:120]}',flush=True)
    save(best,args.out)
    rng=random.Random(args.seed)
    started=time.monotonic();deadline=started+args.seconds
    expanded=0;checked=0;improvements=0;epochs=0
    # Global visit statistics reward exploration of underexplored physical states.
    seen={}; elite=[best]
    while time.monotonic()<deadline and best.score<args.goal:
        epochs+=1
        phase=epochs%4
        source=elite[rng.randrange(len(elite))] if epochs%5==0 else best
        # Rotate across early, middle and late cuts; sometimes rebuild almost everything.
        limit=len(source.visits)-2
        if limit<0:break
        segment=epochs%7
        if segment==0:cut=0
        elif segment==1:cut=min(limit,4)
        elif segment==2:cut=min(limit,8)
        elif segment==3:cut=min(limit,12)
        elif segment==4:cut=min(limit,16)
        elif segment==5:cut=rng.randrange(0,max(1,limit+1))
        else:cut=min(limit,max(0,len(source.visits)-5))
        prefix=replay(source.visits[:cut+1],db,physics)
        # Priority queue search, rather than the fixed-depth beam used in V20-V24.
        pq=[];serial=0; sig=signature(prefix)
        heapq.heappush(pq,(-potential(prefix,phase),serial,prefix))
        episode_seen={sig}
        local_top=[]
        # Limit this episode, then restart from another cut with a different TOF profile.
        episode_budget=args.batch + (args.batch//2 if epochs%3==0 else 0)
        for depth in range(episode_budget):
            if not pq or time.monotonic()>=deadline:break
            _,_,state=heapq.heappop(pq)
            tof=TOF_PROFILES[(phase+depth//8)%len(TOF_PROFILES)]
            cfg=opt.Config(beam_width=12,neighbor_count=args.neighbors,
                branch_factor=args.branch,steps=1,restarts=1,
                seed=args.seed+epochs*101+depth,tof_options=tof,
                diversity_fraction=.92,random_candidates_per_type=11,
                global_random_candidates=20,retain_per_target=3,fuel_slots=.50)
            successors=opt.feasible_moves(state,db,physics,shortlist,cfg,rng)
            expanded+=1
            if not successors:continue
            rng.shuffle(successors)
            for next_state in successors:
                if next_state.score>best.score+1e-6:
                    checked+=1
                    passed,official=check(next_state)
                    if passed and official>best.score+1e-6:
                        best=next_state;improvements+=1
                        save(best,args.out)
                        elite.append(best)
                        elite=sorted(elite,key=lambda s:s.score,reverse=True)[:8]
                        print(f'NEW ESA RECORD={official:.9f} visit={len(best.visits)} day={best.time:.2f}',flush=True)
                sig=signature(next_state)
                if sig in episode_seen:continue
                episode_seen.add(sig)
                visits=seen.get(sig,0)
                seen[sig]=visits+1
                novelty=0.20/math.sqrt(1+visits)
                score_priority=potential(next_state,phase)+novelty
                serial+=1
                heapq.heappush(pq,(-score_priority,serial,next_state))
                if len(pq)>args.pool:
                    # Prune lowest priority candidates; ties preserved by serial.
                    pq=heapq.nsmallest(args.pool,pq);heapq.heapify(pq)
                if next_state.score >= best.score-0.35:
                    local_top.append(next_state)
        if local_top:
            unique={}
            for s in local_top:
                key=signature(s)
                if key not in unique or s.score>unique[key].score: unique[key]=s
            elite=sorted(elite+list(unique.values()),key=lambda s:s.score,reverse=True)[:8]
        if epochs%5==0:
            print(f'PROGRESS epochs={epochs} expanded={expanded} checks={checked} best={best.score:.9f} pool={len(pq)} elapsed={time.monotonic()-started:.1f}s',flush=True)
    passed,score=check(best)
    if not passed:raise RuntimeError('Final ESA verification failed')
    save(best,args.out)
    print(f'FINAL ESA={score:.9f} PASS=True epochs={epochs} expanded={expanded} checks={checked} improvements={improvements} elapsed={time.monotonic()-started:.1f}s out={args.out}',flush=True)

if __name__=='__main__':main()
