
import argparse, json, math, random, time, zipfile
from pathlib import Path
from src.data import load_asteroids
from src.model import Visit
from src.physics import LambertPhysics
from src.simulator import start_state, extend, replay
from src.export import save


def from_file(path, db, phys):
    d=json.loads(Path(path).read_text())
    a,t,m=d['asteroids'],d['arrival_days'],d['mining_days']
    if not len(a)==len(t)==len(m) or not a: raise ValueError('Malformed route')
    return replay(tuple(Visit(int(i),float(x),float(y)) for i,x,y in zip(a,t,m)),db,phys)


def esa_check(state):
    import numpy as np
    import esa_evaluation as esa
    v=state.visits
    ch=esa.convert_to_chromosome([x.arrival for x in v]+[x.mining_days for x in v]+[x.asteroid_id for x in v])
    f=esa.udp.fitness(ch)
    c=np.asarray(f[1:],dtype=float)
    val=-float(f[0])
    good=(len(c)>0 and abs(c[0])<=1e-9 and np.all(c[1:]<=1e-8) and abs(val-state.score)<1e-7)
    return bool(good),val


class Prefix:
    def __init__(self,s,db,phys):
        self.states=[start_state(s.visits[0].asteroid_id)]
        for v in s.visits[1:]:
            prev=self.states[-1]
            nxt=extend(prev,v.asteroid_id,v.arrival-prev.time,v.mining_days,db,phys)
            if nxt is None: raise ValueError('Prefix mismatch')
            self.states.append(nxt)

    def evaluate(self,visits,cut,db,phys):
        s=self.states[cut-1]
        for v in visits[cut:]:
            s=extend(s,v.asteroid_id,v.arrival-s.time,v.mining_days,db,phys)
            if s is None:return None
        return s


def mutate(s,first,count,rng,scale,mode):
    visits=s.visits
    n=len(visits)
    end=min(n,first+count)
    tof=[visits[i].arrival-(visits[i-1].arrival+visits[i-1].mining_days) for i in range(1,n)]
    mine=[visits[i].mining_days for i in range(1,n)]
    for i in range(first,end):
        j=i-1
        if mode==0: # trade transfer time against mining time
            delta=rng.gauss(0,scale)
            tof[j]+=delta
            mine[j]-=delta
        elif mode==1: # adjust mining time, shifting suffix
            mine[j]+=rng.gauss(0,scale)
        elif mode==2: # adjust transfer time, shifting suffix
            tof[j]+=rng.gauss(0,scale)
        else: # joint multi-leg correlated adjustment
            x=rng.gauss(0,scale)
            tof[j]+=x
            mine[j]+=rng.gauss(0,scale*0.8)-0.5*x
        if tof[j] < 0.05 or not 1.0<=mine[j]<=60.0:
            return None
    new=[visits[0]]
    clock=0.0
    for k in range(1,n):
        clock+=tof[k-1]
        new.append(Visit(visits[k].asteroid_id,clock,mine[k-1]))
        clock+=mine[k-1]
    if clock>1827+1e-8:return None
    return tuple(new)


def key(s):
    return tuple((v.asteroid_id,round(v.arrival,4),round(v.mining_days,4)) for v in s.visits)


def preference(s,ref):
    # Preserve suboptimal routes with resources for subsequent refinements.
    return s.score + .02*min(s.fuel,.6) + .00018*max(0,1827-s.time) - .12*max(0,ref-s.score)


def backup(best,output,archive,diagnostics,backup_file):
    save(best,output)
    target=Path(backup_file);target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(output,'BEST_V42.json')
        z.writestr('v42_diagnostics.json',json.dumps(diagnostics,indent=2))
        for i,s in enumerate(sorted(archive,key=lambda x:x.score,reverse=True)[:12]):
            z.writestr(f'archive/route_{i:02d}.json',json.dumps({
                'asteroids':[v.asteroid_id for v in s.visits],
                'arrival_days':[v.arrival for v in s.visits],
                'mining_days':[v.mining_days for v in s.visits],
                'score':s.score,'materials':s.materials,'fuel_fraction':s.fuel,'last_day':s.time
            },indent=2))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(target)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline',required=True)
    ap.add_argument('--seeds-dir',default='results/diverse_seeds')
    ap.add_argument('--out',default='results/v42_best.json')
    ap.add_argument('--backup',default='/kaggle/working/V42_RECORD_BACKUP.zip')
    ap.add_argument('--seconds',type=float,default=450)
    ap.add_argument('--seed',type=int,default=42030)
    ap.add_argument('--archive',type=int,default=24)
    ap.add_argument('--goal',type=float,default=6.0)
    args=ap.parse_args()
    if args.seconds<=0 or args.archive<2: ap.error('invalid parameters')
    db=load_asteroids('data/candidates.txt');phys=LambertPhysics(db)
    best=from_file(args.baseline,db,phys)
    ok,score=esa_check(best)
    if not ok: raise RuntimeError('Baseline did not pass ESA')
    archive=[best]
    seeds=0
    if Path(args.seeds_dir).is_dir():
        for p in sorted(Path(args.seeds_dir).glob('*.json')):
            try:
                s=from_file(p,db,phys)
                passed,_=esa_check(s)
                if passed and key(s)!=key(best):
                    archive.append(s);seeds+=1
            except (ValueError,KeyError,RuntimeError,IndexError):pass
    if Path(args.out).is_file():
        try:
            s=from_file(args.out,db,phys);valid,_=esa_check(s)
            if valid and s.score>best.score+1e-9:best=s;archive.append(s)
        except (ValueError,KeyError,RuntimeError,IndexError):pass
    uniq={key(s):s for s in archive};archive=list(uniq.values())
    print(f'BASELINE ESA={best.score:.12f} PASS=True valid_other_seeds={seeds} archive={len(archive)}',flush=True)
    stats={'algorithm':'correlated-continuous-schedule-evolution','trials':0,'feasible':0,'ESA_checks':0,'improvements':0,'seeds':seeds,'record_start':score,'strategies':{},'best':best.score}
    backup(best,args.out,archive,stats,args.backup)
    rng=random.Random(args.seed)
    start=time.monotonic();last=start;rounds=0
    seen={key(s) for s in archive}
    scales=(.25,.75,1.5,3.0,6.0,12.0)
    while time.monotonic()-start<args.seconds and best.score<args.goal:
        rounds+=1
        archive.sort(key=lambda s:preference(s,best.score),reverse=True)
        source=best if rounds%5==0 else rng.choice(archive[:min(len(archive),12)])
        cache=Prefix(source,db,phys)
        n=len(source.visits)
        if n<3:break
        first=rng.randint(1,n-1)
        length=rng.choice((2,3,4,5))
        mode=rng.randrange(4)
        scale=scales[(rounds//28+mode)%len(scales)]
        name=('transfer_vs_mining','mining_shift','flight_shift','joint')[mode]
        for _ in range(10):
            if time.monotonic()-start>=args.seconds:break
            proposal=mutate(source,first,length,rng,scale,mode)
            stats['trials']+=1
            stats['strategies'][name]=stats['strategies'].get(name,0)+1
            if proposal is None:continue
            candidate=cache.evaluate(proposal,first,db,phys)
            if candidate is None:continue
            stats['feasible']+=1
            sig=key(candidate)
            if sig in seen:continue
            seen.add(sig)
            if candidate.score>best.score+1e-7:
                stats['ESA_checks']+=1
                # full simulation and independent ESA check before accepting
                full=replay(candidate.visits,db,phys)
                valid,official=esa_check(full)
                if valid and official>best.score+1e-7:
                    best=full;stats['improvements']+=1;stats['best']=best.score
                    archive.append(best)
                    backup(best,args.out,archive,stats,args.backup)
                    print(f'NEW ESA RECORD={official:.12f} rounds={rounds} feasible={stats["feasible"]}',flush=True)
            elif candidate.score>=best.score-.2:
                archive.append(candidate)
        if len(archive)>args.archive:
            # Keep diverse schedules across both time and material resources.
            archive.sort(key=lambda s:preference(s,best.score),reverse=True)
            compact=[];buckets=set()
            for s in archive:
                bucket=(tuple(v.asteroid_id for v in s.visits),int(s.time//8),int(s.fuel*12),tuple(int(x*12) for x in s.materials))
                if bucket in buckets:continue
                buckets.add(bucket);compact.append(s)
                if len(compact)==args.archive:break
            if best not in compact:compact.insert(0,best)
            archive=compact[:args.archive]
        now=time.monotonic()
        if now-last>=10:
            last=now
            print(f'PROGRESS elapsed={now-start:.1f}s rounds={rounds} trials={stats["trials"]} feasible={stats["feasible"]} archive={len(archive)} checks={stats["ESA_checks"]} best={best.score:.12f}',flush=True)
    valid,official=esa_check(best)
    if not valid:raise RuntimeError('Final ESA validation failed')
    stats['elapsed']=time.monotonic()-start
    stats['rounds']=rounds;stats['best']=best.score
    Path('results').mkdir(exist_ok=True)
    Path('results/v42_diagnostics.json').write_text(json.dumps(stats,indent=2))
    backup(best,args.out,archive,stats,args.backup)
    print(f'FINAL ESA={official:.12f} PASS=True improvements={stats["improvements"]} checks={stats["ESA_checks"]} elapsed={stats["elapsed"]:.1f}s',flush=True)

if __name__=='__main__':main()
