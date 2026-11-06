
import argparse
from pathlib import Path
from src.data import load_asteroids
from src.physics import LambertPhysics
from src.optimizer import Config, optimize
from src.start_selection import choose_starts
from src.refinement import refine
from src.local_search import improve_route
from src.route_repair import repair_route
from src.middle_search import middle_search
from src.plateau_search import search_plateau
from src.bridge_search import bridge_search
from src.simulator import replay
from src.model import Visit
from src.diverse_search import run_diverse
import json
from src.export import save

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/candidates.txt')
    p.add_argument('--start',type=int,nargs='+',default=[0])
    p.add_argument('--auto-start',type=int,default=0,metavar='N',help='Automatically select N diverse promising starting asteroids')
    p.add_argument('--auto-sample',type=int,default=320,help='Number of candidate start positions to screen')
    p.add_argument('--beam',type=int,default=10)
    p.add_argument('--neighbors',type=int,default=60)
    p.add_argument('--steps',type=int,default=120)
    p.add_argument('--restarts',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',default='results/best.json')
    p.add_argument('--resume',action='store_true',help='Keep existing valid best.json if it scores higher')
    p.add_argument('--quick',action='store_true',help='Fast smoke test')
    p.add_argument('--portfolio',action='store_true',help='Run three complementary search configurations')
    p.add_argument('--warm-start',action='store_true',help='Try continuing the validated saved route')
    p.add_argument('--diverse-only',action='store_true',help='V13 independent global multi-start search')
    p.add_argument('--diverse-passes',type=int,default=6)
    p.add_argument('--diverse-goal',type=float,default=5.0)
    p.add_argument('--bridge-only',action='store_true',help='V12: two-leg feasible middle-route replacements')
    p.add_argument('--bridge-budget',type=int,default=3000)
    p.add_argument('--bridge-neighbors',type=int,default=48)
    p.add_argument('--bridge-rounds',type=int,default=3)
    p.add_argument('--bridge-beam',type=int,default=6)
    p.add_argument('--plateau-only',action='store_true',help='V11: diagnostic multi-step neutral exploration')
    p.add_argument('--plateau-budget',type=int,default=1500)
    p.add_argument('--plateau-width',type=int,default=5)
    p.add_argument('--plateau-rounds',type=int,default=3)
    p.add_argument('--plateau-neighbors',type=int,default=16)
    p.add_argument('--plateau-slack',type=float,default=.05)
    p.add_argument('--middle-only',action='store_true',help='V10: bounded changes to middle visits with full downstream Lambert replay')
    p.add_argument('--middle-budget',type=int,default=1200)
    p.add_argument('--middle-neighbors',type=int,default=24)
    p.add_argument('--middle-rounds',type=int,default=3)
    p.add_argument('--repair-only',action='store_true',help='V9: rebuild portions of saved route using bounded beam search')
    p.add_argument('--repair-cuts',type=int,nargs='+',default=[5,9,13,17])
    p.add_argument('--repair-beam',type=int,default=8)
    p.add_argument('--repair-neighbors',type=int,default=48)
    p.add_argument('--repair-steps',type=int,default=24)
    p.add_argument('--repair-rounds',type=int,default=2)
    p.add_argument('--repair-expansions',type=int,default=2200)
    p.add_argument('--local-only',action='store_true',help='Improve an existing route without a new beam search')
    p.add_argument('--local-search',action='store_true',help='Apply bounded local search to final result')
    p.add_argument('--local-budget',type=int,default=1200,help='Maximum full-route replay attempts')
    p.add_argument('--local-rounds',type=int,default=4,help='Maximum accepted local changes')
    p.add_argument('--local-neighbors',type=int,default=16,help='Nearby replacement candidates per stop')
    p.add_argument('--checkpoint',action='store_true',help='Save validated improvements while searching')
    p.add_argument('--diversity',type=float,default=0.35,help='Fraction of beam slots for diverse routes [0..1]')
    p.add_argument('--fuel-guard',type=float,default=0.12,help='Low-fuel threshold for escape check [0..1]')
    a=p.parse_args()
    if not 0 <= a.diversity <= 1 or not 0 <= a.fuel_guard <= 1:
        p.error('--diversity and --fuel-guard must be in [0,1]')
    if a.local_budget < 0 or a.local_rounds < 0 or a.local_neighbors < 0:
        p.error('--local-budget, --local-rounds and --local-neighbors must be >= 0')
    data=load_asteroids(a.data)
    if a.auto_start < 0 or a.auto_sample < 1:
        p.error('--auto-start must be >=0 and --auto-sample >=1')
    starts=list(dict.fromkeys(a.start))
    if a.auto_start:
        picked=choose_starts(data,a.auto_start,seed=a.seed,sample_size=a.auto_sample)
        starts=list(dict.fromkeys(picked + starts))
        print('Selected initial asteroids:',starts,flush=True)
    physics=LambertPhysics(data)
    cfg=Config(beam_width=a.beam,neighbor_count=a.neighbors,steps=a.steps,
               restarts=a.restarts,seed=a.seed,
               diversity_fraction=a.diversity,fuel_guard=a.fuel_guard)
    if a.quick:
        cfg.steps=min(cfg.steps,8);cfg.beam_width=min(cfg.beam_width,3)
        cfg.neighbor_count=min(cfg.neighbor_count,24);cfg.restarts=1
    prior=None
    if (a.resume or a.local_only or a.repair_only or a.middle_only or a.plateau_only or a.bridge_only or a.diverse_only) and Path(a.out).exists():
        try:
            old=json.loads(Path(a.out).read_text())
            visits=tuple(Visit(i,float(t),float(m)) for i,t,m in zip(old['asteroids'],old['arrival_days'],old['mining_days']))
            prior=replay(visits,data,physics)
            print('Recovered valid previous score:',prior.score)
        except (ValueError,KeyError,TypeError) as exc:
            print('Skipping invalid saved route:',exc)
    if a.diverse_only:
        if a.diverse_passes<1:p.error('--diverse-passes must be >=1')
        print('V13 independent global search; baseline:',prior.score if prior else 'none',flush=True)
        def progress(record, best):
            print('V13 pass {pass}: candidate={candidate_score:.9f} best={best_score:.9f} starts={starts} improved={improved}'.format(**record),flush=True)
            if record['improved']:
                # Persist only replay-verified score improvements.
                checked=replay(best.visits,data,physics)
                save(checked,a.out)
                print('V13 improved checkpoint saved',flush=True)
        best,records=run_diverse(data,physics,cfg,passes=a.diverse_passes,
            auto_starts=a.auto_start or 5,auto_sample=a.auto_sample,
            starts=tuple(a.start),incumbent=prior,goal=a.diverse_goal,on_progress=progress)
        verified=replay(best.visits,data,physics)
        print('V13 search results:',records,flush=True)
        result=save(verified,a.out)
        print('FINAL:',result,'\nSaved to',a.out)
        print('Run python validate_esa.py for official ESA scorer validation.')
        return
    if a.bridge_only:
        if prior is None:
            p.error('--bridge-only requires a valid saved route in --out')
        print('V12 initial score:',prior.score,flush=True)
        improved, diagnostic=bridge_search(prior,data,physics,
            budget=a.bridge_budget,neighbors=a.bridge_neighbors,
            rounds=a.bridge_rounds,beam=a.bridge_beam,seed=a.seed,
            on_improve=lambda st,n: print('V12 MEANINGFUL IMPROVEMENT %.9f at trial %d' % (st.score,n),flush=True))
        print('V12 diagnostics:',diagnostic,flush=True)
        checked=replay(improved.visits,data,physics)
        if checked.score <= prior.score+1e-5:
            print('No meaningful improvement; original best route preserved.')
            checked=prior
        result=save(checked,a.out)
        print('FINAL:',result,'\nSaved to',a.out)
        print('Run python validate_esa.py for official ESA scorer validation.')
        return
    if a.plateau_only:
        if prior is None:
            p.error('--plateau-only requires a valid saved route in --out')
        print('V11 starting score:',prior.score,flush=True)
        improved, diagnostics=search_plateau(prior,data,physics,
            budget=a.plateau_budget,width=a.plateau_width,
            rounds=a.plateau_rounds,neighbors=a.plateau_neighbors,
            seed=a.seed,slack=a.plateau_slack,
            on_improve=lambda st,n: print('V11 SCORE IMPROVED %.9f at trial %d' % (st.score,n),flush=True))
        print('V11 diagnostics:',diagnostics,flush=True)
        verified=replay(improved.visits,data,physics)
        # Do not overwrite the incumbent with a worse experimental route.
        if verified.score + 1e-8 < prior.score:
            verified=prior
        result=save(verified,a.out)
        print('FINAL:',result,'\nSaved to',a.out)
        print('Run python validate_esa.py for official ESA scorer validation.')
        return
    if a.middle_only:
        if prior is None:
            p.error('--middle-only requires a valid saved route in --out')
        print('V10 middle search starting score:',prior.score,flush=True)
        improved, attempts=middle_search(prior,data,physics,budget=a.middle_budget,
            neighbors=a.middle_neighbors,rounds=a.middle_rounds,seed=a.seed,
            on_improve=lambda st,n: print('V10 SCORE IMPROVED %.9f at trial %d' % (st.score,n),flush=True))
        verified=replay(improved.visits,data,physics)
        print('V10 middle trials:',attempts,flush=True)
        result=save(verified,a.out)
        print('FINAL:',result,'\nSaved to',a.out)
        print('Run python validate_esa.py for official ESA scorer validation.')
        return
    if a.repair_only:
        if prior is None:
            p.error('--repair-only requires a valid saved route in --out')
        print('V9 repair starting score:', prior.score, flush=True)
        improved, expansions = repair_route(prior,data,physics,
            cuts=tuple(a.repair_cuts),beam=a.repair_beam,
            neighbors=a.repair_neighbors,steps=a.repair_steps,
            rounds=a.repair_rounds,seed=a.seed,max_expansions=a.repair_expansions,
            on_improve=lambda st,n: print('V9 SCORE IMPROVED %.9f after %d expansions' % (st.score,n),flush=True))
        verified=replay(improved.visits,data,physics)
        print('V9 repair expansions:', expansions,flush=True)
        result=save(verified,a.out)
        print('FINAL:',result,'\nSaved to',a.out)
        print('Run python validate_esa.py for official ESA scorer validation.')
        return
    if a.local_only:
        if prior is None:
            p.error('--local-only requires a valid prior route in --out')
        print('Local search starting score:',prior.score,flush=True)
        local, attempts=improve_route(prior,data,physics,budget=a.local_budget,
                rounds=a.local_rounds,neighbors=a.local_neighbors,seed=a.seed,
                on_improve=lambda s,n: print('Local improvement %.9f at trial %d' % (s.score,n),flush=True))
        verified=replay(local.visits,data,physics)
        print('Local search trials:',attempts,flush=True)
        result=save(verified,a.out)
        print('FINAL:',result,'\nSaved to',a.out)
        print('Run python validate_esa.py for official ESA scorer validation.')
        return
    best=None
    warm=[prior] if (a.warm_start and prior is not None) else []
    def on_improve(s):
        nonlocal best
        print('New score %.5f | %d visits | day %.1f | fuel %.2f%%' %
              (s.score,len(s.visits)-1,s.time,100*s.fuel),flush=True)
        if a.checkpoint and (best is None or s.score > best.score + 1e-9) and (prior is None or s.score > prior.score + 1e-9):
            try:
                checked=replay(s.visits,data,physics)
                save(checked,a.out)
                best=checked
                print('Checkpoint saved:',round(checked.score,7),flush=True)
            except ValueError as exc:
                print('Checkpoint rejected:',exc,flush=True)
    configs=[cfg]
    if a.portfolio:
        # Different exploration/exploitation profiles, not a claim of global optimum.
        configs=[cfg,
            Config(beam_width=max(4,a.beam//2),neighbor_count=max(32,a.neighbors),
                   branch_factor=11,steps=a.steps,restarts=a.restarts,seed=a.seed+101,
                   diversity_fraction=.60,fuel_guard=.22),
            Config(beam_width=max(4,a.beam),neighbor_count=max(32,a.neighbors//2),
                   branch_factor=9,steps=a.steps,restarts=a.restarts,seed=a.seed+503,
                   diversity_fraction=.45,fuel_guard=.08,
                   tof_options=(1.,2.,4.,8.,15.,25.,40.,65.,95.,135.,180.))]
    for index,config in enumerate(configs,1):
        print('Portfolio pass %d/%d' % (index,len(configs)),flush=True)
        candidate=optimize(data,physics,starts,config,on_improve=on_improve,
                           warm_states=warm if index==1 else ())
        if best is None or (candidate.score,sum(candidate.materials),candidate.fuel) > (best.score,sum(best.materials),best.fuel):
            best=candidate
    print('Refining feasible timings...')
    best=refine(best,data,physics)
    verified=replay(best.visits,data,physics)
    if a.local_search:
        print('Applying bounded local search...',flush=True)
        verified, attempts=improve_route(verified,data,physics,budget=a.local_budget,
                rounds=a.local_rounds,neighbors=a.local_neighbors,seed=a.seed,
                on_improve=lambda s,n: print('Local improvement %.9f at trial %d' % (s.score,n),flush=True))
        print('Local search trials:',attempts,flush=True)
    if prior is not None and prior.score > verified.score+1e-9:
        print('Previous solution was better; keeping it.')
        verified=prior
    # A checkpoint may outperform the final refined candidate.
    if a.checkpoint and Path(a.out).exists():
        try:
            checkpoint=json.loads(Path(a.out).read_text())
            visits=tuple(Visit(i,float(t),float(m)) for i,t,m in zip(checkpoint['asteroids'],checkpoint['arrival_days'],checkpoint['mining_days']))
            saved=replay(visits,data,physics)
            if saved.score > verified.score:verified=saved
        except (ValueError,KeyError,TypeError):pass
    result=save(verified,a.out)
    print('FINAL:',result,'\nSaved to',a.out)
    print('Run python validate_esa.py for official ESA scorer validation.')

if __name__=='__main__':main()
