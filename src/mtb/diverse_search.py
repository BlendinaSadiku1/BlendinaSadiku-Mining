
from dataclasses import replace
import random
from .optimizer import optimize, Config
from .start_selection import choose_starts
from .refinement import refine
from .simulator import replay

TOF_PROFILES = (
    (2., 5., 10., 18., 30., 48., 70., 100., 140.),
    (1., 3., 7., 14., 25., 42., 65., 90., 125., 170.),
    (4., 9., 17., 28., 45., 65., 85., 120., 160., 205.),
    (2., 6., 12., 22., 37., 58., 82., 112., 155.),
)

def initial_ids(db, pass_number, seed, auto_starts, auto_sample, extras=()):
    if auto_starts < 0 or auto_sample < 1:
        raise ValueError('Invalid start selection settings')
    starts=choose_starts(db,auto_starts,seed=seed+pass_number*10007,sample_size=auto_sample) if auto_starts else []
    rng=random.Random(seed+pass_number*10007+9001)
    ids=list(db)
    # Some uniformly random starts prevent an orbit-only ranking from locking
    # every pass into the same start geography.
    for _ in range(min(3,auto_starts)):
        starts.append(ids[rng.randrange(len(ids))])
    return list(dict.fromkeys(starts+list(extras)))

def run_diverse(db,physics,base_cfg,passes=6,auto_starts=5,auto_sample=320,
                starts=(0,),incumbent=None,goal=float('inf'),on_progress=None):
    if passes<1:raise ValueError('passes must be >=1')
    best=incumbent
    records=[]
    for i in range(passes):
        cfg=replace(base_cfg,
            seed=base_cfg.seed+i*10007,
            tof_options=TOF_PROFILES[i%len(TOF_PROFILES)],
            diversity_fraction=(.65,.45,.75,.55)[i%4],
            branch_factor=(9,13,11,15)[i%4],
            random_candidates_per_type=(2,4,6,3)[i%4],
            global_random_candidates=(4,8,6,10)[i%4],
            fuel_guard=(.12,.20,.08,.25)[i%4],
        )
        ids=initial_ids(db,i,base_cfg.seed,auto_starts,auto_sample,starts)
        # Avoid numerical-cost explosion: full route search is already expensive.
        candidate=optimize(db,physics,ids,cfg)
        try:
            refined=refine(candidate,db,physics,rounds=1)
            candidate=replay(refined.visits,db,physics)
        except ValueError:
            candidate=replay(candidate.visits,db,physics)
        gained=best is None or candidate.score>best.score+1e-8
        if gained:best=candidate
        records.append({'pass':i+1,'starts':len(ids),'candidate_score':candidate.score,
                        'best_score':best.score,'improved':gained})
        if on_progress:on_progress(records[-1],best)
        if best.score>=goal:break
    return best,records
