
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile


def readscore(path):
    d=json.loads(Path(path).read_text(encoding='utf-8'))
    for key in ('asteroids','arrival_days','mining_days','score'):
        if key not in d: raise ValueError(f'Missing {key} in {path}')
    if not (len(d['asteroids'])==len(d['arrival_days'])==len(d['mining_days'])):
        raise ValueError('Route array lengths differ')
    return float(d['score'])


def backup(root, path, baseline, script):
    z=root/'V26_RECORD_BACKUP.zip'
    tmp=root/'V26_RECORD_BACKUP.tmp.zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as dest:
        dest.write(path,arcname='BEST_V26.json')
        dest.write(baseline,arcname='V25_START.json')
        dest.write(script,arcname='v25_novelty_tree.py')
        dest.write(Path(__file__),arcname='v26_portfolio.py')
    with zipfile.ZipFile(tmp) as src:
        if src.testzip() is not None: raise IOError('Backup ZIP invalid')
    os.replace(tmp,z)
    return z


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',default='results/v26_baseline.json')
    p.add_argument('--out',default='results/v26_best.json')
    p.add_argument('--seconds',type=int,default=900)
    p.add_argument('--seed',type=int,default=26027)
    args=p.parse_args()
    root=Path.cwd(); out=Path(args.out); base=Path(args.baseline)
    script=root/'v25_novelty_tree.py'
    if not script.is_file(): raise FileNotFoundError(script)
    if not base.is_file(): raise FileNotFoundError(base)
    out.parent.mkdir(exist_ok=True,parents=True)
    if base.resolve()==out.resolve(): raise ValueError('Baseline and output differ')
    start=readscore(base)
    if out.exists() and readscore(out)>start: print('Resuming existing checkpoint',flush=True)
    else: shutil.copy2(base,out)
    current=readscore(out)
    print(f'V26 START={current:.12f} BASELINE={start:.12f}',flush=True)
    backup(root,out,base,script)
    started=time.monotonic()
    # Independent exploration scales and random seeds; each validated improvement advances the next stage.
    profiles=[
        {'neighbors':48,'branch':10,'pool':400,'batch':40},
        {'neighbors':96,'branch':16,'pool':240,'batch':18},
        {'neighbors':72,'branch':12,'pool':600,'batch':30},
        {'neighbors':56,'branch':20,'pool':320,'batch':24},
        {'neighbors':100,'branch':12,'pool':480,'batch':36},
        {'neighbors':64,'branch':18,'pool':360,'batch':20},
    ]
    phase=0
    while True:
        remaining=args.seconds-(time.monotonic()-started)
        if remaining<25: break
        phase+=1
        profile=profiles[(phase-1)%len(profiles)]
        phases_left=max(1,min(4,len(profiles)-(phase-1)%len(profiles)))
        budget=min(185,max(25,int(remaining/phases_left)))
        source=out.parent/f'v26_phase_{phase:02d}_base.json'
        dest=out.parent/f'v26_phase_{phase:02d}_result.json'
        shutil.copy2(out,source)
        cmd=[sys.executable,'-u',str(script),'--baseline',str(source),
             '--out',str(dest),'--seconds',str(budget),'--seed',str(args.seed+phase*7919),
             '--neighbors',str(profile['neighbors']),'--branch',str(profile['branch']),
             '--pool',str(profile['pool']),'--batch',str(profile['batch']),'--goal','7.9']
        print(f'PHASE {phase}: budget={budget}s seed={args.seed+phase*7919} params={profile} best={current:.9f}',flush=True)
        # The inner search independently verifies baseline, each new record, and final ESA.
        result=subprocess.run(cmd,cwd=root,env={**os.environ,'MPLBACKEND':'Agg'},
                              timeout=budget+70)
        if result.returncode != 0:
            print(f'PHASE {phase} EXIT={result.returncode}; preserving record',flush=True)
        elif dest.is_file():
            candidate=readscore(dest)
            if candidate>current+1e-7:
                shutil.copy2(dest,out)
                current=candidate
                print(f'NEW V26 RECORD={current:.12f}',flush=True)
            else: print(f'PHASE {phase} no improvement ({candidate:.12f})',flush=True)
        z=backup(root,out,base,script)
        print(f'CHECKPOINT score={current:.12f} zip={z} elapsed={time.monotonic()-started:.1f}s',flush=True)
    print(f'V26 FINAL BEST={current:.12f} gain={current-start:.12f} backup={root/"V26_RECORD_BACKUP.zip"}',flush=True)

if __name__=='__main__': main()
