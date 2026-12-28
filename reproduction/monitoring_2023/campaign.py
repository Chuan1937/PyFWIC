"""Two independent OpenCL devices. Calibrate only on layered data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def command(script,*args):
    return [sys.executable, str(HERE/script), *map(str,args)]


def execute(cmd,log):
    with log.open('a') as stream:
        print(cmd,file=stream,flush=True)
        subprocess.run(cmd,check=True,stdout=stream,stderr=subprocess.STDOUT)


def grid():
    # Original unregularized control + 48 coarse trials.
    return [(1,1,0)] + list(itertools.product((.1,1,10,100),(1,10,100,1000),(.01,1,100)))


def score(a):
    # Equal treatment of both methods and of anomaly/background.
    change = sum(a['rmse'][method]['sw'][area] for method in ('DV','PCS')
               for area in ('outside','reservoir'))/4
    baseline = sum(a['baseline_nrmse'].values())/len(a['baseline_nrmse'])
    return .5*(baseline+change/.125)


def solve(out,device,case,params,profile,branch='both',sigma=11):
    xi,beta,reg=params
    cmd=command('run.py','--out',out,'--device',device,'--case',case,'--profile',profile,
                '--branch',branch,'--xi',xi,'--beta',beta,'--tikhonov-x',reg,
                '--sigma',sigma,'--resume')
    execute(cmd,out.with_suffix('.log'))


def calibrate(root,devices,profile,pool):
    def worker(slot):
        records=[]
        for idx,params in enumerate(grid()):
            if idx%2 != slot:
                continue
            out=root/f'trial{idx:02}'
            record=dict(trial=idx,params=params)
            try:
                solve(out,devices[slot],'layered',params,profile)
                execute(command('figures.py',out/'paper','--run',out),out.with_suffix('.log'))
                audit=json.loads((out/'paper/audit.json').read_text())
                record.update(score=score(audit),baseline=audit['baseline_nrmse'],rmse=audit['rmse'])
            except subprocess.CalledProcessError:
                record.update(error=f'See {out}.log')
            records.append(record)
            (root/f'worker{slot}.json').write_text(json.dumps(records,indent=2))
            print(idx,record.get('score',record.get('error')),flush=True)
        return records

    rows=sum(pool.map(worker,[0,1]),[])
    rows.sort(key=lambda r:(r.get('score',float('inf')),r['trial']))
    (root/'ranking.json').write_text(json.dumps(rows,indent=2))
    valid=[r for r in rows if 'score' in r and r['params'][2]>0]
    if not valid:
        raise RuntimeError('No regularized trial completed')
    return valid[0]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--devices',nargs=2,default=['0:0','0:1'])
    ap.add_argument('--mode',choices=['smoke','reference','search'],default='smoke')
    ap.add_argument('--pdf',type=Path)
    args=ap.parse_args()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['MPLBACKEND']='Agg'
    import pyopencl as cl
    available={f'{i}:{j}':d for i,p in enumerate(cl.get_platforms())
               for j,d in enumerate(p.get_devices()) if 'A10' in d.name.upper()}
    if len(set(args.devices))!=2 or not set(args.devices)<=set(available):
        raise SystemExit(f'Choose two different A10 devices from {list(available)}')
    root=args.out.resolve()/args.mode
    root.mkdir(parents=True,exist_ok=True)
    profile='smoke' if args.mode=='smoke' else 'full'
    def draw(out,marm):
        execute(command('figures.py',out/'paper','--run',out,*(['--marm'] if marm else [])),
                out/'draw.log')

    with ThreadPoolExecutor(2) as pool:
        if args.mode=='search':
            winner=calibrate(root,args.devices,profile,pool)
            params=winner['params']
            layer=root/("trial%02d"%winner['trial'])
            (root/'selected.json').write_text(json.dumps(winner,indent=2))
        else:
            params=(1,1,1)
            layer=root/'layered'
            solve(layer,args.devices[0],'layered',params,profile)
            draw(layer,False)
        for sigma in ([11,5,9,14] if args.mode=='search' else [11]):
            target=root/f'marm_sigma{sigma}'
            target.mkdir(exist_ok=True)
            jobs=[pool.submit(solve,target/b,device,'marmousi',params,profile,b,sigma)
                  for b,device in zip(('dv','pcs'),args.devices)]
            for job in jobs:
                job.result()
            out=target/'combined'
            execute(command('combine.py','--dv',target/'dv','--pcs',target/'pcs','--out',out),
                    target/'combine.log')
            draw(out,True)
            if args.pdf:
                execute(command('compare.py',args.pdf,layer/'paper',out/'paper',target/'compare.pdf'),
                        target/'compare.log')
    print('Completed',root)


if __name__=='__main__':
    main()
