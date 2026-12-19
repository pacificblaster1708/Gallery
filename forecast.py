"""Project costs from completed, full-resolution seed zero jobs, never from a tiny pilot."""
import json
from pathlib import Path
import statistics

def reference(info):
    fits=info['fits']
    trained=sum(f['original_seconds'] for f in fits.values())
    rest=max(0.,info['last_invocation_seconds']-sum(f['elapsed_seconds'] for f in fits.values()))
    if not trained>0:raise ValueError('missing measured training duration')
    def elapsed(key):return max(0.,fits.get(key,{}).get('original_seconds',0.))
    return dict(old=elapsed('old'),fit=elapsed('new')+elapsed('model'),other=rest)

def estimate(job,sample,with_legacy):
    """Explicit sensitivity model. Width and duration affect the audio encoder the most."""
    t=job.size/64. if job.dataset in ('shd','ssc','dvs') else 1.
    w=job.width/128.
    if job.dataset in ('shd','ssc','dvs'):
        network=t*(.5+.5*w)
    else:
        network=(.97+.03*w)*{'k40':1.6,'k10':.75,'pointwise':.25}.get(job.mode,1.)
    # Teacher evaluations are a forward pass. This factor is a hypothesis.
    factor=1.35 if job.variant in ('distill','latched') else 1.
    old=sample['old']*network if with_legacy else 0.
    return old+sample['fit']*network*factor+sample['other']*max(1.,t)*max(1.,w)

def forecast(a,items,scouts,state,distribute):
    if a.tier=='pilot':raise SystemExit('Choose a production tier, e.g. --tier full')
    timings={}
    for j in scouts:
        if state(j,a)!='done':raise SystemExit('Finish --tier scout first. Missing '+str(j.name()))
        info=json.loads((a.out/j.name()/'summary.json').read_text())
        timings[j.study,j.dataset]=reference(info)
    finished={j for j in items if state(j,a)=='done'}
    total=0.
    remaining=0.
    times=[]
    for partition in distribute(items,a.shards):
        loads=[0.]*a.gpus
        for unit in partition:
            pending_seconds=0.
            legacy_needed=not any(j in finished for i,j in unit)
            for i,(_,j) in enumerate(unit):
                sample=timings[j.study,j.dataset]
                total+=estimate(j,sample,i==0)
                if j not in finished:
                    pending_seconds+=estimate(j,sample,legacy_needed)
                    legacy_needed=False
            idx=min(range(a.gpus),key=loads.__getitem__)
            loads[idx]+=pending_seconds
            remaining+=pending_seconds
        times.append(max(loads))
    print('Estimate from full-resolution seed zero jobs. No queue, startup, IO contention or failure allowance.')
    print('Assumptions are in forecast.py. Different architectures and recording lengths can differ substantially.')
    print('Completed jobs',len(finished),'of',len(items))
    print(f'Run from scratch {total/3600:.2f} GPU hours. Remaining {remaining/3600:.2f} GPU hours.')
    print(f'Remaining wall time with {a.shards} simultaneous shards of {a.gpus} GPU(s) each: {max(times)/3600:.2f} hours.')
    print('If the remaining jobs take half or twice the estimate, the remaining GPU hours would be',
          f'{remaining/7200:.2f} to {remaining/1800:.2f}. This is a sensitivity check, not a confidence interval.')
    if a.price is not None:print(f'Remaining device cost at {a.price:.2f} per GPU hour: {a.price*remaining/3600:.2f}')
