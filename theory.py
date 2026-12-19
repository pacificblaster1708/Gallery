"""Constructed falsification suite. Written under theory/, never pooled with training measurements."""
import argparse
import collections
import concurrent.futures
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from identity import claim,atomic_json,digest,code_files
from suite import HERE,STUDIES,preflight,env_for
from config import SEEDS

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)

def case_id(case):
    sig=hashlib.sha256(canonical(case).encode()).hexdigest()
    return f"{case['family']}-{sig[:20]}"

def jobs(study):
    for name in STUDIES if study=='all' else [study]:
        worker=importlib.import_module('theory_'+name)
        for item in worker.plan():
            if item.get('seed',SEEDS[0]) not in SEEDS:raise ValueError('unexpected case seed')
            yield dict(study=name,**item)

def directory(a,case):
    return a.out/'theory'/case['study']/case_id(case)

@functools.lru_cache()
def code(study):
    files=code_files(study)+[HERE/'theory.py',HERE/('theory_'+study+'.py')]
    return {p.name:digest(p) for p in files}

def verify(payload,spec):
    if payload['spec']!=spec or payload['code']!=code(spec['study']):raise ValueError('audit identity changed')
    if payload.get('case_seed')!=spec.get('seed',SEEDS[0]):raise ValueError('unexpected case seed')
    if 'H100' not in payload['system']['device']:raise ValueError('non-H100 audit')
    counts={'corners':1,'wiring':16,'inclusion':6,'enumeration':1,
            'bank':9,'audit':3,'crossing':2,'exhaustive':1,'scale':6,'packet':4,'risk':5,'search':4}
    if spec['family']=='sharp':
        d,s=spec['d'],spec['s']
        q,r=divmod(d,s)
        c=(d-2*q-min(2,r))/d
        n=1 if c==0 else len(set([.01,.04,c/2,.5]))
    elif spec['family']=='ap':n=spec['n']
    elif spec['family']=='capacity':n=2*(spec['d']+1)
    elif spec['family']=='address':n=spec['q']+1
    else:n=counts[spec['family']]
    if len(payload['rows'])!=n:raise ValueError('incomplete family')
    if payload['row_sha256']!=hashlib.sha256(canonical(payload['rows']).encode()).hexdigest():
        raise ValueError('changed audit data')
    if any(row.get('mismatches',0) for row in payload['rows']):raise ValueError('mismatch')
    return True

def status(a,case):
    dest=directory(a,case)/'evidence.json'
    if not dest.exists():return 'pending'
    try:
        verify(json.loads(dest.read_text(encoding='utf8')),case)
        return 'done'
    except (OSError,ValueError,KeyError,TypeError):return 'invalid'

def execute(a,items):
    import torch
    from run import system_info
    from types import SimpleNamespace
    info=system_info(SimpleNamespace(device='cuda'))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for i,spec in enumerate(items):
        state=status(a,spec)
        if state=='done':continue
        where=directory(a,spec)
        if state!='pending':raise RuntimeError('changed files, preserve and use a fresh SNN_OUT: '+str(where))
        where.mkdir(parents=True,exist_ok=True)
        with claim(where/'lock'):
            if status(a,spec)=='done':continue
            # Seedless cases are exact, deterministic enumerations and run once.
            seed=spec.get('seed',SEEDS[0])
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            start=time.perf_counter()
            rows=importlib.import_module('theory_'+spec['study']).run(spec,'cuda')
            torch.cuda.synchronize()
            result=dict(spec=spec,rows=rows,system=info,case_seed=seed,seconds=time.perf_counter()-start,
                        code=code(spec['study']),row_sha256=hashlib.sha256(canonical(rows).encode()).hexdigest())
            verify(result,spec)
            atomic_json(where/'evidence.json',result)
            if not i%10 or i+1==len(items):
                print('Theory shard',a.rank,'case',i+1,'of',len(items),case_id(spec),flush=True)

def collect(a,items):
    from report import write_table
    dest=a.out/'reports'/('theory-'+a.study)
    files=[]
    by=collections.defaultdict(list)
    ledger=[]
    for spec in items:
        path=directory(a,spec)/'evidence.json'
        if not path.is_file():raise SystemExit('Missing theory case '+str(path))
        payload=json.loads(path.read_text(encoding='utf8'))
        verify(payload,spec)
        base=dict(id=case_id(spec),**spec,device=payload['system']['device'])
        ledger.append(dict(**base,seconds=payload['seconds'],rows=len(payload['rows']),
                           case_seed=payload['case_seed'],sha256=digest(path)))
        by[spec['study']+'-'+spec['family']].extend([{**base,**row} for row in payload['rows']])
    dest.mkdir(exist_ok=True,parents=True)
    for key,batch in [*sorted(by.items()),('ledger',ledger)]:
        f=dest/(key+'.csv')
        write_table(f,batch)
        files.append(f)
    from proof_report import summarize,typeset
    diag=summarize(by)
    dest_csv=dest/'diagnostics.csv'
    write_table(dest_csv,diag)
    files.append(dest_csv)
    for study in sorted({s['study'] for s in items}):
        files.append(typeset(dest,diag,study))
    note=dest/'README.txt'
    note.write_text('Generated finite instances and stress simulations only. These are not real benchmark outcomes.\n'
      'diagnostics.csv locates the first maximum in each family. Compile *-checks.tex separately.\n'
      'Use PROOFS.md and the matching appendix. Durations include reference solvers and correctness checks.\n'
      'The elapsed time in ledger.csv is per case. Only rows labeled median_ms are isolated timing scopes.\n'
      'Seeded cases use 0, 1 and 2. Exact seedless enumerations run once. Repeated identities do not provide independent experimental evidence.\n',encoding='utf8')
    files.append(note)
    tmp=dest.with_suffix('.building')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
        for f in files:z.write(f,'theory/'+f.name)
        for spec in items:
            p=directory(a,spec)/'evidence.json'
            z.write(p,p.relative_to(a.out).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise OSError('invalid theory archive')
    os.replace(tmp,dest.with_suffix('.zip'))
    print('Theory report',dest.with_suffix('.zip'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','status','run','collect','worker'])
    tag=HERE/'STUDY'
    default=tag.read_text(encoding='utf8').strip() if tag.exists() else 'all'
    p.add_argument('--study',choices=['all']+STUDIES if default=='all' else [default],
                   default=os.environ.get('SNN_STUDY',default))
    p.add_argument('--out',type=Path,default=Path(os.environ.get('SNN_OUT','runs')))
    p.add_argument('--shards',type=int,default=int(os.environ.get('SNN_SHARDS',1)))
    p.add_argument('--rank',type=int,default=int(os.environ.get('SNN_RANK',0)))
    p.add_argument('--gpus',type=int,default=1)
    a=p.parse_args()
    if default!='all' and default!=a.study:p.error('study mismatch')
    if a.study not in ['all']+STUDIES or min(a.gpus,a.shards)<1 or not 0<=a.rank<a.shards:p.error('study, rank or GPU count')
    a.out=a.out.resolve()
    items=list(jobs(a.study))
    if len(set(map(case_id,items)))!=len(items):raise RuntimeError('plan identity collision')
    # Fixed scramble prevents all large clocks falling on the same device.
    items.sort(key=lambda c:case_id(c).split('-')[-1])
    mine=items[a.rank::a.shards]
    if a.action=='plan':
        print('Constructed cases',len(items),'on this shard',len(mine))
        print(dict(sorted(collections.Counter((x['study'],x['family']) for x in mine).items())))
    elif a.action=='status':print(dict(collections.Counter(status(a,x) for x in mine)))
    elif a.action=='collect':
        if a.shards!=1:p.error('collect once for all shards')
        collect(a,items)
    elif a.action=='worker':
        preflight(1)
        execute(a,mine)
    else:
        if not mine or all(status(a,c)=='done' for c in mine):
            print('Theory shard complete')
            return
        slots=preflight(a.gpus)
        def launch(z):
            idx,gpu=z
            rank=a.rank+idx*a.shards
            args=[sys.executable,str(HERE/'theory.py'),'worker','--study',a.study,'--out',str(a.out),
                  '--rank',str(rank),'--shards',str(a.shards*a.gpus)]
            return subprocess.call(args,env=env_for(gpu))
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
            if any(list(pool.map(launch,enumerate(slots)))):raise SystemExit('Theory failed. Rerun to resume.')
        failures=[case_id(c) for c in mine if status(a,c)!='done']
        if failures:raise SystemExit('Incomplete theory cases '+str(failures[:5]))
        print('Theory shard complete. Collect once all shards finish.')

if __name__=='__main__':main()
