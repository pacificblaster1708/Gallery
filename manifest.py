"""Regenerate or verify the exact three-seed queues. No training or downloads."""
import argparse
import csv
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from config import SEEDS,settings
from suite import HERE,TIERS,jobs,family
import theory

def csv_bytes(rows):
    buf=StringIO()
    table=csv.DictWriter(buf,fieldnames=rows[0],lineterminator='\n')
    table.writeheader()
    table.writerows(rows)
    return buf.getvalue().encode('utf8')

def render():
    study=(HERE/'STUDY').read_text(encoding='utf8').strip()
    tiers=[]
    tierjobs={}
    for tier in TIERS:
        items=jobs(study,tier)
        groups={family(j) for j in items}
        fits=len(items)+len({family(j) for j in items if j.study=='gallery'})
        tiers.append(dict(tier=tier,jobs=len(items),classifier_fits=fits,families=len(groups)))
        tierjobs[tier]=set(items)
    grid=[]
    args=SimpleNamespace(data='data',out='runs',energy=False)
    for i,j in enumerate(jobs(study,'confirm')):
        cfg=settings(j.args(args))
        grid.append(dict(index=i,path=j.name().as_posix(),family='|'.join(map(str,family(j))),
            **asdict(j),epochs=cfg.epochs,batch=cfg.batch,draws=cfg.repeats if j.study=='meter' else '',
            main_grid_rows={'gallery':88,'meter':3520,'refine':112}[j.study],
            tiers='|'.join(t for t in TIERS if j in tierjobs[t])))
    cases=[dict(study=c['study'],family=c['family'],seed=c.get('seed',''),case=theory.case_id(c),
                parameters=theory.canonical(c)) for c in theory.jobs(study)]
    for rows,key in [(grid,'path'),(cases,'case')]:
        if len({r[key] for r in rows})!=len(rows) or {r['seed'] for r in rows if r['seed']!=''}!=set(SEEDS):
            raise ValueError('repeated configuration or unexpected seed')
    # Each randomized case must have all three replicates. The same parameter
    # tuple may alternatively be seedless, but cannot use both conventions.
    coverage={}
    for c in theory.jobs(study):
        base=theory.canonical({k:v for k,v in c.items() if k!='seed'})
        coverage.setdefault(base,[]).append(c.get('seed'))
    if not all(group==[None] or sorted(group)==list(SEEDS) for group in coverage.values()):
        raise ValueError('incomplete theory seed grid')
    return {'tiers.csv':csv_bytes(tiers),'confirm.csv':csv_bytes(grid),'theory.csv':csv_bytes(cases)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true',help='Refresh files instead of checking them')
    a=p.parse_args()
    for name,content in render().items():
        path=HERE/'plans'/name
        if a.write:
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(content)
        if not path.exists() or content!=path.read_bytes():
            raise SystemExit('Plan differs from source: '+str(path))
        print(name,len(content.splitlines())-1,'rows')
if __name__=='__main__':
    main()
