"""Prespecified secondary contrasts. The independent units here are matched training seeds."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
import numpy as np
from evidence import main_setting

ENDPOINT={'gallery':('clock','wire','map10',1),
          'meter':('order','rate','mae',-1),
          'refine':('value','traffic','accuracy',1)}
AXIS={'gallery':('tick',),'meter':('size','mix','shift'),'refine':('length',)}
FACTORS=('mode','variant','size','width','bits','q','encoding','plain','grouped')

def primary_condition(study,r):
    if study=='gallery':return True
    if study=='refine':return r['length']==4
    return r['size']==512 and r['mix']=='0.5' and r['shift']==0

def scores(job,data):
    """Reduce within each job. All deadline and mixture checks are explicit."""
    proposal,baseline,key,direction=ENDPOINT[job.study]
    by_method=defaultdict(list)
    curves=defaultdict(dict)
    main=main_setting(job)
    for row in data['rows']:
        method=row['method']
        if primary_condition(job.study,row) and (main or method in (proposal,baseline)):
            by_method[method].append(row[key])
        if main and method in (proposal,baseline):
            index=tuple(row[k] for k in AXIS[job.study])
            if method in curves[index]:raise ValueError('duplicate paired cell')
            curves[index][method]=row[key]
    if main and job.study=='gallery':
        by_method['rebuilt']=[r[key] for r in data['refreshed']]
    if main and job.study=='meter':
        for row in data['contingency']:
            if primary_condition(job.study,row):by_method[row['method']].append(row[key])
    want=4 if job.study=='gallery' else 1
    if not {proposal,baseline}<=set(by_method) or any(len(v)!=want for v in by_method.values()):
        raise ValueError('incomplete primary endpoints')
    if main:
        nc,nm={'gallery':(4,23),'meter':(80,50),'refine':(4,28)}[job.study]
        if len(curves)!=nc or len(by_method)!=nm or any(len(d)!=2 for d in curves.values()):
            raise ValueError('paired grid does not match the protocol')
    return ({m:float(np.mean(v)) for m,v in by_method.items()},
            {t:direction*(d[proposal]-d[baseline]) for t,d in curves.items()})

@lru_cache(maxsize=2)
def signs(n):
    if n!=3:raise ValueError('requires three paired seeds')
    return np.array(list(product([-1.,1.],repeat=n)),dtype=float)

def summary(d):
    a=np.asarray(d,dtype=np.float64)
    if a.ndim!=1 or not np.isfinite(a).all():raise ValueError('invalid paired vector')
    n=len(a)
    m=a.mean()
    null=(signs(n)*a).mean(1)
    loo=(a.sum()-a)/(n-1)
    return dict(seeds=n,mean_gain=float(m),seed_sd=float(a.std(ddof=1)),
                positive=int(np.sum(a>1.e-12)),negative=int(np.sum(a< -1.e-12)),
                tied=int(np.sum(abs(a)<=1.e-12)),loo_min=float(loo.min()),loo_max=float(loo.max()),
                paired_seed_p=float((np.abs(null)>=abs(m)-1.e-14).mean()),
                **{f'seed{i}':float(v) for i,v in enumerate(a)})

class Matched:
    def __init__(self):
        self.groups=defaultdict(dict)
        self.anchor={}
    def add(self,job,data):
        if job.pilot:raise ValueError('no pilot results')
        key=(job.study,job.dataset)
        condition=tuple(getattr(job,c) for c in FACTORS)
        if main_setting(job) and self.anchor.setdefault(key,condition)!=condition:
            raise ValueError('multiple defaults')
        bucket=self.groups[key,condition]
        if job.seed in bucket:raise ValueError('repeated matched seed')
        bucket[job.seed]=scores(job,data)
    def tables(self,nseeds,primary,holm):
        reference={(r['study'],r['dataset']):r for r in primary}
        if set(self.anchor)!=set(reference):raise ValueError('condition mismatch')
        tables={'paired_controls':[],'paired_curves':[],'paired_interventions':[]}
        for (key,setting),bucket in sorted(self.groups.items()):
            study,dataset=key
            method,base,metric,sign=ENDPOINT[study]
            b=self.anchor[key]
            defaults=self.groups[key,b]
            main=setting==b
            count=nseeds
            if set(bucket)!=set(range(count)) or set(defaults)!=set(range(nseeds)):
                raise ValueError('missing a matched training seed')
            unit=dict(study=study,dataset=dataset,method=method,metric=metric)
            def vector(rows,name):
                return np.array([rows[i][0][name] for i in range(count)])
            prop=vector(bucket,method)
            comp=vector(bucket,base)
            effect=sign*(prop-comp)
            if main:
                row=reference[key]
                v=np.array([row['seed'+str(i)] for i in range(nseeds)])
                if not np.allclose(v,effect,rtol=1.e-7,atol=2.e-7):
                    raise ValueError('summary and individual primary records disagree')
                for other in sorted(bucket[0][0]):
                    if other==method:continue
                    ref=vector(bucket,other)
                    tables['paired_controls'].append(dict(**unit,reference=other,
                           proposal_mean=float(prop.mean()),reference_mean=float(ref.mean()),
                           **summary(sign*(prop-ref))))
                for loc in sorted(bucket[0][1]):
                    values=[bucket[i][1][loc] for i in range(count)]
                    tables['paired_curves'].append(dict(**unit,reference=base,
                        **dict(zip(AXIS[study],loc)),**summary(values)))
            else:
                changes=','.join(f'{f}={v}' for f,v,t in zip(FACTORS,setting,b) if v!=t)
                p0=vector(defaults,method)
                q0=vector(defaults,base)
                original=sign*(p0-q0)
                tables['paired_interventions'].append(dict(**unit,reference=base,
                    changes=changes,original_gain=float(original.mean()),changed_gain=float(effect.mean()),
                    proposal_change=float((sign*(prop-p0)).mean()),reference_change=float((sign*(comp-q0)).mean()),
                    **summary(effect-original)))
        for name,rows in tables.items():
            for study in {r['study'] for r in rows}:
                subset=[r for r in rows if r['study']==study]
                for entry,p in zip(subset,holm([r['paired_seed_p'] for r in subset])):
                    entry['holm_study_and_table']=float(p)
        return {k:v for k,v in tables.items() if v}
