"""Fail-closed collection. Headers, units and recorded configuration stay with each measurement."""
from pathlib import Path
import csv,itertools,json,hashlib,os,zipfile
from collections import defaultdict
import numpy as np
from config import SEEDS

def write_table(path,rows):
    if not rows:raise ValueError('Empty '+str(path))
    names=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=names)
        w.writeheader()
        w.writerows(rows)

def sign_test(d):
    x=np.asarray(d,dtype=float)
    obs=abs(x.mean())
    pool=np.asarray(list(itertools.product([-1.,1.],repeat=len(x))))
    return float(np.mean(np.abs((x*pool).mean(1))>=obs-1e-14))

def holm(p):
    i=np.argsort(p)
    adjusted=np.empty(len(i))
    adjusted[i]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[i]*np.arange(len(p),0,-1)))
    return adjusted

def bootstrap(x,rng,n=10000):
    """Resample test rows after averaging seed-paired differences on each row."""
    x=np.asarray(x)
    draws=256
    samples=[]
    for i in range(0,n,draws):
        sel=rng.integers(0,len(x),(min(draws,n-i),len(x)))
        samples.extend(x[sel].mean(1))
    return np.quantile(samples,[.025,.975]).tolist()

def primary(job,dest):
    if job.grouped or job.encoding!='local' or job.mode!='spike' or job.plain or job.q!=32 or job.bits!=1 or job.width!=128:
        return None
    if job.study=='gallery' and job.variant=='fresh':
        with np.load(dest/'query_metrics.npz') as d:
            # Average AP over predeclared deadlines; the unit is one query.
            return np.mean([d[f'clock_{t}'][:,0]-d[f'wire_{t}'][:,0] for t in [1,2,4,8]],axis=0)
    if job.study=='meter' and job.size in (64,1024):
        with np.load(dest/'b512-0.5-0.npz') as d:
            return np.abs(d['rate']-d['truth'])-np.abs(d['order']-d['truth'])
    if job.study=='refine' and job.size==64 and job.variant=='mixed':
        with np.load(dest/'decisions.npz') as d:
            hit=d['correct'][:,d['b']-d['a']==4]
            at=lambda key:hit[np.arange(len(hit)),d[key+'_4']].astype(float)
            return at('value')-at('traffic')
    return None

def flatten_profile(node,prefix=''):
    if isinstance(node,dict):
        if 'median_ms' in node:
            yield dict(scope=prefix,**{k:v for k,v in node.items() if not isinstance(v,(list,dict))},
                       joules_per_item=(np.mean(node['energy_J_per_item']) if 'energy_J_per_item' in node else ''))
        else:
            for key,item in node.items():yield from flatten_profile(item,prefix+'/'+str(key))

AXES=('study','dataset','variant','mode','encoding','plain','grouped','preview_bits','q','hidden_width','resolution')
DIMENSIONS={'gallery':('method','tick'),'meter':('method','size','mix','shift'),'refine':('method','length')}
def annotation(job,data):
    return dict(job=job.name().as_posix(),study=job.study,dataset=job.dataset,variant=job.variant,
                mode=job.mode,encoding=job.encoding,seed=job.seed,plain=job.plain,grouped=job.grouped,preview_bits=job.bits,
                q=job.q,hidden_width=job.width,resolution=job.size,device=data['system']['device'])

def identified(ident,row):
    clash=ident.keys()&row.keys()
    if clash:raise ValueError('condition collides with measurement '+str(sorted(clash)))
    return {**ident,**row}

def cross_seed(rows,expected):
    """Reduce outcomes within each exact condition. No pooling over datasets or interventions."""
    groups={}
    for r in rows:
        keys=AXES+DIMENSIONS[r['study']]
        index=tuple(r[k] for k in keys)
        seeds=groups.setdefault(index,{})
        if r['seed'] in seeds:raise ValueError('duplicate seed')
        seeds[r['seed']]=r
    out=[]
    for ix,group in groups.items():
        one=next(iter(group.values()))
        nseed=expected(one) if callable(expected) else expected
        if set(group)!=set(range(nseed)):raise ValueError('seed grid incomplete')
        keys=AXES+DIMENSIONS[one['study']]
        aggregate=dict(zip(keys,ix))
        aggregate['seeds']=nseed
        for name,value in one.items():
            if name in keys or name in ('seed','job','device') or value is None:continue
            if not isinstance(value,(int,float)):raise ValueError('non-scalar score '+name)
            a=np.array([group[i][name] for i in range(nseed)],dtype=float)
            if not np.isfinite(a).all():raise ValueError('nonfinite score '+name)
            aggregate[name+'_mean']=float(a.mean())
            aggregate[name+'_sd']=float(a.std(ddof=1)) if nseed>1 else ''
        out.append(aggregate)
    return out

def across_ticks(rows):
    """Average the four matched deadlines within each run before taking seed SD."""
    by=defaultdict(list)
    for row in rows:
        if row['study']=='gallery':by[row['job'],row['method']].append(row)
    for group in by.values():
        if sorted(r['tick'] for r in group)!=[1,2,4,8]:raise ValueError('deadline coverage')
        row=group[0].copy()
        for k in ('map10','top1','overlap','events','tie','bound','certificate','wrong_cert','tie_mean_map10','tie_mean_hit','independent_overlap','observed_gap_shift'):
            row[k]=float(np.mean([r[k] for r in group]))
        row['tick']='mean'
        yield row

def cluster_bootstrap(x,group,rng,n=10000):
    """Resample speakers. Return a row-weighted interval and equal-speaker effect."""
    _,g=np.unique(group,return_inverse=True)
    values=np.bincount(g,weights=x)
    counts=np.bincount(g)
    samples=[]
    for s in range(0,n,128):
        idx=rng.integers(0,len(values),(min(n-s,128),len(values)))
        samples.extend(values[idx].sum(1)/counts[idx].sum(1))
    lo,hi=np.quantile(samples,[.025,.975]).tolist()
    return dict(group_ci_low=lo,group_ci_high=hi,speakers=len(values),
                equal_speaker_gain=float((values/counts).mean()))

def contrasts_from(by_condition,speakers,nseeds=len(SEEDS)):
    if nseeds!=len(SEEDS):raise ValueError('expected three paired seeds')
    primary_rows=[]
    for (study,dataset),byseed in sorted(by_condition.items()):
        if set(byseed)!=set(range(nseeds)):raise ValueError('incomplete paired contrast')
        x=np.stack([byseed[i] for i in range(nseeds)])
        means=x.mean(1)
        lo,hi=['',''] if study=='meter' else bootstrap(x.mean(0),np.random.default_rng(113))
        clusters={}
        if study=='refine':
            clusters=cluster_bootstrap(x.mean(0),speakers[dataset],np.random.default_rng(109))
        primary_rows.append(dict(study=study,dataset=dataset,seeds=nseeds,mean_gain=float(means.mean()),
            seed_sd=float(means.std(ddof=1)),row_ci_low=lo,row_ci_high=hi,**clusters,
            units='fractions, positive favors proposed',paired_seed_p=sign_test(means),
            **{'seed'+str(i):m for i,m in enumerate(means)}))
    for study in set(r['study'] for r in primary_rows):
        chosen=[r for r in primary_rows if r['study']==study]
        for row,p in zip(chosen,holm([r['paired_seed_p'] for r in chosen])):
            row['holm_within_study']=p
    return primary_rows

def other_controls(data,ident):
    for key in ['stress','refreshed','diagnostics','variable','selection','pure','speakers','transfer','degraded','classification','permutation','messages','collection','replacement','harm_control','future','collapsed','gradient','timing','hidden','ap_limits','streaming','contingency','population','address','capacity']:
        for row in data.get(key,[]):
            yield identified({**ident,'family':key},row)
    for name,record in data.get('witness',{}).items():
        yield {**ident,'family':'identification','method':name,**record}
    for method,records in data.get('shortlists',{}).items():
        for record in records:
            d=record.copy()
            for key in ('thresholds','mean_sizes','live_sizes'):
                values=d.pop(key)
                for tick,v in zip([1,2,4,8],values,strict=True):d[f'{key}_{tick}']=v
            yield {**ident,'family':'shortlist','method':method,**d}
    for name,value in data.get('anchor_objectives',{}).items():
        yield {**ident,'family':'installation','method':name,'objective':value,
               'events':data['anchor_events'][name],'host_fit_seconds':data['host_fit_seconds'][name]}
    if 'round_disagreement' in data:
        yield {**ident,'family':'readout','round_disagreement':data['round_disagreement'],
               'checked_windows':data['checked_windows'],'checked_decisions':data['checked_decisions']}

def collect(a,jobs,state):
    bad=[]
    for j in jobs:
        st=state(j,a)
        if st!='done':bad.append((str(j.name()),st))
    if bad:raise SystemExit(f'No final report. {len(bad)} incomplete or incompatible runs. First five: {bad[:5]}')
    dst=a.out/'reports'/(a.study+'-'+a.tier+('-energy' if a.energy else ''))
    dst.mkdir(parents=True,exist_ok=True)
    contrasts=defaultdict(dict)
    speakers={}
    configs=defaultdict(set)
    import evidence
    from paired import Matched
    matched=Matched()
    timings,extras,fits,rows=[],[],[],[]
    by_case,primary_cells,environments=[],[],{}
    studies=sorted(set(j.study for j in jobs))
    pilot=a.tier=='pilot'
    if {j.seed for j in jobs}!=set(SEEDS):raise ValueError('incomplete training seed grid')
    for job in jobs:
        run=a.out/job.name()
        data=json.loads((run/'summary.json').read_text())
        if 'H100' not in data['system']['device'] or data['config']['device']!='cuda':
            raise ValueError('Non-H100 measurement in a benchmark directory')
        if job.pilot!=(a.tier=='pilot'):raise ValueError('pilot contamination')
        for key,sha in data['config']['inputs'].items():configs[key].add(sha)
        if not pilot:
            matched.add(job,data)
            d=primary(job,run)
            if d is not None:
                if not np.isfinite(d).all():raise ValueError('nonfinite pair')
                target=contrasts[job.study,job.dataset]
                if job.seed in target:raise ValueError('ambiguous primary config')
                target[job.seed]=d
                if job.study=='refine':
                    with np.load(run/'decisions.npz') as rec:
                        g=rec['group']
                        if not np.array_equal(g,speakers.setdefault(job.dataset,g)):
                            raise ValueError('speaker IDs changed')
        ident=annotation(job,data)
        rows.extend(identified(ident,row) for row in data['rows'])
        env=json.dumps(data['system'],sort_keys=True)
        key=hashlib.sha256(env.encode()).hexdigest()[:20]
        environments[key]=data['system']
        for r in flatten_profile(data.get('gpu',data.get('profile',{}))):
            timings.append(identified({**ident,'environment':key},r))
        if not job.pilot:
            by_case.extend(evidence.slices(job,run,ident))
            primary_cells.extend(evidence.main_cells(job,data))
        extras.extend(other_controls(data,ident))
        if job.study=='refine':
            for r in data['variable']:
                if r['observed_peak_bits']>r['max_bits']:raise ValueError('actual wire cap')
        for model,fit in data['fits'].items():
            fits.append({**ident,'model':model,**fit,
                         'last_invocation_seconds':data['last_invocation_seconds']})
    if any(len(s)!=1 for s in configs.values()):raise ValueError('dataset changed across jobs')
    if not pilot and set(contrasts)!={(j.study,j.dataset) for j in jobs}:
        raise ValueError('missing a primary comparison')
    written=[]
    def export(name,records):
        file=dst/(name+'.csv')
        write_table(file,records)
        written.append(file)
    export('measurements',rows)
    nseeds=len(SEEDS)
    export('means',cross_seed(itertools.chain(rows,across_ticks(rows)),nseeds))
    export('other_controls',extras)
    export('control_means',list(evidence.aggregate(extras,AXES)))
    export('environments',[dict(environment=k,**v) for k,v in environments.items()])
    export('hardware',timings)
    export('hardware_means',list(evidence.aggregate(({**r,'family':'hardware'} for r in timings),AXES)))
    if by_case:
        export('cases',by_case)
        export('case_means',list(evidence.aggregate(by_case,AXES)))
    if primary_cells:
        cells=evidence.summarize_cells(primary_cells,studies,nseeds)
        export('main_conditions',cells)
    export('training',fits)
    if contrasts:
        primary_rows=contrasts_from(contrasts,speakers,nseeds)
        export('primary',primary_rows)
        paired_tables=matched.tables(nseeds,primary_rows,holm)
        for key,table in paired_tables.items():export(key,table)
        import frontier
        resource=frontier.handles(jobs,extras)
        shared=[]
        if 'refine' in studies:
            from feedback import panel
            shared=panel(jobs,a.out,extras)
            export('receiver_panel',shared)
        from figure_report import emit
        for study in studies:
            tab=frontier.records(study,resource,shared)
            export(study+'-frontier',tab)
            written.append(frontier.typeset(dst,study,tab))
            written.extend(evidence.latex(dst,cells,primary_rows,study))
            written.append(emit(dst,study,paired_tables))
    note=dst/'read_me.txt'
    note.write_text(
        f'Plan {a.study} {a.tier}. {len(jobs)} jobs. {len(rows)} primary-grid measurements.\n'
        +('DEVELOPMENT DATA ONLY. Do not include these in a paper.\n' if a.tier=='pilot' else '')
        +'Every configuration uses seeds 0, 1 and 2. Report the individual values, mean and sample SD.\n'
        'With three pairs the smallest two-sided exact sign-flip p-value is 0.25. These comparisons are descriptive.\n'
        'Row and speaker bootstrap intervals condition on the fitted models. Repeated draws, timings and test '
        'items are not independent training runs. Intervention gain is changed minus original advantage.\n'
        'Multiply fractions by 100 for percentage points. Inspect other_controls.csv for failure cases.\n'
        'Gallery gain is clock minus wire mean AP@10 across deadlines. Meter gain is rate minus order '
        'absolute error at 512 items, concentration 0.5, no corruption. Refine gain is value minus traffic '
        'accuracy at four bins. Its three-receiver comparison conditions on those trained instances.\n'
        'For timing scopes see hardware.csv. Missing energy is unavailable. Separate GPU variants and environments.\n'
        'The standalone TeX reports do not edit the manuscript.\n',
        encoding='utf8')
    written.append(note)
    archive=dst.with_suffix('.zip')
    tmp=dst.with_suffix('.building')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
        for f in written:z.write(f,'report/'+f.name)
        for j in jobs:
            for fname in ('summary.json','config.json','environment.json'):
                z.write(a.out/j.name()/fname,(j.name()/fname).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise OSError('invalid report archive')
    os.replace(tmp,archive)
    print('Report',archive)
