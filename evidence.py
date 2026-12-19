"""Post-training analyses of saved results, without model selection or access to training code."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

CONDITIONS={
    'stress':('method','fault','level'),
    'refreshed':('tick',),
    'diagnostics':('method','shift'),
    'address':('method','length','reverse','sensor'),
    'variable':('method','limit'),
    'speakers':('method','group','length'),
    'transfer':('target','method','tick','size','mix'),
    'degraded':('method','fault','level','length'),
    'classification':('method','shift','length'),
    'permutation':('method',),
    'messages':('method','size','length','limit'),
    'pure':('method','size'),
    'replacement':('method','size','fraction'),
    'harm_control':('method','limit','alpha'),
    'capacity':('method','cap','tick'),
    'future':('method','access','tick'),
    'ap_limits':('method','rule','tick'),
    'shortlist':('method','alpha','rule'),
    'identification':('method',),
    'gradient':('method','layer'),
    'collapsed':('method','tick'),
    'timing':('method','channel','radius'),
    'population':('pool','shift','donor','method','rho'),
    'contingency':('method','size','mix','shift'),
    'streaming':('method','law','tv_budget'),
    'hidden':('method','law','length'),
    'readout':(),
    'hardware':('environment','scope','batch'),
    'by_class':('class_id','method','length'),
    'failure':('group','method','length'),
}
# Selection traces can stop early. Retain all raw iterations without imputing missing ones.
def aggregate(extra,axes):
    groups={}
    skip={'job','device','seed','draw','energy_unavailable','env'}
    for row in extra:
        family=row['family']
        if family not in CONDITIONS:continue
        keys=axes+('family',)+CONDITIONS[family]
        ix=tuple(row.get(k) for k in keys)
        group=groups.setdefault(ix,defaultdict(list))
        group[row['seed']].append(row)
    for ix,group in groups.items():
        family=ix[len(axes)]
        keys=axes+('family',)+CONDITIONS[family]
        out=dict(zip(keys,ix,strict=True))
        out.update(seeds=len(group),seed_ids=','.join(str(x) for x in sorted(group)),
                   observations=sum(map(len,group.values())))
        # A noise draw is a repeated measurement, not another training seed.
        if family!='stress' and any(len(seq)>1 for seq in group.values()):
            raise ValueError('ambiguous control conditions '+str(ix))
        cols=sorted(set().union(*(r.keys() for seq in group.values() for r in seq))-set(keys)-skip)
        for col in cols:
            values=[]
            for seq in group.values():
                arr=[r.get(col) for r in seq]
                if any(v is None or v=='' for v in arr):continue
                if not all(isinstance(v,(float,int,np.number)) for v in arr):continue
                a=np.asarray(arr,dtype=float)
                if not np.isfinite(a).all():raise ValueError('nonfinite control '+col)
                values.append(float(a.mean()))
            if not values:continue
            out[col+'_mean']=float(np.mean(values))
            out[col+'_sd']=float(np.std(values,ddof=1)) if len(values)>1 else ''
            if len(values)!=len(group):out[col+'_observed_seeds']=len(values)
        yield out

def main_setting(job):
    return not job.pilot and not(job.plain or job.grouped) and job.mode=='spike' and job.bits==1 and (
          job.encoding=='local' and job.width==128 and job.q==32 and job.size in (64,1024) and
          job.variant in ('fresh','base','mixed'))

def subsets(y):
    for key in np.unique(y):
        yield int(key), (y==key)

def archive_cases(d):
    """Per-query mean over exactly the four deadlines, grouped only after computing paired outcomes."""
    keys=['clock','wire','unchanged','procrustes','dense_mlp','old_prefix']
    labels=d['labels']
    pairs={k:np.stack([d[k+'_'+str(t)] for t in [1,2,4,8]]).mean(0) for k in keys}
    old=d['old_full_8'][:,2]>0
    tie=d['wire_8'][:,6]==0
    groups=[('all',np.ones(len(labels),bool)),('old_top1_correct',old),('old_top1_wrong',~old),
            ('wire_final_tie',tie),('wire_final_separated',~tie)]
    for k,matrix in pairs.items():
        gain=matrix[:,0]-pairs['wire'][:,0]
        def metric(ix):
            vals=matrix[ix].mean(0)
            return dict(method=k,n=int(ix.sum()),map10=float(vals[0]),overlap=float(vals[1]),
                  top1=float(vals[2]),tie_mean_map10=float(vals[7]),mean_gain=float(gain[ix].mean()),
                  wins=float((gain[ix]>1.e-12).mean()),losses=float((gain[ix]<-1.e-12).mean()))
        for cls,ix in subsets(labels):
            yield dict(family='by_class',class_id=cls,**metric(ix))
        for name,ix in groups:
            if ix.any():yield dict(family='failure',group=name,**metric(ix))

def monitor_cases(one,mixture,k):
    methods=['order','rate','first','clock_order','cycles','cycles_tuned','learned','bcts_em','bbse','confidence']
    classes=np.arange(len(one['truth']))%k
    # Sort-free, fixed bins of absolute error for the rate baseline. These slices are descriptive only.
    err=np.abs(mixture['rate']-mixture['truth'])
    spans=[('all',np.ones_like(err,dtype=bool)),('rate_lt_5pp',err<.05),
           ('rate_5_to_10pp',(err>=.05)&(err<.10)),('rate_ge_10pp',err>=.10)]
    for name in methods:
        def metric(d,ix):
            e=d[name][ix]-d['truth'][ix]
            g=np.abs(d['rate'][ix]-d['truth'][ix])-np.abs(e)
            fields=dict(n=int(ix.sum()),method=name,mae=float(np.abs(e).mean()),bias=float(e.mean()),
                       mean_gain=float(g.mean()),wins=float((g>1.e-12).mean()),losses=float((g< -1.e-12).mean()),
                       realized_mae=float(abs(d[name][ix]-d['realized'][ix]).mean()))
            key=name+'_ci'
            if key in d:
                left,right=d[key][ix].T
                fields.update(coverage=float(((left<=d['truth'][ix])&(d['truth'][ix]<=right)).mean()),
                         width=float((right-left).mean()),vacuous=float(((left==0)&(right==1)).mean()))
            return fields
        for cls,ix in subsets(classes):
            yield dict(family='by_class',class_id=cls,**metric(one,ix))
        for group,ix in spans:
            if ix.any():yield dict(family='failure',group=group,**metric(mixture,ix))

def sensor_cases(d):
    y=d['labels']
    base=d['coarse'].astype(bool)
    fine=d['fine'].astype(bool)
    bank=d['correct'][:,d['b']-d['a']==4].astype(bool)
    possible=bank.any(1)
    stable=bank.all(1)
    slices=[('all',np.ones_like(base)),('repair_available',~base&possible),
            ('unrepairable',~base&~possible),('harm_possible',base&~stable),
            ('always_correct',base&stable),('no_safe_interval',base&~possible),('fine_wrong_but_repairable',~base&~fine&possible)]
    for key in ['value','traffic','raw','gru','spectrum','activity','state','oracle']:
        picked=bank[np.arange(len(y)),d[key+'_4']]
        baseline=bank[np.arange(len(y)),d['traffic_4']]
        def metric(ix):
            return dict(method=key,n=int(ix.sum()),length=4,accuracy=float(picked[ix].mean()),
                  mean_gain=float(picked[ix].mean()-baseline[ix].mean()),
                  repairs=float((~base&picked)[ix].mean()),harms=float((base&~picked)[ix].mean()),
                  wins=float((picked&~baseline)[ix].mean()),losses=float((baseline&~picked)[ix].mean()),
                  opportunity=float((~base&possible)[ix].mean()),missed=float((~base&possible&~picked)[ix].mean()),
                  unavoidable=float((~base&~possible)[ix].mean()),no_safe_interval=float((base&~possible)[ix].mean()),
                  agreement=float((d[key+'_4'][ix]==d['traffic_4'][ix]).mean()))
        for cls,ix in subsets(y):
            yield dict(family='by_class',class_id=cls,**metric(ix))
        for group,ix in slices:
            if ix.any():yield dict(family='failure',group=group,**metric(ix))

def slices(job,folder,ident):
    if not main_setting(job):return
    if job.study=='meter':
        from datasets import K
        with np.load(folder/'b512-one_class-0.npz') as a,np.load(folder/'b512-0.5-0.npz') as b:
            for row in monitor_cases(a,b,K[job.dataset]):yield {**ident,**row}
    else:
        fn,name=(archive_cases,'query_metrics') if job.study=='gallery' else (sensor_cases,'decisions')
        with np.load(folder/(name+'.npz')) as d:
            # Decompress once per array, even when several subgroups use it.
            items={k:d[k] for k in d if k in ('labels','coarse','fine','correct','a','b','old_full_8') or
                   (job.study=='gallery' and k.startswith(('clock_','wire_','unchanged_','procrustes_','dense_mlp_','old_prefix_'))) or
                   (job.study=='refine' and k.endswith('_4'))}
            for row in fn(items):yield {**ident,**row}


NAMES={'m10':'ModelNet10','m40':'ModelNet40','objbg':'OBJ-BG','objonly':'OBJ-ONLY',
       'shd':'SHD','ssc':'SSC','dvs':'DVS Gesture'}
METHODS={
    'gallery':['unchanged','wire','clock','procrustes','dense_ridge','dense_mlp','old_prefix','rebuilt'],
    'meter':['source','confidence','bbse','bcts_em','rate','first','order','clock_order'],
    'refine':['preview','all_fine','stride','precision','best_fixed','uniform','activity','traffic','spectrum','raw','gru','value','oracle'],
}
LABELS={
    'gallery':['Raw','Wire','Timed','Orthogonal','Ridge','MLP','Old prefix','Rebuilt'],
    'meter':['Source','AC','BBSE','BCTS','Rate','First time','Order','Clock'],
    'refine':['Preview alone','Full recording','Evenly spaced fine bins','One-way extra precision',
              'Best fixed training interval','Uniform interval','Busiest interval','Traffic and confidence',
              'Frequency summaries','Raw preview network','Recurrent selector','Membrane and traffic','Hindsight'],
}
DATASETS={'gallery':list(NAMES)[:4],'meter':list(NAMES),'refine':list(NAMES)[4:]}
METRICS={'gallery':['map10'],'meter':['mae'],'refine':['accuracy','repairs','harms','bit_cap']}
def main_cells(job,data):
    if not main_setting(job):return
    study=job.study
    def one(name,**vals):
        for key,value in vals.items():
            yield dict(study=study,dataset=job.dataset,seed=job.seed,method=name,metric=key,score=value)
    for row in data['rows']:
        if study=='meter' and row['size']==512 and row['mix']=='0.5' and row['shift']==0:
            yield from one(row['method'],mae=row['mae'])
        elif study=='refine' and row['length']==4:
            yield from one(row['method'],**{k:row[k] for k in METRICS[study]})
    if study=='gallery':
        rows=defaultdict(list)
        for row in data['rows']:rows[row['method']].append(row['map10'])
        rows['rebuilt']=[r['map10'] for r in data['refreshed']]
        for name,scores in rows.items():
            if len(scores)!=4:raise ValueError('all deadlines required')
            yield from one(name,map10=float(np.mean(scores)))

def summarize_cells(rows,studies,n):
    raw=defaultdict(dict)
    for row in rows:
        k=tuple(row[j] for j in ['study','dataset','method','metric'])
        if row['seed'] in raw[k]:raise ValueError('duplicate main cell')
        raw[k][row['seed']]=row['score']
    for study in studies:
        for ds in DATASETS[study]:
            for method in METHODS[study]:
                for col in METRICS[study]:
                    if (study,ds,method,col) not in raw:
                        raise ValueError('missing main cell '+str((study,ds,method,col)))
    out=[]
    for (study,ds,method,col),seeds in sorted(raw.items()):
        if set(seeds)!=set(range(n)):raise ValueError('main seed grid')
        a=np.array([seeds[j] for j in range(n)])
        if not np.isfinite(a).all():raise ValueError('invalid measurement')
        if col=='bit_cap' and np.ptp(a)!=0:raise ValueError('nonconstant bit cap')
        out.append(dict(study=study,dataset=ds,method=method,metric=col,seeds=n,
                      mean=float(a.mean()),sd=float(a.std(ddof=1)) if n>1 else '',
                      **{'seed'+str(k):v for k,v in sorted(seeds.items())}))
    return out

def latex(folder,cells,primary,study):
    """Return reviewable, separate table rows. This never edits a draft."""
    dataset=DATASETS[study]
    methods=METHODS[study]
    table={(r['dataset'],r['method'],r['metric']):r for r in cells if r['study']==study}
    if {r['seeds'] for r in table.values()}!={3}:raise ValueError('three seeds for typeset tables')
    def val(ds,m,k):
        r=table[ds,m,k]
        if k=='bit_cap':return str(round(r['mean']))
        return r'$%.2f\,{\pm}\,%.2f$'%(100*r['mean'],100*r['sd'])
    def line(entry):return ' & '.join(entry)+r' \\'
    p=folder/(study+'-rows.tex')
    extra=[]
    if study!='refine':
        rows=[line([NAMES[ds]]+[val(ds,m,METRICS[study][0]) for m in methods]) for ds in dataset]
        header=[line(['Collection']+LABELS[study])]
        cols=9
    else:
        cols=8
        header=[r'& &\multicolumn{3}{c}{SHD}&\multicolumn{3}{c}{SSC}\\',
                line(['Policy','Bit cap']+['Accuracy','Repairs','Harms']*2)]
        rows=[]
        for m,label in zip(methods,LABELS[study],strict=True):
            if val('shd',m,'bit_cap')!=val('ssc',m,'bit_cap'):raise ValueError('bit caps differ')
            rows.append(line([label,val('shd',m,'bit_cap')]+[val(ds,m,k) for ds in dataset[:2] for k in METRICS[study][:3]]))
            extra.append(line([label,val('dvs',m,'bit_cap')]+[val('dvs',m,k) for k in METRICS[study][:3]]))
    p.write_text('\n'.join(rows)+'\n',encoding='utf-8')
    def tab(header,body,n):
        return [r'\begin{center}\resizebox{\linewidth}{!}{\begin{tabular}{@{}l'+'c'*(n-1)+r'@{}}\toprule',
                *header,r'\midrule',*body,r'\bottomrule\end{tabular}}\end{center}']
    what={'gallery':'Mean AP@10 in percent over four deadlines',
          'meter':'Mean absolute error in percentage points, 512 examples, concentration 0.5, clean inputs',
          'refine':'Four-bin requests, accuracy, repairs and harms in percent'}[study]
    description={'gallery':'Timed minus Wire AP@10','meter':'Rate minus Order absolute error',
                 'refine':'Membrane and traffic minus Traffic and confidence accuracy'}[study]
    report=[r'\documentclass{article}',r'\setlength{\textwidth}{6.85in}\setlength{\oddsidemargin}{-.18in}\setlength{\textheight}{9in}\setlength{\topmargin}{-.5in}',r'\usepackage{graphicx,booktabs}',
            r'\begin{document}',r'\section*{'+study.title()+' measurements}',
            what+r'. Entries give the mean and sample standard deviation over the three training seeds (0, 1 and 2).',
            *tab(header,rows,cols)]
    files=[p]
    if extra:
        q=folder/'refine-camera-rows.tex'
        q.write_text('\n'.join(extra)+'\n',encoding='utf8')
        files.append(q)
        report+=[r'\subsection*{DVS Gesture}',*tab([line(['Policy','Bit cap','Accuracy','Repairs','Harms'])],
                        extra,5)]
    pairs={r['dataset']:r for r in primary if r['study']==study}
    report+=[r'\subsection*{Paired comparison}',description+
          '. Positive gains favor the proposed method. The exact sign-flip test assumes independent, symmetric seed differences. With three pairs the smallest possible two-sided value is 0.25. Holm adjustment covers datasets within this study. Interpret the differences descriptively.',
          *tab([line(['Collection','Gain (pp)','Seed SD (pp)',r'$p$',r'$p$ (Holm)'])],
          [line([NAMES[ds],'%+.3f'%(100*pairs[ds]['mean_gain']),'%.3f'%(100*pairs[ds]['seed_sd']),
                      '%.5f'%pairs[ds]['paired_seed_p'],'%.5f'%pairs[ds]['holm_within_study']]) for ds in dataset],5)]
    report.extend([r'\clearpage\section*{Additional methods at the main setting}',
                   'Each entry is the mean and sample standard deviation across the same three seeds. Method identifiers match the exported files.'])
    for ds in dataset:
        report.append(r'\subsection*{'+NAMES[ds]+'}')
        cols=METRICS[study]
        def pretty(s):return r'\texttt{'+s.replace('_',r'\_')+'}'
        more=sorted({m for d,m,k in table if d==ds})
        # Bound table height even for 44 monitoring methods.
        for i in range(0,len(more),22):
            report+=[r'\begin{center}\small\begin{tabular}{l'+'c'*len(cols)+r'}\toprule',
                      line(['Method']+[pretty(c) for c in cols]),r'\midrule']
            for m in more[i:i+22]:report.append(line([pretty(m)]+[val(ds,m,k) for k in cols]))
            report+=[r'\bottomrule\end{tabular}\end{center}']
    report.append(r'\end{document}')
    out=folder/(study+'-results.tex')
    out.write_text('\n'.join(report)+'\n',encoding='utf-8')
    return files+[out]
