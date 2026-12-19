"""Post-run supplements for the three resource questions. No figures are generated here."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from evidence import DATASETS,NAMES,main_setting

def vector(a):
    v=np.asarray(a,dtype=np.float64)
    if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError('three finite entries required')
    return v

def handles(jobs,extras):
    jobs_={j.name().as_posix():(j.study,j.dataset,j.seed) for j in jobs if main_setting(j)}
    by=defaultdict(lambda:defaultdict(dict))
    axes={'capacity':('method','cap','tick'),'population':('donor','method','pool','shift','rho'),
          'address':('method','length','reverse','sensor')}
    for r in extras:
        f=r['family']
        if f not in axes or r['job'] not in jobs_:continue
        s,d,h=jobs_[r['job']]
        if (r['study'],r['dataset'],r['seed'])!=(s,d,h):raise ValueError('wrong key')
        k=tuple(r[x] for x in axes[f])
        dst=by[s,d][k]
        if h in dst:raise ValueError('duplicate resource record')
        dst[h]=r
    if set(by)!={(s,d) for s,d,h in jobs_.values()}:raise ValueError('missing resource record')
    for (s,d),group in by.items():
        for k,rows in group.items():
            if set(rows)!={0,1,2}:raise ValueError(f'incomplete resource record {s} {d} {k}')
    return by

def pull(group,k,x):
    return vector([group[k][i][x] for i in range(3)])

def describe(a,label):
    v=vector(a)
    return {label:float(v.mean()),label+'_sd':float(v.std(ddof=1))}

def gallery(group):
    deadlines=(1,2,4,8)
    rules=('fit_cap','instant_cap','trim','random_cap')
    for b in [0,1,8,16,32,64,96,128]:
        def scores(m):
            return np.mean([pull(group,(m,b,t),'map10') for t in deadlines],axis=0)
        best=scores('fit_cap')
        cost=pull(group,('fit_cap',b,8),'objective')
        for m in rules:
            def item(x):return pull(group,(m,b,8),x)
            if any(np.any(item(x)>b) for x in ['peak','active','events']):
                raise ValueError('capacity violation')
            if np.any(item('objective')<cost-1.e-6):raise ValueError('dominated fit')
            score=scores(m)
            output=dict(cap=b,method=m,peak_observed=int(item('peak').max()),
                        **describe(score,'ap'),**describe(best-score,'refit_difference'))
            for x in ('active','events','objective','map10','frame_bytes','archive_bits_per_record'):
                output.update(describe(item(x),x))
            yield output

def meter(group,ds):
    levels=(0.,.02,.05,.1) if ds in DATASETS['gallery'] else (0.,.1,.3,.5)
    for pool,shift in [('audit',0.)]+[('test',x) for x in levels]:
        for rho in (.01,.04,.1):
            for a,b in (('rate','order'),('order','rate')):
                def item(x):return pull(group,(a,b,pool,shift,rho),x)
                truth=item('donor_optimum')-item('recipient_optimum')
                if not np.allclose(truth,item('exact_difference'),atol=1.e-9,rtol=0):
                    raise ValueError('different gap conventions')
                lower=item('lower_difference')
                if (lower>truth+4.e-6).any():raise ValueError('invalid separation')
                out=dict(pool=pool,shift=shift,rho=rho,donor=a,recipient=b,
                         **describe(truth,'exact_gap'),**describe(lower,'lower_bound'),
                         positive_lower=int((lower>4.e-6).sum()),**describe(item('retained'),'retained'))
                if pool=='audit':
                    safe=item('safe_difference')
                    if np.any(safe>lower+2.e-9):raise ValueError('wrong sampling direction')
                    out.update(**describe(safe,'audit_bound'),positive_audit=int((safe>4.e-6).sum()))
                yield out

def refine(group,panel,ds):
    rows=[r for r in panel if r['dataset']==ds]
    lookup={(r['method'],r['length'],r['reverse']):r for r in rows}
    if len(rows)!=len(lookup) or len(rows)!=112:raise ValueError('missing panel')
    for p in ('value','traffic','raw','gru'):
        for length in (1,2,4,8):
            def get(b,s,x):return pull(group,(p,length,b,s),x)
            for b in range(7):
                bound=lookup[p,length,b]
                full=get(6,'excess','accuracy')
                out=dict(method=p,length=length,reverse=b,suffix=6-b,
                         **{k:bound[k] for k in ('shared_maximum','blind_maximum','informed_maximum','full_feedback')})
                if np.ptp(get(b,'excess','bits'))!=0:raise ValueError('variable total cost')
                out['total_bits']=int(get(b,'excess','bits')[0])
                for sensor in ('excess','activity','random'):
                    x=get(b,sensor,'accuracy')
                    if abs(x.mean()-bound[sensor])>1.e-10:raise ValueError('panel disagrees')
                    if abs(x.mean()-bound['shared_maximum'])>1.e-10 and x.mean()>bound['shared_maximum']:
                        raise ValueError('sensor beat shared oracle')
                    if b==6 and not np.array_equal(x,full):raise ValueError('feedback endpoint')
                    if not np.all(get(b,sensor,'bits')==out['total_bits']):raise ValueError('payload')
                    out.update(describe(x,sensor))
                    out.update(describe(x-get(0,sensor,'accuracy'),sensor+'_minus_blind'))
                    out.update(describe(x-full,sensor+'_minus_full'))
                yield out

def records(study,by,panel):
    out=[]
    for ds in DATASETS[study]:
        g=by[study,ds]
        if study=='gallery':rows=gallery(g)
        if study=='meter':rows=meter(g,ds)
        if study=='refine':rows=refine(g,panel,ds)
        out.extend(dict(study=study,dataset=ds,seeds=3,**r) for r in rows)
    expected={'gallery':128,'meter':210,'refine':336}
    if len(out)!=expected[study]:raise ValueError('resource summaries')
    return out


CONFIG={
 'gallery':('How many wires can fire?',
     'The refit optimizes the projected objective separately at each cap. Trim keeps the strongest savings of the full fit. Random takes a seeded subset. Immediate allows disconnection but no delay.',
     ['Cap','Rule','Cost','Live','Events','Peak','Mean AP','Last AP','Gain'],
     r'Cost is the average fitting objective. Live counts connected outputs. Events average final traffic. Peak is the greatest observed traffic across queries and seeds. AP is in percent. Gain is mean AP of the timed refit less that of the given row, in percentage points over four deadlines.'),
 'meter':('Does a hard pair of mixtures survive?',
     'The comparison subtracts the recipient ambiguity radius from the donor radius. Bounds use the saved witness and a fixed competing estimate. R denotes rate and O denotes order.',
     ['Pool','Shift',r'$\rho$','Donor','Other','Gap','Bound','Kept','Audit','Count'],
     r'Gap and Bound give the optimized finite-pool gap and its lower bound in percentage points. Kept is the retained fraction of the mixture difference. Audit includes the sampling allowance. Count gives the number of positive bounds above solver tolerance, using the allowance where available. The test diagnostic uses labels after the monitor has been frozen.'),
 'refine':('Who determines the address?',
     'Three trained receivers see the same recordings. The receiver sends the high bits of the preferred interval. The sensor supplies the remaining bits. Every row uses the same total address length.',
     ['Span','Back','Out','Excess','Activity','Random','Shared','Full','Gain'],
     r'Accuracy is in percent. Back and Out count bits from receiver and sensor. Shared is a label-aware maximum with a common suffix per prefix. Full sends the complete preferred address. Gain is the effect of feedback for the excess rule relative to zero reverse bits at the same span, in percentage points. The panel is fixed. It is not a population of unseen devices.')}
def typeset(folder,study,rows):
    head,lead,names,tail=CONFIG[study]
    body=[r'\documentclass[10pt]{article}',r'\usepackage{booktabs}',
          r'\setlength{\textwidth}{6.65in}\setlength{\oddsidemargin}{-.075in}',
          r'\setlength{\textheight}{9.25in}\setlength{\topmargin}{-.62in}',
          r'\begin{document}']
    def s(v):return '%.2f'%v
    def p(v):return s(100*v)
    def fmt(r):
        if study=='gallery':
            labels={'fit_cap':'Refit','trim':'Trim','random_cap':'Random','instant_cap':'Immediate'}
            return [r['cap'],labels[r['method']],s(r['objective']),s(r['active']),s(r['events']),
                    r['peak_observed'],p(r['ap']),p(r['map10']),p(r['refit_difference'])]
        if study=='meter':
            return [r['pool'],s(r['shift']),s(r['rho']),r['donor'][0].upper(),r['recipient'][0].upper(),
                    p(r['exact_gap']),p(r['lower_bound']),s(r['retained']),
                    p(r['audit_bound']) if 'audit_bound' in r else '---',r.get('positive_audit',r['positive_lower'])]
        return [r['length'],r['reverse'],r['suffix'],p(r['excess']),p(r['activity']),p(r['random']),
                p(r['shared_maximum']),p(r['full_feedback']),p(r['excess_minus_blind'])]
    for i,ds in enumerate(DATASETS[study]):
        if i:body.append(r'\clearpage')
        data=[r for r in rows if r['dataset']==ds and (study!='refine' or r['method']=='value')]
        assert len(data)=={'refine':28,'meter':30,'gallery':32}[study]
        body.extend([r'\section*{'+NAMES[ds]+' / '+head+'}',lead,
                      r'\begin{center}\small\renewcommand{\arraystretch}{1.15}',
                      r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+'r'*(len(names)-1)+r'@{}}\toprule',
                      ' & '.join(names)+r' \\\midrule'])
        for j,r in enumerate(data):
            if j and not j%{'gallery':4,'meter':6,'refine':7}[study]:
                body.append(r'\addlinespace[3pt]')
            body.append(' & '.join(map(str,fmt(r)))+r' \\')
        body.extend([r'\bottomrule\end{tabular*}\end{center}',tail,
            r'\paragraph{Scope.} All models use seeds 0, 1 and 2. These quantities describe the observed runs. The CSV gives full precision and variation across seeds.'])
        if study=='refine':body.append('This page uses the membrane and traffic selector. The export also includes the other receiver policies.')
    body.append(r'\end{document}')
    path=Path(folder)/(study+'-frontier.tex')
    path.write_text('\n'.join(body)+'\n',encoding='utf8')
    return path
