"""Worst-case diagnostics for finite checks. Consumes only verified evidence rows."""
from collections import defaultdict
import math
from pathlib import Path

# name, plain-language quantity, isolation tolerance (None means descriptive)
# A positive part is used only for one-sided inequalities.
def deviations(study,f,r):
    plus=lambda x:max(0.,float(x))
    if study=='gallery':
        if f=='corners':
            yield 'Gap identity',r['max_residual'],0.
            yield 'Shared endpoint identity',r['max_joint_residual'],0.
        elif f=='wiring':
            yield 'Optimal cost error',r['abs_error'],2.e-7
        elif f=='inclusion':
            yield 'Extra leave-one-out failures',plus(r['worst_loo_failures']-r['loo_limit']),0.
            yield 'Lost coverage after pruning',plus(r['coverage']-r['nested']),1.e-7
        elif f=='ap':
            yield 'AP endpoint error',r['max_endpoint_error'],1.e-10
            yield 'Unlabeled bound overrun',plus(r['actual_maximum']-r['blind_cap']),1.e-10
        elif f=='capacity':
            yield 'Partial matching cost error',r['error'],1.e-7
            yield 'Peak witness error',abs(r['active']-r['peak']),0.
            yield 'Output limit overrun',plus(r['peak']-r['cap']),0.
        else:raise ValueError(f)
    elif study=='meter':
        if f=='enumeration':
            yield 'Ring range error',r['largest_range_residual'],0.
            yield 'Short-cycle range error',r['cycle_residual'],0.
            yield 'Local jitter range error',r['restricted_residual'],0.
        elif f=='sharp':
            yield 'Equal weight error',abs(r['unit_span']-r['d']*r['factor']),1.e-9
            yield 'Range shortfall',plus(-r['min_random_slack']),1.e-7
            if r['case']=='rotation':
                yield 'Two-prior optimization error',r['residual'],2.e-6
        elif f=='bank':
            for name,pre,key in [('Selection','', 'budget_optimum'),('Transport','shifted_','shifted_optimum')]:
                value=max(0.,r[pre+'lower']-r[key],r[key]-r[pre+'upper'])
                yield name+' bracket violation',value,2.e-6
        elif f=='crossing':
            if r['rule']=='mixture':
                yield 'Crossing probability excess',plus(r['probability']-r['alpha']),1.e-10
            elif r['rule']=='pointwise':
                yield 'Pointwise excess (control)',plus(r['probability']-r['alpha']),None
            else:raise ValueError('unknown rule')
        elif f=='audit':
            name='Stable miss frequency' if r['shift']==0 else 'Shifted miss frequency'
            yield name,1.-r['coverage'],None
        else:raise ValueError(f)
    elif study=='refine':
        if f in ('exhaustive','scale'):
            yield ('Short' if f=='exhaustive' else 'Long')+' count mismatches',r['mismatches'],0.
        elif f=='packet':
            yield 'Incorrect returned cells',r['mismatches'],0.
            yield 'Bytes over budget',plus(r['max_payload']-r['limit']),0.
        elif f=='risk':
            yield 'Extra leave-one-out failures',plus(r['worst_loo_failures']-r['loo_limit']),0.
            yield 'Largest observed harm fraction',r['observed_union'],None
        elif f=='search':
            yield 'Optimal coverage error',r['max_abs_gap'],0.
            yield 'Coverage disagreements',r['mismatches'],0.
        elif f=='address':
            yield 'Optimal feedback error',max(r['absolute_error'],abs(r['shape_optimum']-r['expected']),
                                                 abs(r['attained']-r['expected'])),1.e-10
        else:raise ValueError(f)
    else:raise ValueError(study)

def summarize(grouped):
    """Each maximum retains an exact pointer, including a deterministic choice for ties."""
    buckets=defaultdict(list)
    for key,rows in sorted(grouped.items()):
        study,f=key.split('-',1)
        if not rows:raise ValueError('empty proof family')
        for i,r in enumerate(rows):
            if r['study']!=study or f!=r['family']:raise ValueError('family mismatch')
            for metric,v,tol in deviations(study,f,r):
                if not math.isfinite(v) or v<0:raise ValueError('invalid discrepancy '+metric)
                if tol is not None and v>tol:
                    raise ValueError(f"{r['id']} line {i+2}: {metric} {v:g} > {tol:g}")
                buckets[study,f,metric,tol].append((float(v),r['id'],i+2))
    out=[]
    for (study,f,metric,tol),sample in buckets.items():
        v,case,line=max(sample,key=lambda x:x[0])
        out.append(dict(study=study,family=f,diagnostic=metric,
            interpretation='descriptive' if tol is None else 'check',
            cases=len({t[1] for t in sample}),records=len(sample),
            maximum=v,tolerance='' if tol is None else tol,
            source=study+'-'+f+'.csv',csv_line=line,case_id=case,
            equal_maxima=sum(rv==v for rv,*_ in sample)))
    return out

def typeset(folder,rows,study):
    subset=[r for r in rows if r['study']==study]
    if not subset:raise ValueError('empty proof audit')
    body=[r'\documentclass[10pt]{article}',r'\usepackage{booktabs,amsmath}',
          r'\setlength{\textwidth}{6.65in}\setlength{\oddsidemargin}{-.075in}',
          r'\setlength{\textheight}{8.9in}\setlength{\topmargin}{-.55in}',
          r'\begin{document}\pagestyle{empty}',
          r'\section*{'+study.title()+r' / Constructed cases}',
          r'Each line gives the largest discrepancy in a finite check. An inequality contributes its positive violation. A zero tolerance means an exact comparison. For a descriptive quantity we report the maximum observed value without a pass criterion.',
          r'\begin{center}\small\renewcommand{\arraystretch}{1.13}',
          r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule',
          r'Family & Quantity & Cases & Rows & Maximum & Tolerance\\\midrule']
    def number(x):
        if x=='':return r'---'
        if x==0:return '0'
        a,b=('%.3e'%x).split('e')
        if -2<=int(b)<=3:return '%.4g'%x
        return r'$%s\cdot10^{%d}$'%(a.rstrip('0').rstrip('.'),int(b))
    prev=None
    for r in subset:
        tag=r['family']
        if prev is not None and tag!=prev:body.append(r'\addlinespace[3pt]')
        body.append(' & '.join([tag if tag!=prev else '',r['diagnostic'],str(r['cases']),str(r['records']),
                            number(r['maximum']),number(r['tolerance'])])+r' \\')
        prev=tag
    body.extend([r'\bottomrule\end{tabular*}\end{center}',
        r'\paragraph{Reading the table.} Cases are parameter settings. A case can contribute multiple rows for budgets, cutoffs or comparison rules. These counts cannot be used as independent sample sizes. Repeated constructions may coincide.',
        r'\paragraph{Audit trail.} The file \texttt{diagnostics.csv} gives the case identifier, family file and line of the first maximum, along with the number of ties. The ledger links each case to its parameters and full evidence file. Inspect discrepancies at full precision before rounding.',
        r'\paragraph{Scope.} Exhausting small instances can falsify a proposed identity. Its validity on arbitrary inputs rests on the mathematical argument. Empirical performance on learned systems requires the separate benchmark.',
        r'\end{document}'])
    path=Path(folder)/(study+'-checks.tex')
    path.write_text('\n'.join(body)+'\n',encoding='utf-8')
    return path
