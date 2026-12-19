"""Generate editable TikZ evidence from a validated three-seed collection.
The H100 collector calls this only after primary pairs agree with the individual records.
"""
from collections import defaultdict
import math
from evidence import NAMES,DATASETS

DESCRIPTIONS={'gallery':'Timed minus immediate AP at ten',
              'meter':'Rate error minus order error',
              'refine':'Membrane and traffic minus traffic-only accuracy'}
PRIMARY={'gallery':'AP at ten, averaged over four deadlines',
         'meter':'Mean absolute error on clean batches of 512, concentration 0.5',
         'refine':'Accuracy for a four-bin request'}
CONTROLS={'gallery':'Timed minus the named reference',
          'meter':'Error of the named reference minus order error',
          'refine':'Membrane and traffic minus the named reference'}
EXPLAIN={
'mode=count_tie':'First count tie gradient','mode=pointwise':'Independent points','mode=one_step':'One step per graph block',
'mode=k10':'Ten neighbors','mode=k40':'Forty neighbors','mode=analog':'Analog dynamics',
'mode=instant':'Instant threshold','mode=constant':'Constant stimulus',
'plain=True':'No local contrast','grouped=True':'Participant split','variant=latched':'Conflict-dependent anchors',
'variant=warm':'Warm start','variant=frozen_head':'Frozen head','variant=distill':'Distillation',
'variant=anchored':'Anchored training','variant=fine':'Fine training','variant=preview':'Preview training',
'encoding=linear':'Linear encoder','encoding=lag':'One predecessor','encoding=stationary':'No clock features'}
BEGIN=r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{times,tikz}
\setlength{\textwidth}{6.95in}
\setlength{\oddsidemargin}{-.225in}
\setlength{\textheight}{9.2in}
\setlength{\topmargin}{-.6in}
\setlength{\parindent}{0pt}
\definecolor{B}{RGB}{0,0,175}
\definecolor{G}{RGB}{0,119,0}
\definecolor{R}{RGB}{191,0,0}
\begin{document}
"""
def tex(value):
    name=str(value)
    if any(x in name for x in '%#{}&^$~\\'):raise ValueError('unexpected TeX label')
    return name.replace('_',r'\_')

def ticks(rows):
    values=[abs(100*r['seed'+str(i)]) for _,r in rows for i in range(r['seeds'])]
    if not values or not all(map(math.isfinite,values)):raise ValueError('missing seed values')
    peak=max(max(values)*1.04,.01)
    z=10**math.floor(math.log10(peak))
    return next(z*x for x in [1.,1.5,2.,2.5,3.,4.,5.,6.,8.,10.] if z*x>=peak)

def label_change(s):
    return ', '.join(EXPLAIN.get(a,a.replace('=',' ').replace('_',' ')) for a in s.split(','))

def panel(title,subtitle,units,rows):
    if not 1<=len(rows)<=28:raise ValueError('panel length')
    bound=ticks(rows)
    at=lambda v:258+118*100*v/bound
    step=min(23,447/len(rows))
    start=-9
    end=start-step*len(rows)
    lines=[r'\section*{'+tex(title)+'}',tex(subtitle)+r'\par\smallskip',tex(units)+r'\par\medskip',
        r'\begin{center}\begin{tikzpicture}[x=1pt,y=1pt,line width=.45pt,every node/.style={text=black,font=\fontfamily{phv}\fontseries{m}\fontshape{n}\fontsize{8.3}{9.4}\selectfont,inner sep=0pt}]',
        r'\node[anchor=west] at (1,4) {Condition};',
        r'\node at (258,4) {Change in percentage points};',
        r'\node[anchor=east] at (488,4) {Mean $\pm$ seed SD};',
        r'\draw (0,-5)--(490,-5);',
        rf'\draw[R,dashed] (258,-5)--(258,{end:.4f});']
    for i,(label,r) in enumerate(rows):
        vals=[r['seed'+str(j)] for j in range(r['seeds'])]
        y=start-step*(i+.5)
        x=at(r['mean_gain'])
        left=at(r['loo_min'])
        right=at(r['loo_max'])
        lines.append(rf'\node[anchor=west] at (1,{y:.3f}) '+'{'+tex(label)+'};')
        for j,v in enumerate(vals):
            px=at(v)
            py=y+((j*7)%len(vals)/(len(vals)-1)-.5)*6.5
            lines.append(rf'\draw[G,line width=.5pt,fill=white] ({px:.4f},{py:.4f}) circle (1.18pt);')
        lines.append(rf'\draw[black,line width=.85pt] ({left:.4f},{y:.4f})--({right:.4f},{y:.4f});')
        for pos in (left,right):
            lines.append(rf'\draw ({pos:.4f},{y-2:.4f})--({pos:.4f},{y+2:.4f});')
        lines.append(rf'\fill[B] ({x:.4f},{y:.4f}) circle (1.84pt);')
        lines.append(rf'\node[anchor=east] at (488,{y:.3f}) '+r'{$%+.3f\ \pm\ %.3f$};'%(100*r['mean_gain'],100*r['seed_sd']))
    lines.append(rf'\draw (0,{end:.4f})--(490,{end:.4f});')
    for ix in range(-2,3):
        x=258+59*ix
        lines.append(rf'\draw ({x},{end:.4f})--({x},{end-3:.4f});')
        lines.append(rf'\node at ({x},{end-11:.4f}) '+'{$'+('%g'%(ix*bound/2))+'$};')
    lines.extend([r'\end{tikzpicture}\end{center}',r'\small',
        r'\textbf{Reading the marks.} Each green circle is a paired seed. The blue dot is their mean. The black line spans the means obtained by leaving out one seed at a time. It is a sensitivity check. The dashed red line marks zero. The horizontal scale can change across panels.',
        r'\par\smallskip With three paired observations the smallest two-sided exact sign-flip probability is 0.25. Read these comparisons descriptively. The CSV files contain the individual effects.',
        r'\normalsize'])
    return '\n'.join(lines)

def emit(folder,study,tables):
    docs=[]
    for dataset in DATASETS[study]:
        rows=defaultdict(list)
        for name,data in tables.items():
            rows[name]=[r for r in data if r['study']==study and r['dataset']==dataset]
        name=NAMES[dataset]
        if any(r['seeds']!=3 for key in ('paired_curves','paired_controls') for r in rows[key]):
            raise ValueError('three matched seeds required')
        curve=rows['paired_curves']
        grid=[]
        if study=='meter':
            for r in sorted(curve,key=lambda a:(a['shift'],a['size'])):
                if r['mix']=='0.5':grid.append(('Level %g, batch %d'%(r['shift'],r['size']),r))
        elif study=='gallery':
            grid=[('Deadline '+str(r['tick']),r) for r in curve]
        else:
            grid=[('Length '+str(r['length']),r) for r in curve]
        if len(grid)!=(16 if study=='meter' else 4):raise ValueError('curve incomplete')
        docs.append(panel(name+' / Operating conditions',DESCRIPTIONS[study]+'.',
             'Three matched training seeds. Positive values favor the proposed rule.'+
             (' The class concentration is 0.5.' if study=='meter' else ''),grid))
        points=rows['paired_controls']
        if len(points)!={'gallery':22,'refine':27,'meter':49}[study]:raise ValueError('control incomplete')
        size=25 if len(points)>28 else 28
        for off in range(0,len(points),size):
            tag=' ('+str(off//size+1)+' of 2)' if len(points)>28 else ''
            grid=[(r['reference'],r) for r in points[off:off+size]]
            docs.append(panel(name+' / Reference methods'+tag,PRIMARY[study]+'.',
                     CONTROLS[study]+'. Three matched training seeds. Check each method for access to extra information.',grid))
        if 'paired_interventions' in tables:
            grid=[(label_change(r['changes']),r) for r in rows['paired_interventions']]
            if any(r['seeds']!=3 for _,r in grid):raise ValueError('three matched seeds required')
            docs.append(panel(name+' / Interventions',DESCRIPTIONS[study]+'. '+PRIMARY[study]+'.',
                     'Three matched training seeds. Positive values mean that the named intervention increased the difference between the methods relative to the default.',grid))
    file=folder/(study+'-paired-figures.tex')
    file.write_text(BEGIN+'\n\\clearpage\n'.join(docs)+'\n\\end{document}\n',encoding='utf8')
    return file
