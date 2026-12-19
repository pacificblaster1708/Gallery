"""Single source for CLI defaults, validation and job directories."""
import argparse
import math
from pathlib import Path
from datasets import POINTS,EVENTS,K

# The experimental unit is one fit for each of these three seeds.
SEEDS=(0,1,2)

def settings(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('study',choices=['gallery','meter','refine'])
    p.add_argument('--dataset',choices=list(K),required=True)
    p.add_argument('--data',default='data')
    p.add_argument('--out',default='runs')
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--seed',default=SEEDS[0],type=int,choices=SEEDS)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--epochs',type=int)
    p.add_argument('--batch',type=int)
    p.add_argument('--width',type=int)
    p.add_argument('--size',type=int)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--variant')
    p.add_argument('--q',type=int,default=32)
    p.add_argument('--bits',type=int,choices=[1,2,3,4],default=1)
    p.add_argument('--mode',choices=['spike','constant','analog','instant','pointwise','one_step','k10','k40','count_tie'],default='spike')
    p.add_argument('--encoding',choices=['local','stationary','linear','lag'],default='local')
    p.add_argument('--grouped',action='store_true',help='Disjoint training participants across roles')
    p.add_argument('--plain' ,action='store_true')
    p.add_argument('--energy',action='store_true',help="Exclusive physical GPU only")
    p.add_argument('--exhaustive' ,action='store_true')
    p.add_argument('--lengths',type=int,nargs='+',default=[1,2,4,8])
    p.add_argument('--repeats',type=int)
    a=p.parse_args(argv)
    options={'gallery':['fresh','warm','distill','latched','frozen_head'],'meter':['base'],'refine':['mixed','fine','preview','anchored']}
    a.variant=a.variant or options[a.study][0]
    if a.variant not in options[a.study]: p.error('Bad variant for this study')
    if a.study=='gallery' and a.dataset not in POINTS: p.error('Use a point dataset')
    if a.study=='refine' and a.dataset not in EVENTS: p.error('Use an event dataset')
    graph=a.dataset in POINTS
    if a.mode in ('pointwise','one_step','k10','k40','count_tie') and not graph:p.error('requires a point cloud')
    if a.mode=='constant' and not graph: p.error('constant drive requires point data')
    if a.mode=='instant' and a.study!='refine': p.error('instant requires refine')
    if a.study=='meter' and not graph and a.mode!='spike': p.error('meter event data use spiking modes')
    if a.mode=='analog' and a.variant=='latched': p.error('latched requires a spiking network')
    if graph and a.encoding!='local': p.error('time encoding requires event data')
    if a.encoding=='lag' and (a.study!='refine' or a.mode!='spike'):
        p.error('lag is the temporal replay control')
    if graph and a.plain: p.error('plain is an event control')
    if a.grouped and (graph or a.pilot): p.error('grouped needs a full event benchmark with participant metadata (remove --pilot)')
    for value in (a.size,a.batch,a.epochs,a.width,a.repeats):
        if value is not None and value<1:p.error('positive integer required')
    if not math.isfinite(a.lr):p.error('invalid learning rate')
    if a.study=='meter' and a.width is not None and a.width<3:p.error('meter needs at least three wires')
    if a.width is not None and a.width<2:p.error('need at least two channels')
    if a.mode=='analog' and not graph and (a.q<=0 or a.q&(a.q-1)):p.error('use a power-of-two scale')
    a.size=a.size or ((48 if a.pilot else 1024) if graph else (16 if a.pilot else 64))
    if a.dataset=='dvs' and a.size not in (16,32,64,128):p.error('use 16, 32, 64 or 128 bins')
    a.epochs=a.epochs or (3 if a.pilot else (180 if graph else 80))
    a.width=a.width or (24 if a.pilot else 128)
    a.batch=a.batch or (32 if graph else 128)
    a.repeats=a.repeats or (3 if a.pilot else 100)
    if min(a.epochs,a.size,a.width,a.q,a.repeats,a.lr)<=0 or a.batch<2: p.error('Invalid size')
    if a.size>4096 or a.q>4096 or a.size*a.q>2**22: p.error('outside validated precision range')
    if not a.pilot and a.device!='cuda': p.error('Use CUDA for benchmark runs')
    if a.study=='refine' and (min(a.lengths)<1 or max(a.lengths)>a.size or len(set(a.lengths))!=len(a.lengths)):
        p.error('Use distinct lengths between 1 and T')
    return a

def folder(a):
    extra=f'{a.variant}-s{a.seed}-n{a.size}-d{a.width}-q{a.q}'
    if a.mode!='spike': extra+='-'+a.mode
    if a.study=='refine': extra+=f'-c{a.bits}'
    if a.encoding!='local': extra+='-'+a.encoding
    if a.plain: extra+='-plain'
    if a.grouped:extra+='-grouped'
    return Path(a.out)/('pilot' if a.pilot else 'benchmark')/a.study/a.dataset/extra
