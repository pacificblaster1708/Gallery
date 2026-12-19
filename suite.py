"""Single host H100 queues and statically sharded Slurm arrays. One fit at a time per GPU."""
from __future__ import annotations
import argparse
import concurrent.futures as cf
from dataclasses import dataclass,asdict,replace
import math
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter,defaultdict
from datasets import POINTS,EVENTS,COUNTS,prepare,transfer_sets,required_files
from config import SEEDS,settings,folder
from identity import identity,claim,active,Busy,atomic_json,validate_rows,verify_artifacts

HERE=Path(__file__).resolve().parent
STUDIES=['gallery','meter','refine']
TIERS=['pilot','scout','core','primary','main','full','confirm']

@dataclass(frozen=True)
class Job:
    study:str
    dataset:str
    variant:str
    seed:int
    size:int
    width:int=128
    mode:str='spike'
    bits:int=1
    q:int=32
    encoding:str='local'
    plain:bool=False
    grouped:bool=False
    pilot:bool=False

    def name(self):
        x=f'{self.variant}-s{self.seed}-n{self.size}-d{self.width}-q{self.q}'
        if self.mode!='spike': x+='-'+self.mode
        if self.study=='refine': x+=f'-c{self.bits}'
        if self.encoding!='local': x+='-'+self.encoding
        if self.plain: x+='-plain'
        if self.grouped: x+='-grouped'
        return Path('pilot' if self.pilot else 'benchmark')/self.study/self.dataset/x

    def args(self,a):
        flags=[self.study,'--dataset',self.dataset,'--seed',str(self.seed),'--variant',self.variant,
               '--out',str(a.out),'--data',str(a.data),'--width',str(self.width),'--mode',self.mode,
               '--encoding',self.encoding,'--size',str(self.size),'--q',str(self.q),'--bits',str(self.bits)]
        if self.pilot: flags+=['--pilot','--epochs','2']
        if self.plain: flags+=['--plain']
        if self.grouped: flags+=['--grouped']
        if a.energy: flags+=['--energy']
        if self.study=='refine' and self.pilot: flags+=['--exhaustive']
        return flags

def jobs(study,tier):
    if tier not in TIERS or study not in ['all']+STUDIES:raise ValueError('bad plan selection')
    # Tiers select existing rows. They never add replicates.
    tier={'scout':'core','primary':'core','confirm':'full'}.get(tier,tier)
    alljobs=[]
    if tier=='pilot':
        alljobs=[Job('gallery','objbg','fresh',0,48,width=24,pilot=True),
                 Job('meter','shd','base',0,16,width=24,pilot=True),
                 Job('refine','shd','mixed',0,16,width=24,pilot=True),
                 Job('refine','dvs','mixed',0,16,width=24,pilot=True)]
        alljobs=[replace(j,seed=i) for i in SEEDS for j in alljobs]
    else:
        for i in SEEDS:
            for name in POINTS:
                alljobs.append(Job('gallery',name,'fresh',i,1024))
                if tier!='core':
                    for v in ['warm','distill','latched','frozen_head']:
                        alljobs.append(Job('gallery',name,v,i,1024))
                    for mode in ['analog','constant']:
                        alljobs.append(Job('gallery',name,'fresh',i,1024,mode=mode))
                if tier=='full':
                    for mode in ['pointwise','one_step','k10','k40','count_tie']:
                        alljobs.append(Job('gallery',name,'fresh',i,1024,mode=mode))
                    for w in [64,256]:
                        for v in ['fresh','warm']:
                            alljobs.append(Job('gallery',name,v,i,1024,width=w))
            for name in [*POINTS,*EVENTS]:
                size=1024 if name in POINTS else 64
                alljobs.append(Job('meter',name,'base',i,size))
                if tier!='core':
                    if name in POINTS:
                        for mode in ['analog','constant']:
                            alljobs.append(Job('meter',name,'base',i,size,mode=mode))
                    else:
                        alljobs.append(Job('meter',name,'base',i,size,plain=True))
                if tier=='full':
                    if name in POINTS:
                        for mode in ['pointwise','one_step','k10','k40','count_tie']:
                            alljobs.append(Job('meter',name,'base',i,size,mode=mode))
                    for w in [64,256]:
                        alljobs.append(Job('meter',name,'base',i,size,width=w))
                    if name in EVENTS:
                        alljobs.append(Job('meter',name,'base',i,size,grouped=True))
                        for enc in ['linear','stationary']:
                            alljobs.append(Job('meter',name,'base',i,size,encoding=enc))
                        for t in [32,128]:
                            alljobs.append(Job('meter',name,'base',i,t))
            for name in EVENTS:
                alljobs.append(Job('refine',name,'mixed',i,64))
                if tier!='core':
                    for variant in ['anchored','fine','preview']:
                        alljobs.append(Job('refine',name,variant,i,64))
                    for mode in ['analog','instant']:
                        alljobs.append(Job('refine',name,'mixed',i,64,mode=mode))
                    for bits in [2,3]:
                        alljobs.append(Job('refine',name,'mixed',i,64,bits=bits))
                if tier=='full':
                    for w in [64,256]:
                        alljobs.append(Job('refine',name,'mixed',i,64,width=w))
                    for t in [32,128]:
                        for bits in [1,2]:
                            alljobs.append(Job('refine',name,'mixed',i,t,bits=bits))
                    for q in [8,128]:
                        alljobs.append(Job('refine',name,'mixed',i,64,q=q))
                    alljobs.append(Job('refine',name,'mixed',i,64,plain=True))
                    alljobs.append(Job('refine',name,'mixed',i,64,grouped=True))
                    for enc in ['linear','stationary','lag']:
                        alljobs.append(Job('refine',name,'mixed',i,64,encoding=enc))
    if study!='all': alljobs=[j for j in alljobs if j.study==study]
    paths={j.name() for j in alljobs}
    configs={replace(j,seed=SEEDS[0]) for j in alljobs}
    if len(paths)!=len(alljobs) or set(alljobs)!={replace(j,seed=i) for j in configs for i in SEEDS}:
        raise ValueError('repeated run or incomplete three-seed grid')
    return alljobs

def family(j):
    if j.study!='gallery':return ('single',j.study,j.name().as_posix())
    return (j.study,j.dataset,j.seed,j.mode,j.width,j.size,j.pilot)

def estimate_work(unit):
    """Scheduling hint in weighted training examples, never reported as measured time."""
    j=unit[0][1]
    raw=COUNTS[j.dataset][0] if not j.pilot else 60*(POINTS.get(j.dataset) or EVENTS[j.dataset])
    multiplier=1. if j.dataset in POINTS else .035*(j.size/64)**.8
    if j.dataset=='dvs':multiplier*=6.
    if j.study=='refine':multiplier*=2.8
    total=len(unit)+(.6 if j.study=='gallery' else 0.)
    if j.mode=='analog' and j.dataset in POINTS:multiplier*=.78
    multiplier*={'k40':1.6,'k10':.75,'pointwise':.25}.get(j.mode,1.)
    return total*multiplier*raw

def distribute(items,n):
    """Group shared legacy encoders before deterministic largest-first placement."""
    if n<1:raise ValueError('positive shard count')
    grouped=defaultdict(list)
    for i,j in enumerate(items):grouped[family(j)].append((i,j))
    partitions=[[] for _ in range(n)]
    load=[0.]*n
    for group in sorted(grouped.values(),key=estimate_work,reverse=True):
        slot=min(range(n),key=load.__getitem__)
        partitions[slot].append(group)
        load[slot]+=estimate_work(group)
    return partitions

def state(j,a,deep=False):
    p=a.out/j.name()
    if (p/'summary.json').is_file():
        try:
            info=json.loads((p/'summary.json').read_text())
            cfg=info['config']
            if cfg['energy']!=a.energy:return 'energy-setting'
            args=settings(j.args(a))
            if folder(args)!=p:return 'name-error'
            if cfg!=identity(args):return 'mismatch'
            if json.loads((p/'config.json').read_text())!=cfg:return 'config-changed'
            if json.loads((p/'environment.json').read_text())!=info['system']:return 'environment-changed'
            if 'H100' not in info['system']['device'] or cfg['device']!='cuda':return 'wrong-device'
            validate_rows(info)
            if not verify_artifacts(p,info,deep):return 'damaged'
            return 'done'
        except FileNotFoundError:return 'missing-input'
        except (OSError,ValueError,KeyError,TypeError,StopIteration):
            return 'invalid'
    if active(p/'worker.lock') or active(p/'dispatch.lock'):return 'active'
    if (p/'FAILED').exists():return 'failed'
    if (p/'config.json').exists() or (p/'RUNNING').exists():return 'partial'
    return 'pending'

def preflight(n):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()<n:
        raise RuntimeError(f'Need {n} visible CUDA GPUs, found {torch.cuda.device_count()}')
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if devices==['']:devices=[str(i) for i in range(torch.cuda.device_count())]
    devices=[k.strip() for k in devices[:n]]
    if len(devices)!=n or len(set(devices))!=n:raise ValueError('Ambiguous CUDA_VISIBLE_DEVICES')
    for i,key in enumerate(devices):
        p=torch.cuda.get_device_properties(i)
        print('GPU',key,p.name,round(p.total_memory/(2**30),1),'GiB',flush=True)
        if 'H100' not in p.name or 'MIG' in p.name or key.startswith('MIG-'):
            raise RuntimeError('This benchmark plan requires full H100 GPUs')
    return devices

def env_for(gpu):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1')
    env.setdefault('OMP_NUM_THREADS','3')
    env.setdefault('OPENBLAS_NUM_THREADS','1')
    env.setdefault('MKL_NUM_THREADS','1')
    return env

def launch(j,a,gpu,index,total):
    dest=a.out/j.name()
    dest.mkdir(exist_ok=True,parents=True)
    status=state(j,a)
    if status=='done':return True
    if status not in ('pending','partial','failed'):
        print('Cannot claim',dest,status,flush=True)
        return False
    try:
        with claim(dest/'dispatch.lock'):
            if (dest/'summary.json').is_file():return state(j,a)=='done'
            args=[sys.executable,str(HERE/'run.py')]+j.args(a)
            print(f'[{index+1}/{total}] GPU {gpu} {j.name()}',flush=True)
            with open(dest/'train.log','a',encoding='utf8') as log:
                print('Launch',time.ctime(),args,file=log,flush=True)
                proc=subprocess.Popen(args,env=env_for(gpu),stdout=log,stderr=subprocess.STDOUT)
                try:rc=proc.wait()
                except BaseException:
                    proc.terminate()
                    proc.wait()
                    raise
            if rc or state(j,a)!='done':
                (dest/'FAILED').write_text(f'exit {rc}\n')
                print('FAILED',dest/'train.log',flush=True)
                return False
            (dest/'FAILED').unlink(missing_ok=True)
            return True
    except Busy:
        print('Another process owns',dest,flush=True)
        return False

def run_family(unit,a,gpu,total):
    for i,j in unit:
        if not launch(j,a,gpu,i,total):return False
    return True

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','prepare','verify','run','resume','status','collect','forecast'])
    default=(HERE/'STUDY').read_text().strip() if (HERE/'STUDY').is_file() else 'all'
    p.add_argument('--study',choices=['all']+STUDIES if default=='all' else [default],default=default)
    p.add_argument('--tier',choices=TIERS,default='confirm')
    p.add_argument('--gpus',type=int,default=1)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--energy',action='store_true',help='Exclusive boards only. Keep identical on restart.')
    p.add_argument('--data',type=Path,default=Path(os.environ.get('SNN_DATA','data')))
    p.add_argument('--out',type=Path,default=Path(os.environ.get('SNN_OUT','runs')))
    p.add_argument('--manifest',type=Path)
    p.add_argument('--deep',action='store_true',help='Check every saved artifact hash during status.')
    p.add_argument('--price',type=float,help='Optional price per GPU hour for the forecast')
    a=p.parse_args(argv)
    if min(a.gpus,a.shards)<1 or not 0<=a.rank<a.shards: p.error('bad GPU count or rank')
    if a.price is not None and (a.price<0 or not math.isfinite(a.price)):p.error('bad rate')
    a.data=a.data.resolve()
    a.out=a.out.resolve()
    return a

def input_pairs(items):
    return sorted({(name,j.size) for j in items for name in (j.dataset,)+transfer_sets(j)})

def run_shard(a,units,items,slots):
    bad=[]
    # A family stays on one GPU, so all update variants reuse one legacy checkpoint.
    with cf.ThreadPoolExecutor(len(slots)) as pool:
        queue={}
        it=iter(units)
        def push(gpu):
            unit=next(it,None)
            if unit is not None:
                queue[pool.submit(run_family,unit,a,gpu,len(items))]=(gpu,unit)
        for gpu in slots:push(gpu)
        while queue:
            for f in cf.wait(queue,return_when=cf.FIRST_COMPLETED).done:
                gpu,unit=queue.pop(f)
                if not f.result():
                    bad.append([str(j.name()) for _,j in unit])
                    print('Stopping new launches on this slot.',flush=True)
                else:push(gpu)
    if bad:raise SystemExit('Inspect train.log and rerun with resume: '+str(bad))
    print('Shard complete. Collect once every shard finishes.')

def main():
    a=parse()
    items=jobs(a.study,a.tier)
    units=distribute(items,a.shards)[a.rank]
    parts=[x for group in units for x in group]
    data=input_pairs(items)
    extra=len({family(j) for j in items if j.study=='gallery'})
    print('Jobs',dict(Counter(j.study for j in items)),'total',len(items),
          'distinct classifier fits',len(items)+extra)
    print('Required caches',data)
    if a.manifest:
        a.manifest.parent.mkdir(exist_ok=True,parents=True)
        atomic_json(a.manifest,[dict(index=i,job=asdict(j),path=j.name().as_posix(),args=j.args(a))
                                for i,j in parts])
    if a.action=='plan':
        print('Shard',a.rank,'of',a.shards,'jobs',len(parts),'families',len(units))
        return
    if a.action=='prepare':
        if a.shards!=1:raise ValueError('Prepare once before submitting the array')
        with claim(a.data/'.prepare.lock'):
            for name,size in data:print('Verified',prepare(a.data,name,size),flush=True)
        return
    if a.action=='verify':
        slots=preflight(a.gpus)
        def check(gpu):
            return subprocess.call([sys.executable,str(HERE/'accelerator.py'),'--study',a.study],
                                   env=env_for(gpu))
        with cf.ThreadPoolExecutor(len(slots)) as pool:
            codes=list(pool.map(check,slots))
            if any(codes):raise SystemExit('H100 checks failed: '+str(codes))
        return
    if a.action=='status':
        status=[(state(j,a,a.deep),j) for _,j in parts]
        print(dict(Counter(s for s,_ in status)))
        for st,j in status:
            if st not in ('pending','done'):print(st,j.name())
        return
    if a.action=='forecast':
        from forecast import forecast
        return forecast(a,items,jobs(a.study,'scout'),state,distribute)
    if a.action=='collect':
        if a.shards!=1:raise ValueError('Collect once for all ranks')
        from report import collect
        return collect(a,items,lambda j,o:state(j,o,deep=True))
    if not parts:return
    if active(a.data/'.prepare.lock'):raise SystemExit('Finish data preparation first')
    missing={str(filepath) for _,j in parts for filepath in required_files(settings(j.args(a)))
             if not filepath.is_file()}
    if missing:raise SystemExit('Run prepare first. Missing '+', '.join(sorted(missing)))
    states=[(state(j,a),j) for _,j in parts]
    blocked=[(s,str(j.name())) for s,j in states if s not in ('pending','failed','partial','done')]
    if blocked:raise SystemExit('Incompatible or active jobs. '+str(blocked[:5]))
    todo={j for s,j in states if s!='done'}
    if not todo:
        print('Already finished.')
        return
    units=[[(i,j) for i,j in unit if j in todo] for unit in units]
    run_shard(a,[u for u in units if u],items,preflight(a.gpus))

if __name__=='__main__':main()
