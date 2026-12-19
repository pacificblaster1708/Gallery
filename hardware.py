"""Synchronized resident workloads. Optional NVML measures total board joules, including idle."""
from pathlib import Path
import time
import numpy as np
import torch

def meter():
    import pynvml as nv
    nv.nvmlInit()
    uuid=str(torch.cuda.get_device_properties(0).uuid)
    if not uuid.startswith('GPU-'): uuid='GPU-'+uuid
    handle=nv.nvmlDeviceGetHandleByUUID(uuid)
    name=nv.nvmlDeviceGetName(handle)
    if 'MIG' in str(name): raise RuntimeError('shared board')
    read=lambda: nv.nvmlDeviceGetTotalEnergyConsumption(handle)*1.e-3
    read()
    return read

@torch.inference_mode()
def measure(functions,batch,energy=False,steps=50,warmup=8):
    if not torch.cuda.is_available(): raise RuntimeError('GPU measurements require CUDA')
    rng=np.random.default_rng(316)
    times={k:[] for k in functions}
    meta={}
    for name,fn in functions.items():
        for _ in range(warmup): fn()
        torch.cuda.synchronize()
        before=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        meta[name]=dict(extra_bytes=int(torch.cuda.max_memory_allocated()-before))
    for _ in range(steps):
        for name in rng.permutation(list(functions)):
            fn=functions[name]
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            fn()
            torch.cuda.synchronize()
            times[name].append((time.perf_counter_ns()-start)/1.e6)
    for name,samples in times.items():
        med,p95=np.percentile(samples,[50,95])
        meta[name].update(batch=int(batch),samples_ms=samples,median_ms=float(med),
                          p95_ms=float(p95),items_per_second=float(1000*batch/np.mean(samples)))
    if energy:
        try:
            read=meter()
            for name in functions: meta[name]['energy_J_per_item']=[]
            for _ in range(5):
                for name in rng.permutation(list(functions)):
                    n=max(2,min(100000,int(1500/max(.001,meta[name]['median_ms']))))
                    torch.cuda.synchronize()
                    start=read()
                    for _ in range(n): functions[name]()
                    torch.cuda.synchronize()
                    joules=read()-start
                    if joules<=0: raise RuntimeError('counter unavailable or wrapped')
                    meta[name]['energy_J_per_item'].append(joules/(batch*n))
        except Exception as e:
            for item in meta.values():
                item.pop('energy_J_per_item',None)
                item['energy_unavailable']=str(e)
            print('No usable total board counter:',str(e),flush=True)
    return meta

def arrivals(seq):
    t=seq.size(1)
    return torch.where(seq.bool().any(1),seq.argmax(1)+1,t+1)

@torch.inference_mode()
def retrieval(net,x,g,model,T,cfg,schedules):
    ids,actions,_=model
    g=torch.tensor(g,device=cfg.device).float()
    ids=torch.tensor(ids,device=cfg.device)
    actions=torch.tensor(actions,device=cfg.device).long()
    col=torch.arange(len(ids),device=cfg.device)
    def translate(arr):
        return actions[col,arr[:,ids]]
    def retrieve(q):
        return torch.argsort(torch.cdist(q.float(),g,p=1),dim=1,stable=True)[:,:10]
    deadlines=(1,2,4,T)
    widths=next(r['thresholds'] for r in schedules if r['rule']=='anchor' and r['alpha']==.1)
    def scan_path(arr,prune):
        # Single-query survivor tracing. Dynamic compaction and synchronization count.
        z=translate(arr)
        remain=g
        found=[]
        for tick,width in zip(deadlines,widths):
            q=torch.where(z<=tick,z,T+1).float()
            d=torch.cdist(q,remain,p=1)[0]
            gap=d.kthvalue(10).values+(float('inf') if width is None else width)
            picked=remain[d<=gap]
            if prune:remain=picked
            found.append(picked)
        return found
    res={}
    for b in [1,min(len(x),cfg.batch)]:
        q=torch.tensor(x[:b],device=cfg.device).float()
        t=arrivals(net(q)[1])
        tasks={'lookup':lambda:translate(t),
                        'raw_search':lambda:retrieve(t),
                        'adapted_search':lambda:retrieve(translate(t)),
                        'encoder':lambda:net(q),
                        'raw_end_to_end':lambda:retrieve(arrivals(net(q)[1])),
                        'end_to_end':lambda:retrieve(translate(arrivals(net(q)[1])))}
        if net.mode!='analog':
            tasks.update(direct_encoder=lambda:net.direct(q),
                         direct_end_to_end=lambda:retrieve(translate(net.direct(q)[1])))
        if b==1:tasks.update(full_restarts=lambda:scan_path(t,False),nested_retrieval=lambda:scan_path(t,True))
        res[b]=measure(tasks,b,cfg.energy)
    return res

@torch.inference_mode()
def telemetry(net,x,path,cfg):
    with np.load(Path(path)/'order.npz') as f:
        w=torch.tensor(f['w'],device=cfg.device,dtype=torch.float32)
        c=float(f['b'])
    with np.load(Path(path)/'learned.npz') as f:
        pairs=torch.tensor(f['pairs'],device=cfg.device)
        w2=torch.tensor(f['w'],device=cfg.device,dtype=torch.float32)
        c2=float(f['b'])
    with np.load(Path(path)/'rate.npz') as f:
        wr=torch.tensor(f['w'],device=cfg.device,dtype=torch.float32)
        cr=float(f['b'])
    def rate(s):return s.float().mean((0,1))@wr+cr
    def adaptive(s):
        h=arrivals(s)
        a,b=h[:,pairs[0]],h[:,pairs[1]]
        summed=(2*(a<b).int()+(a==b).int()).sum(0)
        return summed.float()@w2/(2*len(s))+c2
    def sketch(h):
        r=h.roll(1,1)
        return (2*(h<r).int()+(h==r).int()).sum(0)
    def score(h): return sketch(h).float()@w/(2*len(h))+c
    def apply(s): return score(arrivals(s))
    res={}
    for b in [1,min(len(x),cfg.batch)]:
        q=torch.tensor(x[:b],device=cfg.device).float()
        s=net(q)[1]
        tasks={'spike_order':lambda:apply(s),'selected_order':lambda:adaptive(s),'counts':lambda:s.sum((0,1)),
            'rate':lambda:rate(s),'rate_end_to_end':lambda:rate(net(q)[1]),
            'encoder':lambda:net(q),'end_to_end':lambda:apply(net(q)[1])}
        if hasattr(net,'direct') and net.mode!='analog':
            tasks.update(direct_encoder=lambda:net.direct(q),
                direct_end_to_end=lambda:score(net.direct(q)[1]))
        res[b]=measure(tasks,b,cfg.energy)
    return res
