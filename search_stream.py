"""Hard-budget archive search experiments; labels are only read by the evaluator."""
import time
import numpy as np
import torch
from follow_data import baselines,baseline_mappings
from pulse_compiler import T,S,DEADLINES,Compiler,cap_stream,clock_replay,check_stream,feature,kernel_fit,center
from gallery import translator
from capacity import select
from retrieval_controls import tie_expectation


def frame(code):
    """One count byte per tick followed by one byte per old-wire ID."""
    if len(code)>255:raise ValueError("byte protocol limit")
    buf=bytearray()
    for t in range(1,S):
        j=np.flatnonzero(code==t)
        buf.append(len(j));buf.extend(j.astype(np.uint8).tobytes())
    return bytes(buf)


def decode(buf,d):
    out=np.full(d,S,dtype=np.int32)
    i=0
    for t in range(1,S):
        if i>=len(buf):raise ValueError('truncated header')
        size=buf[i];i+=1
        for j in buf[i:i+size]:
            if j>=d or out[j]!=S:raise ValueError('duplicate or invalid wire')
            out[j]=t
        i+=size
    if i!=len(buf):raise ValueError('bad length')
    return out


def fitted_cap(cost,x,B):
    i,j,lut,_=select(cost,B,T)
    out=np.full_like(x,S)
    live=x[:,i]
    out[:,j]=np.where(live<=T,lut[np.arange(len(j)),np.minimum(live,T)-1],S)
    return out


class Evaluator:
    def __init__(self,d,device):
        self.device=device
        self.g=torch.as_tensor(d['og'],device=device,dtype=torch.float32)
        self.yg=d['yg'].astype(int);self.yq=d['yq'].astype(int)
        self.k=min(10,len(self.g)-1)
        self.denom=np.minimum(self.k,np.bincount(self.yg)[self.yq])
        if np.any(self.denom==0):raise ValueError('class absent in archive')
        self.old=self.dist(d['oq'])
        self.ids=np.argsort(self.old,axis=1,kind='stable')[:,:self.k]

    def dist(self,q):
        x=torch.as_tensor(q,dtype=torch.float32,device=self.device)
        return torch.cdist(x,self.g,p=1).cpu().numpy()

    def measure(self,q,direct=False):
        d=q if direct else self.dist(q)
        order=torch.as_tensor(d,device=self.device).argsort(dim=1,stable=True)[:,:self.k].cpu().numpy()
        hits=self.yg[order]==self.yq[:,None]
        ap=(hits*hits.cumsum(1)/np.arange(1,self.k+1)).sum(1)/self.denom
        ties=tie_expectation(d,order,self.yg,self.yq,self.k)[0]
        overlap=(order[:,:,None]==self.ids[:,None,:]).any(2).mean(1)
        kth=np.take_along_axis(d,order[:,-1:],axis=1)
        tied=((d<=kth).sum(1)>self.k)
        # Mean squared gap error over all ordered pairs = 2 Var(discrepancy).
        residual=d-self.old
        return dict(ap=ap,tie_ap=ties,top1=hits[:,0].astype(float),overlap=overlap,
                    gap_mse=2*residual.var(1,dtype=np.float64),cutoff_tie=tied.astype(float))


def bench(model,routes,x,g,B,device,repeats,expected):
    """Resident, synchronized translation + complete four-deadline retrieval, fixed shapes."""
    from hardware import measure
    if device!='cuda':return {}
    G=torch.as_tensor(g,device=device,dtype=torch.float32)
    tables={m:[torch.as_tensor(v,device=device,dtype=torch.long) for v in routes[m][:2]]
            for m in ('clock','drop')}
    cols=torch.arange(x.shape[1],device=device)
    ticks=torch.arange(1,S,device=device)
    def fixed(z,m):
        ids,lut=tables[m]
        y=lut[cols,z[:,ids]]
        # Lexicographic time/ID truncation, equivalent to accepting while credit remains.
        rank=torch.argsort(torch.argsort(y,dim=1,stable=True),dim=1,stable=True)
        return torch.where(rank<B,y,S)
    def matched(z):
        ceiling=(fixed(z,'drop')[:,:,None]<=ticks).sum(1)
        return model.forward(z,B,ceiling=ceiling)
    def final(z):
        return [torch.argsort(torch.cdist(torch.where(z<=t,z,S).float(),G,p=1),
                              dim=1,stable=True)[:,:10] for t in DEADLINES]
    logs={}
    for count in (1,min(len(x),32)):
        z=torch.as_tensor(x[:count],device=device,dtype=torch.long)
        senders={'gap':lambda:model.forward(z,B),'clock':lambda:fixed(z,'clock'),
                 'drop':lambda:fixed(z,'drop'),'gap_under_drop':lambda:matched(z)}
        tasks={}
        for name,fn in senders.items():
            if not np.array_equal(fn().cpu().numpy(),expected[name][:count]):
                raise AssertionError('benchmark parity '+name)
            tasks[name+'_sender']=fn
            tasks[name+'_path']=lambda fn=fn:final(fn())
        logs[str(count)]=measure(tasks,count,steps=repeats,warmup=3)
    return logs


@torch.inference_mode()
def run(d,seed,tier,device):
    import score_index
    x,g=d['nq'],d['og']
    D=x.shape[1];primary=min(64,D)
    budgets=sorted(set(min(i,D) for i in dict(pilot=[64],core=[32,64,128],
                                               full=[8,16,32,64,96,128])[tier]))
    # Prevent leakage into every fitting path, even when more arrays exist.
    train={k:d[k] for k in ('na','oa','og')}
    route=baseline_mappings(train)
    base=baselines({**train,'nq':x,'oq':d['oq']},mappings=route)
    cost=translator(train['na'],train['oa'],g,T,DEADLINES,'clock',components=True)
    source=Compiler(train['na'],train['oa'],g,device)
    coord=Compiler(train['na'],train['oa'],g,device,'coordinate')
    if tier=='full':
        neighbor=Compiler(train['na'],train['oa'],g,device,'neighbors')
        shuffled=Compiler(train['na'],np.random.default_rng(27+seed).permutation(train['oa']),g,device)
        part=Compiler(train['na'][::2],train['oa'][::2],g,device)
    evaluation=Evaluator(d,device)
    records=[];paired=[];benchmarks={};stops=[]
    def evaluate(name,paths,cap,stream,direct=False,incoming=x):
        if stream:
            code=paths[-1];check_stream(code,incoming,cap)
            if not np.array_equal(paths,clock_replay(code)):raise AssertionError('retraction')
            for row in code[:32]:
                buf=frame(row)
                if not np.array_equal(decode(buf,D),row) or len(buf)!=T+int((row<=T).sum()):
                    raise AssertionError('frame')
        vals=[]
        for tick,v in zip(DEADLINES,paths):
            r=evaluation.measure(v,direct)
            if stream:
                pulses=(v<=tick).sum(1)
                r.update(pulses=pulses,bytes=pulses+tick)
            vals.append(r)
            row=dict(method=name,budget=cap,tick=tick,stream=int(stream),
                     **{k:float(a.mean()) for k,a in r.items()})
            if stream:row['peak']=int(r['pulses'].max())
            records.append(row)
        avg={k:np.stack([r[k] for r in vals]).mean(0) for k in vals[0]}
        avg.pop('pulses',None);avg.pop('bytes',None)
        summary=dict(method=name,budget=cap,tick=0,stream=int(stream),
                     **{k:float(a.mean()) for k,a in avg.items()})
        if stream:
            summary.update(final_pulses=float(vals[-1]['pulses'].mean()),final_bytes=float(vals[-1]['bytes'].mean()),
                           peak=int(vals[-1]['pulses'].max()))
        records.append(summary)
        return avg
    oracles={m:evaluate(m,base[m],-1,False) for m in ['dense_ridge','procrustes','old_prefix','old_full']}
    # Unrestricted ranking from the same fitted teacher. This can revise its answers,
    # depends on the archive and is not an upper bound on category AP.
    na,oa,og,q=[torch.as_tensor(v,dtype=torch.float32) for v in (train['na'],train['oa'],g,x)]
    target=center(torch.cdist(oa,og,p=1))
    direct=[]
    for t in DEADLINES:
        weight,bias=kernel_fit(feature(na,t),target,1.)
        direct.append((feature(q,t)@weight+bias).numpy())
    oracles['score_ridge']=evaluate('score_ridge',direct,-1,False,True)
    del direct
    for B in budgets:
        codes={m:cap_stream(base[m][-1],x,B) for m in ['wire','clock','drop','unchanged']}
        codes.update(refit=fitted_cap(cost,x,B),gap=source.emit(x,B),no_wait=source.emit(x,B,wait=False),
                     coordinate=coord.emit(x,B))
        # Paired-prefix test: no more pulses than suppression at every prefix of each query.
        ceiling=(codes['drop'][:,:,None]<=np.arange(1,S)).sum(1)
        limit=torch.as_tensor(ceiling,device=device)
        for name,model,wait in [('gap_under_drop',source,True),('coordinate_under_drop',coord,True),
                                ('no_wait_under_drop',source,False)]:
            codes[name]=model.emit(x,B,wait=wait,ceiling=limit)
            if not np.all((codes[name][:,:,None]<=np.arange(1,S)).sum(1)<=ceiling):
                raise AssertionError('matched cumulative pulses')
        if tier=='full':
            codes.update(rank_boost=neighbor.emit(x,B),late=source.emit(x,B,late=True),
                         shuffled=shuffled.emit(x,B),half_anchor=part.emit(x,B))
        metrics={m:evaluate(m,clock_replay(y),B,True) for m,y in codes.items()}
        for name in ('gap','gap_under_drop'):
            for ref,v in {**metrics,**oracles}.items():
                if name==ref:continue
                a=metrics[name];diff=a['ap']-v['ap']
                paired.append(dict(method=name,budget=B,reference=ref,tick=0,delta_ap=float(diff.mean()),
                    delta_tie_ap=float((a['tie_ap']-v['tie_ap']).mean()),delta_overlap=float((a['overlap']-v['overlap']).mean()),
                    wins=float((diff>1e-10).mean()),losses=float((diff< -1e-10).mean()),
                    harm=float(np.maximum(-diff,0).mean()),queries=len(x)))
        if B==primary:
            repeats=30 if tier=='full' else 10
            from stability import evaluate_stops
            for m in ['drop','clock','gap','gap_under_drop']:
                benchmarks[m]=score_index.assess(codes[m],g,device=device,ticks=DEADLINES,repeats=repeats)
                trace,exit_stats=evaluate_stops(codes[m],g,B,device)
                for step in trace:stops.append(dict(method=m,budget=B,**step,**exit_stats))
            benchmarks['sender_and_path']=bench(source,route,x,g,B,device,repeats,codes)
            if tier=='full':
                # Freeze every fitted parameter. The same perturbed input goes to every sender.
                from gallery import apply
                from retrieval_controls import transmission
                for law,level in [('loss',.2),('delay',2),('shared',.25)]:
                    noisy=transmission(x,T,T,np.random.default_rng(8032+seed),law,level)
                    fixed={m:cap_stream(apply(noisy,route[m]),noisy,B) for m in ['drop','wire','clock']}
                    limit=torch.as_tensor((fixed['drop'][:,:,None]<=np.arange(1,S)).sum(1),device=device)
                    fixed.update(gap=source.emit(noisy,B),gap_under_drop=source.emit(noisy,B,ceiling=limit),
                                 coordinate_under_drop=coord.emit(noisy,B,ceiling=limit))
                    for m,y in fixed.items():
                        evaluate('fault_'+law+'_'+m,clock_replay(y),B,True,incoming=noisy)
    return dict(rows=records,paired=paired,benchmarks=benchmarks,stops=stops,
                sender_bytes=source.storage,provenance=d['metadata'])
