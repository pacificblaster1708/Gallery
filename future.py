"""Distribution-free pruning for the eventual translated query. No old query labels are used.
A query may only reveal arrivals at or before the deadline. Distances are exact small integers.
"""
import torch
import numpy as np

def limits(received,ids,table,t,T,mode):
    """received contains sentinel T+1 in every unresolved position of the incoming stream."""
    if not 1<=t<=T or mode not in ('observed','router','emissions'):raise ValueError('horizon')
    d=len(ids)
    x=received[:,ids].long()
    y=table[torch.arange(d,device=x.device),x]
    s=T+1
    if mode=='observed': # Only the output positions and times already emitted.
        known=y<=t
        return torch.where(known,y,t+1),torch.where(known,y,s)
    if mode=='emissions': # The receiver also knows which outputs are possible in the LUT.
        known=y<=t
        lower=table[:,1:].masked_fill(table[:,1:]<=t,s).amin(1)
    else: # Each trigger precommits the eventual output, even if it will arrive later.
        known=x<=t
        lower=table[:,t+1:s+1].amin(1)
    return torch.where(known,y,lower),torch.where(known,y,s)

def distances(g,lo,hi):
    lower=lo[:,None]
    upper=hi[:,None]
    center=g[None].expand(len(lo),-1,-1).clamp(min=lower,max=upper)
    dl=(g[None]-lower).abs()
    dh=(g[None]-upper).abs()
    cheap=(g[None]-center).abs().sum(2)
    high=torch.maximum(dl,dh).sum(2)
    mid2=(dl+dh).sum(2)
    return center,mid2,cheap,high

def best_gap(center,mid2,pivots):
    """Maximum distance(pivot)-distance(record) over all shared completions."""
    v=center.gather(1,pivots[:,:,None].expand(-1,-1,center.shape[2]))
    delta=torch.cdist(v.float(),center.float(),p=1).to(torch.int64)
    return mid2.gather(1,pivots)[:,:,None]-mid2[:,None,:]+2*delta # twice the exact gap

def surviving(g,lo,hi,k,factors=(1,2,4)):
    if not 1<=k<=len(g):raise ValueError('bad cutoff')
    center,mid2,cheap,high=distances(g,lo,hi)
    n=g.shape[0]
    order=high.argsort(dim=-1,stable=True)
    pivots=order[:,:min(n,max(factors)*k)]
    records=torch.arange(n,device=g.device)
    earlier=pivots[:,:,None]<records[None,None,:]
    def precedes(delta,earlier):
        return (delta<0)|((delta==0)&earlier)
    survivors={}
    interval=high.gather(1,pivots[:,:k])[:,:,None]-cheap[:,None,:]
    survivors['independent']=precedes(interval,earlier[:,:k]).sum(1)<k
    rivals=precedes(best_gap(center,mid2,pivots),earlier)
    for m in factors:
        survivors['joint'+str(m)]=rivals[:,:m*k].sum(1)<k
    return survivors

@torch.no_grad()
def audit(x,archive,model,T,k,times,cfg,path):
    """Use full matrices for the audit. Retain a cumulative mask of logically needed records."""
    ids,lut,_=model
    dev=cfg.device
    idx=torch.as_tensor(ids,device=dev,dtype=torch.long)
    tbl=torch.as_tensor(lut,device=dev,dtype=torch.long)
    g=torch.as_tensor(archive,device=dev,dtype=torch.long)
    total={}
    saved={}
    for block in np.array_split(x,max(1,(len(x)+31)//32)):
        raw=torch.as_tensor(block,device=dev,dtype=torch.long)
        q=tbl[torch.arange(len(idx),device=dev),raw[:,idx]]
        oracle=(q[:,None,:]-g).abs().sum(-1).argsort(dim=1,stable=True)[:,:k]
        for mode in ('observed','emissions','router'):
            alive={}
            for t in times:
                prefix=raw.masked_fill(raw>t,T+1)
                lo,hi=limits(prefix,idx,tbl,t,T,mode)
                if not bool(((lo<=q)&(q<=hi)).all()):raise AssertionError('missed feasible completion')
                keep=surviving(g,lo,hi,k)
                previous=None
                for method,mask in keep.items():
                    if previous is not None and (mask&~previous).any():
                        raise AssertionError('stronger condition lost a dominance relation')
                    previous=mask
                    before=alive.get(method,torch.ones_like(mask))
                    alive[method]=mask&before
                    exact=alive[method].gather(1,oracle).all(1)
                    if not bool(exact.all()):raise AssertionError('removed a final translated result')
                    count=alive[method].sum(1)
                    if t==T and not bool((count==k).all()):raise AssertionError('terminal shortlist')
                    key=(mode,method,t)
                    values=torch.stack([before.sum(),count.sum(),(count==k).sum(),(~exact).sum()]).cpu().numpy()
                    total[key]=total.get(key,0)+values
                    saved.setdefault(f'{mode}_{method}_{t}',[]).append(count.cpu().numpy().astype(np.int32))
    np.savez_compressed(path/'future.npz',**{k:np.concatenate(v) for k,v in saved.items()})
    rows=[]
    for (mode,method,t),(before,after,fixed,viol) in total.items():
        rows.append(dict(method=method,access=mode,tick=t,queries=len(x),archive=len(g),
                     previous_fraction=float(before/(len(g)*len(x))),survivors=float(after/len(x)),
                     fraction=float(after/(len(g)*len(x))),determined=float(fixed/len(x)),
                     removed_target=int(viol)))
    return rows
