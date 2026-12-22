"""Exact stop certificate for stable ordered top k under a hard future packet budget."""
import numpy as np
import torch
from pulse_compiler import S,T,DEADLINES


@torch.inference_mode()
def certified(prefix,g,t,budget,k=10):
    """All unused output coordinates may fire from t+1. Ignore future input constraints.

    Returns whether every continuation preserves the current ordered first k, and
    a looser test using a common upper bound on every pairwise gap change.
    No query suffix or label is an argument.
    """
    if not 1<=t<=T or not 1<=k<=len(g):raise ValueError('tick or k')
    if ((prefix>t)&(prefix!=S)).any():raise ValueError('pass only the prefix')
    remaining=budget-(prefix!=S).sum(1)
    if (remaining<0).any():raise ValueError('prefix exceeds limit')
    dist=torch.cdist(prefix.float(),g.float(),p=1)
    ids=dist.argsort(dim=1,stable=True)
    # Adjacent ranks inside top k and the kth against every outsider suffice.
    a=torch.cat([ids[:,:k-1],ids[:,k-1:k].expand(-1,len(g)-k)],1)
    b=ids[:,1:]
    margin=dist.gather(1,b)-dist.gather(1,a)-(b<a).float()
    loose=(margin>=2*(T-t)*remaining[:,None]).all(1)
    if t==T or budget==0:return loose,loose
    # Rank inversion can exploit only silent wires. Positive per-wire score
    # improvements attain their maxima together at the very next legal tick.
    cap=(S-g).float().clamp(max=T-t)
    delta=2*(cap[b]-cap[a]).clamp_min_(0.)
    delta.mul_((prefix==S)[:,None,:])
    m=min(budget,g.shape[1])
    top=delta.topk(m,dim=2).values
    total=(top*(torch.arange(m,device=g.device)<remaining[:,None,None])).sum(-1)
    return (margin>=total).all(1),loose


@torch.inference_mode()
def evaluate_stops(code,gallery,budget,device,ticks=DEADLINES):
    """Offline replay of a feedback stop. No savings in measured runtime implied."""
    g=torch.as_tensor(gallery,device=device,dtype=torch.float32)
    q=torch.as_tensor(code,device=device,dtype=torch.float32)
    k=min(10,len(g)-1)
    stop=np.full(len(q),T,dtype=int)
    summaries=[]
    for t in ticks:
        if t==T:continue
        pre=torch.where(q<=t,q,S)
        cert,loose=torch.cat([torch.stack(certified(z,g,t,budget,k),1)
                             for z in pre.split(16)],0).T.cpu().numpy()
        if np.any(loose&~cert):raise AssertionError('loose inclusion')
        stop[cert]=np.minimum(stop[cert],t)
        frozen=torch.where(torch.as_tensor(stop<=t,device=device)[:,None],
                           torch.where(q<=torch.as_tensor(stop,device=device)[:,None],q,S),pre)
        def top(x):return torch.cdist(x,g,p=1).argsort(dim=1,stable=True)[:,:k]
        if not torch.equal(top(pre),top(frozen)):raise AssertionError('intermediate exit')
        summaries.append(dict(tick=t,certified=float(cert.mean()),loose=float(loose.mean()),
                              stopped=float((stop<=t).mean())))
    truncated=np.where(code<=stop[:,None],code,S)
    if not torch.equal(top(q),top(torch.as_tensor(truncated,device=device,dtype=q.dtype))):
        raise AssertionError('terminal exit')
    saved=(truncated!=code).sum(1)
    return summaries,dict(mean_stop=float(stop.mean()),saved_pulses=float(saved.mean()),
                          positive_savings=float((saved>0).mean()),ordered_topk_exact=1)
