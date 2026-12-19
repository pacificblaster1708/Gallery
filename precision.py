"""From a simultaneous distance-gap limit to bounds on average precision (AP).

This is an audit after fitting. No query label enters calibration, matching or a ranked list.
Category-specific tabs need archive labels. The prefix bound uses distances alone.
"""
import math
from pathlib import Path
import numpy as np
import torch

BIG=1<<56

def shelf(distance,classes,k):
    """Exact stable integer keys. Retain k smallest relevant and k smallest other keys per class."""
    n=distance.size(1)
    if not 1<=k<=n:raise ValueError('cutoff')
    if distance.is_floating_point() and not torch.equal(distance,distance.round()):
        raise ValueError('integer distances required')
    col=torch.arange(n,device=distance.device)
    y=classes.long()
    ids=torch.arange(int(y.max())+1,device=y.device)
    counts=torch.bincount(y)
    if (counts==0).any():raise ValueError('class without archive support')
    largest=int(counts.max())
    i=torch.arange(max(k,largest),device=y.device)[None,:]
    valid=i<counts[:,None]
    starts=counts.cumsum(0)-counts
    groups=torch.argsort(y)[(starts[:,None]+i).clamp_max(n-1)]
    keys=distance.long()*(n+1)+col
    positive=keys[:,groups].masked_fill(~valid[None,:,:],BIG).topk(k,largest=False).values
    # The first k nonmembers must lie within the first k+class_size records.
    lim=min(n,k+largest)
    small,which=keys.topk(lim,largest=False)
    negative=small[:,None,:].masked_fill(y[which][:,None,:]==ids[None,:,None],BIG).topk(k,largest=False).values
    return positive,negative,counts,n,small[:,:min(lim,2*k)]//(n+1)

def bound(s,delta):
    pos,neg,counts,n,_=s
    k=pos.size(-1)
    shift=(n+1)*int(delta)
    if shift<0 or shift>=BIG//4:raise ValueError('bad width')
    j=torch.arange(1,k+1,device=pos.device)
    # An equal numeric score is decided by the archive row id encoded in the low digit.
    def ap(u):
        rank=j+torch.searchsorted(neg.contiguous(),u.contiguous())
        return ((j.double()/rank)*((rank<=k)&(j<=counts[:,None]))).sum(2)/counts.clamp_max(k)
    return ap(pos+shift),ap(pos-shift)

def blind(sorted_dist,k,delta):
    """Rank-prefix capacity argument, independent of labels including support size."""
    batch,n=sorted_dist.shape
    if not 0<=delta or n<k: raise ValueError('sorted input')
    device=sorted_dist.device
    if delta==0:return torch.zeros(batch,device=device,dtype=torch.double)
    j=torch.arange(1,k+1,device=device)
    m=j[None,:]
    prefix=j[:,None]
    valid=(m<=prefix)&(prefix+m<=n)
    before=(prefix-m).clamp(0,n-1)
    after=(prefix+m-1).clamp(0,n-1)
    cross=sorted_dist[:,after]-sorted_dist[:,before]
    cap=torch.where(valid&(cross<=delta),m,0).amax(2)
    # All unknown support sizes. A total at least k contributes as k.
    def tri(z):return z*(z+1)*.5
    u=torch.minimum(prefix,m).double()
    weight=1./j.double()
    weight[:-1]=weight[:-1]-weight[1:]
    benefit=tri(u)-tri((u-cap[:,:,None]).clamp_min(0))
    return ((weight[None,:,None]*benefit).sum(1)/j).amax(1).clamp_max(1.)

def split_radius(a,alpha):
    from fractions import Fraction
    q=Fraction(str(alpha))
    m=len(a)
    rank=m+1-(m+1)*q.numerator//q.denominator
    return math.inf if rank>m else int(torch.kthvalue(a,rank).values)

@torch.no_grad()
def audit(method,paths,oc,g,old_test,yg,yq,k,cal_error,T,cfg,path):
    """Compute both endpoints for every catalog class. Calibration sees pairs only."""
    device=cfg.device
    ticks=[1,2,4,T]
    m=len(oc)
    convert=lambda a:torch.as_tensor(a,device=device)
    archive=convert(g).float()
    def dist(x):return torch.cdist(convert(x).float(),archive,p=1).round().long()
    old=dist(oc)
    def span(q):
        x=dist(q[:m])-old
        return x.amax(1)-x.amin(1)
    actual=torch.stack([span(q) for q in paths]).amax(0)
    projected=convert(2*cal_error).long().amax(1)
    if (projected<actual).any():raise AssertionError('calibration range')
    # alpha=.10, and the same matched calibration rows as the other archive tests.
    specs={'gap':split_radius(actual,.1),'projection':split_radius(projected,.1)}
    # Any two distance gaps differ by no more than twice the full L1 diameter.
    ceiling=2*g.shape[1]*T
    labels=convert(yg).long()
    out=[]
    saved={}
    store={key:[] for key in specs}
    for begin in range(0,len(yq),256):
        end=min(begin+256,len(yq))
        true=convert(old_test[begin:end]).long()
        target=bound(shelf(true,labels,k),0)[0]
        cases=convert(yq[begin:end]).long()[:,None]
        nr=torch.arange(len(cases),device=device)
        lo={key:torch.zeros_like(target) for key in specs}
        hi={key:torch.ones_like(target) for key in specs}
        blocks={key:[] for key in specs}
        for tick,q in zip(ticks,paths,strict=True):
            score=dist(q[m+begin:m+end])
            shift=score-true
            gap=shift.amax(1)-shift.amin(1)
            s=shelf(score,labels,k)
            current=bound(s,0)[0]
            for key,radius in specs.items():
                delta=min(radius,ceiling)
                a,b=bound(s,delta)
                # For a category-free bound we need 2k distances even when the largest group has size < k.
                ordered=s[-1] if s[-1].size(1)==min(score.size(1),2*k) else score.topk(min(score.size(1),2*k),largest=False).values
                blind_cap=blind(ordered,k,delta)
                lo[key]=torch.maximum(lo[key],a)
                hi[key]=torch.minimum(hi[key],b)
                conflict=(lo[key]>hi[key]+1e-10).any(1)
                joint=torch.maximum(hi[key]-current,current-lo[key]).amax(1)
                joint=torch.where(conflict,1.,joint)
                single=torch.maximum(b-current,current-a).amax(1)
                achievable=(current-target).abs()
                realized=achievable[nr,cases[:,0]]
                known=achievable.amax(1)
                failing=((target<a-1e-9)|(target>b+1.e-9)).any(1)
                if ((gap<=delta)&(failing|(known>blind_cap+1.e-9))).any():
                    raise AssertionError('invalid AP envelope')
                if (single>blind_cap+1e-9).any():raise AssertionError('class interval exceeds blind bound')
                blocks[key].append(torch.stack((realized,known,blind_cap,single,joint,gap.double(),
                         (gap>delta).double(),(realized>joint+1.e-9).double(),conflict.double(),
                         failing.double(),(known>joint+1.e-9).double()),1))
        for key in specs:
            store[key].append(torch.stack(blocks[key],1).cpu().numpy())
    for key,radius in specs.items():
        bank=np.concatenate(store[key])
        saved[key]=bank
        all_gap=bank[:,:,6].max(1)>0
        all_fail=bank[:,:,10].max(1)>0
        if np.any(all_fail&~all_gap):raise AssertionError('invalid simultaneous interval')
        for i,t in enumerate(ticks):
            x=bank[:,i,:]
            out.append(dict(method=method,rule=key,tick=t,delta=radius if np.isfinite(radius) else None,
                    unbounded_quantile=not np.isfinite(radius),actual_change=float(x[:,0].mean()),
                    worst_category=float(x[:,1].mean()),blind=float(x[:,2].mean()),
                    category=float(x[:,3].mean()),intersection=float(x[:,4].mean()),
                    conflict=float(x[:,8].mean()),failed=float(x[:,7].mean()),
                    failed_any_category=float(all_fail.mean()),gap_failure=float(all_gap.mean()),
                    below_five_points=float((x[:,4]<=.05+1e-10).mean())))
    np.savez_compressed(Path(path)/('ap-'+method+'.npz'),**saved)
    return out
