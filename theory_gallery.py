"""Constructed retrieval problems. Direct enumerations are independent of the trained networks."""
import itertools
from functools import lru_cache
from fractions import Fraction
import numpy as np
import torch

from config import SEEDS

def plan():
    for seed in SEEDS:
        for d,t,law in itertools.product(range(2,8),[2,4,8],['iid','coupled','silent']):
            yield dict(family='capacity',d=d,t=t,law=law,seed=seed)
        for n,delta,law in itertools.product(range(2,8),[0,1,2],['ties','separated','random']):
            yield dict(family='ap',n=n,delta=delta,law=law,seed=seed)
        for d,s,law in itertools.product([2,3,5,8,12],[3,5,9,17],['iid','coupled','ties']):
            yield dict(family='corners',d=d,s=s,law=law,seed=seed)
        for (d,t),noise in itertools.product([(2,2),(3,2),(2,3),(3,3),(2,4)],
                                              ['none','erasure','heterogeneous','jitter']):
            yield dict(family='wiring',d=d,t=t,noise=noise,seed=seed)
        for m,condition in itertools.product([15,31,63,255],['iid','tied','changed']):
            yield dict(family='inclusion',m=m,condition=condition,seed=seed)

def corners(spec,device,small=False):
    from future import best_gap,distances,surviving
    d,s=spec['d'],spec['s']
    n,N=(5 if small else 64),13
    bits=torch.arange(2**d,device=device)[:,None]>>torch.arange(d,device=device)
    bits=bits%2
    rand=lambda *shape:torch.randint(1,s+1,shape,device=device)
    x,y=rand(n,d),rand(n,d)
    ar=rand(n,N,d)
    if spec['law']=='coupled':ar=ar[:,:,:1].expand(-1,-1,d).contiguous()
    if spec['law']=='ties':ar[:,2:]=ar[:,1:2].clone()
    l,u=ar.amin(1),ar.amax(1)
    radius=(x.clamp(min=l,max=u)-y.clamp(min=l,max=u)).abs().sum(1)
    def width(z):
        deltas=((z-x[:,None]).abs()-(z-y[:,None]).abs()).sum(2)
        return deltas.amax(1)-deltas.amin(1)
    all_points=l[:,None]+(u-l)[:,None]*bits
    full=width(all_points)
    actual=width(ar)
    if not torch.equal(full,2*radius) or bool((actual>full).any()):raise AssertionError('projection range')
    # Reverse the role of record and query boxes and enumerate all possible future corners.
    lo=torch.minimum(x,y)
    hi=torch.maximum(x,y)
    g=ar[0]
    mid,m2,_,_=distances(g,lo,hi)
    pairs=best_gap(mid,m2,torch.arange(N,device=device).expand(n,-1))
    maximum=torch.full_like(pairs,-2*d*s)
    kept=surviving(g,lo,hi,3)
    recovered=0
    for chunk in bits.split(256):
        z=lo[:,None]+(hi-lo)[:,None]*chunk
        q=torch.cdist(z.float(),g[None].float().expand(n,-1,-1),p=1).long()
        maximum=torch.maximum(maximum,(q[:,:,:,None]-q[:,:,None,:]).amax(1))
        winners=q.argsort(dim=2,stable=True)[:,:,:3].flatten(1)
        last=torch.ones_like(kept['joint1'])
        for v in kept.values():
            if not bool(v.gather(1,winners).all() and (v<=last).all()):raise AssertionError('dominance loss')
            last=v
        recovered+=len(chunk)*n
    if not torch.equal(2*maximum,pairs):raise AssertionError('shared completion gap')
    return [dict(trials=n,corners=recovered,record_pairs=n*N*N,
                 max_residual=int((full-2*radius).abs().max()),max_joint_residual=int((2*maximum-pairs).abs().max()),
                 observed_slack=float((full-actual).float().mean()),**{k:float(v.float().mean()) for k,v in kept.items()})]

@lru_cache(maxsize=12)
def legal(d,t):
    S=t+1
    actions=np.array(list(itertools.product(*(range(i,S+1) for i in range(1,S+1)))),dtype=int)
    grid=np.array(list(itertools.product(range(len(actions)),repeat=d)))
    monotone=(np.diff(actions,axis=1)>=0).all(1)[grid].all(1)
    immediate=(actions==np.arange(1,S+1)).all(1)[grid].all(1)
    drop=((actions==np.arange(1,S+1))|(actions==S)).all(1)[grid].all(1)
    return actions,grid,dict(clock=np.ones(len(grid),bool),monotone=monotone,drop=drop,immediate=immediate)

def wiring(spec,device,small=False):
    from gallery import translator,channel_law
    d,T,name=spec['d'],spec['t'],spec['noise']
    S=T+1
    rng=np.random.default_rng(spec['seed']+12)
    x,y,g=[rng.integers(1,S+1,size=(n,d)) for n in (31,31,11)]
    levels={'none':(0.,0),'erasure':(.4,0),'heterogeneous':(.7*(np.arange(d)%2==0),0),'jitter':(0.,2)}
    law=channel_law(d,T,*levels[name])
    times=sorted(set([1,T//2,T]))
    actions,grid,masks=legal(d,T)
    look=torch.tensor(actions,device=device)
    ids=torch.tensor(grid,device=device)
    deadlines=torch.tensor(times,device=device)
    px=torch.tensor(x,device=device)
    py=torch.tensor(y,device=device)
    prob=torch.tensor(law,device=device)
    archive=torch.tensor(g,device=device)
    lo=archive.amin(0)
    hi=archive.amax(0)
    # Compute legal table costs by visiting observations directly, without paired histograms.
    values=torch.zeros(d,d,len(look),2,device=device,dtype=torch.float64)
    for j in range(d):
        f=look[:,None,:,None]
        z=torch.where(f<=deadlines,f,S)
        err=(z.clamp(lo[j],hi[j])-py[:,j][None,:,None,None].clamp(lo[j],hi[j])).abs().double().mean(-1)
        for i in range(d):
            p=prob[i,px[:,i]-1,:]
            values[i,j,:,0]=(err*p).sum(2).mean(1)
            values[i,j,:,1]=((look<S)[:,None,:]*p).sum(2).mean(1)
    costs=torch.stack([sum(values[i,j,ids[:,j]] for j,i in enumerate(perm))
                       for perm in itertools.permutations(range(d))])
    records=[]
    for price in [0.,.125,.5,2.]:
        total=costs[:,:,0]+price*costs[:,:,1]
        for variant,mask in masks.items():
            selected=torch.as_tensor(mask,device=device)
            answer=float(total[:,selected].amin())
            mapping=translator(x,y,g,T,times,kind=variant,emit=price,channel=law)
            err=abs(mapping[-1]-answer)
            if err>2.e-7:raise AssertionError('enumerated assignment mismatch')
            if name=='erasure':
                # Evaluate the clean optimizer under erasure. It must remain optimal, even on a tie.
                ids0,table,_=translator(x,y,g,T,times,kind=variant,emit=price)
                clean_cost=0.
                for j,i in enumerate(ids0):
                    row=int(np.flatnonzero((actions==table[j,1:]).all(1))[0])
                    comp=values[i,j,row]
                    clean_cost+=float(comp[0]+price*comp[1])
                if abs(clean_cost-answer)>2.e-7:raise AssertionError('uniform erasure invariance')
            records.append(dict(method=variant,price=price,translators=int(mask.sum()*len(costs)),
                                optimum=answer,abs_error=err))
    return records

def inclusion(spec,device,small=False):
    n=8 if small else 256
    m=spec['m']
    condition=spec['condition']
    T,D,N,k=8,12,41,3
    x=torch.randint(1,T+2,(n,m+1,D),device=device)
    g=torch.randint(1,T+2,(N,D),device=device)
    y=(x+torch.randint(-1,2,x.shape,device=device)).clamp(1,T+1)
    if condition=='changed':y[:,-1]=T+2-x[:,-1]
    if condition=='tied':g[:N//2]=g[0].clone()
    old=torch.cdist(y.float(),g.float(),p=1).argsort(dim=2,stable=True)[:,:,:k]
    ds=[]
    needed=[]
    for t in (1,2,4,8):
        q=x.masked_fill(x>t,T+1)
        d=torch.cdist(q.float(),g.float(),p=1)
        ds.append(d[:,-1])
        required=d.gather(2,old).amax(2)-d.kthvalue(k,dim=2).values
        needed.append(required)
    all_slack=torch.stack(needed,dim=-1)
    result=[]
    for scale in [(1,1,1,1),(4,3,2,1)]:
        s=torch.tensor(scale,device=device)
        # Integer rescaling avoids 1/3 roundoff at the inclusion boundary.
        scores=(all_slack.long()*(12//s)).amax(-1)
        for alpha in (.05,.1,.2):
            p=Fraction(str(alpha))
            rank=m+1-((m+1)*p.numerator//p.denominator)
            if rank==m+1:cut=torch.full((n,),10**6,device=device)
            else:cut=scores[:,:m].kthvalue(rank,1).values
            # Direct leave-one-out check by counting strict exceedances of the pooled kth threshold.
            count=(scores>scores.kthvalue(rank,1).values[:,None]).sum(1)
            if bool((count>m+1-rank).any()):raise AssertionError('finite rank')
            mask=torch.ones((n,N),device=device,dtype=torch.bool)
            restart=torch.ones(n,device=device,dtype=torch.bool)
            reads=0
            for d,w in zip(ds,scale):
                reads+=int(mask.sum())
                threshold=d.masked_fill(~mask,torch.inf).kthvalue(k,1).values
                full=d.kthvalue(k,1).values
                restart&=((d-full[:,None])*12<=cut[:,None]*w).gather(1,old[:,-1]).all(1)
                mask&=(d-threshold[:,None])*12<=cut[:,None]*w
            nested=mask.gather(1,old[:,-1]).all(1)
            if not torch.equal(restart,scores[:,-1]<=cut) or bool((restart&~nested).any()):
                raise AssertionError('stopped coverage')
            result.append(dict(scale='flat' if scale[0]==1 else 'weighted',alpha=alpha,trials=n,rank=rank,
                         coverage=float(restart.float().mean()),nested=float(nested.float().mean()),
                         average_reads=reads/n,mean_size=float(mask.sum(1).float().mean()),
                         worst_loo_failures=int(count.max()),loo_limit=m+1-rank))
    return result

@torch.no_grad()
def run(spec,device,small=False):
    return {'corners':corners,'wiring':wiring,'inclusion':inclusion,'ap':ap,'capacity':capacity}[spec['family']](spec,device,small)


def ap(spec,device,small=False):
    """Maximize and minimize AP directly over all normalized integral score errors."""
    import precision
    n,delta=spec['n'],spec['delta']
    i=torch.arange(n,device=device)
    if spec['law']=='ties':
        d=torch.randint(0,2,(n,),device=device)
    elif spec['law']=='separated':
        d=3*torch.randperm(n,device=device)
    else:
        d=torch.randint(0,n,(n,),device=device)
    z=(torch.arange(1,1<<n,device=device)[:,None]>>i)&1
    counts=z.sum(1)
    base=delta+1
    errors=(torch.arange(base**n,device=device)[:,None]//(base**i))%base
    ranks=((errors+d)*(n+1)+i).argsort(1)
    good=z[:,ranks].double()
    all_ap=(good*good.cumsum(2)/(1+i)).cumsum(2)
    keys=d*(n+1)+i
    pos=keys.masked_fill(~z.bool(),precision.BIG).sort(1).values
    neg=keys.masked_fill(z.bool(),precision.BIG).sort(1).values
    sortedd=d.sort().values[None,:]
    out=[]
    for k in range(1,n+1):
        shelf=(pos[None,:,:k],neg[None,:,:k],counts,n,sortedd)
        lo,hi=precision.bound(shelf,delta)
        exact=all_ap[:,:,k-1]/counts[:,None].clamp_max(k)
        err=torch.maximum((lo[0]-exact.amin(1)).abs(),(hi[0]-exact.amax(1)).abs())
        unknown=precision.blind(sortedd,k,delta)
        move=(exact-exact[:,:1]).abs().amax()
        if (err>1e-10).any() or (move>unknown+1e-10).any():raise AssertionError('AP extrema')
        out.append(dict(cutoff=k,labelings=len(z),perturbations=len(errors),
                        comparisons=len(z)*len(errors),max_endpoint_error=float(err.max()),
                        actual_maximum=float(move),blind_cap=float(unknown[0]),mismatches=0))
    return out


@torch.no_grad()
def capacity(spec,device,small=False):
    """Every full permutation gives a candidate optimal partial matching for every budget."""
    from gallery import translator
    from capacity import select,serialize,verify_anchor
    d,T=spec['d'],spec['t']
    n=19
    def draw():
        return torch.randint(1,T+2,(n,d),device=device).cpu().numpy()
    x,y,g=draw(),draw(),draw()
    if spec['law']=='coupled':
        x[:,1:]=x[:,:1]
        y[:,1:]=y[:,:1]
    if spec['law']=='silent':
        x[:,::2]=T+1
        g[:,::2]=T+1
    times=list(range(1,T+1))
    P=torch.as_tensor(list(itertools.permutations(range(d))),device=device)
    j=torch.arange(d,device=device)
    out=[]
    for kind in ('clock','immediate'):
        parts=translator(x,y,g,T,times,kind,components=True)
        cost,actions,zero=parts
        # Independently accumulate the cost for each candidate link from actual anchor outputs.
        enter=torch.as_tensor(x,device=device)
        target=torch.as_tensor(y,device=device)
        lo=torch.as_tensor(g.min(0),device=device)
        hi=torch.as_tensor(g.max(0),device=device)
        pred=torch.as_tensor(actions,device=device)[j[None,:,None],j[None,None,:],enter[:,:,None]]
        values=target.clamp(lo,hi)[:,None,:]
        fees=sum(abs(torch.where(pred<=t,pred,T+1).clamp(lo,hi)-values).sum(0) for t in times).double()/len(times)
        allowance=abs(hi-values).sum(0).double()
        if not np.allclose(fees.cpu().numpy(),cost,atol=1.e-8,rtol=0):raise AssertionError('per-link objective')
        if not np.allclose(allowance.cpu().numpy()[0],zero,atol=1.e-8,rtol=0):raise AssertionError('blank assignment')
        savings=(allowance-fees)[P,j].clamp_min(0.)
        by_size=savings.sort(1,descending=True).values.cumsum(1).amax(0)
        optimum=torch.nn.functional.pad(by_size,(1,0))
        if d<=4:
            masks=((torch.arange(2**d,device=device)[:,None]>>j)%2).double()
            grid=savings@masks.T
            for b in range(d+1):
                if abs(float(grid[:,masks.sum(1)<=b].max()-optimum[b]))>1.e-7:
                    raise AssertionError('partial masks')
        curve=[]
        for B in range(d+1):
            rule='instant_cap' if kind=='immediate' else 'fit_cap'
            model=select(parts,B,T,rule)
            _,bits=serialize(model,d,T)
            achieved=verify_anchor(x,y,g,T,times,model)
            wanted=(zero.sum()-float(optimum[B]))/n
            diff=abs(achieved-wanted)
            gain=(zero.sum()/n-achieved)
            curve.append(gain)
            # Construct a single input attaining peak traffic on the full product.
            i0,j0,table,_=model
            observed=np.full((1,d),T+1,dtype=np.int64)
            observed[0,i0]=(table<=T).argmax(1)+1
            lut=np.pad(table,((0,0),(1,1)),constant_values=T+1)
            peak=int((lut[np.arange(len(i0)),observed[0,i0]]<=T).sum())
            if peak!=len(i0):raise AssertionError('peak witness')
            if len(model[0])>B or diff>1.e-7:raise AssertionError('partial optimum')
            out.append(dict(method=kind,cap=B,permutations=len(P),achieved=achieved,minimum=wanted,
               active=len(model[0]),peak=peak,bits=bits,error=diff,gain=gain,mismatches=0))
        if np.any(np.diff(curve)<-1.e-7) or np.any(np.diff(curve,2)>1.e-7):
            raise AssertionError('diminishing returns')
    return out
