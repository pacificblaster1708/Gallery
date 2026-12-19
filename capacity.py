"""Universal output-pulse caps and exact sparse lookup on a fixed archive."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from codec import bits_for,pack,unpack

METHODS=('fit_cap','trim','random_cap','instant_cap')

def widths(d):
    return sorted({0,1,d,(3*d+3)//4,*((d+i-1)//i for i in (2,4,8,16))})

def match(pair,silent,B):
    """An exact cardinality matching. A dummy assignment means a disconnected output."""
    d=len(silent)
    if not 0<=B<=d or pair.shape!=(d,d):raise ValueError('size of wire budget')
    if B==0:return np.empty(0,int),np.empty(0,int)
    # Real pairs that cannot help can be replaced by silence.
    c=np.empty((2*d-B,2*d-B),float)
    c[:d,:d]=np.minimum(pair,silent)
    c[d:,:d]=silent
    c[:d,d:]=0.
    c[d:,d:]=np.inf
    i,j=linear_sum_assignment(c)
    idx=np.flatnonzero((i<d)&(j<d))
    if len(idx)!=B:raise AssertionError('matching cardinality')
    return i[idx],j[idx]

def select(data,B,T,rule='fit_cap',permutation=None):
    pair,actions,silent=data
    d=len(silent)
    if rule not in METHODS or not 0<=B<=d:raise ValueError('bad capacity choice')
    if rule in ('fit_cap','instant_cap'):
        i,j=match(pair,silent,B)
    else:
        i,j=match(pair,silent,d)
        index=np.argsort(-(silent[j]-pair[i,j]),kind='stable') if rule=='trim' else permutation
        if index is None or not np.array_equal(np.sort(index),np.arange(d)):raise ValueError('priority')
        i,j=i[index[:B]],j[index[:B]]
    keep=pair[i,j]<silent[j]
    i,j=i[keep],j[keep]
    order=np.argsort(j)
    i,j=i[order],j[order]
    lut=actions[i,j,1:T+1]
    objective=silent.sum()+(pair[i,j]-silent[j]).sum()
    return i,j,lut,float(objective)

def serialize(model,d,T):
    i,j,lut,_=model
    w=bits_for(d)
    h=bits_for(T+1)
    v=bits_for(d+1)
    n=len(i)
    if (n>d or len(j)!=n or lut.shape!=(n,T) or len(np.unique(i))!=n or len(np.unique(j))!=n
        or np.any(i<0) or np.any(i>=d) or np.any(j<0) or np.any(j>=d)
        or np.any(lut<np.arange(1,T+1)) or np.any(lut>T+1)):
        raise ValueError('malformed partial router')
    payload,nbits=pack((np.asarray([n]),v),(i,w),(j,w),(lut-1,h))
    # The header is part of the encoded bytes. Decode it before parsing variable-size fields.
    bits=np.unpackbits(np.frombuffer(payload,dtype=np.uint8),bitorder='little')[:v]
    count=int(bits.astype(np.int64)@(1<<np.arange(v)))
    size,u,z,values=unpack(payload,(1,v),(count,w),(count,w),(count*T,h))
    if not all(np.array_equal(a,b) for a,b in ((size,[n]),(u,i),(z,j),(values.reshape(count,T)+1,lut))):
        raise AssertionError('sparse router round trip')
    return payload,nbits

def install(model,g,T):
    """Cache the exact contribution of disconnected outputs for each original record."""
    i,j,lut,_=model
    device=g.device
    as_index=lambda x:torch.as_tensor(x,device=device,dtype=torch.long)
    take=as_index(i)
    subset=g[:,as_index(j)].contiguous()
    bias=((T+1-g).sum(1)-(T+1-subset).sum(1)).contiguous()
    table=torch.nn.functional.pad(as_index(lut),(1,1),value=T+1)
    columns=torch.arange(len(j),device=device)
    def translate(x):
        return table[columns,x.index_select(1,take)]
    def distances(q):
        if not len(i):return bias[None,:].expand(len(q),-1)
        return torch.cdist(q.float(),subset,p=1)+bias[None,:]
    return translate,distances

def keys(distance,k,indices):
    return ((len(indices)+1)*distance.long()+indices).topk(k,dim=1,largest=False,sorted=True).indices

def verify_anchor(x,y,g,T,times,model):
    i,j,lut,obj=model
    lo,hi=g.min(0),g.max(0)
    r=np.full_like(x,T+1)
    table=np.pad(lut,((0,0),(1,1)),constant_values=T+1)
    r[:,j]=table[np.arange(len(i)),x[:,i]]
    a=np.clip(y,lo,hi)
    cost=sum(np.abs(np.clip(np.where(r<=t,r,T+1),lo,hi)-a).sum() for t in times)/len(times)
    if abs(cost-obj)>1.e-6:raise AssertionError('budgeted objective')
    return float(cost)/len(x)

@torch.inference_mode()
def experiment(x,y,g,new,yg,yq,T,cfg,path,translator):
    from hardware import measure
    d=g.shape[1]
    times=[1,2,4,T]
    budgets=widths(d)
    batches={}
    fitted={}
    for kind in ('clock','immediate'):
        fitted[kind]=translator(x,y,g,T,times,kind,components=True)
    perm=np.random.default_rng(926+cfg.seed).permutation(d)
    dev=cfg.device
    G=torch.as_tensor(g,device=dev,dtype=torch.float32)
    new=torch.as_tensor(new,device=dev,dtype=torch.long)
    tags=torch.as_tensor(yg,device=dev,dtype=torch.long)
    test=torch.as_tensor(yq,device=dev,dtype=torch.long)
    k=min(len(g)-1,10)
    ar=torch.arange(len(g),device=dev)
    rank=torch.arange(1,k+1,device=dev)
    den=torch.bincount(tags)[test].clamp_max(k)
    if not bool((den>0).all()):raise ValueError('missing relevant archive record')
    saved={}
    result=[]
    for B in budgets:
        for rule in METHODS:
            info=fitted['immediate' if rule=='instant_cap' else 'clock']
            model=select(info,B,T,rule,perm)
            ids,j,lut,_=model
            payload,nbits=serialize(model,d,T)
            objective=verify_anchor(x,y,g,T,times,model)
            saved[f'{rule}_{B}']=np.frombuffer(payload,np.uint8)
            translate,distance=install(model,G,T)
            out=translate(new)
            # A dense reconstruction on a fixed subset checks every distance, including ties.
            n=min(32,len(new))
            dense=torch.full((n,d),T+1,device=dev,dtype=torch.float32)
            dense[:,torch.as_tensor(j,device=dev)]=out[:n].float()
            direct=torch.cdist(dense,G,p=1)
            if not torch.equal(direct,distance(out[:n])):raise AssertionError('cached silence')
            if rule=='fit_cap' and cfg.device=='cuda' and B in (budgets[0],(d+3)//4,(d+1)//2,d):
                for batch in sorted({1,min(len(new),cfg.batch)}):
                    def scope(size=batch,fn=translate,lookup=distance):
                        return keys(lookup(fn(new[:size])),k,ar)
                    batches.setdefault(batch,{})['cap_'+str(B)]=scope
            for t in times:
                q=torch.where(out<=t,out,T+1)
                count=(q<=T).sum(1)
                ix=keys(distance(q),k,ar)
                good=tags[ix]==test[:,None]
                ap=((good.cumsum(1).double()/rank)*good).sum(1)/den
                result.append(dict(method=rule,cap=B,tick=t,active=len(j),
                    useful_bits=nbits,frame_bytes=len(payload),
                    archive_bits_per_record=bits_for(T+1)*len(j)+bits_for((d-len(j))*T+1),
                    coordinates=len(j),objective=objective,events=float(count.double().mean()),
                    peak=int(count.max()),map10=float(ap.mean()),top1=float(good[:,0].double().mean()),
                    dense_checks=n*len(g) if t==T else 0))
    np.savez_compressed(path/'capacity.npz',**saved)
    profile={}
    if cfg.device=='cuda':
        with np.load(path/'clock.npz') as f:
            full_id=torch.as_tensor(f['source'],device=dev)
            full_lut=torch.as_tensor(f['lut'],device=dev)
        row=torch.arange(d,device=dev)
        for b,functions in batches.items():
            def original(size=b):
                q=full_lut[row,new[:size,full_id]]
                return keys(torch.cdist(q.float(),G,p=1),k,ar)
            functions['dense']=original
            profile[str(b)]=measure(functions,b,cfg.energy)
    return result,profile
