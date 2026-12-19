"""Preflight on the assigned H100. Synthetic tensors are confined to correctness checks."""
from __future__ import annotations
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from nets import Graph,Packets,seed_all

def step(model,x,y,loss_fn=None,teacher=None):
    optimizer=torch.optim.AdamW(model.parameters(),.002)
    z,s=model(x)
    loss=F.cross_entropy(z,y,label_smoothing=.05)
    if loss_fn is not None:loss=loss_fn(model,x,y,z,s,loss,0)
    if teacher is not None:
        with torch.no_grad():old=teacher(x)[1]
        loss=loss+((1-s).cumprod(1)-(1-old).cumprod(1)).abs().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
    optimizer.step()
    if not loss.isfinite():raise ValueError('nonfinite preflight')
    return s.detach()

def point_check(dev,old_required):
    from nets import two_phases
    a,b=torch.meshgrid(*(torch.arange(-32,33,device=dev)/8,)*2,indexing='ij')
    n,h=two_phases(a,b,4,4)
    v=torch.zeros_like(a)
    pulses=[]
    for d in [a]*4+[b]*4:
        v=v+d
        pulses.append((v>=1).long())
        v=v-pulses[-1]
    s=torch.stack(pulses,0)
    first=torch.where(s.any(0),s.argmax(0)+1,9)
    if not (torch.equal(n,s.sum(0)) and torch.equal(h,first)):
        raise AssertionError('direct graph evaluation')
    y=torch.arange(32,device=dev)%40
    x=torch.randn(32,1024,3,device=dev)
    old=Graph(40,256).to(dev).eval() if old_required else None
    spikes=step(Graph(40,256).to(dev),x,y,teacher=old)
    from nets import route_response,gradient_audit
    h=torch.tensor([.51,.72],device=dev).reshape(1,1,1,2).requires_grad_()
    u,v=[route_response(h,4,changed) for changed in (False,True)]
    if not torch.equal(u,v) or torch.equal(torch.autograd.grad(u.sum(),h)[0],torch.autograd.grad(v.sum(),h)[0]):
        raise AssertionError('same forward, different surrogate')
    alternative=Graph(40,128,mode='count_tie').to(dev)
    step(alternative,x,y)
    if len(gradient_audit(alternative,x[:8].cpu().numpy(),np.arange(8),'new'))!=4:
        raise AssertionError('local gradients')
    del alternative
    # Largest neighborhood enabled by the plan.
    probe=Graph(40,128,mode='k40').to(dev)
    _=step(probe,x,y)
    probe.eval()
    logits,h,c=probe.direct(x)
    if not bool(logits.isfinite().all() and ((h>=1)&(h<=9)&(c>=0)&(c<=8)).all()):
        raise AssertionError('collapsed graph range')
    if not bool(((spikes==0)|(spikes==1)).all()):raise AssertionError('nonbinary graph trace')

def retrieval_check(dev):
    from precision import shelf,bound,blind
    from capacity import select,install,keys,serialize
    from gallery import translator
    from theory_gallery import capacity
    capacity(dict(d=4,t=4,law='coupled'),dev)
    rng=np.random.default_rng(192)
    x,y,g=[rng.integers(1,10,(47,32)) for _ in range(3)]
    parts=translator(x,y,g,8,[1,2,4,8],components=True)
    G=torch.as_tensor(g,dtype=torch.float32,device=dev)
    idx=torch.arange(len(g),device=dev)
    for budget in (0,1,9,32):
        route=select(parts,budget,8)
        serialize(route,32,8)
        translate,distance=install(route,G,8)
        query=translate(torch.as_tensor(x,device=dev))
        full=torch.full_like(G,9.)
        full[:,torch.as_tensor(route[1],device=dev)]=query.float()
        dense=torch.cdist(full,G,p=1)
        if not torch.equal(dense,distance(query)):raise AssertionError('partial search')
        expected=torch.argsort(dense,dim=1,stable=True)[:,:10]
        if not torch.equal(expected,keys(distance(query),10,idx)):
            raise AssertionError('integer top-k order')
    n=94
    d=torch.randint(0,256,(117,n),device=dev)
    y=torch.arange(n,device=dev)%40
    s=shelf(d,y,10)
    p=bound(s,0)[0]
    lo,hi=bound(s,9)
    mask=blind(d.topk(20,largest=False).values,10,9)
    if (torch.maximum(hi-p,p-lo).amax(1)>mask+1.e-9).any():raise AssertionError('rank audit')

def meter_check(dev):
    from wiring import firsts,library
    import table_shift
    R=torch.eye(40,device=dev,dtype=torch.double)
    p=torch.rand(12,40,device=dev,dtype=torch.double).softmax(1)
    x,err,_=table_shift.solve(R,p,p,dev)
    np.testing.assert_allclose(np.trace(x,axis1=1,axis2=2),1.,atol=1.e-9)
    from theory_meter import audit,crossing,bank
    bank(dict(d=4,k=4,law='confounded',seed=3),dev)
    audit(dict(k=4,m=256,n=128),dev,True)
    crossing(dict(horizon=32,start=8,alpha=.01),dev)
    from hardware import arrivals
    s=torch.randint(0,2,(125,64,91),device=dev)
    s[:9]=0
    h=firsts(s.cpu().numpy())
    y=np.arange(len(s))%5
    _,ref=library(h,y,5,'cpu')
    _,got=library(h,y,5,dev)
    np.testing.assert_array_equal(ref,got)
    np.testing.assert_array_equal(h+1,arrivals(s.float()).cpu().numpy())
    y=torch.arange(128,device=dev)%35
    x=torch.randint(0,16,(128,128,70),device=dev).float()
    step(Packets(35,128).to(dev),x,y)

def refine_check(dev):
    from theory_refine import address
    from feedback import prefix,complete,decode
    address(dict(q=3,length=4,p=.25),dev)
    choices=torch.arange(61,device=dev)
    matrix=torch.eye(61,device=dev)
    for bits in range(7):
        codes=prefix(choices,6,bits)
        recovered=decode(codes,complete(matrix,codes,bits),bits,6)
        if not torch.equal(choices,recovered):raise AssertionError('non-power-of-two addresses')
    from temporal import RawPolicy
    from hidden import cover
    frame=torch.randint(0,2,(32,128,512),device=dev).float()
    a0=torch.arange(125,device=dev)
    p=RawPolicy(512,recurrent=True).to(dev)
    v=p(frame,torch.zeros(32,125,5,device=dev),a0,a0+4)
    v.square().mean().backward()
    if not all(w.grad.isfinite().all() for w in p.parameters()):raise AssertionError('recurrent policy')
    h=cover(torch.ones(8,128,device=dev,dtype=torch.float64),8,4)
    if not bool((h[:,-1]==32).all()):raise AssertionError('coverage')
    from splice import windows,splice,replay,subrange
    from refine import quant,paired_loss,online,budget_online
    from transport import sensor_reply
    for t in [1,7,32,64,128]:
        a,b=windows(t,sorted(set((1,min(t,4),min(t,8),t))),dev)
        x=torch.randint(-64,65,(4,t,31),device=dev)
        y=torch.randint(-64,65,(4,t,31),device=dev)
        for edge in (None,(x.flip(1),y.flip(1))):
            ref=replay(x,y,32,a,b,edges=edge)
            z=splice(x,y,32,a,b,edge)[1]
            direct=subrange(x,y,32,a,b,edge)
            if not torch.equal(z,ref) or not torch.equal(direct,ref):raise AssertionError('H100 replay')
    n=128
    x=torch.randint(0,4,(n,128,70),device=dev).float()
    y=torch.arange(n,device=dev)%35
    model=Packets(35,128,32,encoding='lag').to(dev)
    lengths=[1,2,4,8]
    step(model,x,y,paired_loss('anchored',1,lengths))
    a,b=windows(128,lengths,dev)
    model.eval()
    with torch.no_grad():
        low=x.clamp_max(1)
        u,v=quant(model,low),quant(model,x)
        edges=(model.drive(x,low).long(),model.drive(low,x).long())
        out=splice(u,v,32,a,b,edges)[1]
        for j in [0,127,len(a)//2,len(a)-1]:
            merged=low.clone()
            l,r=int(a[j]),int(b[j])
            merged[:,l:r]=x[:,l:r]
            if not torch.equal(out[:,j],model(merged)[1].sum(1)):raise AssertionError('lag mismatch')
        def reply(index,length):
            pos=index[:,None]+torch.arange(length,device=dev)[None,:]
            return x[torch.arange(n,device=dev)[:,None],pos]
        policy=lambda f:f[:,:,8]
        online(model,policy,low,4,1,reply)
        budget_online(model,policy,low,lengths,1,280,lambda i:sensor_reply(x,1,a,b,i))

def vision_check(dev,study):
    n,t=128,128
    y=torch.arange(n,device=dev)%11
    x=torch.randint(0,12,(n,t,512),device=dev).float()
    if study=='meter':
        step(Packets(11,128,32,vision=True).to(dev),x,y)
    else:
        from refine import paired_loss,quant,all_edits,frame_features
        from splice import windows
        m=Packets(11,128,32,vision=True).to(dev)
        step(m,x,y,paired_loss('mixed',1,[1,2,4,8]))
        m.eval()
        with torch.no_grad():
            u=quant(m,x.clamp_max(1))
            features,_=frame_features(m,x.clamp_max(1),u,1)
            if features.shape!=(n,t,26):raise ValueError('vision features')
            a,b=windows(t,[4],dev)
            a,b=a[[0,7,-1]],b[[0,7,-1]]
            _,expect=all_edits(m,u,quant(m,x),a,b)
            for j in range(3):
                mix=x.clamp_max(1)
                mix[:,a[j]:b[j]]=x[:,a[j]:b[j]]
                if not torch.equal(expect[:,j],m(mix)[1].sum(1)):
                    raise ValueError('vision frame disagreement')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=['all','gallery','meter','refine'],default='all')
    study=p.parse_args().study
    props=torch.cuda.get_device_properties(0)
    if 'H100' not in props.name:raise RuntimeError('An H100 is required')
    seed_all(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    if study in ('all','gallery','meter'):point_check('cuda',study!='meter')
    if study in ('all','gallery'):retrieval_check('cuda')
    if study in ('all','meter'):meter_check('cuda')
    if study in ('all','refine'):refine_check('cuda')
    if study!='gallery':vision_check('cuda',study)
    torch.cuda.synchronize()
    print(json.dumps(dict(status='preflight passed',study=study,device=props.name,
        peak_bytes=torch.cuda.max_memory_allocated(),torch=str(torch.__version__),cuda=torch.version.cuda)))

if __name__=='__main__':main()
