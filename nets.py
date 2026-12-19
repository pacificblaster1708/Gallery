"""Graph classifier, packet classifier, and shared evaluation utilities."""
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def seed_all(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def step(x):
    # Closed threshold, triangular surrogate of unit half-width.
    y=x.clamp(-1,1)
    s=y-.5*y*y.abs()
    return (x>=0).to(x.dtype)+(s-s.detach())

def quantize(x,scale):
    y=x*scale
    return y.round().detach()+(y-y.detach())

def response(x,ticks):
    v=torch.zeros_like(x)
    spikes=[]
    for _ in range(ticks):
        v=v+x
        s=step(v-1)
        v=v-s.detach()
        spikes.append(s)
    return torch.stack(spikes,dim=1)

def canonical_order(x):
    """Lexicographic xyz order without quantizing coordinates or inspecting labels."""
    if x.ndim!=3 or x.size(-1)!=3:raise ValueError('expected an xyz cloud')
    ix=torch.arange(x.size(1),device=x.device).expand(x.size(0),-1)
    for axis in (2,1,0):
        val=x[:,:,axis].gather(1,ix)
        ix=ix.gather(1,torch.argsort(val,dim=1,stable=True))
    return x.gather(1,ix[:,:,None].expand_as(x))

def direct_block(v,d,m):
    # Compute in binary64 from the same already-rounded phase drives.
    # v can be larger than one after a previous suprathreshold drive.
    if m<0:raise ValueError('length')
    v=v.double()
    d=d.double()
    pos=torch.where(d>0,d,1.)
    j=((1-v)/pos).ceil().clamp(1,m+1)
    j=torch.where(d>0,j,torch.where(v+d>=1.,1.,float(m+1)).double())
    negative=v/torch.where(d<=0,1-d,1.)
    c=torch.where(d<=0,negative.floor(),
        torch.where(d<1,(v+d*m).floor(),m+1-j)).clamp(0,m)
    return c,v+d*m-c,j.clamp(1,m+1)

def two_phases(a,b,m,n):
    if m<1 or n<0:raise ValueError('length')
    x,v,first=direct_block(torch.zeros_like(a),a,m)
    y,_,later=direct_block(v,b,n)
    return (x+y).long(),torch.where(x>0,first,m+later).long()


def first_count_winner(h,ticks):
    """First neighbor maximizing the quantized count. Only used for a surrogate gradient."""
    with torch.no_grad():
        v=h.amax(-1)
        count=(ticks*v).floor_().clamp_(0,ticks)
        threshold=(count/ticks).masked_fill_(count==0,-torch.inf)
        candidates=(h>=threshold.unsqueeze(-1))
        return candidates.to(torch.uint8).argmax(-1)

def route_response(h,ticks,by_count):
    v=h.max(-1).values.transpose(1,2)
    if not by_count:return response(v,ticks).mean(1)
    # Same hard output by construction. Only the gradient carrier changes.
    idx=first_count_winner(h,ticks)
    chosen=h.gather(-1,idx.unsqueeze(-1)).squeeze(-1).transpose(1,2)
    hard=response(v.detach(),ticks).mean(1)
    alternate=response(chosen,ticks).mean(1)
    return hard+(alternate-alternate.detach())

@torch.no_grad()
def local_slope(u,ticks):
    v=torch.zeros_like(u)
    total=torch.zeros_like(u)
    for t in range(1,ticks+1):
        v=v+u
        total=total+t*(1-(v-1).abs()).clamp_min(0)
        v=v-(v>=1).to(v.dtype)
    return total/ticks

@torch.no_grad()
def gradient_audit(model,x,idx,role):
    """One fixed validation subset, per-cell Jacobians with unit upstream coefficient."""
    if model.mode in ('analog','pointwise'):return []
    device=next(model.parameters()).device
    sample=np.asarray(idx[:min(8,len(idx))])
    current=torch.as_tensor(x[sample],device=device,dtype=torch.float32)
    if not len(current):raise ValueError('empty validation sample')
    records=[]
    def examine(layer,ticks):
        def hook(module,inputs,h):
            v,a=h.max(-1)
            b=first_count_winner(h,ticks)
            w=h.gather(-1,b.unsqueeze(-1)).squeeze(-1)
            count=lambda u:(u*ticks).floor().clamp(0,ticks)
            if not torch.equal(count(v),count(w)):raise AssertionError('inconsistent quantized winner')
            p,q=local_slope(v,ticks),local_slope(w,ticks)
            changed=a!=b
            # Squared distance is a sum on different axes and zero on a common axis.
            sq=changed*(p*p+q*q)
            avg=lambda z:float(z.double().mean())
            records.append(dict(method=role,layer=layer,ticks=ticks,queries=len(sample),
                cells=v.numel(),rerouted=avg(changed),flat=avg(count(v)==0),
                same_derivative=avg(sq==0),first_zero=avg(p==0),tied_zero=avg(q==0),
                rms_jacobian=float(sq.double().mean().sqrt()),gradient_mass=avg(p),tied_mass=avg(q)))
        return hook
    hooks=[layer.norm.register_forward_hook(examine(i,layer.ticks)) for i,layer in enumerate(model.blocks,1)]
    try:model.eval()(current)
    finally:
        for hook in hooks:hook.remove()
    return records

class Edges(nn.Module):
    def __init__(self,d,h,k,ticks,analog=False,count_tie=False):
        super().__init__()
        self.k=k
        self.analog=analog
        self.count_tie=count_tie
        self.ticks=ticks
        self.map=nn.Linear(d*2,h,bias=False)
        self.norm=nn.BatchNorm2d(h)

    def forward(self,x,closed=False):
        b,n,d=x.shape
        with torch.no_grad():
            m=x.square().sum(2)
            dist=m[:,:,None]+m[:,None,:]-2*(x@x.transpose(1,2))
            # Row index is a deterministic tie breaker for spike-count ties.
            if d!=3 and not self.analog:
                dist=dist.mul(self.ticks**2).round().mul(n+1)+torch.arange(n,device=x.device)
            ix=dist.topk(min(self.k,n),largest=False).indices
        j=ix+torch.arange(b,device=x.device)[:,None,None]*n
        nbr=x.reshape(b*n,d)[j]
        cen=x[:,:,None,:].expand_as(nbr)
        h=self.norm(self.map(torch.cat((nbr-cen,cen),-1)).permute(0,3,1,2))
        if self.count_tie and self.training and not closed:
            return route_response(h,self.ticks,True)
        v=h.max(-1).values.transpose(1,2)
        if self.analog:return F.relu(v)
        if closed:
            # Constant drive from a zero initial state, one subtractive reset per tick.
            return (self.ticks*v).floor().clamp(0,self.ticks)/self.ticks
        return response(v,self.ticks).mean(1)

class PointLayer(nn.Module):
    """Independent point features. No neighbor graph or pairwise difference."""
    def __init__(self,d,h):
        super().__init__()
        self.map=nn.Linear(d,h,bias=False)
        self.norm=nn.BatchNorm1d(h)
        self.ticks=4

    def forward(self,x,closed=False):
        v=self.norm(self.map(x).transpose(1,2)).transpose(1,2)
        if closed:return (self.ticks*v).floor().clamp(0,self.ticks)/self.ticks
        return response(v,self.ticks).mean(1)

class Graph(nn.Module):
    def __init__(self,classes,width=128,ticks=8,pilot=False,mode="spike"):
        super().__init__()
        sizes=[3,12,16,20,24] if pilot else [3,64,64,128,256]
        self.mode=mode
        self.canonical=True
        degree={'k10':10,'k40':40}.get(mode,6 if pilot else 20)
        steps=1 if mode=='one_step' else 4
        self.blocks=nn.ModuleList(PointLayer(d,h) if mode=='pointwise' else Edges(d,h,degree,steps,mode=='analog',mode=='count_tie')
                                  for d,h in zip(sizes,sizes[1:]))
        self.ticks=ticks
        self.hidden=nn.Sequential(nn.Linear(2*sum(sizes[1:]),width,bias=False),nn.BatchNorm1d(width))
        self.read=nn.Linear(width,classes)

    def drives(self,x,closed=False):
        if self.canonical:x=canonical_order(x)
        parts=[]
        for block in self.blocks:
            x=block(x,closed=closed)
            parts.append(x)
        h=torch.cat(parts,-1)
        z=self.hidden(torch.cat((h.mean(1),h.max(1).values),1))
        # A constant drive would make time a proxy for rate. Two drives
        # make order observable, with a stronger max contribution in the first half.
        a,b=self.hidden[0].weight.chunk(2,dim=1)
        delta=.35*(F.linear(h.max(1).values,b)-F.linear(h.mean(1),a))
        if self.mode=='constant':delta=delta*0
        return z,delta

    def forward(self,x):
        z,delta=self.drives(x)
        if self.mode=="analog":
            # Width-matched ANN control. Quantize continuous embeddings after fitting only.
            act=z.sigmoid()
            times=(1+self.ticks*(1-act)).round().long()
            return self.read(act*self.ticks),(times[:,None,:]==torch.arange(1,self.ticks+1,device=z.device)[None,:,None]).float()
        v=torch.zeros_like(z)
        seq=[]
        for t in range(self.ticks):
            v=v+(.28*z+.12)+(delta if 2*t<self.ticks else -delta)
            s=step(v-1)
            v=v-s.detach()
            seq.append(s)
        seq=torch.stack(seq,1)
        return self.read(seq.sum(1)), seq

    @torch.no_grad()
    def direct(self,x):
        if self.mode=='analog':raise ValueError('the analog model has no subtractive reset')
        z,delta=self.drives(x,closed=True)
        base=.28*z+.12
        m=(self.ticks+1)//2
        cnt,first=two_phases(base+delta,base-delta,m,self.ticks-m)
        return self.read(cnt.to(z.dtype)),first,cnt

class Packets(nn.Module):
    """Local event features followed by parallel integer hard-reset cells."""
    def __init__(self,classes,width=128,q=32,local=True,mode='spike',encoding='local',vision=False):
        super().__init__()
        self.local=local
        self.vision=vision
        self.mode=mode
        self.q=q
        self.width=width
        # Only within-bin features. No temporal convolutions or batch statistics.
        self.encoding=encoding
        if vision and encoding!='linear':
            # All normalization statistics are per frame, including during training.
            self.stem=nn.Sequential(
                nn.Conv2d(4 if local else 2,24,3,stride=2,padding=1,bias=False),
                nn.GroupNorm(4,24),nn.SiLU(),
                nn.Conv2d(24,32,3,stride=2,padding=1,bias=False),
                nn.GroupNorm(4,32),nn.SiLU(),nn.Flatten())
        bands=512 if vision else 70
        dim=(bands*(2 if local and (not vision or encoding=='linear') else 1))
        dim*=2 if encoding=="lag" else 1
        if encoding=='linear':
            self.inmap=nn.Linear(dim,width,bias=False)
        else:
            # These are within-frame features. No recurrent operation precedes the audited layer.
            self.inmap=nn.Sequential(nn.Linear(dim+8,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,width))
            with torch.no_grad():
                self.inmap[-1].bias.fill_(.06)
        self.read=nn.Linear(width,classes)
    def local_features(self,x):
        a=x.log1p()
        if self.vision:
            shape=x.shape[:2]
            z=a.reshape(-1,2,16,16)
            if self.local:z=torch.cat([z,F.max_pool2d(z,3,1,1)-z],1)
            return (self.stem(z) if self.encoding!='linear' else z).reshape(*shape,-1)
        if self.local:
            m=F.max_pool1d(a.reshape(-1,1,70),3,1,1).reshape_as(a)
            a=torch.cat((a,m-a),-1)
        return a

    def drive(self,x,predecessors=None):
        a=self.local_features(x)
        active=x.sum(2,keepdim=True)>0
        if self.encoding=='lag':
            prev=x if predecessors is None else predecessors
            lag=a if predecessors is None else self.local_features(predecessors)
            a=torch.cat([a,F.pad(lag[:,:-1],(0,0,1,0))],dim=2)
            active=active|F.pad((prev[:,:-1].sum(2,keepdim=True)>0),(0,0,1,0))
        elif predecessors is not None:
            raise ValueError('alternate predecessors require lag encoding')
        if self.encoding!='linear':
            pos=torch.linspace(0,7,x.size(1),device=x.device)
            hats=1-(pos[:,None]-torch.arange(8,device=x.device)).abs()
            hats=hats.clamp_min(0) if self.encoding in ('local','lag') else hats*0
            a=torch.cat((a,hats[None].expand(len(x),-1,-1)),2)
        u=self.inmap(a).clamp(-2,2)*active
        return quantize(u,self.q)
    def forward(self,x):
        u=self.drive(x)
        if self.mode=='analog':
            s=F.relu(u/self.q)
            return self.read(s.sum(1)),s
        if self.mode=='instant':
            s=step(u/self.q-1)
            return self.read(s.sum(1)),s
        v=torch.zeros_like(u[:,0])
        spikes=[]
        for j in u.unbind(1):
            v=v+j
            s=step(v/self.q-1)
            v=v*(1-s.detach())
            spikes.append(s)
        s=torch.stack(spikes,1)
        return self.read(s.sum(1)),s

def batches(x,y,ids,device,bs,shuffle=False,aug=False):
    ids=np.random.permutation(ids) if shuffle else np.asarray(ids)
    if shuffle and len(ids)%bs==1:
        ids=ids[:-1]
    for i in range(0,len(ids),bs):
        sub=ids[i:i+bs]
        a=torch.as_tensor(x[sub].astype('float32',copy=False),device=device)
        b=torch.as_tensor(y[sub],dtype=torch.long,device=device)
        if aug and a.size(-1)==3:
            a=a*torch.empty((len(a),1,3),device=device).uniform_(.8,1.25)
            a=a+torch.empty((len(a),1,3),device=device).uniform_(-.1,.1)
            # The graph canonicalizes its rows before breaking distance ties.
        yield a,b

@torch.no_grad()
def infer(net,x,y,ids,cfg):
    net.eval()
    out=[]
    for a,b in batches(x,y,ids,cfg.device,cfg.batch):
        logits,s=net(a)
        out.append((logits.cpu().numpy(),s.byte().cpu().numpy()))
    return tuple(np.concatenate(k) for k in zip(*out))

def save(path,content):
    path=Path(path)
    tmp=path.with_suffix('.partial')
    torch.save(content,tmp)
    os.replace(tmp,path)

def fit(net,x,y,train,val,cfg,out,loss_fn=None,teacher=None):
    """Fixed epochs, select earliest validation maximum. Atomic epoch resume."""
    out=Path(out)
    ckpt=out.with_suffix('.pt')
    rolling=out.with_suffix('.resume')
    net=net.to(cfg.device)
    if cfg.device=='cuda':torch.cuda.reset_peak_memory_stats()
    before=time.perf_counter()
    resumed=0.
    prior_epochs=0
    preexisting=ckpt.exists()
    if not preexisting:
        opt=torch.optim.AdamW(net.parameters(),lr=cfg.lr,weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg.epochs,eta_min=cfg.lr/50)
        best=-1
        start=0
        history=[]
        best_state=None
        if rolling.is_file():
            d=torch.load(rolling,map_location='cpu',weights_only=True)
            net.load_state_dict(d['model'])
            opt.load_state_dict(d['opt'])
            sched.load_state_dict(d['sched'])
            start,best,best_state,history=d['next'],d['best'],d['state'],d['history']
            resumed=float(d.get('seconds',0.))
            prior_epochs=start
        for epoch in range(start,cfg.epochs):
            seed_all(37_003*cfg.seed+epoch)
            net.train()
            total=torch.zeros((),device=cfg.device,dtype=torch.float64)
            n_examples=0
            for a,b in batches(x,y,train,cfg.device,cfg.batch,True,True):
                opt.zero_grad(set_to_none=True)
                logits,s=net(a)
                loss=F.cross_entropy(logits,b,label_smoothing=.05)
                if loss_fn is not None:
                    loss=loss_fn(net,a,b,logits,s,loss,epoch)
                if teacher is not None and cfg.variant=='frozen_head':
                    # Influence loss through the frozen old classifier. Its parameters never update.
                    old_logits=F.linear(s.sum(1),teacher.read.weight.detach(),teacher.read.bias.detach())
                    loss=loss+F.cross_entropy(old_logits,b)
                elif teacher is not None:
                    with torch.no_grad():
                        z,old=teacher(a)
                    if cfg.variant=="latched":
                        # Cumulative OR for hard bits, with the usual surrogate derivative.
                        latch=lambda h: 1-(1-h).cumprod(1)
                        loss=loss+(latch(s)-latch(old)).abs().mean()
                    else:
                        loss=loss+F.kl_div(F.log_softmax(logits,-1),F.softmax(z,-1),reduction="batchmean")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
                opt.step()
                total+=loss.detach()*len(a)
                n_examples+=len(a)
            sched.step()
            logits,_=infer(net,x,y,val,cfg)
            acc=float((logits.argmax(1)==y[val]).mean())
            if acc>best:
                best=acc
                best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            history.append((epoch+1,float(total)/n_examples,acc))
            print(out.name,history[-1],flush=True)
            save(rolling,dict(model=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                              next=epoch+1,best=best,state=best_state,history=history,seconds=resumed+time.perf_counter()-before))
        save(ckpt,dict(state=best_state,history=history,seconds=resumed+time.perf_counter()-before))
        if rolling.exists(): rolling.unlink()
    d=torch.load(ckpt,map_location='cpu',weights_only=True)
    net.load_state_dict(d['state'])
    if cfg.device=='cuda':torch.cuda.synchronize()
    h=d['history']
    if len(h)!=cfg.epochs:raise ValueError('incompatible checkpoint length')
    if not hasattr(cfg,'_fits'):cfg._fits={}
    cfg._fits[out.name]=dict(parameters=sum(p.numel() for p in net.parameters()),best_epoch=int(1+np.argmax([r[2] for r in h])),epochs=len(h),
          best_validation=float(max(r[2] for r in h)),cached=preexisting,
          resumed_after=prior_epochs,elapsed_seconds=float(time.perf_counter()-before),
          original_seconds=float(d.get('seconds',0.)),
          peak_allocated_bytes=(int(torch.cuda.max_memory_allocated()) if cfg.device=='cuda' else None))
    return net.eval()
