"""Online irreversible emission by pursuit in archive score space, with optional deferral.

The sender gets one credit per observed first event. Unused credits may carry over.
Only the symbol stream is sent. The receiver and archived timestamps are unchanged.
"""
import math
import numpy as np
import torch

T=8
S=T+1
DEADLINES=(1,2,4,8)


def center(x):
    return x-x.mean(-1,keepdim=True)


def prefix(x,t):
    return torch.where(x<=t,x,S)


def feature(x,t):
    # d-dimensional visible strengths, with zeros for all unobserved channels
    return (S-prefix(x,t)).float()/T


def cap_stream(code,incoming,budget):
    """Enforce the same causal credit rule on fixed routes. Break simultaneous ties by ID."""
    out=np.full_like(code,S)
    for t in range(1,S):
        live=(incoming<=t).sum(1)
        left=np.minimum(live,budget)-(out<=T).sum(1)
        candidates=code==t
        out[candidates&(candidates.cumsum(1)<=left[:,None])]=t
    return out


def check_stream(code,x,budget):
    if code.shape!=x.shape or code.min()<1 or code.max()>S:raise ValueError('invalid code')
    for t in range(1,S):
        if np.any((code<=t).sum(1)>np.minimum((x<=t).sum(1),budget)):
            raise AssertionError('prefix budget violation')


def atoms(g):
    """Silence scores s0 and all centered changes A[t,j,:] of legacy L1 scores."""
    strength=(S-g).float()
    s0=center(-strength.sum(1))
    # The omitted -(S-t) term is constant across gallery records.
    A=torch.stack([center(2*strength.clamp(max=S-t).T) for t in range(1,S)])
    return s0,A


def kernel_fit(x,y,lam):
    """Ridge with intercept, unpenalized common offset. CPU double precision off-line."""
    a=x.double();b=y.double()
    xm=a.mean(0);ym=b.mean(0);a=a-xm
    W=torch.linalg.solve(a.T@a+lam*torch.eye(a.shape[1],dtype=a.dtype,device=a.device),a.T@(b-ym))
    return W.float(),(ym-xm@W).float()


class Compiler:
    def __init__(self,new,old,gallery,device='cuda',space='gap',lam=1.,weights=None):
        if new.shape!=old.shape or new.shape[1]!=gallery.shape[1] or len(new)<2:raise ValueError('shape')
        if any(np.min(a)<1 or np.max(a)>S for a in (new,old,gallery)):raise ValueError('alphabet')
        self.device=device
        x,y,g=[torch.as_tensor(a,dtype=torch.float32) for a in (new,old,gallery)]
        self.d=x.shape[1]
        if space=='coordinate':
            # Trivial Euclidean old-code geometry. Same features, greedy rule and packet.
            D=self.d
            A=torch.stack([(S-t)*torch.eye(D) for t in range(1,S)])
            target=S-y
        elif space in ('gap','neighbors'):
            b,A=atoms(g)
            oldscore=-torch.cdist(y,g,p=1)
            goal=center(oldscore)
            if space=='neighbors':
                # Secondary ablation: boost the 10 nearest records of each anchor.
                chosen=oldscore.argsort(dim=1,descending=True,stable=True)[:,:min(10,len(g))]
                hit=torch.zeros_like(goal).scatter(1,chosen,1.)
                goal=goal+center(hit)*goal.std(dim=1,keepdim=True,unbiased=False)
            target=goal-b
        else:raise ValueError(space)
        A=A.flatten(0,1).contiguous()
        self.gram=(A@A.T).to(device)
        self.diag=self.gram.diagonal().contiguous()
        # Project the score teacher onto all event atoms at fit time. No gallery scan
        # or paired old query is needed by the sender at deployment.
        dots=target@A.T
        fits=[kernel_fit(feature(x,t),dots,lam) for t in range(1,S)]
        self.W=torch.stack([w for w,b in fits]).to(device)
        self.bias=torch.stack([b for w,b in fits]).to(device)
        self.storage=sum(p.numel()*p.element_size() for p in [self.W,self.bias,self.gram,self.diag])

    @torch.inference_mode()
    def forward(self,z,budget,wait=True,late=False,ceiling=None,diagnose=False):
        """Input tensor format [batch,width]. The state at t depends only on its prefix.

        Immediate gain for j = 2<residual,A[t,j]> - ||A[t,j]||^2. Discount a later
        action on j by how many remaining deadlines that action can still influence.
        Only strictly positive net gains commit. No retractions or retransmissions.
        """
        B,D=z.shape
        code=torch.full_like(z,S,dtype=torch.long)
        used=torch.zeros((B,T*D),device=z.device)
        ix=torch.arange(B,device=z.device)
        norm=self.diag.view(T,D)
        stats=[]
        for t in range(1,S):
            if late and t<T:continue
            credit=(z<=t).sum(1).clamp(max=budget)-(code<=T).sum(1)
            if ceiling is not None:credit=torch.minimum(credit,ceiling[:,t-1]-(code<=T).sum(1))
            # One synchronization per tick to bound the greedy loop.
            steps=min(budget,max(0,int(credit.max().item())))
            if not steps:continue
            expected=feature(z,t)@self.W[t-1]+self.bias[t-1]
            remaining=sum(u>=t for u in DEADLINES)
            if wait and t<T:
                weight=z.new_tensor([sum(u>=r for u in DEADLINES)/remaining for r in range(t+1,S)],dtype=torch.float32)
            for step in range(steps):
                dots=(expected-used).view(B,T,D)
                benefit=2*dots[:,t-1]-norm[t-1]
                if wait and t<T:
                    later=(2*dots[:,t:]-norm[t:])*weight[None,:,None]
                    benefit=benefit-later.amax(1).clamp_min(0)
                benefit=benefit.masked_fill(code!=S,-torch.inf)
                value,j=benefit.max(1)
                accept=(credit>step)&(value>1.e-5)
                addr=(t-1)*D+j
                if diagnose:
                    gain=2*dots[ix,t-1,j]-norm[t-1,j]
                    stats.append(torch.where(accept,gain,0.))
                code[ix,j]=torch.where(accept,t,code[ix,j])
                used.add_(self.gram.index_select(0,addr)*accept[:,None])
        if diagnose:
            return code,torch.stack(stats) if stats else torch.zeros((1,B),device=z.device)
        return code

    def emit(self,x,budget,**opts):
        z=torch.as_tensor(x,dtype=torch.long,device=self.device)
        result=self.forward(z,budget,**opts).cpu().numpy().astype(np.int32)
        check_stream(result,x,budget)
        return result


def clock_replay(codes):
    return np.stack([np.where(codes<=t,codes,S) for t in DEADLINES])
