"""Post-hoc archive tests. All distances are integer city-block distances."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import orthogonal_procrustes

def orthogonal(x,y,query,T):
    u,v=x.mean(0),y.mean(0)
    r,_=orthogonal_procrustes((x-u).astype(float),(y-v).astype(float))
    return np.rint((query-u)@r+v).clip(1,T+1).astype('int32')

def legacy_ids(old,g,k):
    return np.argsort(cdist(old,g,'cityblock'),axis=1,kind='stable')[:,:k]

def required_slack(dist,ids,k):
    kth=np.partition(dist,k-1,axis=1)[:,k-1]
    worst=np.take_along_axis(dist,ids,1).max(1)
    return worst-kth

def calibrate(traces,old_ids,g,k,ladder=None,alphas=(.05,.1,.2)):
    """One marginal calibration over the entire path. All times use the same rows."""
    m=len(old_ids)
    slack=np.stack([required_slack(cdist(q[:m],g,'cityblock'),old_ids,k) for q in traces],1)
    scale=np.ones(len(traces)) if ladder is None else np.asarray(ladder)
    if np.any(scale<=0) or scale.shape!=(len(traces),): raise ValueError('positive scale per tick')
    path=np.sort((slack/scale).max(1))
    tolerances={}
    for alpha in alphas:
        if not 0<alpha<1:raise ValueError('bad coverage')
        i=int(np.ceil((m+1)*(1-alpha)))
        threshold=path[i-1] if i<=m else np.inf
        # Round outward for the integer boundary distances, even under floating evaluation.
        tolerances[alpha]=np.nextafter(threshold*scale,np.inf)
    return tolerances

def scale_from_anchors(traces,old_ids,g,k):
    """The same pre-calibration anchors can set the scale. No calibration row enters."""
    return np.asarray([max(1.,float(np.quantile(
        required_slack(cdist(q,g,'cityblock'),old_ids,k),.8,method='higher')))
        for q in traces],dtype=float)

def live_search(queries,g,k,widths):
    """Search one query as the clock advances. Stop comparing eliminated rows."""
    keep=np.arange(len(g))
    seen=[]
    reads=0
    for q,width in zip(queries,widths,strict=True):
        if width<0 or not 1<=k<=len(keep): raise ValueError('bad cutoff')
        d=np.abs(g[keep]-q).sum(1)
        reads+=len(keep)
        keep=keep[d<=np.partition(d,k-1)[k-1]+width]
        seen.append(keep.copy())
    return seen,reads

class Shortlist:
    """Batch audit. Uses full distances to compare the live rule against a dense restart."""
    def __init__(self,wanted,n,widths,k):
        self.target=wanted[:,:k]
        self.widths=widths
        self.n=n
        self.k=k
        self.live=np.ones((len(wanted),n),bool)
        self.ok=np.ones(len(wanted),bool)
        self.sizes=[]
        self.nested=[]
        self.reads=0
        self.total=0

    def update(self,d,kth):
        width=self.widths[len(self.sizes)]
        keep=d<=kth[:,None]+width
        self.sizes.append(float(keep.sum(1).mean()))
        self.ok&=np.take_along_axis(keep,self.target,1).all(1)
        self.reads+=int(self.live.sum())
        self.total+=d.size
        if len(self.sizes)==1:
            self.live=keep
        else:
            # Only live distances can influence the k-th nearest remaining record.
            restricted=np.where(self.live,d,np.inf)
            cutoff=np.partition(restricted,self.k-1,1)[:,self.k-1]
            self.live&=d<=cutoff[:,None]+width
        self.nested.append(float(self.live.sum(1).mean()))
        if (self.live.sum(1)<self.k).any():raise AssertionError('too few survivors')

    def result(self,alpha,rule):
        live_ok=np.take_along_axis(self.live,self.target,1).all(1)
        if (self.ok&~live_ok).any():raise AssertionError('lost a simultaneously covered target')
        return dict(alpha=alpha,rule=rule,simultaneous=float(self.ok.mean()),
                    live_coverage=float(live_ok.mean()),gallery=self.n,
                    thresholds=[None if not np.isfinite(w) else int(np.floor(w)) for w in self.widths],
                    mean_sizes=self.sizes,live_sizes=self.nested,
                    live_read_fraction=float(self.reads/self.total))


def utility(q,g,yq,yg,k):
    indices=np.argsort(cdist(q,g,'cityblock'),axis=1,kind='stable')[:,:k]
    good=yg[indices]==yq[:,None]
    ap=(good.cumsum(1)/np.arange(1,k+1)*good).sum(1)/np.minimum(k,np.bincount(yg)[yq])
    return float(ap.mean()),float(good[:,0].mean())

def transmission(x,t,T,rng,kind,level):
    """Corrupt only incoming query events. The archive and translation stay frozen."""
    if kind in ('alternating','mismatch'):
        lossy=np.arange(x.shape[1])%2==int(kind=='mismatch')
        return np.where((rng.random(x.shape)<level)&lossy[None,:],T+1,x)
    if kind=='loss':
        return np.where(rng.random(x.shape)<level,T+1,x)
    if kind=='delay':
        return np.where(x<=T,np.minimum(T+1,x+rng.integers(0,int(level)+1,x.shape)),T+1)
    if kind=='shared':
        return np.where(rng.random((1,x.shape[1]))<level,T+1,x)
    if kind=='clock':
        return np.where(x<=T,np.rint(x*level).clip(1,T+1),T+1).astype(int)
    raise ValueError(kind)

def stress_test(x,y,g,yg,nq,oq,yq,cfg,T,model,apply,translator,protected=None):
    # Repeat three random fault realizations with shared inputs across methods.
    rows=[]
    k=min(10,len(g)-1)
    fixed=translator(x,y,g,T,[1,2,4,T],'immediate')
    for name,levels in [('loss',[.05,.15,.3]),('delay',[1,2,3]),('shared',[.05,.15,.3]),('clock',[.75,1.25,1.5]),
                        ('alternating',[.3,.6,.9]),('mismatch',[.6])]:
        for i,level in enumerate(levels):
            for draw in range(1 if name=='clock' or cfg.pilot else 3):
                rng=np.random.default_rng(9500+100*cfg.seed+10*i+draw)
                q=transmission(nq,T,T,rng,name,level)
                choices={'wire':apply(q,fixed),'clock':apply(q,model),'unchanged':q}
                choices.update({a:apply(q,m) for a,m in (protected or {}).items()})
                for label,query in choices.items():
                    mm,hit=utility(query,g,yq,yg,k)
                    rows.append(dict(method=label,fault=name,level=level,draw=draw,map10=mm,top1=hit))
    return rows


def tie_membership(distance,k):
    """Inclusion probability if distances in the boundary block are randomly ordered."""
    kth=np.partition(distance,k-1,axis=1)[:,k-1,None]
    better=distance<kth
    tied=distance==kth
    p=(k-better.sum(1))/tied.sum(1)
    return better+tied*p[:,None]

def tie_expectation(distance,order,archive_classes,query_classes,k):
    """Exact AP averaged over every independent ordering inside each distance block.

    Inside a block with m items and r positives, conditional on the current item
    being positive, each preceding item in that block is positive with probability
    (r-1)/(m-1). Include the entire tie block even if only its prefix is returned.
    """
    if k<1 or k>distance.shape[1]: raise ValueError('cutoff out of range')
    take=order[:,:k]
    hit=archive_classes[take]==query_classes[:,None]
    val=np.take_along_axis(distance,take,1)
    j=np.arange(k)[None,:]
    earlier=np.c_[np.ones(len(hit),bool),val[:,1:]!=val[:,:-1]]
    left=np.maximum.accumulate(np.where(earlier,j,0),axis=1)
    later=np.c_[earlier[:,1:],np.ones(len(hit),bool)]
    right=np.minimum.accumulate(np.where(later,j+1,k)[:,::-1],axis=1)[:,::-1]
    prefix=np.c_[np.zeros(len(hit),int),hit.cumsum(1)]
    prior=np.take_along_axis(prefix,left,1)
    r=np.take_along_axis(prefix,right,1)-prior
    m=right-left
    boundary=val==val[:,-1:]
    tied=distance==val[:,-1:]
    m=np.where(boundary,tied.sum(1)[:,None],m)
    hits=(tied&(archive_classes[None,:]==query_classes[:,None])).sum(1)
    r=np.where(boundary,hits[:,None],r)
    expectation=(r/m)*(prior+1+(j-left)*(r-1)/np.maximum(1,m-1))
    denom=np.minimum(k,np.bincount(archive_classes)[query_classes])
    if np.any(denom==0):raise ValueError('Class missing from archive')
    ap=(expectation/(j+1)).sum(1)/denom
    return ap,(r/m)[:,0]
