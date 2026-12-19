"""First-spike translators for a fixed archive. No gallery item is used for fitting a network."""
import time
from pathlib import Path
import os
import shutil
import json
from identity import claim,atomic_json,digest
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from datasets import K,groups,transfer_sets
from nets import Graph, fit, infer, seed_all
from retrieval_controls import (orthogonal,stress_test,legacy_ids,Shortlist,calibrate,
                                scale_from_anchors,live_search,tie_membership,tie_expectation)

def arrival(spikes):
    """Indices 1..T. The silence symbol is T+1."""
    return np.where(spikes.any(1),spikes.argmax(1)+1,spikes.shape[1]+1).astype(np.int32)

def prefix(x,t,T):
    return np.where(x<=t,x,T+1)

def channel_law(d,T,loss=0.,delay=0):
    """Marginal law per incoming wire. Last row and column represent silence."""
    loss=np.broadcast_to(np.asarray(loss,float),(d,))
    if not np.isfinite(loss).all() or loss.min()<0 or loss.max()>1 or int(delay)!=delay or delay<0:
        raise ValueError('invalid loss or delay')
    kernel=np.zeros((d,T+1,T+1))
    for s in range(T+1):
        for t in range(int(delay)+1):
            kernel[:,s,min(T,s+t)]+=(1-loss)/(delay+1)
        kernel[:,s,T]+=loss
    return kernel

def translator(x,y,g,T,times,kind='clock',emit=0.,channel=None,components=False):
    """Causal maps indexed by [old coordinate, incoming first time].
    Optimize the gallery-box ranking error functional, not semantic accuracy.
    """
    if x.shape!=y.shape or len(x)==0 or x.shape[1]!=g.shape[1]:
        raise ValueError('paired anchor shapes')
    if min(times)<1 or max(times)>T or emit<0 or len(g)==0:
        raise ValueError('deadline, price or empty archive')
    if any(np.min(v)<1 or np.max(v)>T+1 for v in (x,y,g)):
        raise ValueError('times outside alphabet')
    if kind not in ('clock','immediate','reuse','unclipped','drop','monotone','offline'):
        raise ValueError('unknown translator')
    D=x.shape[1]
    J=T+2
    grid=np.arange(J)
    lower,upper=g.min(0),g.max(0)
    if kind=='unclipped': lower,upper=np.ones(D),np.full(D,T+1)
    clip=np.clip(grid[None,:],lower[:,None],upper[:,None])
    unseen=clip[:,-1,None,None]
    dist=np.abs(clip[:,:,None]-clip[:,None,:])
    frac=np.array([np.mean(np.asarray(times)>=j) for j in grid])[None,:,None]
    costs=dist*frac+(1-frac)*np.abs(unseen-clip[:,None,:])
    costs+=emit*(grid<=T)[None,:,None]
    # C[i,j,t,r] is the cost for new i -> legacy j when t is decoded as r.
    xx=(x[:,:,None]==grid).reshape(len(x),-1).astype(np.float32)
    yy=(y[:,:,None]==grid).reshape(len(y),-1).astype(np.float32)
    hist=(xx.T@yy).reshape(D,J,D,J).transpose(0,2,1,3)
    if channel is not None:
        P=np.asarray(channel,float)
        if (P.shape!=(D,T+1,T+1) or not np.isfinite(P).all() or P.min()<0
            or not np.allclose(P.sum(-1),1,rtol=1e-10,atol=1e-10) or np.tril(P,-1).any()):
            raise ValueError('expected a causal stochastic transition law on incoming times')
        kernel=np.pad(P,((0,0),(1,0),(1,0)))
        hist=kernel[:,None].swapaxes(-1,-2)@hist
    C=hist@costs.transpose(0,2,1)
    silent=C[0,:,:,T+1].sum(-1).copy()
    invalid=grid[None,:]<grid[:,None]
    if kind=='offline': invalid=np.broadcast_to(grid==0,(J,J))
    if kind=='immediate': invalid=grid[None,:]!=grid[:,None]
    if kind=='drop': invalid=(grid[None,:]!=grid[:,None])&(grid[None,:]!=T+1)
    C[:,:,invalid]=np.inf
    # Prefer silence when an incoming time was absent or all actions tie.
    actions=J-1-np.argmin(C[:,:,:,::-1],axis=3)
    pair=C.min(3).sum(2)
    if kind=='monotone':
        # DP conditioned on the previous emission being a lower bound for the next.
        tail=np.zeros((D,D,J))
        back=np.zeros_like(C,dtype=np.uint16)
        for s in range(J-1,0,-1):
            step=C[:,:,s]+tail
            tail=np.minimum.accumulate(step[:,:,::-1],axis=2)[:,:,::-1]
            best=np.zeros((D,D),dtype=np.uint16)
            for r in range(J-1,-1,-1):
                if r==J-1:best.fill(r)
                else:best=np.where(step[:,:,r]<tail[:,:,r+1],r,best)
                back[:,:,s,r]=best
        pair=tail[:,:,0]
    if components:
        if kind not in ('clock','immediate'):raise ValueError('budget supports timed and wire policies')
        return pair,actions,silent
    if kind=='reuse': ids=pair.argmin(0)
    else:
        rows,cols=linear_sum_assignment(pair)
        ids=rows[np.argsort(cols)]
    chosen=actions[ids,np.arange(D)]
    if kind=='monotone':
        lower=np.zeros(D,dtype=int)
        for s in range(1,J):
            lower=back[ids,np.arange(D),s,lower]
            chosen[:,s]=lower
    return ids,chosen,float(pair[ids,np.arange(D)].sum()/len(x))

def apply(x,m):
    ids,action,_=m
    return action[np.arange(len(ids)),x[:,ids]]

def radius(query,old,g):
    a,b=g.min(0),g.max(0)
    return np.abs(query.clip(a,b)-old.clip(a,b)).sum(1)

def quantile(a,alpha=.1):
    k=int(np.ceil((len(a)+1)*(1-alpha)))
    return float(np.sort(a)[k-1]) if k<=len(a) else np.inf

def rank(z,g):
    d=cdist(z,g,'cityblock')
    return np.argsort(d,axis=1,kind='stable'),d

def ridge(x,y,xq,T):
    """Dense least-squares, allowed to revise its whole output at each deadline."""
    u=np.column_stack((x/T,np.ones(len(x))))
    v=np.column_stack((xq/T,np.ones(len(xq))))
    a=np.eye(u.shape[1]);a[-1,-1]=0
    return np.rint(v@np.linalg.solve(u.T@u+a,u.T@y)).clip(1,T+1).astype(np.int32)

def dense_fit(x,y,allnew,T,times,cfg):
    # A single shared MLP for all query prefixes, with no restriction on revisions.
    seed_all(cfg.seed)
    d=x.shape[1]
    mlp=torch.nn.Sequential(torch.nn.Linear(d+1,2*d),torch.nn.ReLU(),torch.nn.Linear(2*d,d)).to(cfg.device)
    opt=torch.optim.AdamW(mlp.parameters(),lr=.004)
    def inp(z,t):
        return torch.tensor(np.column_stack((prefix(z,t,T),np.full(len(z),t)))/(T+1),
                            dtype=torch.float32,device=cfg.device)
    u=torch.cat([inp(x,t) for t in times])
    v=torch.tensor(y,dtype=torch.float32,device=cfg.device).repeat(len(times),1)/(T+1)
    for _ in range(10 if cfg.pilot else 100):
        opt.zero_grad()
        F.smooth_l1_loss(mlp(u),v).backward()
        opt.step()
    with torch.no_grad():
        return [np.rint(mlp(inp(allnew,t)).cpu().numpy()*(T+1)).clip(1,T+1).astype(np.int32) for t in times]

def evaluate(x,y,g,ng,yg,nc,oc,nq,oq,yq,T,cfg,path):
    times=[1,2,4,T]
    z=np.vstack((nc,nq))
    objective={}
    rng=np.random.default_rng(cfg.seed)
    paths={'unchanged':[prefix(z,t,T) for t in times],
           'old_prefix':[prefix(np.vstack((oc,oq)),t,T) for t in times],
           'old_full':[np.vstack((oc,oq))]*len(times),
           'procrustes':[orthogonal(prefix(x,t,T),y,prefix(z,t,T),T) for t in times],
           'dense_ridge':[ridge(prefix(x,t,T),y,prefix(z,t,T),T) for t in times],
           'dense_mlp':dense_fit(x,y,z,T,times,cfg)}
    k=min(10,len(g)-1)
    if k<1:raise ValueError('archive needs two rows')
    idx_anchor=legacy_ids(y,g,k)
    idx_cal=legacy_ids(oc,g,k)
    ref=legacy_ids(oq,g,k)
    old_distance=cdist(oq,g,'cityblock')
    membership=tie_membership(old_distance,k)
    model_times={}
    uniform=('clock','wire','drop','monotone','reuse','unclipped','last_only','event_price',
             'shuffled','quarter','half','cheap','costly','dense_ridge','unchanged')
    schedules={}
    events={}
    # Known high-loss positions are fixed by input ID, not test performance.
    unreliable=np.arange(x.shape[1])%2==0
    channels={'protected':channel_law(x.shape[1],T,.6*unreliable),
              'jitter_fit':channel_law(x.shape[1],T,0.,2)}
    protected={}
    wire_checks=[]
    for key,kind,ratio,ts,cost in [
            ('wire','immediate',1,times,0.),('clock','clock',1,times,0.),
            ('drop','drop',1,times,0.),('monotone','monotone',1,times,0.),
            ('reuse','reuse',1,times,0.),('unclipped','unclipped',1,times,0.),
            ('last_only','clock',1,[T],0.),('quarter','clock',.25,times,0.),
            ('half','clock',.5,times,0.),('shuffled','clock',1,times,0.),
            ('cheap','clock',1,times,.125),('event_price','clock',1,times,.5),
            ('costly','clock',1,times,2.),('offline','offline',1,times,0.),
            ('protected','clock',1,times,0.),('jitter_fit','clock',1,times,0.)]:
        n=max(1,int(len(x)*ratio))
        start=time.perf_counter()
        model=translator(x[:n],(rng.permutation(y) if key=='shuffled' else y)[:n],g,T,ts,kind,cost,channel=channels.get(key))
        if key in channels:protected[key]=model
        model_times[key]=time.perf_counter()-start
        objective[key]=model[2]
        np.savez(path/(key+'.npz'),source=model[0],lut=model[1])
        pred=apply(z,model)
        paths[key]=[prefix(pred,t,T) for t in times]
        if kind not in ('reuse','offline'):
            from codec import route,export_table,load_table
            frame,bits=export_table(*model[:2],T)
            ids,table=load_table(frame,g.shape[1],T)
            pulses=route((z==t for t in range(1,T+1)),ids,table)
            for tick,emission in enumerate(pulses,1):
                if not np.array_equal(emission,pred==tick):
                    raise AssertionError('packed table failed sequential prefix test')
            np.savez(path/(key+'-packed.npz'),payload=np.frombuffer(frame,np.uint8),bits=bits)
            wire_checks.append(dict(method=key,table_bits=bits,frame_bytes=len(frame),
                                   checked_frames=len(z)*T))
        anchor=apply(x,model)
        events[key]=int((anchor<=T).sum())
        if key in ('clock','wire','drop','monotone'):
            schedules[key]=scale_from_anchors([prefix(anchor,t,T) for t in times],idx_anchor,g,k)
    chain=np.array([objective[key] for key in ('offline','clock','drop','wire')])
    if np.any(np.diff(chain)<-1.e-7):raise AssertionError('relaxation chain')
    price_path=[events[key] for key in ('clock','cheap','event_price','costly')]
    if np.any(np.diff(price_path)>0): raise AssertionError('nonmonotone event response')
    rows=[]
    details={}
    sets={}
    ap_envelopes=[]
    for key,preds in paths.items():
        errors=np.stack([radius(p[:len(nc)],oc,g) for p in preds],1)
        r=quantile(errors.max(1))
        if key in ('clock','wire'):
            import precision as ap_limits
            ap_envelopes.extend(ap_limits.audit(key,preds,oc,g,old_distance,yg,yq,k,errors,T,cfg,path))
        monitors={}
        if key in uniform:
            regimes={'flat':None}
            if key in schedules:regimes['anchor']=schedules[key]
            for rule,schedule in regimes.items():
                for alpha,widths in calibrate(preds,idx_cal,g,k,schedule).items():
                    monitors[(rule,alpha)]=Shortlist(ref,len(g),widths,k)
        for t,p in zip(times,preds):
            q=p[len(nc):]
            indices,dist=rank(q,g)
            chosen=indices[:,:k]
            kth=np.take_along_axis(dist,indices[:,k-1:k],1)[:,0]
            for audit in monitors.values():audit.update(dist,kth)
            gap=np.take_along_axis(dist,indices[:,k:k+1],1)[:,0]-kth
            overlap=(chosen[:,:,None]==ref[:,None,:k]).any(2).mean(1)
            good=yg[chosen]==yq[:,None]
            precision=good.cumsum(1)/np.arange(1,k+1)
            ap=(good*precision).sum(1)/np.minimum(k,np.bincount(yg)[yq])
            random_ap,random_hit=tie_expectation(dist,indices,yg,yq,k)
            independent_overlap=(tie_membership(dist,k)*membership).sum(1)/k
            # The two extreme contributions in the observed archive may come from different records.
            max_gap=np.ptp(dist-old_distance,axis=1)
            actual=radius(q,oq,g)
            if np.any(max_gap>2*actual):raise AssertionError('range bound smaller than observed gap')
            if key in ('clock','wire','old_full','unchanged'):
                details[f'indices_{key}_{t}']=chosen
                details[f'distances_{key}_{t}']=np.take_along_axis(dist,chosen,1).astype(np.int32)
            if np.any((gap>2*actual)&(overlap!=1)): raise AssertionError('invalid deterministic bound')
            cert=gap>2*r
            wrong=cert&(overlap<1)
            details[f'{key}_{t}']=np.stack((ap,overlap,good[:,0],cert,wrong,actual,gap,
                                                   random_ap,random_hit,independent_overlap,max_gap),1)
            rows.append(dict(method=key,tick=t,map10=float(ap.mean()),overlap=float(overlap.mean()),
                tie_mean_map10=float(random_ap.mean()),tie_mean_hit=float(random_hit.mean()),
                independent_overlap=float(independent_overlap.mean()),observed_gap_shift=float(max_gap.mean()),
                top1=float(good[:,0].mean()),certificate=float(cert.mean()),wrong_cert=float(wrong.mean()),
                bound=float(actual.mean()),tie=float((gap==0).mean()),events=float((q<=T).sum(1).mean())))
        if monitors:
            sets[key]=[m.result(alpha,rule) for (rule,alpha),m in monitors.items()]
        if key=='clock':
            # Reproduce sampled traces by computing only the requested candidate distances.
            for (rule,alpha),m in monitors.items():
                for j in np.unique(np.linspace(0,len(nq)-1,min(12,len(nq)),dtype=int)):
                    live,_=live_search([p[len(nc)+j] for p in preds],g,k,m.widths)
                    if not np.array_equal(live[-1],np.flatnonzero(m.live[j])):
                        raise AssertionError('sequential live replay')
                details[f'survived_{rule}_{alpha}']=np.take_along_axis(m.live,ref,1)
                details[f'num_{rule}_{alpha}']=m.live.sum(1)
    backfill=[]
    for t in times:
        ind,_=rank(prefix(nq,t,T),ng)
        rel=(yg[ind[:,:k]]==yq[:,None])
        p=rel.cumsum(1)/np.arange(1,k+1)
        ap=(p*rel).sum(1)/np.minimum(k,np.bincount(yg)[yq])
        backfill.append(dict(tick=t,map10=float(ap.mean()),top1=float(rel[:,0].mean())))
    np.savez_compressed(path/'query_metrics.npz',**details,labels=yq,reference=ref)
    stress=stress_test(x,y,g,yg,nq,oq,yq,cfg,T,translator(x,y,g,T,times),apply,translator,protected)
    return dict(rows=rows,ap_limits=ap_envelopes,refreshed=backfill,anchor_objectives=objective,host_fit_seconds=model_times,
                anchor_events=events,shortlists=sets,stress=stress,messages=wire_checks)


def legacy_fit(net,x,y,indices,val,cfg,path):
    """One immutable trained archive encoder per data, protocol, seed and architecture."""
    if not hasattr(cfg,'_old_identity'):return fit(net,x,y,indices,val,cfg,path/'old')
    shared=Path(cfg.out)/'.legacy'/cfg._old_identity
    shared.mkdir(exist_ok=True,parents=True)
    with claim(shared/'fit.lock'):
        fingerprint=shared/'identity.json'
        checkpoint=shared/'old.pt'
        if fingerprint.is_file():
            meta=json.loads(fingerprint.read_text())
            if meta['key']!=cfg._old_identity or digest(checkpoint)!=meta['sha256']:
                raise ValueError('shared checkpoint integrity failure')
        model=fit(net,x,y,indices,val,cfg,shared/'old')
        if not fingerprint.is_file():
            atomic_json(fingerprint,dict(key=cfg._old_identity,sha256=digest(checkpoint)))
        local=path/'old.pt'
        if not local.is_file():
            tmp=path/'old.copy'
            shutil.copyfile(checkpoint,tmp)
            os.replace(tmp,local)
        if digest(local)!=digest(checkpoint):raise ValueError('inconsistent local old checkpoint')
    return model

def run(data,cfg,path):
    x,y,xe,ye=data
    # Calibration is sampled without class quotas and never used for training.
    permutation=np.random.default_rng(104).permutation(len(y))
    cal,ids=np.split(permutation,[len(y)//10])
    tr,val,anchor,gallery=[ids[j] for j in groups(y[ids],[55,10,10,15])]
    oldtr,_=groups(y[tr],[3,2],111)
    T=8
    seed_all(cfg.seed)
    def model(): return Graph(K[cfg.dataset],cfg.width,T,cfg.pilot,cfg.mode)
    old=legacy_fit(model(),x,y,tr[oldtr],val,cfg,path)
    seed_all(17001+cfg.seed)
    new=model()
    if cfg.variant=='warm': new.load_state_dict(old.state_dict())
    new=fit(new,x,y,tr,val,cfg,path/'new',teacher=old if cfg.variant in ('distill','latched','frozen_head') else None)
    from strata import accuracy_report,graph_permutation
    performance=[]
    closed=[]
    predictions={}
    checks=[]
    setup=[]
    def codes(net,role):
        code=[]
        for name,ix in [('anchor',anchor),('calibration',cal),('archive',gallery)]:
            if cfg.device=='cuda':torch.cuda.synchronize()
            begin=time.perf_counter()
            code.append(arrival(infer(net,x,y,ix,cfg)[1]))
            if cfg.device=='cuda':
                torch.cuda.synchronize()
                setup.append(dict(method=role,part=name,rows=len(ix),seconds=time.perf_counter()-begin))
        logits,s=infer(net,xe,ye,np.arange(len(ye)),cfg)
        predictions[role]=logits
        if cfg.mode!='analog':
            from strata import collapsed
            stats,direct=collapsed(cfg,net,xe,role,logits,s,ye)
            closed.append(stats)
            predictions[role+'_direct_time']=direct
        performance.append(accuracy_report(ye,logits.argmax(1),K[cfg.dataset],role,
                           rate=float(s.mean()),silence=float((s.sum(1)==0).mean())))
        checks.append(graph_permutation(cfg,net,xe,ye,role))
        return code+[arrival(s)]
    oa,oc,og,oq=codes(old,'old')
    na,nc,ng,nq=codes(new,'new')
    np.savez_compressed(path/'classifiers.npz',labels=ye,**predictions)
    np.savez_compressed(path/'times.npz',oa=oa,oc=oc,og=og,oq=oq,na=na,nc=nc,ng=ng,nq=nq,
                        yg=y[gallery],yq=ye,train=tr,old_train=tr[oldtr],val=val,anchor=anchor,cal=cal,gallery=gallery)
    result=evaluate(na,oa,og,ng,y[gallery],nc,oc,nq,oq,ye,T,cfg,path)
    from nets import gradient_audit
    result['gradient']=gradient_audit(old,x,val,'old')+gradient_audit(new,x,val,'new')
    result.update(classification=performance,permutation=checks,collection=setup)
    from capacity import experiment
    constrained,profile=experiment(na,oa,og,nq,y[gallery],ye,T,cfg,path,translator)
    result['capacity']=constrained
    if closed:
        from retrieval_controls import utility
        with np.load(path/'clock.npz') as f:
            frozen=f['source'],f['lut'],0.
        q=apply(predictions['new_direct_time'],frozen)
        k=min(10,len(og)-1)
        for t in [1,2,4,T]:
            ap,hit=utility(prefix(q,t,T),og,ye,y[gallery],k)
            step=next(r for r in result['rows'] if r['method']=='clock' and r['tick']==t)
            closed.append(dict(method='translated',tick=t,map10=ap,top1=hit,
                      delta_map10=ap-step['map10'],delta_top1=hit-step['top1']))
        result['collapsed']=closed
    if cfg.pilot or (cfg.width==128 and cfg.mode=='spike' and cfg.variant=='fresh'):
        from future import audit
        ticks=[1,2,4,T]
        model=translator(na,oa,og,T,ticks)
        result['future']=audit(nq,og,model,T,min(10,len(og)-1),ticks,cfg,path)
    if transfer_sets(cfg):
        from strata import gallery_domains
        result['transfer']=gallery_domains(cfg,old,new,(na,oa),og,y[gallery],oc,nc,T,path)
    if cfg.device=='cuda':
        from hardware import retrieval
        result['gpu']=retrieval(new,xe,og,translator(na,oa,og,T,[1,2,4,T]),T,cfg,result['shortlists']['clock'])
        result['gpu']={**{str(k):v for k,v in result['gpu'].items()},'wire_cap':profile}
    return result
