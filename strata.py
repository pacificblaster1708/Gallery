"""Evaluation-only transfer, speaker clusters, and class-conditional failure modes."""
import numpy as np
from datasets import transfer_data,speaker_groups,analysis_groups
from nets import infer

def gallery_domains(cfg,old,new,anchor,archive,y_archive,cal_legacy,cal_new,T,path):
    """Freeze the map and all tolerances before obtaining any external codes."""
    from gallery import arrival,translator,apply,prefix,rank
    from retrieval_controls import legacy_ids,calibrate,Shortlist
    k=min(10,len(archive)-1)
    ticks=(1,2,4,T)
    models={k:translator(*anchor,archive,T,ticks,j) for k,j in [('clock','clock'),('wire','immediate')]}
    old_target=legacy_ids(cal_legacy,archive,k)
    cutoffs={key:calibrate([prefix(apply(cal_new,model),t,T) for t in ticks],
                            old_target,archive,k,alphas=(.1,))[.1] for key,model in models.items()}
    output=[]
    for target,x,y in transfer_data(cfg):
        legacy,query=[arrival(infer(net,x,y,np.arange(len(y)),cfg)[1]) for net in (old,new)]
        wanted=legacy_ids(legacy,archive,k)
        np.savez_compressed(path/('transfer-'+target+'.npz'),old=legacy,new=query,y=y,wanted=wanted)
        for key,model in models.items():
            z=apply(query,model)
            monitor=Shortlist(wanted,len(archive),cutoffs[key],k)
            for t in ticks:
                pred=prefix(z,t,T)
                ids,d=rank(pred,archive)
                chosen=ids[:,:k]
                kth=d[np.arange(len(ids)),chosen[:,-1]]
                monitor.update(d,kth)
                good=y_archive[chosen]==y[:,None]
                precision=good.cumsum(1)/np.arange(1,k+1)
                ap=(good*precision).sum(1)/np.minimum(k,np.bincount(y_archive)[y])
                overlap=(chosen[:,:,None]==wanted[:,None,:]).any(2).mean(1)
                row=dict(target=target,method=key,tick=t,map10=float(ap.mean()),
                         overlap=float(overlap.mean()),top1=float(good[:,0].mean()))
                if t==T:
                    rec=monitor.result(.1,'flat')
                    row.update(simultaneous=rec['simultaneous'],live_coverage=rec['live_coverage'],
                               live_read_fraction=rec['live_read_fraction'])
                output.append(row)
    return output

def meter_domains(cfg,net,predict,baseline,k,path):
    """Fixed monitor. Target file labels are confined to the empirical evaluator."""
    from meter import targets
    from scipy.special import softmax
    rows=[]
    for target,x,y in transfer_data(cfg):
        logits,sp=infer(net,x,y,np.arange(len(y)),cfg)
        np.savez_compressed(path/('transfer-'+target+'.npz'),spikes=sp,logits=logits,labels=y)
        p=softmax(logits.astype(float),axis=1)
        ok=(p.argmax(1)==y).astype(float)
        monitors=predict(p,sp)
        for j,mix in enumerate(('natural','0.5','one_class')):
            n=512
            ids,truth=targets(y,ok,k,np.random.default_rng(149*cfg.seed+n+(0,2,4)[j]),cfg.repeats,n,mix)
            out=baseline(p,ids)
            out.update({key:h[ids].mean(1) for key,(h,_) in monitors.items()})
            for name,guess in out.items():
                error=guess.clip(0.,1.)-truth
                row=dict(target=target,mix=mix,method=name,size=n,mae=float(abs(error).mean()),
                         bias=float(error.mean()),truth=float(truth.mean()))
                if name in monitors:
                    lo,hi,rad=monitors[name][1]
                    low=(guess+lo-rad/np.sqrt(n)).clip(0,1)
                    high=(guess+hi+rad/np.sqrt(n)).clip(0,1)
                    row.update(width=float((high-low).mean()),coverage=float(
                        ((truth>=low)&(truth<=high)).mean()))
                rows.append(row)
    return rows

def session_means(values,index):
    return np.bincount(index,weights=values)/np.bincount(index)

def speaker_meter(cfg,pred,p,ok,path):
    speaker,seen=speaker_groups(cfg)
    data={k:v for k,(v,_) in pred.items() if k in ('order','learned','hybrid','rate','first','learned_low','clock_order','cycles','cycles_tuned')}
    data['confidence']=p.max(1)
    notes=[]
    np.savez_compressed(path/'speakers.npz',group=speaker,seen=seen,correct=ok,**data)
    for name,ix in analysis_groups(speaker,seen):
        _,cluster=np.unique(speaker[ix],return_inverse=True)
        actual=session_means(ok[ix],cluster)
        for key,v in data.items():
            estimate=session_means(v[ix],cluster).clip(0,1)
            err=estimate-actual
            notes.append(dict(group=name,method=key,groups=len(actual),utterances=int(ix.sum()),
                              accuracy=float(actual.mean()),session_mae=float(abs(err).mean()),
                              bias=float(err.mean()),p95=float(np.quantile(abs(err),.95))))
    return notes

def speaker_refine(cfg,records,rows):
    speaker,seen=speaker_groups(cfg)
    records['group']=speaker
    records['seen']=seen
    bank=records['correct']
    result=[]
    for length in cfg.lengths:
        legal=records['b']-records['a']==length
        gold=bank[:,legal]
        for r in rows:
            if r['length']!=length:continue
            method=r['method']
            if method in ('preview','all_fine'):
                y=records['coarse' if method=='preview' else 'fine']
            elif method=='uniform':y=gold.mean(1)
            elif method in ('stride','precision'):y=records[f'{method}_{length}']
            else:y=gold[np.arange(len(gold)),records[f'{method}_{length}']]
            for name,ix in analysis_groups(speaker,seen):
                _,cluster=np.unique(speaker[ix],return_inverse=True)
                per=session_means(y[ix],cluster)
                result.append(dict(group=name,method=method,length=length,groups=len(per),utterances=int(ix.sum()),
                                   accuracy=float(y[ix].mean()),speaker_accuracy=float(per.mean()),
                                   p10=float(np.quantile(per,.1))))
    return result


def accuracy_report(y,pred,classes,method,**condition):
    """Separate average example performance from equal-class performance."""
    y=np.asarray(y,dtype=np.int64)
    pred=np.asarray(pred,dtype=np.int64)
    if pred.shape!=y.shape or y.ndim!=1 or not len(y):raise ValueError('labels')
    freq=np.bincount(y,minlength=classes)
    correct=np.bincount(y[y==pred],minlength=classes)
    present=freq>0
    recall=correct[present]/freq[present]
    return dict(method=method,n=len(y),classes=int(present.sum()),accuracy=float(correct.sum()/len(y)),
                macro_recall=float(recall.mean()),minimum_recall=float(recall.min()),**condition)

def graph_permutation(cfg,net,x,y,method):
    """Rerun a held-out batch and an exactly permuted copy. Check both decisions and the interface."""
    import torch
    rng=np.random.default_rng(1942)
    with torch.inference_mode():
        ix=rng.choice(len(x),size=min(cfg.batch,len(x)),replace=False)
        q=torch.as_tensor(x[ix],device=cfg.device,dtype=torch.float32)
        perm=torch.as_tensor(rng.permutation(q.size(1)),device=q.device)
        ref,h=net(q)
        z,s=net(q[:,perm,:])
        if not torch.equal(h,s) or not torch.equal(ref.argmax(1),z.argmax(1)):
            raise AssertionError('canonical graph changed under point permutation')
        # Diagnostic counterfactual with input order resolving discrete ties.
        prev=net.canonical
        try:
            net.canonical=False
            ref_raw,h0=net(q)
            z_raw,s0=net(q[:,perm,:])
        finally:net.canonical=prev
    return dict(method=method,queries=len(ix),canonical_class_changes=int((ref.argmax(1)!=z.argmax(1)).sum()),
                canonical_trace_changes=int((h!=s).flatten(1).any(1).sum()),
                index_class_changes=int((ref_raw.argmax(1)!=z_raw.argmax(1)).sum()),
                index_trace_changes=int((h0!=s0).flatten(1).any(1).sum()))

def collapsed(cfg,net,x,role,logits,spikes,y):
    """A stepped simulation and a direct evaluation of identical frozen weights."""
    from nets import batches
    net.eval()
    def collect():
        for a,_ in batches(x,y,np.arange(len(y)),cfg.device,cfg.batch):
            yield tuple(v.detach().cpu().numpy() for v in net.direct(a))
    z,h,c=(np.concatenate(v) for v in zip(*collect()))
    first=np.where(spikes.any(1),spikes.argmax(1)+1,spikes.shape[1]+1)
    return dict(method=role,count_diff=float(np.mean(c!=spikes.sum(1))),
        first_diff=float(np.mean(h!=first)),any_first_diff=float(np.mean((h!=first).any(1))),
        pred_diff=float(np.mean(z.argmax(1)!=logits.argmax(1))),
        direct_accuracy=float(np.mean(z.argmax(1)==y)),step_accuracy=float(np.mean(logits.argmax(1)==y)),
        mean_logit_error=float(np.abs(z-logits).mean())),h
