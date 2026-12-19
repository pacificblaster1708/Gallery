"""Read benchmark inputs. The official test set never participates in fitting."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import urllib.request
import time
import numpy as np
from sources import MODEL, fetch, unpack_model, write_m10_lists

AUDIO = {'shd':20,'ssc':35}
EVENTS = {**AUDIO,'dvs':11}
POINTS = {'m10':10,'m40':40,'objbg':15,'objonly':15}
K = {**POINTS, **EVENTS}
CHECK = {
    "shd_train":"d47c9825dee33347913e8ce0f2be08b0",
    "shd_test":"3062a80ec0c5719404d5b02e166543b1",
    "ssc_train":"cc61f72a5a5b6d564a3cfdbc75dadcc5",
    "ssc_test":"e3cf5aa4524459b8e5141b9b34a9e759",
}
def filehash(p, algo='sha256'):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,algo).hexdigest()

AUDIO_URL='https://zenkelab.org/datasets/'

def audio_file(root,name,split):
    key=f'{name}_{split}'
    path=root/(key+'.h5.gz')
    if not path.exists():
        url=AUDIO_URL+path.name
        tmp=path.with_suffix('.part')
        for n in range(4):
            try:
                with urllib.request.urlopen(url,timeout=180) as src, open(tmp,'wb') as dst:
                    shutil.copyfileobj(src,dst,2**20)
                if filehash(tmp,'md5')!=CHECK[key]:
                    raise ValueError('Mismatched dataset checksum '+key)
                tmp.replace(path)
                break
            except (OSError,ValueError):
                if n==3: raise
                time.sleep(2**n)
    if filehash(path,'md5')!=CHECK[key]:
        raise ValueError('Preserve unexpected file and use a fresh data root: '+str(path))
    dst=path.with_suffix('')
    # Decompress from verified bytes every time we rebuild the cache.
    with gzip.open(path,'rb') as src, open(dst,'wb') as out:
        shutil.copyfileobj(src,out,2**20)
    return dst

def audio(root,name,split,ticks):
    import h5py
    dst=audio_file(root,name,split)
    with h5py.File(dst,'r') as f:
        y=f['labels'][:].reshape(-1).astype('int64')
        ts=f['spikes/times']
        units=f['spikes/units']
        x=np.empty((len(y),ticks,70),dtype=np.uint16)
        for i in range(0,len(y),128):
            for j,(s,u) in enumerate(zip(ts[i:i+128],units[i:i+128])):
                # A known clock, not the last observed spike, determines the frame.
                bins=np.clip((s*ticks/1.4).astype(np.int64),0,ticks-1)
                counts=np.bincount(bins*70+u.astype(np.int64)//10,minlength=ticks*70)
                if counts.max()>65535: raise OverflowError('audio counts')
                x[i+j]=counts.reshape(ticks,70)
    return x,y

def clouds(root,name,split,size):
    if name.startswith('obj') or name=='pb':
        import h5py
        from scan import scan_sources
        p=scan_sources(root,name,download=True)[int(split=='test')]
        with h5py.File(p) as f:
            x,y=f['data'][:,:,:3],f['label'][:].reshape(-1)
        if size>x.shape[1]: raise ValueError('Too many points')
        rng=np.random.default_rng(704)
        x=np.stack([a[rng.choice(len(a),size,replace=False)] for a in x])
    else:
        folder=root/'raw'/'modelnet40_normal_resampled'
        if not (folder/'.extracted').is_file() and not (folder/'modelnet40_train.txt').is_file():
            unpack_model(fetch(root/'raw',*MODEL),folder)
        if name=='m10': write_m10_lists(folder)
        names=(folder/f'modelnet{name[1:]}_shape_names.txt').read_text().split()
        ids=(folder/f'modelnet{name[1:]}_{split}.txt').read_text().split()
        x=np.empty((len(ids),size,3),np.float32)
        y=[]
        for i,uid in enumerate(ids):
            cat=uid.rsplit('_',1)[0]
            y.append(names.index(cat))
            x[i]=np.loadtxt(folder/cat/(uid+'.txt'),delimiter=',',max_rows=size,
                            usecols=(0,1,2),dtype=np.float32)
    x=x.astype(np.float32)
    x-=x.mean(1,keepdims=True)
    x/=np.maximum(np.linalg.norm(x,axis=2).max(1)[:,None,None],1e-8)
    return x,np.asarray(y,dtype=np.int64)

def cache(root,name,size):
    return Path(root)/f'{name}-{size}-v1.npz'

def prepare(root,name,size):
    path=cache(root,name,size)
    if name=='dvs' and (not path.is_file() or not speakers_path(Path(root),name).is_file()):
        from gesture import gesture_cache
        path=gesture_cache(root,size)
    if path.is_file():
        check_cache(path,name,size)
        if name in AUDIO:write_speakers(Path(root),name)
        if name in EVENTS:check_groups(root,name)
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    d={}
    for split in (('test',) if name=='pb' else ('train','test')):
        print('Preparing',name,size,split,flush=True)
        x,y=(audio if name in AUDIO else clouds)(path.parent,name,split,size)
        if len(y)!=len(x) or set(np.unique(y))!=set(range(K.get(name,15))) or not np.isfinite(x).all():
            raise ValueError('Check data: '+name)
        d[split+'_x']=x
        d[split+'_y']=y
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**d)
    os.replace(tmp,path)
    if name in AUDIO:write_speakers(path.parent,name)
    if name in EVENTS:check_groups(root,name)
    check_cache(path,name,size)
    return path

def groups(y,weights,seed=112):
    """Stratify once, keeping row IDs disjoint across all roles."""
    rng=np.random.default_rng(seed)
    out=[[] for _ in weights]
    for c in np.unique(y):
        ix=rng.permutation(np.where(y==c)[0])
        if len(ix)<len(weights): raise ValueError('Insufficient rows per class')
        cuts=np.round(np.cumsum(weights)[:-1]*len(ix)/sum(weights)).astype(int)
        for b,a in zip(out,np.split(ix,cuts)):
            if not len(a): raise ValueError('Empty split')
            b.extend(a)
    return [rng.permutation(ix) for ix in out]

def load(root,name,size,pilot=False):
    with np.load(cache(root,name,size),allow_pickle=False) as f:
        x,y=f['train_x'],f['train_y']
        if pilot:
            # A development-only run cannot produce official test scores.
            tr,te=pilot_ids(y,name)
            return x[tr],y[tr],x[te],y[te]
        return x,y,f['test_x'],f['test_y']

COUNTS={'m10':(3991,908),'m40':(9843,2468),'objbg':(2309,581),'objonly':(2309,581),
        'shd':(8156,2264),'ssc':(75466,20382),'pb':(11416,2882),'dvs':(1077,264)}

def speakers_path(root,name):
    return Path(root)/f'{name}-groups-v1.npz'

def write_speakers(root,name):
    import h5py
    dest=speakers_path(root,name)
    if dest.is_file():return dest
    xs=[]
    for split in ['train','test']:
        # These HDF5 files are produced by audio() from the verified compressed release.
        source=Path(root)/(name+'_'+split+'.h5')
        if not source.exists():
            source=audio_file(Path(root),name,split)
        with h5py.File(source,'r') as f:
            xs.append(f['extra/speaker'][:].reshape(-1))
    if tuple(map(len,xs))!=COUNTS[name]:raise ValueError('wrong speaker order')
    _,code=np.unique(np.concatenate(xs),return_inverse=True)
    train,test=np.split(code.flatten(),[len(xs[0])])
    temp=dest.with_suffix('.tmp.npz')
    np.savez(temp,train=train,test=test)
    os.replace(temp,dest)
    return dest

def pilot_ids(y,name):
    rng=np.random.default_rng(804)
    ids=np.concatenate([rng.permutation(np.where(y==i)[0])[:60] for i in range(K[name])])
    tr,te=groups(y[ids],[4,1],808)
    return ids[tr],ids[te]

def check_groups(root,name):
    with np.load(speakers_path(Path(root),name),allow_pickle=False) as f:
        train,test=f['train'],f['test']
        if (len(train),len(test))!=COUNTS[name] or train.ndim!=1 or test.ndim!=1:
            raise ValueError('unexpected participant metadata')
        if name in ('ssc','dvs') and np.intersect1d(train,test).size:
            raise ValueError('unexpected shared test participant')

def role_split(cfg,y,weights):
    """Grouped control assigns whole training participants to disjoint roles."""
    if not getattr(cfg,'grouped',False):return groups(y,weights)
    if cfg.dataset not in EVENTS or cfg.pilot:raise ValueError('need benchmark participant metadata')
    with np.load(speakers_path(Path(cfg.data),cfg.dataset),allow_pickle=False) as f:
        subject=f['train']
    if len(subject)!=len(y):raise ValueError('participant order changed')
    rng=np.random.default_rng(112)
    order=rng.permutation(np.unique(subject))
    # Largest-remainder quotas, breaking ties in favor of earlier roles.
    quota=np.asarray(weights)*len(order)/sum(weights)
    nums=np.floor(quota).astype(int)
    nums[np.argsort(nums-quota,kind='stable')[:len(order)-nums.sum()]]+=1
    result=[rng.permutation(np.flatnonzero(np.isin(subject,block))) for block in np.split(order,nums.cumsum()[:-1])]
    if any(len(np.unique(y[ix]))!=K[cfg.dataset] for ix in result):
        raise ValueError('empty class in an identity-disjoint split')
    return result

def speaker_groups(cfg):
    """Report integer cluster indices only. A pilot accesses training speakers only."""
    with np.load(speakers_path(cfg.data,cfg.dataset),allow_pickle=False) as f:
        train=f['train']
        if cfg.pilot:
            with np.load(cache(cfg.data,cfg.dataset,cfg.size)) as data:
                i,j=pilot_ids(data['train_y'],cfg.dataset)
            train,test=train[i],train[j]
        else:test=f['test']
    seen=np.isin(test,np.unique(train))
    return test.astype(np.int64),seen

def analysis_groups(speaker,seen):
    for key,idx in [('all',np.ones(len(seen),bool)),('overlap',seen),('unseen',~seen)]:
        if idx.any():yield key,idx

def transfer_sets(cfg):
    if cfg.pilot or cfg.width!=128 or cfg.mode!='spike' or cfg.variant not in ('fresh','base'):return ()
    if cfg.dataset=='objbg':return ('objonly','pb')
    if cfg.dataset=='objonly':return ('objbg','pb')
    return ()

def transfer_data(cfg):
    for name in transfer_sets(cfg):
        with np.load(cache(cfg.data,name,cfg.size)) as file:
            yield name,file['test_x'],file['test_y']

def required_files(cfg):
    files=[cache(cfg.data,cfg.dataset,cfg.size)]
    if cfg.dataset in EVENTS:files.append(speakers_path(cfg.data,cfg.dataset))
    return files+[cache(cfg.data,n,cfg.size) for n in transfer_sets(cfg)]

def check_cache(path,name,size):
    """Read and validate all arrays including ZIP CRCs before any accelerator is booked."""
    with np.load(path,allow_pickle=False) as data:
        for split in (('test',) if name=='pb' else ('train','test')):
            y=data[split+'_y']
            x=data[split+'_x']
            channels=512 if name=='dvs' else 70 if name in AUDIO else 3
            n=COUNTS[name][int(split=='test')]
            if x.shape!=(n,size,channels) or y.shape!=(n,):raise ValueError('bad shape in '+str(path))
            if y.dtype!=np.int64 or set(np.unique(y))!=set(range(K.get(name,15))):raise ValueError('bad labels')
            if name in EVENTS:
                if x.dtype!=np.uint16:raise ValueError('bad count type')
            elif x.dtype!=np.float32 or not np.isfinite(x).all() or np.abs(x).max()>1.0001:
                raise ValueError('unrecognized point normalization')
            del x


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data')
    p.add_argument('--datasets',nargs='+',choices=list(K)+['pb'],default=list(K)+['pb'])
    p.add_argument('--points',type=int,default=1024)
    p.add_argument('--ticks',type=int,nargs='+',default=[64])
    a=p.parse_args()
    for name in a.datasets:
        for size in (a.ticks if name in EVENTS else [a.points]):
            path=prepare(a.data,name,size)
            print(path,filehash(path),flush=True)
