"""Read the segmented IBM DVS Gesture release without unpacking any member to disk."""
from __future__ import annotations
import hashlib
import http.client
import os
from pathlib import Path
import re
import tarfile
import time
import urllib.request
import numpy as np

ROOT='https://zenodo.org/api/records/8060604/files/'
ARCHIVES={
    'train':('ibmGestureTrain.tar.gz',2443675558,'3a8f0d4120a166bac7591f77409cb105'),
    'test': ('ibmGestureTest.tar.gz',691455012,'56070e45dadaa85fff82e0fbfbc06de5')}
SITES=512  # two polarities by 16 by 16 cells
MILLISECOND_WINDOW=2048

def md5(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'md5').hexdigest()

def download_urls(name):
    return (ROOT+name+'/content','https://zenodo.org/records/8060604/files/'+name+'?download=1')

def fetch(root,split):
    name,size,checksum=ARCHIVES[split]
    root=Path(root)/'raw'
    root.mkdir(parents=True,exist_ok=True)
    path=root/name
    if path.exists():
        if path.stat().st_size!=size or md5(path)!=checksum:
            raise ValueError(f'Unexpected bytes in {path}. Preserve it and choose a fresh data root.')
        return path
    part=path.with_suffix('.gz.partial')
    urls=download_urls(name)
    last_error=None
    for attempt in range(10):
        offset=part.stat().st_size if part.exists() else 0
        if offset==size:break
        if offset>size:raise ValueError('File is larger than the release: '+str(part))
        url=urls[attempt%len(urls)]
        print('Fetching',name,'byte',offset,'of',size,flush=True)
        request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-','Accept-Encoding':'identity'})
        try:
            with urllib.request.urlopen(request,timeout=150) as f:
                if f.status==200:offset=0
                elif f.status!=206 or not f.getheader('Content-Range','').startswith(f'bytes {offset}-'):
                    raise OSError('Unexpected response '+str(f.status))
                with part.open('ab' if offset else 'wb') as dest:
                    while data:=f.read(2**22):
                        dest.write(data)
                        if dest.tell()>size:raise ValueError('Archive size changed')
                        if dest.tell()%(128*2**20)<len(data):
                            print(name,round(100*dest.tell()/size,1),'%',flush=True)
        except (OSError,http.client.HTTPException) as ex:
            print('Transfer interrupted',type(ex).__name__,flush=True)
            last_error=ex
            time.sleep(min(12,1+attempt*2))
    if not part.is_file() or part.stat().st_size!=size or md5(part)!=checksum:
        raise ValueError(f'Download incomplete or digest mismatch for {part}') from last_error
    os.replace(part,path)
    return path



def bins(events,ticks):
    """A 2048-ms fixed window with 16-by-16 cells and separate polarities."""
    if ticks<1 or MILLISECOND_WINDOW%ticks:raise ValueError('ticks must partition 2048 ms')
    if events.ndim!=2 or events.shape[1]!=4:raise ValueError('event layout')
    x,y,p,t=events.T
    if not np.isfinite(events).all():raise ValueError('nonfinite event')
    if np.any((t<0)|(x<0)|(y<0)|(x>=128)|(y>=128)|((p!=0)&(p!=1))):
        raise ValueError('event outside sensor')
    keep=t<MILLISECOND_WINDOW
    time_bin=(t[keep]/(MILLISECOND_WINDOW//ticks)).astype(np.int64)
    loc=((p[keep].astype(np.int64)*16+y[keep].astype(np.int64)//8)*16+
         x[keep].astype(np.int64)//8)
    return np.bincount(time_bin*SITES+loc,minlength=ticks*SITES).reshape(ticks,SITES)

def recording(stream,ticks):
    ver=np.lib.format.read_magic(stream)
    if ver!=(1,0):raise ValueError('unknown gesture array header')
    shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    if len(shape)!=2 or shape[1]!=4 or dtype!=np.float64 or fortran:
        raise ValueError('expected x, y, polarity and time in milliseconds')
    left=int(shape[0])
    counts=np.zeros((ticks,SITES),dtype=np.int64)
    while left:
        n=min(left,2**17)
        data=stream.read(4*n*dtype.itemsize)
        if len(data)!=4*n*dtype.itemsize:raise ValueError('truncated event array')
        current=np.frombuffer(data,dtype).reshape(n,4)
        counts+=bins(current,ticks)
        left-=n
    if not counts.sum() or counts.max()>65535:raise ValueError('empty or overflowing 16-bit clip')
    return counts.astype(np.uint16)

def read_recordings(filename,split,ticks=128):
    tag='ibmGesture'+split.title()+'/'
    entries={}
    # Read the numeric arrays in the archive stream. Never extract paths or load pickles.
    with tarfile.open(filename,'r|gz',bufsize=2**20) as archive:
        for m in archive:
            if not m.isfile() or not m.name.endswith('.npy') or '/._' in m.name:continue
            path=m.name.removeprefix('./')
            match=re.fullmatch(tag+r'user(\d+)_([^/]+)/(\d+)\.npy',path)
            if match is None or path in entries:raise ValueError('unknown gesture file '+path)
            actor,light,label=match.groups()
            with archive.extractfile(m) as stream:
                entries[path]=(recording(stream,ticks),int(label),int(actor),light)
            if len(entries)%100==0:print(split,'clips',len(entries),flush=True)
    if not entries:raise ValueError('no event clips')
    frames,labels,actors,conditions=zip(*(entries[key] for key in sorted(entries)))
    if set(labels)!=set(range(11)):raise ValueError('bad class set')
    return np.stack(frames),np.array(labels,dtype=np.int64),np.array(actors,dtype=np.int64),np.array(conditions)

def _write(path,**values):
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**values)
    os.replace(tmp,path)

def gesture_cache(root,ticks):
    """Pool a single high-resolution pass to all shorter clocks by exact summation."""
    if ticks not in (16,32,64,128):raise ValueError('use a supported gesture length')
    root=Path(root)
    base=root/'dvs-128-v1.npz'
    ids=root/'dvs-groups-v1.npz'
    if not base.is_file() or not ids.is_file():
        cols={}
        meta={}
        for split in ('train','test'):
            X,y,who,cond=read_recordings(fetch(root,split),split)
            cols[split+'_x'],cols[split+'_y']=X,y
            meta[split]=who
            meta[split+'_light']=cond
        if set(meta['train'])&set(meta['test']):raise ValueError('shared test subject')
        _write(ids,**meta)
        _write(base,**cols)
    if ticks==128:return base
    cols={}
    with np.load(base,allow_pickle=False) as f:
        for split in ('train','test'):
            x=f[split+'_x']
            out=x.reshape(len(x),ticks,128//ticks,SITES).sum(2,dtype=np.int64)
            if out.max()>65535:raise ValueError('gesture count overflow')
            cols[split+'_x']=out.astype(np.uint16)
            cols[split+'_y']=f[split+'_y']
    path=root/f'dvs-{ticks}-v1.npz'
    _write(path,**cols)
    return path
