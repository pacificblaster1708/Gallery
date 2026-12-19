"""Fetch versioned benchmark inputs. Data stays on the training host."""
from pathlib import Path, PurePosixPath
import hashlib, os, shutil, tarfile, time, urllib.request

HF='https://huggingface.co/datasets/'
MODEL=(HF+'Pointcept/modelnet40_normal_resampled-compressed/resolve/e8c65cbfb3a8f38d291f26144a3c2d0b5b429616/modelnet40_normal_resampled.tar.gz',
       1700496277,'51fdef7563cd4b6eeec4c59db2af3a862efd68a50c6908d2a2985410eb508168')
SCAN=('https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip',13099259542,None)


# Contiguous IDs audited against the official ModelNet10 train/test OFF file names.
MN10={'bathtub':(106,156),'bed':(515,615),'chair':(889,989),'desk':(200,286),'dresser':(200,286),
      'monitor':(465,565),'night_stand':(200,286),'sofa':(680,780),'table':(392,492),'toilet':(344,444)}
SCANS={'objbg':('main_split','standard'),'objonly':('main_split_nobg','standard'),'pb':('main_split','pb')}

def fingerprint(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def valid(path,n,sha):
    return path.is_file() and path.stat().st_size==n and (not sha or fingerprint(path)==sha)

def fetch(directory,url,n,sha):
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/url.rsplit('/',1)[1]
    if target.exists():
        if valid(target,n,sha):return target
        raise ValueError('Unexpected data at '+str(target)+'. Preserve it and choose a new cache.')
    tmp=target.with_suffix(target.suffix+'.partial')
    for attempt in range(5):
        offset=tmp.stat().st_size if tmp.exists() else 0
        if offset==n:break
        try:
            print('Downloading',target.name,'at',offset,'of',n,'bytes',flush=True)
            req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=180) as src:
                if src.status==206:
                    if not src.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise ValueError('Bad range response')
                elif src.status==200:offset=0
                else:raise ValueError('Unexpected HTTP status')
                with tmp.open('ab' if offset else 'wb') as dst:
                    while block:=src.read(4*1024*1024):
                        dst.write(block)
                        if dst.tell()>n:raise ValueError('Archive size changed')
                        if dst.tell()%(256*1024**2)<len(block):print(target.name,round(100*dst.tell()/n,1),'%',flush=True)
            if tmp.stat().st_size==n:break
        except (OSError,EOFError) as err:
            print('Retry',attempt+1,type(err).__name__,flush=True)
            if attempt==4:raise
            time.sleep(2**attempt)
    if not valid(tmp,n,sha):raise ValueError('Incomplete download or checksum mismatch at '+str(tmp))
    os.replace(tmp,target)
    return target

def member(reader,path,size):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size==size:return
    temp=path.with_suffix(path.suffix+'.partial')
    with temp.open('wb') as dst:shutil.copyfileobj(reader,dst,length=1024*1024)
    if temp.stat().st_size!=size:raise ValueError('Incomplete member '+str(path))
    os.replace(temp,path)

def unpack_model(path,target):
    if (target/'.extracted').exists():return
    with tarfile.open(path,'r|gz') as src:
        for item in src:
            p=PurePosixPath(item.name)
            if not item.isfile() or p.suffix!='.txt' or '..' in p.parts or p.is_absolute():continue
            if not all(c.isascii() and (c.isalnum() or c in '_.') for c in p.name):continue
            if p.name.startswith('modelnet') and p.name.endswith(('_train.txt','_test.txt','_shape_names.txt')):out=target/p.name
            else:
                cat=p.stem.rsplit('_',1)[0]
                if not cat or cat[0]=='.' or p.parent.name!=cat:continue
                out=target/cat/p.name
            with src.extractfile(item) as reader:member(reader,out,item.size)
    if not (target/'chair/chair_0001.txt').exists():raise ValueError('Unexpected ModelNet layout')
    (target/'.extracted').touch()

def write_m10_lists(folder):
    def put(key,ids):
        p=folder/('modelnet10_'+key+'.txt')
        rows=list(ids)
        if p.is_file():
            old=p.read_text().split()
            if len(old)!=len(rows) or set(old)!=set(rows):raise ValueError('Unexpected ModelNet10 split in '+str(p))
        else:p.write_text('\n'.join(rows)+'\n')
    put('shape_names',MN10)
    for split in ('train','test'):
        put(split,(f'{cat}_{i:04d}' for cat,(end,total) in MN10.items()
                   for i in (range(1,end+1) if split=='train' else range(end+1,total+1))))
