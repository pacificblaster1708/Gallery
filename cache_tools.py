"""Move only prepared arrays between a download host and an offline compute cluster."""
import argparse
import contextlib
import os
import zipfile
from pathlib import Path
import json
from datasets import required_files,check_cache,check_groups
from config import settings
from suite import HERE,STUDIES,jobs,input_pairs
from identity import claim,digest

def required(study,tier,root):
    files=set()
    pairs=set()
    tasks=jobs(study,tier)
    pairs.update(input_pairs(tasks))
    for task in tasks:
        # The argument parser also enforces the experiment protocol.
        from types import SimpleNamespace
        args=SimpleNamespace(data=root,out=Path('runs'),energy=False)
        files.update(required_files(settings(task.args(args))))
    return sorted(files),sorted(pairs)

def check(study,tier,root):
    from datasets import EVENTS
    files,pairs=required(study,tier,root)
    missing=[p.name for p in files if not p.is_file()]
    if missing:raise SystemExit('Missing prepared inputs '+', '.join(missing))
    for name,size in pairs:
        check_cache(root/f'{name}-{size}-v1.npz',name,size)
    for name in sorted({n for n,s in pairs if n in EVENTS}):
        check_groups(root,name)
    return {p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in files}

def build(study,tier,root,target):
    if target.exists():raise FileExistsError('Use a fresh destination for the portable cache')
    files=check(study,tier,root)
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
        for name in files:z.write(root/name,name)
        z.writestr('prepared.json',json.dumps(files,sort_keys=True,indent=2))
    with zipfile.ZipFile(target) as z:
        bad=z.testzip()
        if bad is not None:raise ValueError('damaged cache file '+str(bad))
    return files

def main():
    p=argparse.ArgumentParser(description=__doc__)
    tag=HERE/'STUDY'
    default=tag.read_text().strip() if tag.exists() else 'all'
    p.add_argument('op',choices=['pack','check'])
    p.add_argument('tier',choices=['pilot','core','main','primary','full','confirm','scout'],default='confirm',nargs='?')
    p.add_argument('--data',type=Path,default=Path(os.environ.get('SNN_DATA','data')))
    p.add_argument('--study',choices=STUDIES+['all'] if default=='all' else [default],default=os.environ.get('SNN_STUDY',default))
    p.add_argument('--zip',type=Path,default=Path('prepared.zip'))
    a=p.parse_args()
    if a.study not in (STUDIES+['all'] if default=='all' else [default]):p.error('study not included')
    if not a.data.is_dir():p.error('missing data folder')
    with claim(a.data/'.prepare.lock') if a.op=='pack' else contextlib.nullcontext():
        if a.op=='pack':
            files=build(a.study,a.tier,a.data,a.zip)
            print('Prepared file archive',a.zip)
        else:
            files=check(a.study,a.tier,a.data)
            manifest=a.data/'prepared.json'
            if manifest.exists():
                known=json.loads(manifest.read_text(encoding='utf-8'))
                for name,entry in files.items():
                    if known.get(name)!=entry:raise ValueError('prepared cache differs '+name)
                print('Digests match the transfer manifest')
            else:
                print('Validated local caches, no transfer manifest supplied')
    print(len(files),'arrays and metadata files, total bytes',sum(x['bytes'] for x in files.values()))

if __name__=='__main__':main()
