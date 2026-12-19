"""Run one signed configuration. Jobs use the same worker on a host and in a Slurm shard."""
import os
import socket
import json
import platform
import time
import numpy as np
import torch
import scipy
import h5py
from config import settings,folder
from datasets import load
from identity import (identity,claim,atomic_json,verify_artifacts,old_key,
                      record_artifacts,validate_rows,summary_digest)

def system_info(a):
    details=dict(torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
        scipy=scipy.__version__,h5py=h5py.__version__,python=platform.python_version(),device='cpu')
    if a.device=='cuda':
        prop=torch.cuda.get_device_properties(0)
        if 'H100' not in prop.name:raise RuntimeError('This plan requires an H100')
        details.update(device=prop.name,bytes=int(prop.total_memory),
                       capability=list(torch.cuda.get_device_capability(0)),
                       cudnn=torch.backends.cudnn.version(),
                       matmul='highest',tf32=False)
    return details

def worker(a,output):
    inputs=identity(a)
    meta=output/'config.json'
    if meta.exists() and json.loads(meta.read_text())!=inputs:
        raise ValueError('Config, inputs or code differ. Choose another --out directory: '+str(output))
    dest=output/'summary.json'
    if dest.is_file():
        existing=json.loads(dest.read_text())
        if existing['config']!=inputs or not verify_artifacts(output,existing,deep=True):
            raise ValueError('Artifact mismatch. Preserve these files and use a different output root.')
        validate_rows(existing)
        print('Complete',dest)
        return
    info=system_info(a)
    atomic_json(meta,inputs)
    runtime=output/'environment.json'
    if runtime.is_file() and json.loads(runtime.read_text())!=info:
        raise ValueError('Resume on matching software and accelerator, or use a fresh output root.')
    atomic_json(runtime,info)
    a._old_identity=old_key({**inputs,'environment':info})
    if a.study=='gallery': from gallery import run
    elif a.study=='meter': from meter import run
    else: from refine import run
    if a.device=='cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    begin=time.perf_counter()
    result=run(load(a.data,a.dataset,a.size,a.pilot),a,output)
    if a.device=='cuda':torch.cuda.synchronize()
    result['last_invocation_seconds']=time.perf_counter()-begin
    result['config']=inputs
    result['system']=info
    result['fits']=a._fits
    result['artifacts']=record_artifacts(output)
    result['summary_sha256']=summary_digest(result)
    validate_rows(result)
    atomic_json(dest,result)
    print('Finished',dest,flush=True)

def main():
    a=settings()
    if a.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available. Check PyTorch and the assigned GPU.')
    output=folder(a)
    output.mkdir(parents=True,exist_ok=True)
    with claim(output/'worker.lock'):
        marker=output/'RUNNING'
        marker.write_text(f'{socket.gethostname()} pid={os.getpid()} job={os.environ.get("SLURM_JOB_ID","")} start={time.time()}\n')
        try:worker(a,output)
        finally:marker.unlink(missing_ok=True)

if __name__=='__main__':main()
