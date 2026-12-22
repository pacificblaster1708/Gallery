"""Independent follow-up studies. Run python next.py --help from this project."""
from pathlib import Path
import os,sys,subprocess,csv,json,hashlib,statistics,platform,itertools,zipfile,math,argparse,time
from collections import defaultdict,Counter

ROOT=Path(__file__).resolve().parent
STUDY=(ROOT/'STUDY').read_text().strip().lower()
G=STUDY=='gallery'
POINTS=['m40','m10','objbg','objonly']
EVENTS=['shd','ssc','dvs']
SEEDS=(0,1,2)


def schedule(tier):
    if tier=='pilot':return [('m40',0,'fresh' if G else 'original')]
    return [(ds,seed,rule) for seed in SEEDS for ds in (POINTS if G else POINTS+EVENTS)
            for rule in ((['fresh','warm','distill','latched','frozen_head'] if tier=='full' else ['fresh'])
                         if G else (['original','grouped'] if tier=='full' and ds in EVENTS else ['original']))]


def partitions(tier,workers):
    # Reuse Gallery's old backbone within a seed/dataset and balance dissimilar costs.
    groups=defaultdict(list)
    for ds,seed,r in schedule(tier):groups[ds,seed].append((ds,seed,r))
    weights={'ssc':6,'shd':2,'dvs':2,'m40':5,'m10':2,'objbg':1,'objonly':1}
    result=[[] for _ in range(workers)];cost=[0]*workers
    for k,jobs in sorted(groups.items(),key=lambda kv:-weights[kv[0][0]]*len(kv[1])):
        i=cost.index(min(cost));result[i]+=jobs;cost[i]+=weights[k[0]]*len(jobs)
    return result


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def code_id():
    return digest({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for pat in ('*.py','*_reference.json','STUDY') for p in ROOT.glob(pat)})


def job_file(args,job):
    ds,seed,rule=job
    return args.out/args.tier/'jobs'/f'{ds}-{rule}-s{seed}.json'


def inventory(a):
    """Path existence only. The loaders check hashes, schemas and compatible roles."""
    import config,datasets
    counts=Counter()
    for ds,seed,v in schedule(a.tier):
        flags=['--variant',v] if G else (['--grouped'] if v=='grouped' else [])
        cfg=config.settings([STUDY,'--dataset',ds,'--seed',str(seed),'--out',str(a.runs),*flags])
        root=config.folder(cfg)
        rel=root.relative_to(a.runs)
        data=datasets.cache(a.data,ds,cfg.size).is_file()
        ids=ds not in EVENTS or datasets.speakers_path(a.data,ds).is_file()
        if G:
            cached=(a.cache/'arrival-v1'/rel/'arrivals.json').is_file()
            traces=(root/'times.npz').is_file()
            weights=all((root/f).is_file() for f in ['old.pt','new.pt'])
        else:
            cached=(a.cache/'meter-features'/rel/'primary.json').is_file()
            levels=('0','0.1','0.3','0.5') if ds in EVENTS else ('0','0.02','0.05','0.1')
            traces=all((root/f).is_file() for f in ['source.npz']+['target-'+s+'.npz' for s in levels])
            weights=(root/'model.pt').is_file()
        state=('need group IDs' if v=='grouped' and not ids else 'cache' if cached else
               'recordings' if traces else 'prepare data' if not (data and ids) else
               'checkpoints' if weights else 'check shared weights or fit')
        print(ds,v,seed,state,root)
        counts[state]+=1
    print('File presence only. Run verifies digests.',dict(counts))


def load(path,job,tier,token):
    if not path.is_file():return None
    body=json.loads(path.read_text(encoding='utf8'))
    expect=body.pop('digest')
    if (digest(body)!=expect or body['source']!=token or body['study']!=STUDY or
        body['tier']!=tier or body['job']!=list(job) or not body['result']['rows']):
        raise ValueError('Stale or damaged result. Choose a fresh --out directory: '+str(path))
    return body


def fit(args,job,torch):
    ds,seed,rule=job
    kw=dict(data=str(args.data),runs=str(args.runs),cache=str(args.cache),
            device='cuda',train_missing=args.train_missing)
    import follow_data
    if G:
        import search_stream
        d=follow_data.load_data(ds,seed,rule,**kw)
        m=d['metadata']
        original=m['origin']=='original_times' or m.get('old_source')==m.get('new_source')=='original'
        if m.get('expected_ap') and original:
            m['ap_parity_max_error']=float(max(follow_data.verify_baselines(d).values()))
        return search_stream.run(d,seed,args.tier,'cuda')
    import audit_stream
    d=follow_data.load_meter(ds,seed,grouped=rule=='grouped',**kw)
    return audit_stream.run(d,seed,args.tier,'cuda')


def worker(a):
    jobs=partitions(a.tier,a.shards*a.gpus)[a.rank*a.gpus+a.worker]
    if not jobs:return
    import torch,numpy,scipy
    from identity import claim
    if not torch.cuda.is_available():raise SystemExit("No CUDA GPU. This launcher requires a CUDA PyTorch build.")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    token=code_id()
    info=dict(device=torch.cuda.get_device_name(0),vram=int(torch.cuda.get_device_properties(0).total_memory),
              torch=str(torch.__version__),cuda=torch.version.cuda,numpy=numpy.__version__,scipy=scipy.__version__,
              python=platform.python_version(),worker=a.worker,shard=a.rank)
    for job in jobs:
        p=job_file(a,job);p.parent.mkdir(parents=True,exist_ok=True)
        with claim(p.with_suffix('.lock')):
            if load(p,job,a.tier,token):
                print('Already complete',job,flush=True);continue
            t=time.perf_counter();print('Starting',job,info['device'],flush=True)
            result=fit(a,job,torch)
            torch.cuda.synchronize()
            body=dict(job=list(job),study=STUDY,tier=a.tier,source=token,system=info,
                      seconds=time.perf_counter()-t,result=result)
            body['digest']=digest(body)
            tmp=p.with_suffix('.tmp')
            tmp.write_text(json.dumps(body,allow_nan=False),encoding='utf8')
            os.replace(tmp,p)
            print('Completed',job,'rows',len(result['rows']),'seconds',round(body['seconds'],1),flush=True)
            del result,body;torch.cuda.empty_cache()


def write_csv(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def exact(vals):
    obs=abs(sum(vals))
    return sum(abs(sum(v*s for v,s in zip(vals,sign)))>=obs-1e-12
               for sign in itertools.product((-1,1),repeat=len(vals)))/2**len(vals)


def summarize(rows,keys,seeds):
    grouped=defaultdict(dict)
    for r in rows:
        k=tuple(r.get(x) for x in keys)
        if r['seed'] in grouped[k]:raise ValueError(('duplicate',k))
        grouped[k][r['seed']]=r
    out=[]
    for key,byseed in grouped.items():
        if set(byseed)!=set(seeds):raise ValueError(('missing seed',key))
        dest=dict(zip(keys,key));dest['seeds']=len(seeds)
        fields=[k for k in byseed[seeds[0]] if k not in keys+['seed','stream','reps','queries','replicates']]
        for k in fields:
            vals=[byseed[s][k] for s in seeds]
            dest[k+'_mean']=statistics.mean(vals)
            if len(vals)>1:dest[k+'_sd']=statistics.stdev(vals)
        out.append(dest)
    return out


def contrasts(rows,paired,seeds):
    group=defaultdict(dict)
    for r in rows:
        if G:
            if r['tick']!=0 or r['budget']!=64:continue
            keys=['dataset','variant']
        else:
            if r['budget']!=64 or r['law']!='mix05':continue
            keys=['dataset','variant','shift']
        key=tuple(r[k] for k in keys)
        group[key].setdefault(r['method'],{})[r['seed']]=r
    out=[]
    for k,methods in group.items():
        options=([('gap',x,'ap') for x in ['drop','clock','wire','coordinate','refit','no_wait']]+
                 [('gap_under_drop',x,m) for m in ('ap','tie_ap','overlap','final_pulses')
                  for x in ('drop','coordinate_under_drop','no_wait_under_drop')]) if G else (
                 [('safe_time',x,m) for x in ('safe_counts','safe_matched_null','safe_maxprob','safe_output','audit_time','srs_cs')
                  for m in ('mae','design_mse','width')]+
                 [('safe_fused','safe_fused_count','mae'),('safe_time','scaled_time','mae')]+
                 [('audit_time',x,'mae') for x in ['audit_counts','audit_matched_null','audit_maxprob','uniform','scaled_time','audit_reverse','audit_output']]+
                 [('audit_time',x,'width') for x in ['srs_cs','srs_exact']])
        for main,ref,metric in options:
            vals=[(methods[main][i][metric]-methods[ref][i][metric])*(1 if G and metric!='final_pulses' else -1) for i in seeds]
            out.append(dict(**dict(zip(keys,k)),method=main,reference=ref,metric=metric,
                     **{'seed'+str(i):v for i,v in zip(seeds,vals)},gain=statistics.mean(vals),
                     sd=statistics.stdev(vals) if len(vals)>1 else None,
                     exact_two_sided_p=exact(vals) if len(vals)>1 else None))
    return out


def main_effects(comparisons,seeds):
    """Equal weight per primary dataset. Keep all variants and shifts in comparisons."""
    groups=defaultdict(list)
    for r in comparisons:
        if r['variant']!=('fresh' if G else 'original') or r.get('shift',0)!=0:continue
        groups[r['method'],r['reference'],r['metric']].append(r)
    rows=[]
    if not groups:raise ValueError("No primary comparisons")
    for (m,ref,metric),part in groups.items():
        values={f'seed{i}':statistics.mean(r[f'seed{i}'] for r in part) for i in seeds}
        rows.append(dict(method=m,reference=ref,metric=metric,collections=len(part),
                         wins=sum(r['gain']>0 for r in part),**values,
                         gain=statistics.mean(values.values()),
                         sd=statistics.stdev(values.values()) if len(seeds)>1 else None))
    return rows


def collect(a):
    entries=[];missing=[];token=code_id()
    for j in schedule(a.tier):
        p=job_file(a,j);data=load(p,j,a.tier,token)
        if data is None:missing.append(p.name)
        else:entries.append(data)
    print(f'{len(entries)} complete, {len(missing)} missing',missing[:8])
    if a.action=='status':return
    if missing:raise SystemExit('Incomplete. Rerun with the same tier and paths to resume.')
    tier=a.out/a.tier
    folder=tier/'report';folder.mkdir(parents=True,exist_ok=True)
    seeds=[0] if a.tier=='pilot' else list(SEEDS)
    rows=[];paired=[];env=[];bench=[];stops=[]
    for e in entries:
        ds,seed,v=e['job'];meta=dict(dataset=ds,variant=v,seed=seed)
        res=e['result']
        env.append(dict(**meta,**e['system'],origin=res['provenance']['origin'],seconds=e['seconds'],source=token))
        rows.extend(dict(**meta,**r) for r in res['rows'])
        paired.extend(dict(**meta,**r) for r in res['paired'])
        if G:
            stops.extend(dict(**meta,**r) for r in res['stops'])
            for m,b in res['benchmarks'].items():
                if m=='sender_and_path':
                    for batch,configs in b.items():
                        for method,ms in configs.items():
                            bench.append(dict(**meta,scope=method,batch=batch,median_ms=ms['median_ms'],
                                    p95_ms=ms['p95_ms'],sender_bytes=res['sender_bytes'] if 'gap' in method else ''))
                else:
                    assert b['exact_agreement']
                    for batch,timing in b['timing'].items():
                        for method,ms in timing['methods'].items():
                            bench.append(dict(**meta,scope='receiver_'+method,input=m,batch=batch,
                                median_ms=ms.get('median_ms'),p95_ms=ms.get('p95_ms'),index_bytes=b['index_bytes'],
                                postings_all_queries=b['work'].get(method,{}).get('postings_read','')))
    keys=['dataset','variant','budget','method']+(['tick'] if G else ['law','shift','batch'])
    pkeys=keys+(['reference'] if G else [])
    files=dict(measurements=rows,paired=paired,environments=env,means=summarize(rows,keys,seeds),
               paired_means=summarize(paired,pkeys,seeds),comparisons=contrasts(rows,paired,seeds))
    files['primary']=main_effects(files['comparisons'],seeds)
    if bench:files['hardware']=bench
    if stops:
        files['stops']=stops
        files['stop_means']=summarize(stops,keys,seeds)
    for name,content in files.items():write_csv(folder/(name+'.csv'),content)
    archive=tier/(STUDY+'-'+a.tier+'-results.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in files:z.write(folder/(name+'.csv'),'report/'+name+'.csv')
        for j in schedule(a.tier):
            p=job_file(a,j);z.write(p,'jobs/'+p.name)
        for item in ['RESEARCH.md','README.md']:z.write(ROOT/item,item)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise IOError("ZIP validation failed")
    print('Saved',archive.resolve())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','plan','inventory','run','status','collect','check'])
    p.add_argument('--tier',default='pilot',choices=['pilot','core','full'])
    for name,env,default in [('data','SNN_DATA','data'),('runs','SNN_OUT','runs'),
                             ('cache','NEXT_CACHE','follow_cache'),('out','NEXT_OUT','follow_results')]:
        p.add_argument('--'+name,type=Path,default=os.environ.get(env,default))
    p.add_argument('--train-missing',action='store_true',help='Allow a fit in the separate cache only when required.')
    p.add_argument('--gpus',type=int,default=1)
    p.add_argument('--shards',type=int,default=int(os.getenv('SNN_SHARDS','1')))
    p.add_argument('--rank',type=int,default=int(os.getenv('SNN_RANK','0')))
    p.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    if min(a.gpus,a.shards)<1 or not 0<=a.rank<a.shards:p.error('invalid GPU/shard count or rank')
    if a.action=='plan':
        chunks=partitions(a.tier,a.gpus*a.shards)
        print(STUDY,a.tier,'jobs',len(schedule(a.tier)),'GPU slots',len(chunks))
        for i,jobs in enumerate(chunks):print('slot',i,len(jobs),'jobs',jobs)
    elif a.action=='inventory':inventory(a)
    elif a.action=='prepare':
        import datasets
        for name in dict.fromkeys(x[0] for x in schedule(a.tier)):
            size=1024 if name in POINTS else 64
            print('Preparing',name,flush=True)
            datasets.prepare(a.data,name,size)
            datasets.check_cache(datasets.cache(a.data,name,size),name,size)
    elif a.action=='check':
        cmd=[sys.executable,'-m','unittest','-v','test_followup']
        if G:cmd.append('test_score_index')
        else:cmd.append('tests.test_follow_data')
        subprocess.run(cmd,cwd=ROOT,check=True)
        if G:subprocess.run([sys.executable,'follow_data.py','--self-test'],cwd=ROOT,check=True)
    elif a.action in ('collect','status'):collect(a)
    elif a.worker is not None:worker(a)
    else:
        import torch
        total=torch.cuda.device_count()
        if total<a.gpus:raise SystemExit(f'Need {a.gpus} visible CUDA device(s), got {total}')
        env=os.environ.copy()
        raw=env.get('CUDA_VISIBLE_DEVICES')
        visible=[v.strip() for v in raw.split(',')] if raw else list(map(str,range(total)))
        slots=partitions(a.tier,a.gpus*a.shards)
        processes=[]
        for i in range(a.gpus):
            if not slots[a.rank*a.gpus+i]:continue
            env.update(CUDA_VISIBLE_DEVICES=visible[i],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            processes.append(subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--worker',str(i)],env=env))
        codes=[x.wait() for x in processes]
        if any(codes):raise SystemExit(f'Worker failed: {codes}. Successful jobs are safe. Fix the first error and rerun.')
        if a.shards==1:collect(a)
        else:print('Shard finished. After all shards finish run collect once.')
if __name__=='__main__':main()
