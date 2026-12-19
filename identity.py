"""Immutable run identities, completeness checks, and advisory locks for shared queues."""
import contextlib
import functools
import hashlib
import json
import os
from pathlib import Path
import tempfile

from datasets import required_files,filehash

HERE=Path(__file__).resolve().parent
DEPS={'gallery':['retrieval_controls','future','precision','capacity'],'meter':['wiring','ring','cycles','jitter','sequential','table_shift','transfer_bound'],'refine':['splice','transport','safeguard','temporal','hidden','feedback']}

def code_files(study):
    names=['config','identity','run','codec','datasets','nets','sources','scan','gesture','hardware','strata',study]+DEPS[study]
    return [HERE/(k+'.py') for k in names]

@functools.lru_cache(maxsize=4096)
def _cached(path,size,modified):
    return filehash(path)

def digest(path):
    path=Path(path).resolve()
    s=path.stat()
    return _cached(path,s.st_size,s.st_mtime_ns)

def identity(cfg):
    files=required_files(cfg)
    args={k:v for k,v in vars(cfg).items() if k not in ('out','data') and not k.startswith('_')}
    args['inputs']={p.name:digest(p) for p in files}
    args['sha256']=args['inputs'][files[0].name]
    args.update({p.name:digest(p) for p in code_files(cfg.study)})
    return args

def old_key(inputs):
    # The successor's training variant and profiling switches cannot affect the old model.
    subset={k:v for k,v in inputs.items() if k not in ('variant','energy','inputs','exhaustive','repeats')}
    return hashlib.sha256(json.dumps(subset,sort_keys=True).encode()).hexdigest()

def atomic_json(dest,info):
    p=Path(dest)
    payload=json.dumps(info,allow_nan=False,indent=2,sort_keys=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf8',delete=False,dir=p.parent,
                                     prefix=p.name+'.',suffix='.tmp') as f:
        temp=Path(f.name)
        f.write(payload+'\n')
        f.flush()
        os.fsync(f.fileno())
    try: os.replace(temp,p)
    finally: temp.unlink(missing_ok=True)

def record_artifacts(folder):
    files=[p for p in folder.iterdir() if p.suffix in ('.pt','.npz') and p.is_file()]
    return {f.name:dict(bytes=f.stat().st_size,sha256=digest(f)) for f in sorted(files)}

def verify_artifacts(folder,info,deep=False):
    records=info['artifacts']
    if not records:return False
    for name,entry in records.items():
        if Path(name).name!=name or not name.endswith(('.npz','.pt')):return False
        p=folder/name
        if not p.is_file() or p.stat().st_size!=entry['bytes']:return False
        if deep and digest(p)!=entry['sha256']:return False
    return True

def summary_digest(payload):
    """Hash the numeric report with its provenance, after normalizing JSON object keys."""
    clean={k:v for k,v in payload.items() if k!='summary_sha256'}
    normalized=json.loads(json.dumps(clean,allow_nan=False))
    return hashlib.sha256(json.dumps(normalized,separators=(',',':'),sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()

METHODS={
'gallery':set('cheap clock costly dense_mlp dense_ridge drop event_price half jitter_fit last_only monotone offline old_full old_prefix procrustes protected quarter reuse shuffled unchanged unclipped wire'.split()),
'meter':set('atc bbse bcts_em cal_atc cal_confidence cal_doc clock_order confidence cycles cycles_box cycles_tuned cycles_tuned_box degree1 degree2 degree4 doc early em first half high_price hybrid last late learned learned_half learned_low learned_quarter level low_price matched_random matched_rate max_range no_price occurrence order outputs permuted quarter random_ring rate reverse soft_bbse source'.split()),
'refine':set('activity all_fine avoid_harm best_fixed boundary center first gain gru last leverage linear log no_margin onset oracle precision preview ranking raw saturation shuffled spectrum state stride traffic uniform value'.split())}

def check_grid(result,seen):
    cfg=result['config']
    study=cfg['study']
    if result.get('summary_sha256')!=summary_digest(result):raise ValueError('summary changed')
    if cfg['dataset'] in ('m10','m40','objbg','objonly') and cfg['mode'] not in ('analog','pointwise'):
        roles=['old','new'] if study=='gallery' else ['classifier']
        wanted={(m,b) for m in roles for b in range(1,5)}
        rows=result.get('gradient',[])
        if len(rows)!=len(wanted) or {(r['method'],r['layer']) for r in rows}!=wanted:
            raise ValueError('missing gradient control')
        if any(r['queries']<=0 or r['cells']<=0 or not 0<=r['rerouted']<=1 or r['rms_jacobian']<0 for r in rows):
            raise ValueError('bad gradient diagnostic')
    if study=='gallery':
        axes=[(u,) for u in (1,2,4,8)]
        files=['old.pt','new.pt','query_metrics.npz','times.npz','classifiers.npz','clock-packed.npz']
        files+=['ap-clock.npz','ap-wire.npz','capacity.npz']
        from capacity import METHODS as routes,widths
        capped=result['capacity']
        D=cfg['width']
        pairs={(m,B,t) for m in routes for B in widths(D) for t in (1,2,4,8)}
        grid={(r['method'],r['cap'],r['tick']):r for r in capped}
        if set(grid)!=pairs or len(capped)!=len(pairs):raise ValueError('capacity sweep')
        for (m,B,t),r in grid.items():
            if r['peak']>r['active'] or r['active']>B or r['events']>r['peak']+1.e-8:
                raise ValueError('wire cap exceeded')
            if r['objective']<grid['fit_cap',B,t]['objective']-1.e-6:
                raise ValueError('infeasible budget optimum')
        for r in result['rows']:
            if r['method']=='clock' and abs(r['map10']-grid['fit_cap',D,r['tick']]['map10'])>1.e-6:
                raise ValueError('unconstrained cap changed the search')
        envelopes={(r['method'],r['tick'],r['rule']) for r in result['ap_limits']}
        if envelopes!={(m,t,u) for m in ('clock','wire') for t in (1,2,4,8) for u in ('gap','projection')}:
            raise ValueError('missing precision bounds')
        if len(result['refreshed'])!=4 or len(result['messages'])!=14:raise ValueError('archive evidence')
        if cfg['mode']!='analog' and len(result['collapsed'])!=6:raise ValueError('missing direct graph controls')
        if result.get('future'):
            if any(r['removed_target'] for r in result['future']):raise ValueError('unsafe elimination')
            files.append('future.npz')
    elif study=='meter':
        sizes=[32,128] if cfg['pilot'] else [32,128,512,2048]
        graph=cfg['dataset'] in ('m10','m40','objbg','objonly')
        levels=[0,.02,.05,.1] if graph else [0,.1,.3,.5]
        axes=[(n,mix,lev) for n in sizes for mix in ('natural','0.1','0.5','2','one_class') for lev in levels]
        files=['model.pt','roles.npz','source.npz','calibration.npz']+[f'b{n}-{mix}-{lev}.npz' for n,mix,lev in axes]
        files+=[f'{name}.npz' for name in result['witness']]
        if cfg['pilot'] or (cfg['width']==128 and cfg['size'] in (64,1024) and cfg['mode']=='spike'
                            and cfg['encoding']=='local' and not cfg['grouped'] and not cfg['plain']):
            files.append('stream.npz')
            pop=result['population']
            banks=('rate','first','order','learned')
            pools=[('audit',0.)]+[('test',level) for level in levels]
            combos={(pool,lev,donor,method,rho) for pool,lev in pools for donor in banks for method in banks for rho in (.01,.04,.1)}
            if len(pop)!=len(combos) or combos!={(r['pool'],r['shift'],r['donor'],r['method'],r['rho']) for r in pop}:
                raise ValueError('incomplete transferred witness')
            if any(r['lower_difference']>r['exact_difference']+4.e-6 or
                   (r['pool']=='audit' and r['safe_difference']>r['lower_difference']+1.e-8) for r in pop):
                raise ValueError('invalid population bound')
            controls=result['contingency']
            wanted={(method,n,mix,level) for n,mix,level in axes for method in
                         ('direct_hard','scale_order','scale_rate','over_order','over_rate','over_hard')}
            if len(controls)!=len(wanted) or wanted!={(r['method'],r['size'],r['mix'],r['shift']) for r in controls}:
                raise ValueError('incomplete contingency controls')
            if any(r['max_solver_gap']>1.e-10 for r in controls if r['method'].startswith('over_')):
                raise ValueError('contingency residual')
            h={(r['method'],r['law'],r['tv_budget']) for r in result['streaming']}
            if h!={(name,law,v) for name in ['order','rate','clock_order','cycles','audit_only']
                          for law in ['matched','steady','ramp','switch','feedback','damaged'] for v in (0.,.125,.25,1.)}:
                raise ValueError('missing monitor trajectory')
        clock_variants={(r['method'],r['channel'],r['radius']) for r in result['timing']}
        if clock_variants!={(m,f,u) for m in ('order','clock_order') for f,rr in
                 [('delay',[1,2,4]),('jitter',[1,2]),('erase',[0])] for u in rr}:
            raise ValueError('incomplete timing error experiment')
        if graph and cfg['mode']!='analog':
            files.append('direct.npz')
            if len(result['collapsed'])!=1:raise ValueError('missing direct graph control')
        if len(result['messages'])!=16 or len(result['diagnostics'])!=32:raise ValueError('monitor evidence')
    else:
        axes=[(l,) for l in cfg['lengths']]
        files=['model.pt','value.pt','traffic.pt','raw.pt','gru.pt','roles.npz','guard.npz','decisions.npz','variable.npz']
        files.append('address.npz')
        address=result['address']
        expected_addr={(L,b,p,r) for L in cfg['lengths'] for b in range((cfg['size']-L).bit_length()+1)
                         for p in ('value','traffic','raw','gru') for r in ('activity','excess','random')}
        if len(address)!=len(expected_addr) or {(r['length'],r['reverse'],r['method'],r['sensor']) for r in address}!=expected_addr:
            raise ValueError('incomplete address sweep')
        points={(r['length'],r['method']):r for r in result['rows']}
        blind={}
        for r in address:
            point=points[r['length'],r['method']]
            if r['bits']!=r['forward']+r['reverse'] or r['bits']!=point['bit_cap']:
                raise ValueError('address cost')
            if r['suffix']==0 and (r['agreement']!=1 or abs(r['accuracy']-point['accuracy'])>2.e-6):
                raise ValueError('full feedback')
            if r['reverse']==0 and r['accuracy']!=blind.setdefault((r['sensor'],r['length']),r['accuracy']):
                raise ValueError('one-way dependence on receiver')
        if 1 in cfg['lengths']:
            files.append('single_bin.npz')
            combos={(d['method'],d['length'],d['law']) for d in result['hidden']}
            if combos!={(m,l,k) for m in ['value','raw','gru','traffic'] for l in cfg['lengths']
                         for k in ['uniform','eligible','overflow']}:raise ValueError('incomplete hidden-bin grid')
            for d in result['hidden']:
                if abs(d['hindsight']-d['accuracy']-d['hidden_gap']-d['policy_gap'])>1e-7:
                    raise ValueError('information accounting')
        sizes=[256,512,1024,2048] if cfg['dataset']=='dvs' else [35,70,140,280]
        methods='avoid_harm gain gru oracle precision raw skip spectrum traffic traffic_peak value'.split()
        v={(r['limit'],r['method']) for r in result['variable']}
        if v!={(n,m) for n in sizes for m in methods}:raise ValueError('budget grid')
        for r in result['variable']:
            if r['observed_peak_bits']>r['max_bits'] or r['bits']>r['observed_peak_bits']+1e-3:
                raise ValueError('peak wire budget')
        if any(r['bits']>r['bit_cap']+1e-3 for r in result['rows']):raise ValueError('fixed wire budget')
        risk={(r['limit'],r['alpha']) for r in result['harm_control']}
        if risk!={(n,p) for n in sizes for p in (.005,.01,.025,.05,.10)}:raise ValueError('risk grid')
        base=next(x['accuracy'] for x in result['rows'] if x['method']=='preview')
        for row in result['variable']+result['harm_control']:
            if abs(row['accuracy']-base-(row['repairs']-row['harms']))>2.e-6:
                raise ValueError('adaptive accounting')
            if row['bits']>row['max_bits']+1.e-3:raise ValueError('adaptive payload')
    if seen!={(method,)+x for method in METHODS[study] for x in axes}:raise ValueError('condition grid mismatch')
    missing=set(files)-set(result['artifacts'])
    if missing:raise ValueError('missing artifact declarations: '+str(sorted(missing)))

def validate_rows(result):
    """Partial summaries and duplicated measurements must not appear complete."""
    a=result['config']
    study=a['study']
    rows=result['rows']
    axis={'gallery':('tick',),'meter':('size','mix','shift'),'refine':('length',)}[study]
    seen={(row['method'],)+tuple(row[k] for k in axis) for row in rows}
    check_grid(result,seen)
    if len(seen)!=len(rows):raise ValueError('duplicate measurement rows')
    if study=='gallery':
        expected=22*4
        if a['pilot'] or (a['width']==128 and a['mode']=='spike' and a['variant']=='fresh'):
            if len(result.get('future',[]))!=48:raise ValueError('missing completion proof audit')
        core={'clock','wire','drop','monotone','dense_ridge','dense_mlp','offline','protected','jitter_fit'}
        if not result.get('shortlists') or not result.get('stress'):raise ValueError('incomplete archive controls')
    elif study=='meter':
        expected=44*5*4*(2 if a['pilot'] else 4)
        core={'order','rate','learned','matched_rate','bbse','confidence','bcts_em','clock_order','degree2','cycles','cycles_box','cycles_tuned','cycles_tuned_box'}
        if len(result.get('witness',{}))!=32 or not result.get('pure'):raise ValueError('incomplete monitor')
    else:
        expected=28*len(a['lengths'])
        core={'value','traffic','spectrum','raw','preview','precision','oracle','all_fine'}
        if not result.get('checked_windows') or not result.get('checked_decisions'):
            raise ValueError('missing correctness audit')
        if len(result.get('harm_control',[]))!=20:raise ValueError('missing risk audit')
        if len(result['variable'])!=44:raise ValueError('missing budget settings')
    if len(rows)!=expected or not core.issubset({r['method'] for r in rows}):
        raise ValueError(f'{study} expected {expected} rows, found {len(rows)}')
    if any('accuracy' in r and abs(r['accuracy']-r['repairs']+r['harms']-
                next(x['accuracy'] for x in rows if x['method']=='preview' and x['length']==r['length']))>2.e-6
           for r in rows if study=='refine'):
        raise ValueError('repair-harm accounting')
    if a['device']=='cuda' and 'H100' not in result['system']['device']:raise ValueError('H100 required')
    if a['device']=='cuda' and not result.get('gpu',result.get('profile')):raise ValueError('missing profile')
    json.dumps(result,allow_nan=False)

class Busy(RuntimeError):pass

@contextlib.contextmanager
def claim(path):
    """Keep the same inode. Linux releases flock when the final worker descriptor closes."""
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            if f.tell()==0:
                f.write(b'\0')
                f.flush()
            f.seek(0)
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise Busy(str(path)) from e
        else:
            import fcntl
            try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as e:raise Busy(str(path)) from e
        yield f

def active(path):
    if not Path(path).exists():return False
    try:
        with claim(path):return False
    except Busy:return True
