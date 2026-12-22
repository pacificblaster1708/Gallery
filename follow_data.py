"""Read-only reuse of Gallery first arrivals or reconstruction via original networks.

The returned code arrays oa, na, oc, nc, og, ng, oq, nq are integer matrices
with ticks 1..8 and 9 for silence. Prefix o/n denotes the old/new encoder,
suffix a/c/g/q denotes anchors, calibration, gallery or queries. Gallery
indices refer to the training split, queries to the separate evaluation split.
Use only paired anchors and the old gallery to fit a translator. Labels ya/yc
are optional diagnostics (None if the original data file is unavailable).
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

import config
import datasets
from identity import Busy, atomic_json, claim, code_files, digest, old_key, summary_digest

T = 8
TICKS = (1, 2, 4, 8)
SCHEMA = 1
VARIANTS = ('fresh', 'warm', 'distill', 'latched', 'frozen_head')
PARTS = {'a': 'anchor', 'c': 'cal', 'g': 'gallery', 'q': 'query'}
CODE_NAMES = tuple(role + s for role in ('o', 'n') for s in PARTS)
SPLITS = ('train', 'old_train', 'val', 'anchor', 'cal', 'gallery')
KEYS = CODE_NAMES + SPLITS + ('yg', 'yq')


def _config(dataset, seed, variant, data, runs, mode, width, pilot, device):
    args = ['gallery', '--dataset', dataset, '--seed', str(seed), '--variant', variant,
            '--data', str(data), '--out', str(runs), '--mode', mode, '--device', device]
    if pilot:
        args.append('--pilot')
    if width is not None:
        args += ['--width', str(width)]
    return config.settings(args)


def _identity(cfg):
    # Profiling energy cannot affect weights or first arrivals.
    settings = {k: v for k, v in vars(cfg).items()
                if not k.startswith('_') and k not in ('data', 'out', 'energy')}
    settings.update({p.name: digest(p) for p in code_files('gallery')})
    return settings


def _text(path):
    return json.loads(path.read_text(encoding='utf8'))


def _check_run(path, cfg, info):
    """Verify only the immutable inputs and artifacts we actually consume."""
    if not (path/'summary.json').is_file():
        if not any((path/f).exists() for f in ('times.npz', 'old.pt', 'new.pt')):
            return None
        key = config.folder(cfg).relative_to(Path(cfg.out)).as_posix()
        result = _text(Path(__file__).with_name('gallery_reference.json')).get(key)
        if result is None:
            raise ValueError(f'Unverified original run in {path}. Restore its summary or use a fresh --runs path.')
    else:
        result = _text(path/'summary.json')
        if summary_digest(result) != result.get('summary_sha256'):
            raise ValueError(f'Changed summary at {path}')
    inputs = result['config']
    if (path/'config.json').is_file() and inputs != _text(path/'config.json'):
        raise ValueError(f'Run configuration disagrees with summary at {path}')
    bad = sorted(k for k, v in info.items() if inputs.get(k) != v)
    if bad:
        raise ValueError(f'Original configuration or source differs at {path}: {bad}. Use the original LF files.')
    source = datasets.cache(cfg.data, cfg.dataset, cfg.size)
    checksum = inputs['inputs'][source.name]
    if checksum != inputs['sha256'] or (source.is_file() and digest(source) != checksum):
        raise ValueError(f'Dataset hash mismatch for {source}')
    if not cfg.pilot and 'H100' not in result['system']['device']:
        raise ValueError('Expected original H100 benchmark metadata')
    return result


def _artifact(path, result, name):
    p = path/name
    if result is None or not p.is_file():
        return None
    entry = result['artifacts'][name]
    if p.stat().st_size != entry['bytes'] or digest(p) != entry['sha256']:
        raise ValueError(f'Corrupt original artifact: {p}')
    return p


def _split(y):
    """Keep the exact index order of gallery.run, including archive tie order."""
    cal, ids = np.split(np.random.default_rng(104).permutation(len(y)), [len(y)//10])
    tr, val, anchor, archive = [ids[j] for j in datasets.groups(y[ids], [55, 10, 10, 15])]
    old, _ = datasets.groups(y[tr], [3, 2], 111)
    return dict(train=tr, old_train=tr[old], val=val, anchor=anchor, cal=cal, gallery=archive)


def _labels(cfg, source):
    with np.load(source, allow_pickle=False) as f:
        train_y = f['train_y']
        if cfg.pilot:
            tr, te = datasets.pilot_ids(train_y, cfg.dataset)
            return train_y[tr], train_y[te]
        return train_y, f['test_y']


def _validate(d, cfg, labels=None):
    for name in KEYS:
        if not np.issubdtype(d[name].dtype, np.integer):
            raise ValueError(f'{name}: integer array required')
    for name in SPLITS + ('yg', 'yq'):
        if d[name].ndim != 1 or not len(d[name]):
            raise ValueError(f'{name}: expected a nonempty vector')
    ids = np.concatenate([d[k] for k in SPLITS if k != 'old_train'])
    if not np.array_equal(np.sort(ids), np.arange(len(ids))):
        raise ValueError('Training roles overlap or do not cover the source split')
    old = d['old_train']
    if len(np.unique(old)) != len(old) or not np.isin(old, d['train']).all():
        raise ValueError('Old training IDs must be a distinct subset of the new training IDs')
    if not cfg.pilot and (len(ids), len(d['yq'])) != datasets.COUNTS[cfg.dataset]:
        raise ValueError('Unexpected benchmark split counts')
    if len(d['cal']) != len(ids)//10 or len(d['yg']) != len(d['gallery']):
        raise ValueError('Calibration or gallery row count mismatch')
    d['query'] = np.arange(len(d['yq']), dtype=np.int64)
    for name in CODE_NAMES:
        a = d[name]
        size = len(d[PARTS[name[1]]])
        if a.shape != (size, cfg.width) or a.min() < 1 or a.max() > T+1:
            raise ValueError(f'{name}: unexpected shape or first-time symbols')
    classes = np.arange(datasets.POINTS[cfg.dataset])
    if not np.array_equal(np.unique(d['yg']), classes) or not np.isin(d['yq'], classes).all():
        raise ValueError('Unexpected class coverage')
    if labels is not None:
        y, ye = labels
        for name, v in _split(y).items():
            if not np.array_equal(d[name], v):
                raise ValueError(f'{name}: prepared and saved role assignments differ')
        if not np.array_equal(y[d['gallery']], d['yg']) or not np.array_equal(ye, d['yq']):
            raise ValueError('Class labels do not match prepared data')
        d.update(ya=y[d['anchor']], yc=y[d['cal']])
    for name in ('ya', 'yc'):
        d.setdefault(name, None)
        if d[name] is not None and d[name].shape != d[PARTS[name[1]]].shape:
            raise ValueError('Auxiliary label count mismatch')


@contextlib.contextmanager
def _lock(path):
    # Training one old encoder can block the other variants of its seed.
    # Wait for that fit instead of duplicating GPU work.
    with contextlib.ExitStack() as stack:
        while True:
            try:
                stack.enter_context(claim(path))
                break
            except Busy:
                time.sleep(1)
        yield


def _save_npz(path, d):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)})
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in (*KEYS, 'ya', 'yc') if k in z}


def _fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _load_or_fit(net, role, cfg, train, val, x, y, cache, source, token, train_missing, teacher=None):
    import torch
    from nets import fit
    if source is not None:
        # Never pass an original checkpoint path to code that can write files.
        state = torch.load(source, map_location='cpu', weights_only=True)
        if len(state['history']) != cfg.epochs:
            raise ValueError(f'Incomplete checkpoint: {source}')
        net.load_state_dict(state['state'])
        return net.to(cfg.device).eval(), digest(source), 'original'
    directory = cache/'fits'/role/_fingerprint(token)
    with _lock(directory/'fit.lock'):
        file = directory/(role+'.pt')
        record = directory/'complete.json'
        if record.is_file():
            if not file.is_file() or _text(record) != {'sha256': digest(file), 'identity': token}:
                raise ValueError(f'Cache verification failed for {directory}')
        elif file.is_file():
            raise ValueError(f'Checkpoint is missing its manifest in {directory}. Use a fresh cache.')
        elif not train_missing:
            raise FileNotFoundError(f'Missing verified {role} encoder. Pass --train-missing to fit in {cache}.')
        kind = 'cache' if file.is_file() else 'fitted'
        net = fit(net, x, y, train, val, cfg, directory/role, teacher=teacher)
        if not record.exists():
            atomic_json(record, {'sha256': digest(file), 'identity': token})
        return net, digest(file), kind


def _reconstruct(cfg, directory, result, cache, train_missing, token):
    import torch
    from run import system_info
    from nets import Graph, infer, seed_all
    from gallery import arrival

    source = datasets.cache(cfg.data, cfg.dataset, cfg.size)
    if not source.is_file():
        raise FileNotFoundError(f'Missing {source} and no original times.npz. Prepare the data with datasets.py.')
    old_file = _artifact(directory, result, 'old.pt')
    new_file = _artifact(directory, result, 'new.pt')
    if old_file is None and result is not None:
        shared_key = old_key({**result['config'], 'environment': result['system']})
        shared = Path(cfg.out)/'.legacy'/shared_key
        old_file = _artifact(shared, result, 'old.pt')
    # All variants in a matched family share the same old checkpoint.
    if old_file is None:
        for v in VARIANTS:
            peer = _config(cfg.dataset, cfg.seed, v, cfg.data, cfg.out, cfg.mode, cfg.width, cfg.pilot, cfg.device)
            other = config.folder(peer)
            if v == cfg.variant or not (other/'old.pt').is_file() or not (other/'summary.json').is_file():
                continue
            check = _check_run(other, peer, _identity(peer))
            candidate = _artifact(other, check, 'old.pt')
            if result is None or digest(candidate) == result['artifacts']['old.pt']['sha256']:
                old_file = candidate
                break

    if not train_missing and (old_file is None or new_file is None) and not (cache/'fits').exists():
        raise FileNotFoundError(
            f'No complete first-time cache or checkpoint pair at {directory}. '
            'Restore the original runs, or give --train-missing to fit the missing encoders.')
    if new_file and not old_file:
        # Avoid pairing a previously trained successor with an unrelated retrain.
        if not train_missing:
            raise FileNotFoundError('The old counterpart is missing. Restore it or allow a matched pair of refits.')
        new_file = None
    if cfg.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Checkpoint extraction or training needs the allocated H100')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    environment = system_info(cfg)
    with np.load(source, allow_pickle=False) as f:
        x, y = f['train_x'], f['train_y']
    if (x.shape != (datasets.COUNTS[cfg.dataset][0], cfg.size, 3) or y.shape != x.shape[:1]
        or x.dtype != np.float32 or y.dtype != np.int64 or not np.isfinite(x).all()
        or np.abs(x).max() > 1.0001
        or not np.array_equal(np.unique(y), np.arange(datasets.POINTS[cfg.dataset]))):
        raise ValueError(f'Invalid training split in {source}')
    if cfg.pilot:
        tr, test = datasets.pilot_ids(y, cfg.dataset)
        x, y, xe, ye = x[tr], y[tr], x[test], y[test]
    ids = _split(y)
    env_token = {'base': token, 'runtime': environment}
    old_token = dict(env_token, base={k:v for k,v in token.items() if k != 'variant'})
    def model():
        return Graph(datasets.POINTS[cfg.dataset], cfg.width, T, cfg.pilot, cfg.mode)
    seed_all(cfg.seed)
    old, old_hash, old_kind = _load_or_fit(model(), 'old', cfg, ids['old_train'], ids['val'],
                                           x, y, cache, old_file, old_token, train_missing)
    seed_all(17001 + cfg.seed)
    new = model()
    if cfg.variant == 'warm':
        new.load_state_dict(old.state_dict())
    teacher = old if cfg.variant in ('distill', 'latched', 'frozen_head') else None
    new, new_hash, new_kind = _load_or_fit(new, 'new', cfg, ids['train'], ids['val'],
                                           x, y, cache, new_file, dict(env_token, old=old_hash), train_missing, teacher)
    if not cfg.pilot:
        with np.load(source, allow_pickle=False) as f:
            xe, ye = f['test_x'], f['test_y']
        if (xe.shape != (datasets.COUNTS[cfg.dataset][1], cfg.size, 3) or ye.shape != xe.shape[:1]
            or xe.dtype != np.float32 or ye.dtype != np.int64 or not np.isfinite(xe).all()
            or np.abs(xe).max() > 1.0001):
            raise ValueError(f'Invalid test split in {source}')
    d = dict(ids, yg=y[ids['gallery']], yq=ye, query=np.arange(len(ye)))
    for role, net in (('o', old), ('n', new)):
        for s, part in PARTS.items():
            inputs, labels = (xe, ye) if s == 'q' else (x, y)
            d[role+s] = arrival(infer(net, inputs, labels, d[part], cfg)[1])
    provenance = dict(origin='checkpoints', old_sha256=old_hash, new_sha256=new_hash,
                      old_source=old_kind, new_source=new_kind, runtime=environment)
    return d, provenance


def load_data(dataset, seed, variant='fresh', *, data='data', runs='runs', cache='follow_cache',
              train_missing=False, mode='spike', width=None, pilot=False, device='cuda'):
    """Recover the frozen Gallery run. No fitting is authorized unless train_missing=True.

    Use the root containing benchmark/gallery under runs. Original runs are read
    only. A portable, checksummed arrival cache lives in cache/arrival-v1.
    Full runs use original settings, including 1024 points and 180 epochs.
    """
    cfg = _config(dataset, seed, variant, data, runs, mode, width, pilot, device)
    directory = config.folder(cfg)
    info = _identity(cfg)
    result = _check_run(directory, cfg, info)
    times = _artifact(directory, result, 'times.npz')
    source = datasets.cache(cfg.data, cfg.dataset, cfg.size)
    cache = Path(cache)
    work = cache/'arrival-v1'/directory.relative_to(Path(runs))
    if work.resolve() == directory.resolve() or directory.resolve() in work.resolve().parents:
        raise ValueError('Do not place the follow-up cache inside an original run folder.')
    source_hash = result['config']['sha256'] if result else (digest(source) if source.is_file() else None)
    token = dict(info, schema=SCHEMA, data_sha256=source_hash)
    with _lock(work/'arrival.lock'):
        npz, meta = work/'arrivals.npz', work/'arrivals.json'
        if meta.is_file():
            record = _text(meta)
            if not npz.is_file() or digest(npz) != record['sha256']:
                raise ValueError(f'Corrupt arrival cache at {work}. Use a new --cache directory.')
            if source_hash is None:
                token['data_sha256'] = record['identity']['data_sha256']
            if record['identity'] != token:
                raise ValueError(f'Arrival cache identity mismatch at {work}. Use a new --cache directory.')
            if times is not None and record.get('times_sha256') != digest(times):
                raise ValueError('A different original times.npz is now present. Use a fresh cache.')
            if result and record.get('original_summary') != result['summary_sha256']:
                raise ValueError('Source run changed. Use a fresh cache.')
            d = _read_npz(npz)
            _validate(d, cfg, _labels(cfg, source) if source.is_file() else None)
        else:
            if times is not None:
                d = _read_npz(times)
                record = dict(origin='original_times', times_sha256=digest(times),
                              old_sha256=result['artifacts']['old.pt']['sha256'],
                              new_sha256=result['artifacts']['new.pt']['sha256'])
            else:
                d, record = _reconstruct(cfg, directory, result, cache, train_missing, token)
            _validate(d, cfg, _labels(cfg, source) if source.is_file() else None)
            _save_npz(npz, d)
            record.update(identity=token, sha256=digest(npz),
                          original_summary=result['summary_sha256'] if result else None)
            if result:
                record['original_runtime'] = result['system']
                record['expected_ap'] = {r['method'] + '/' + str(r['tick']): r['map10'] for r in result['rows']}
            atomic_json(meta, record)
    d['metadata'] = record
    return d


def baseline_mappings(d, ticks=TICKS):
    """Fit exactly the three legacy causal policies using unlabeled anchor pairs and archive."""
    from gallery import translator
    return {name: translator(d['na'], d['oa'], d['og'], T, list(ticks), kind)
            for name, kind in [('wire','immediate'), ('clock','clock'), ('drop','drop')]}


def baselines(d, ticks=TICKS, split='q', mappings=None):
    """Return predictions keyed by method, each [n_deadlines, n_examples, width].

    Dense predictors and old_full are comparison oracles with different access.
    No calibration, test or gallery labels enter estimation. Passing only the
    selected split plus oa, na, og is sufficient for each call.
    """
    from gallery import apply, prefix, ridge
    from retrieval_controls import orthogonal
    ticks = tuple(ticks)
    if not ticks or any(int(t) != t or not 1 <= t <= T for t in ticks):
        raise ValueError('Invalid deadlines')
    if split not in PARTS:
        raise ValueError('Use a, c, g, or q')
    x, y = d['na'], d['oa']
    new, old = d['n'+split], d['o'+split]
    def prefixes(z):
        return np.stack([prefix(z, t, T) for t in ticks])
    results = {'unchanged': prefixes(new), 'old_prefix': prefixes(old),
               'old_full': np.repeat(old[None], len(ticks), axis=0)}
    for key, func in [('dense_ridge', ridge), ('procrustes', orthogonal)]:
        results[key] = np.stack([func(prefix(x,t,T), y, prefix(new,t,T), T) for t in ticks])
    if mappings is None:
        mappings = baseline_mappings(d, ticks)
    for key, model in mappings.items():
        results[key] = prefixes(apply(new, model))
    return results


def verify_baselines(d, tolerance=1e-10):
    """Compare archived category AP to the frozen legacy implementations. Evaluation only."""
    from retrieval_controls import utility
    meta = d['metadata']
    direct = meta.get('old_source') == meta.get('new_source') == 'original'
    if not meta.get('expected_ap') or not (meta['origin'] == 'original_times' or direct):
        raise ValueError('Baseline parity requires the original summary and verified first times or both original checkpoints')
    errors = {}
    k = min(10, len(d['og'])-1)
    for name, queries in baselines(d).items():
        for t, x in zip(TICKS, queries, strict=True):
            ap, _ = utility(x, d['og'], d['yq'], d['yg'], k)
            key = name+'/'+str(t)
            errors[key] = abs(ap-meta['expected_ap'][key])
    if max(errors.values()) > tolerance:
        raise ValueError(f'Baseline differences exceed tolerance: {errors}')
    return errors


def _self_test():
    """Exercise split ordering, archive-only reuse, checksum rejection, and causality."""
    from gallery import apply, prefix
    cfg = _config('m10', 0, 'fresh', 'unused', '.', 'spike', None, True, 'cpu')
    y = np.repeat(np.arange(10), 48)
    ye = np.repeat(np.arange(10), 12)
    rng = np.random.default_rng(505)
    d = _split(y)
    d.update(query=np.arange(len(ye)), yg=y[d['gallery']], yq=ye)
    for k in CODE_NAMES:
        d[k] = rng.integers(1,T+2,size=(len(d[PARTS[k[1]]]),cfg.width),dtype=np.int32)
    _validate(d, cfg, (y, ye))
    mappings = baseline_mappings({k: d[k] for k in ('oa','na','og')})
    for split in PARTS:
        pred = baselines({k: d[k] for k in ('oa','na','og','n'+split,'o'+split)},
                         split=split, mappings=mappings)
        assert len(pred) == 8
        for k, model in mappings.items():
            for j, t in enumerate(TICKS):
                online = prefix(apply(prefix(d['n'+split], t, T), model), t, T)
                np.testing.assert_array_equal(pred[k][j], online)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prior = root/'runs'/config.folder(cfg)
        prior.mkdir(parents=True)
        _save_npz(prior/'times.npz', {k: d[k] for k in KEYS})
        name = datasets.cache('.',cfg.dataset,cfg.size).name
        inputs = dict(_identity(cfg), energy=False, sha256='0'*64, inputs={name:'0'*64})
        atomic_json(prior/'config.json', inputs)
        actual = prior/'times.npz'
        assets = {'times.npz': {'bytes': actual.stat().st_size, 'sha256': digest(actual)},
                  'old.pt': {'sha256':'1'*64}, 'new.pt': {'sha256':'2'*64}}
        result = dict(config=inputs, artifacts=assets, system={'device':'cpu'}, rows=[])
        result['summary_sha256'] = summary_digest(result)
        atomic_json(prior/'summary.json', result)
        kwargs = dict(data=root/'empty', runs=root/'runs', cache=root/'cache', pilot=True, device='cpu')
        for _ in range(2):
            recovered = load_data('m10', 0, **kwargs)
            for key in KEYS:
                np.testing.assert_array_equal(recovered[key], d[key])
            assert recovered['ya'] is None
        with actual.open('ab') as f:
            f.write(b'bad')
        try:
            load_data('m10', 0, **kwargs)
        except ValueError as exc:
            assert 'Corrupt original' in str(exc)
        else:
            raise AssertionError('Modified artifact was accepted')
    print('Gallery extraction self-test passed. Synthetic records only.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=sorted(datasets.POINTS))
    p.add_argument('--seed', type=int, choices=config.SEEDS, default=0)
    p.add_argument('--variant', choices=VARIANTS, default='fresh')
    p.add_argument('--mode', default='spike')
    p.add_argument('--width', type=int)
    p.add_argument('--runs', default=os.environ.get('SNN_OUT','runs'),
                   help='Original read-only run root with benchmark/gallery underneath')
    p.add_argument('--data', default=os.environ.get('SNN_DATA','data'))
    p.add_argument('--cache', default='follow_cache', help='New writable cache')
    p.add_argument('--train-missing', action='store_true', help='Fit missing encoders in the new cache only')
    p.add_argument('--verify', action='store_true', help='Compare 32 AP values against the original summary')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--pilot', action='store_true', help='Train-only development split')
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda', help='CPU is for pilots only')
    a = p.parse_args()
    if a.self_test:
        _self_test()
        return
    if not a.dataset:
        p.error('specify --dataset or --self-test')
    d = load_data(a.dataset, a.seed, a.variant, data=a.data, runs=a.runs,
                  cache=a.cache, train_missing=a.train_missing, mode=a.mode,
                  width=a.width, pilot=a.pilot, device=a.device)
    print(a.dataset, a.seed, a.variant, d['metadata']['origin'],
          {v:len(d[v]) for v in PARTS.values()}, d['metadata']['sha256'])
    if a.verify:
        errors = verify_baselines(d)
        print('Legacy AP parity:', len(errors), 'values. Maximum error', max(errors.values()))


if __name__ == '__main__':
    main()
