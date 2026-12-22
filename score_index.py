"""Exact streaming top-10 for the frozen Gallery first-time archive.

Let h=9-time, with h=0 for silence. At deadline t let q contain h only
for pulses that have arrived. The L1 distance to a record with heights g is

    sum(q) + sum(g) - 2 sum_j min(q_j, g_j).

The first term is common to all archive records. Initialize one score per
record with sum(g). On the first arrival on wire j, subtract 2 min(q_j,g_j)
at its postings. Each pulse is irreversible, so later deadlines only need
new arrivals. All methods rank every record, with archive row as the tie
breaker. This index does not prune candidates or change the AP objective.

The numpy path is for validation. Use device='cuda' to measure the torch
implementation with CUDA synchronization. No fallback to host timing.
"""
from operator import index as integer
from time import perf_counter_ns
import numpy as np


def _matrix(x, name):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    if x.ndim != 2 or min(x.shape) == 0:
        raise ValueError(f"{name} must be a nonempty matrix")
    if (x.dtype.kind not in "iuf" or not np.isfinite(x).all()
            or x.min() < 1 or x.max() > 9
            or (x.dtype.kind == "f" and not np.equal(x, np.floor(x)).all())):
        raise ValueError(f"{name} must use integer first times 1..8 or silence 9")
    return np.ascontiguousarray(x, dtype=np.int32)


def _inputs(code, gallery, ticks):
    x = _matrix(code, "code")
    y = _matrix(gallery, "gallery")
    if x.shape[1] != y.shape[1]:
        raise ValueError("code and gallery widths differ")
    # Four low bits for height, 27 positive bits for the archive id.
    # Dense CUDA L1 sums fit exactly in fp32, including intermediate sums.
    if len(y) > 2**27 or y.shape[1] > 2**21:
        raise ValueError("archive exceeds the exact packed indexing range")
    ts = tuple(integer(t) for t in ticks)
    if not ts or ts != tuple(sorted(set(ts))) or ts[0] < 1 or ts[-1] > 8:
        raise ValueError("use strictly increasing deadlines in 1..8")
    return x, y, ts


def _index(y):
    height = 9 - y
    wire, row = np.nonzero(height.T)
    ptr = np.empty(y.shape[1] + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(np.bincount(wire, minlength=y.shape[1]), out=ptr[1:])
    packed = (row.astype(np.int32) << 4) | height[row, wire]
    base = height.sum(axis=1, dtype=np.int32)
    return base, ptr, packed


def _dense(x, y, ticks, torch=None):
    k = min(10, len(y))
    ids = []
    for t in ticks:
        if torch is None:
            prefix = np.where(x <= t, x, np.int32(9))
            distance = np.abs(prefix[:, None, :] - y[None, :, :]).sum(2, dtype=np.int32)
            ids.append(np.argsort(distance, axis=1, kind="stable")[:, :k])
        else:
            prefix = torch.where(x <= t, x, 9.)
            distance = torch.cdist(prefix, y, p=1)
            ids.append(torch.argsort(distance, dim=1, stable=True)[:, :k])
    return np.stack(ids, 1) if torch is None else torch.stack(ids, dim=1)


def _postings(x, idx, ticks, restart=False, torch=None, trace=None):
    """Expand variable length posting lists in a single batched operation.

    Returns [batch, deadlines, min(10, archive size)]. The flattened score
    scatter is integer-valued. Its result is independent of add order.
    """
    base, ptr, packed = idx
    m = len(base)
    k = min(10, m)
    ids = []
    previous = 0
    for t in ticks:
        if restart or previous == 0:
            score = (np.broadcast_to(base, (len(x), m)).copy() if torch is None
                     else base.unsqueeze(0).expand(len(x), m).clone())
        # The same arrival mask is available from the stream at deadline t.
        # In restart mode previous stays at zero.
        active = (x > previous) & (x <= t)
        if torch is None:
            batch, wire = np.nonzero(active)
        else:
            batch, wire = torch.nonzero(active, as_tuple=True)
        if len(wire):
            begin = ptr[wire]
            lengths = ptr[wire + 1] - begin
            # p-th expanded entry uses its global position minus all lengths
            # before its event, plus the start offset of that event's wire.
            if torch is None:
                event = np.repeat(np.arange(len(wire), dtype=np.int64), lengths)
                offsets = begin + lengths - np.cumsum(lengths)
                address = offsets[event] + np.arange(len(event), dtype=np.int64)
                word = packed[address]
                dst = batch[event] * m + (word >> 4)
                delta = 2 * np.minimum((9 - x[batch, wire])[event], word & 15)
                np.subtract.at(score.reshape(-1), dst, delta)
            else:
                event = torch.repeat_interleave(lengths)
                offsets = begin + lengths - torch.cumsum(lengths, 0)
                address = offsets[event] + torch.arange(len(event), device=x.device)
                word = packed[address]
                dst = batch[event] * m + (word >> 4)
                delta = 2 * torch.minimum((9 - x[batch, wire])[event], word & 15)
                score.view(-1).scatter_add_(0, dst, -delta)
            count = len(word)
            del event, address, word, dst, delta
        else:
            count = 0
        if trace is not None:
            trace[t][0] += len(wire)
            trace[t][1] += count
        if torch is None:
            ids.append(np.argsort(score, axis=1, kind="stable")[:, :k])
        else:
            ids.append(torch.argsort(score, dim=1, stable=True)[:, :k])
        if not restart:
            previous = t
    return np.stack(ids, 1) if torch is None else torch.stack(ids, dim=1)


def rank_prefixes(code, gallery, ticks=(1, 2, 4, 8)):
    """Numpy incremental receiver, useful for a deterministic rank check."""
    x, y, ts = _inputs(code, gallery, ticks)
    return _postings(x, _index(y), ts)


def _work(trace, n, m, width, ts, restarts):
    events = sum(v[0] for v in trace.values())
    postings = sum(v[1] for v in trace.values())
    # Actual list lengths seen during indexing. Logical payload operands,
    # not memory-bus transactions, cache misses or physical HBM bandwidth.
    return {
        "by_tick": {str(t): {"events_processed": trace[t][0],
                              "postings_read": trace[t][1]} for t in ts},
        "events_processed": events,
        "postings_read": postings,
        "postings_read_per_query": postings / n,
        "posting_payload_bytes": 4 * postings,
        "pointer_operand_bytes": 2 * 8 * events,
        "score_initializations": n * m * restarts,
        "score_updates": postings,
        "query_symbol_positions_scanned": n * width * len(ts),
        "sort_input_records": n * m * len(ts),
    }


def _timing(methods, torch, device, repeats, n):
    def sync():
        if torch is not None:
            torch.cuda.synchronize(device)

    samples = {k: [] for k in methods}
    peak = {}
    for name, f in methods.items():
        for _ in range(5):
            f()
        sync()
        if torch is not None:
            before = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            f()
            sync()
            peak[name] = int(torch.cuda.max_memory_allocated(device) - before)
    rng = np.random.default_rng(8411)
    names = list(methods)
    for _ in range(repeats):
        for j in rng.permutation(len(names)):
            name = names[int(j)]
            sync()
            start = perf_counter_ns()
            result = methods[name]()
            sync()
            elapsed = perf_counter_ns() - start
            samples[name].append(elapsed / 1.e6)
            del result
    return {name: {"batch": n, "median_ms": float(np.median(times)),
                   "p95_ms": float(np.percentile(times, 95)),
                   "queries_per_second": float(1000. * n / np.mean(times)),
                   "peak_extra_cuda_bytes": peak.get(name), "samples_ms": times}
            for name, times in samples.items()}


def assess(code, gallery, device="cuda", ticks=(1, 2, 4, 8), repeats=30):
    """Validate every rank, record work and benchmark a fixed, shared subset.

    Inputs have shapes [queries, wires] and [archive rows, wires]. The output
    is JSON-serializable. A mismatch raises immediately instead of allowing
    downstream aggregation of a non-equivalent ranking. Use device='cpu'
    only for correctness testing. Host index construction, input placement
    and code generation are outside each per-batch receiver measurement.
    """
    repeats = integer(repeats)
    if repeats < 1:
        raise ValueError("repeats must be positive")
    code, gallery, ts = _inputs(code, gallery, ticks)
    n, d = code.shape
    m = len(gallery)
    torch = None
    if str(device) != "cpu":
        import torch
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CUDA timing requested but unavailable")
    start = perf_counter_ns()
    host_index = _index(gallery)
    build_ms = (perf_counter_ns() - start) / 1.e6
    base, ptr, packed = host_index
    index_bytes = {"base": base.nbytes, "offsets": ptr.nbytes, "postings": packed.nbytes}
    if torch is None:
        x, dense_x, dense_y, idx = code, code, gallery, host_index
        device_name = "numpy-validation"
        chunk = 16
    else:
        x = torch.as_tensor(code, device=device)
        dense_x = x.float()
        dense_y = torch.as_tensor(gallery, device=device, dtype=torch.float32)
        idx = tuple(torch.as_tensor(v, device=device) for v in host_index)
        device_name = torch.cuda.get_device_name(device)
        chunk = 32
    traces = {k: {t: [0, 0] for t in ts} for k in ("incremental", "posting_restart")}
    errors = {k: np.zeros(len(ts), dtype=np.int64) for k in traces}
    for first in range(0, n, chunk):
        sl = slice(first, first + chunk)
        reference = _dense(dense_x[sl], dense_y, ts, torch)
        for name, trace in traces.items():
            got = _postings(x[sl], idx, ts, name == "posting_restart", torch, trace)
            different = (got != reference).any(-1).sum(0)
            errors[name] += different if torch is None else different.cpu().numpy()
        del got, reference
    if any(v.any() for v in errors.values()):
        raise AssertionError(f"top-10 ranking mismatch by deadline: {errors}")
    work = {k: _work(tr, n, m, d, ts, 1 if k == "incremental" else len(ts))
            for k, tr in traces.items()}
    work["dense_restart"] = {"pair_coordinate_evaluations": n * m * d * len(ts),
                             "gallery_coordinate_operand_bytes": n * m * d * len(ts) * 4,
                             "query_symbol_positions_scanned": n * d * len(ts),
                             "sort_input_records": n * m * len(ts)}
    timing = {}
    sample = np.random.default_rng(2317).permutation(n)[:32]
    for b in sorted({1, min(32, n)}):
        ids = sample[:b]
        rows = ids if torch is None else torch.as_tensor(ids, device=device)
        q = x[rows]
        full_q = dense_x[rows]
        methods = {
            "incremental": lambda: _postings(q, idx, ts, False, torch),
            "posting_restart": lambda: _postings(q, idx, ts, True, torch),
            "dense_restart": lambda: _dense(full_q, dense_y, ts, torch),
        }
        timing[str(b)] = {"query_rows": ids.tolist(),
                          "methods": _timing(methods, torch, device, repeats, b)}
    return {
        "queries": n, "gallery_rows": m, "wires": d, "topk": min(10, m),
        "ticks": list(ts), "device": device_name, "exact_agreement": True,
        "mismatched_rankings_by_tick": {k: v.tolist() for k, v in errors.items()},
        "index_bytes": sum(index_bytes.values()), "index_components_bytes": index_bytes,
        "index_entries": len(packed), "index_host_build_ms": build_ms,
        "dense_gallery_bytes": gallery.nbytes,
        "score_state_bytes_per_query": 4 * m, "work": work,
        "timing": timing, "repeats": repeats, "warmups": 5,
        "work_scope": ("Logical operands over all queries. Posting payload counts actual "
                       "gathered 32-bit words. No cache, sort workspace, scatter traffic "
                       "or DRAM traffic estimate. Every deadline sorts all archive rows."),
        "timing_scope": ("Receiver only, all deadlines per invocation, five warm-ups, "
                         "resident inputs, interleaved methods. Includes event discovery, "
                         "list expansion, sorting and any device synchronization. "
                         "Peak extra allocation excludes resident data and index."),
    }
