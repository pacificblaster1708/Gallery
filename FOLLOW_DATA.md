# Reusing Gallery on the H100

Run commands in the Gallery repository containing the original Python modules and follow_data.py. Use the original assignments, splits, full-precision inference and raw integer first-spike symbols. The loader writes only to the new cache. Use the same path to share a fitted old encoder across successor variants. Keep the original runs read-only.

## Fast path

Set RUNS to the parent of benchmark/gallery on the machine holding the old experiment.

```bash
RUNS=/scratch/your-account/Gallery/runs
DATA=/scratch/your-account/Gallery/data
CACHE=/scratch/your-account/Gallery-follow
python follow_data.py --dataset m10 --variant fresh --seed 0 \
  --runs "$RUNS" --cache "$CACHE" --data "$DATA" --verify
```

Keep config.json, summary.json and times.npz in the same relative directory where available. For example, benchmark/gallery/m10/fresh-s0-n1024-d128-q32/ holds the files for this command. The December report ZIP contains the first two files. Retain times.npz from the full run directory. When a summary is absent the bundled gallery_reference.json can check the exact recordings or weights from the 60 matched December jobs. Prepared data is optional for intact recordings. If supplied, the loader also checks its hash, regenerates every split and cross-checks labels.

The --verify switch recomputes 32 historical AP values from raw codes with the original solver and stable ranking. It is a post-fit audit for the saved times or both original checkpoints. Small BLAS differences can affect rounding near ties, so use the pinned environment. A failed comparison should be investigated. Omit --verify on retrained runs.

## Checkpoints only

If times.npz was deleted and old.pt, new.pt, config.json and summary.json remain, provide the original prepared data. The loader checks the archived checkpoint hashes, regenerates arrivals with the original validation-selected models and leaves the old runs unchanged. No optimizer step runs. A verified old.pt shared by a different variant is eligible if its hash agrees. Use trusted checkpoints only.

## Report files only

The reports contain neither per-example first times nor weights. If the complete run directory is gone, prepare the original data and explicitly enable fitting. Use an empty RUNS root and the same CACHE across jobs.

```bash
python datasets.py --data "$DATA" --datasets m10 m40 objbg objonly --points 1024
RUNS="$CACHE/original-unavailable"
python follow_data.py --dataset m10 --seed 0 --variant fresh \
  --runs "$RUNS" --data "$DATA" --cache "$CACHE" --train-missing
```

This command trains only the missing encoders for that dataset, seed and variant. Full training uses the original 180 epochs and the original held-out validation split. It skips the old report, theorem and hardware sweeps. Missing original fits can change results. Use one coherent new set of encoders across all paired comparisons. Do not splice a retrained model into a historical result. A successor without its matching old encoder triggers a matched refit when authorized. Hash failures never silently trigger retraining. Preserve the old cache and choose a new cache directory if changing experiment inputs.

## Python interface

```python
import follow_data
d = follow_data.load_data("m10", 0, "fresh", runs=RUNS, data=DATA, cache=CACHE)
train = {k: d[k] for k in ("na", "oa", "og")}
maps = follow_data.baseline_mappings(train)
# Perform all design and tuning before evaluating the final query arrays.
reference = follow_data.baselines(d, split="q", mappings=maps)
```

- Raw arrival matrices have shape [rows, width]. Ticks are 1 through 8. Silence is 9. The first letter is old or new. The second letter selects anchor (a), calibration (c), gallery (g), or test query (q).
- yg and yq are class labels for category AP. ya and yc are optional diagnostic labels from the prepared data. The paired-anchor baseline fit only consumes na, oa and og. ng represents the counterfactual rebuilt archive. Query outputs of the old encoder are diagnostic references.
- train, old_train, val, anchor, cal and gallery index the source training split. query indexes the evaluation split. The archive order breaks distance ties. Do not sort or shuffle the archive after extraction.
- baselines returns arrays [4, rows, width] for ticks 1, 2, 4, 8. Keys are unchanged, wire, drop, clock, dense_ridge, procrustes, old_prefix and old_full. Dense methods can revise emitted values. old_full has access to later events.
- metadata records input and code hashes, origin and the content fingerprint. Transfer cached arrivals by copying the entire arrival-v1 tree, including the paired manifest. The label-free fast path omits anchor and calibration labels when the original prepared data is absent.
- python follow_data.py --self-test checks synthetic schema validation, role separation, read-only reuse, corrupted-file rejection and causal lookup timing. It produces no empirical result.
