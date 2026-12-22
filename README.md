# Gallery | H100 follow-up

Can a causal sender use fewer or equal pulses than suppression at every tick and improve search against a frozen archive?

Read [the research plan and proofs](RESEARCH.md) before opening any results. This package contains the experiment code, source verification records, tests and shell commands. No test scores have been generated for the proposed method. Dataset storage, original model weights and GPU access stay on your cluster.

To run Meter and Gallery together, use the [two-project guide](START-HERE.md). The instructions below run Gallery alone.

## 1. Environment

Use Linux and an H100 allocation. The December jobs used Python 3.12, PyTorch 2.8.0 with CUDA 12.8, NumPy 2.3.5, SciPy 1.15.3 and h5py 3.13.0. Reuse that environment if available. Otherwise start from Python 3.12 with a compatible NVIDIA driver.

~~~bash
git clone https://github.com/pacificblaster1708/Gallery.git
cd Gallery
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch ; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
python next.py check
~~~

Skip the clone and directory change if you are already in this repository. Skip the environment creation and PyTorch install if you are already in the original environment. The checks are invariant tests. The run command launches only on CUDA. Fitting the sender uses host linear algebra. Timing uses synchronized GPU calls. Give each worker an exclusive GPU to interpret the latency results.

## 2. Point to the original jobs

Use persistent paths. SNN_OUT is the old directory that directly contains benchmark. NEXT_OUT is a different directory. Use different working directories for the two studies and keep them outside the original run trees. Set the paths in each new shell.

~~~bash
export SNN_OUT=/shared/Gallery/runs
export SNN_DATA=/shared/Gallery/data
export NEXT_CACHE=$PWD/follow_cache
export NEXT_OUT=$PWD/follow_results
python next.py inventory --tier full
python next.py plan --tier full --gpus 4
~~~

Inventory checks presence only. The loaders verify identity, data and artifact hashes when consuming the files. The preferred artifact is times.npz under each original job folder. A complete original summary with config is ideal. The included ledger also verifies isolated recordings from the 60 matching December jobs. The next choice is old.pt and new.pt plus prepared point clouds. Use only trusted checkpoints. Keep the source files byte-for-byte intact with LF endings. The accompanying [loader notes](FOLLOW_DATA.md) give the expected folder structure.

If you have only the December .tgz reports, select a new empty old-run path and use the alternate commands in step 4. Partial reports cannot reconstruct per-example data. If you have just some original runs, preserve them and use --train-missing on the missing jobs after preparing data. Investigate any hash failure rather than mixing incompatible artifacts.

## 3. Fast path on one host

Start with one actual ModelNet40 seed. Once that works, run the full plan directly. Set N to your assigned GPU count on this host. The launcher respects CUDA_VISIBLE_DEVICES and assigns one independent worker per active GPU. Do not wrap it in torchrun.

~~~bash
python next.py run --tier pilot --gpus 1
N=4
python next.py run --tier full --gpus "$N"
~~~

The pilot uses the real evaluation split and original full-size model. Use it for execution and feasibility only. Do not tune parameters to this output. The full tier repeats its evaluation with the complete protocol and reuses the recovered features. Refits happen only with --train-missing.

| Tier | Jobs | Scope |
|---|---:|---|
| pilot | 1 | ModelNet40, seed 0, fresh, cap 64 |
| core | 12 | Four point collections, fresh, caps 32, 64 and 128 |
| full | 60 | All four collections, five updates, six caps, three input faults and four deadlines |

Each job evaluates many methods on the same frozen encoder outputs. The full plan already contains the core methods. Tier outputs are separate and do not provide additional independent seeds. Seeds are 0, 1 and 2. Work is grouped by dataset and seed for old-model reuse, giving up to 12 parallel groups.

## 4. Fallback for missing original runs

If you have no reusable originals, change SNN_OUT to an empty path. Leave it pointing at the original root for partial reuse. Prepare once on a connected host with writable storage. The [data notes](DATA.md) list the sources. Skip preparation if all required prepared arrays are already there. Store the same prepared bytes on every node.

~~~bash
export SNN_OUT=$PWD/no_original_runs
export SNN_DATA=$PWD/data
python next.py prepare --tier full
python next.py run --tier pilot --gpus 1 --train-missing
N=4
python next.py run --tier full --gpus "$N" --train-missing
~~~

This can incur substantial training cost. With no survivors the full plan can fit 12 old models and 60 successors at 180 epochs each. The full mode has no dependency on a completed pilot. Original checkpoints remain read-only. New fits and extracted arrays live in NEXT_CACHE. Retain it for interruption recovery. Use new cache and output paths if changing inputs. Always compare methods on the same recovered models. The report records origin per job.

## 5. Optional multi-node execution

Use this instead of the one-host full command. Example for two nodes with four GPUs each and a shared filesystem supporting advisory locks. Run the same command once on each node with RANK=0 on one and RANK=1 on the other. Append --train-missing if needed. All nodes must have the same paths, version, tier, GPU count and number of shards.

~~~bash
RANK=0
python next.py run --tier full --gpus 4 --shards 2 --rank "$RANK"
~~~

After all nodes finish, collect once on any node. A single host collects automatically. A failed job leaves other finished jobs intact. Reissue the original command to resume. Do not run competing copies of the same shard. A completed job is reused only if its result checksum, job and code match. Changing input paths requires a fresh NEXT_OUT.

~~~bash
python next.py status --tier full
python next.py collect --tier full
~~~

## 6. Results

The results archive is `$NEXT_OUT/full/gallery-full-results.zip`. It contains the raw job summaries, environment, elapsed seconds, checksums and CSV reports. It does not contain raw examples or checkpoints. Keep the cache until the paper is final.

Start with report/primary.csv. Each collection gets equal weight. Positive gain is favorable. AP and overlap use fractions. Pulse gain is reference minus proposed. The hardware and stops reports separate measured times from simulated early exits. The full comparisons table includes controls and secondary conditions. Measurements and paired tables retain individual seed values. Means report sample SD across seeds. The exact two-sided sign-flip diagnostic assumes sign symmetry across independent seeds. With three seeds its smallest possible value is .25. Use effect sizes and seed consistency. Summed per-job seconds include host work and exclude setup, so they are only an approximation to occupied GPU time.
