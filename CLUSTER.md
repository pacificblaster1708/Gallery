# Running one campaign across N H100s

The commands below assume the environment in [README.md](README.md). Use Linux and full physical H100s. Each experiment occupies one device. The scheduling unit is a group of jobs that can share a checkpoint. A group stays together even when several devices are available.

## Before a run

Run commands from the repository root. Default data and output directories are `data/` and `runs/`. On a cluster, use durable absolute paths on a filesystem that supports POSIX advisory locks. Point `SNN_PYTHON` at the same interpreter on every node.

```bash
export SNN_PYTHON="$(command -v python)"
export SNN_DATA="$PWD/data"
export SNN_OUT="$PWD/runs"
python manifest.py
bash h100.sh plan confirm
bash h100.sh theory-plan
bash h100.sh links
bash h100.sh prepare confirm
bash h100.sh cache-check confirm
```

Preparation requires network access or staged files. See [DATA.md](DATA.md) for source links and offline transfer. If all three studies share the same source data directory, run preparation serially, starting with Meter for its combined input list. Give each study its own output directory. Skip preparation when a transferred cache passes its checks.

Read `plans/confirm.csv` to inspect the full grid. Each distinct training configuration has one row for each of seeds 0, 1 and 2. `full` and `confirm` select that same grid. `scout`, `core` and `primary` select the same baseline subset. `main` is an intermediate subset. These commands overlap. The campaign already includes the baseline and ablations and omits the development-only `pilot` and `smoke` commands.

## One host

Keep the scheduler's `CUDA_VISIBLE_DEVICES` assignment. Set N to the number of full H100 devices you want to use in that allocation.

```bash
N=4
bash h100.sh campaign "$N"
```

Training jobs run first. Idle devices take the next available group. Theory checks then run on the same allocation. The launcher collects both reports when the queues finish. A campaign fails if a worker fails or the backend detects an incompatible result.

## Slurm

From a shared checkout, set the account, partition, GRES and wall time to values recognized by your cluster. By default each worker requests one H100, six CPUs, 40 GB host RAM and 24 hours. The time request is a scheduler limit. Queue runtimes depend on the hardware and filesystem.

```bash
# export SNN_ACCOUNT=my_account
# export SNN_PARTITION=gpu
# export SNN_GRES=gpu:h100:1
# export SNN_WALLTIME=24:00:00
N=4
bash submit.sh campaign "$N" plan
bash submit.sh campaign "$N" submit
```

The first command previews `sbatch`. The second submits one contiguous, zero-based job array. There are N array elements by default. On a site with short time limits, set e.g. `export SNN_ARRAY_TASKS=16` before both commands to create 16 smaller partitions with at most N running at once. The example creates no extra replicates. Each element runs one disjoint training partition and one disjoint theory partition. Logs appear in `slurm-<array>_<rank>.log`. Preserve the full array shape when restarting.

Wait for every array element to succeed. From the original shell, outside the array, run this once.

```bash
bash h100.sh finish
```

## Progress and restart

```bash
bash h100.sh status confirm
bash h100.sh theory-status
bash h100.sh audit confirm
```

The audit checks trained artifacts in depth. Inspect each job's `train.log` before resuming. Use the same launch command and paths after a preemption. For Slurm, wait for the previous array to stop before resubmitting. Jobs with valid completed summaries skip. Saved classifier epochs are resumed and completed classifier checkpoints are reused. An interrupted epoch, evaluation or theory case can restart from its last durable boundary. Never delete live locks or edit summaries to mark work complete.

Keep all checkpoint files, the same seed, the same software and the same GPU variant for a resumed job. The code checks input hashes, experiment settings and artifacts. If an identity changes, preserve the previous work and use a fresh output root. A fresh output root starts a new run. Avoid sharing a GPU with other processes while timing.

## Outputs

- `$SNN_OUT/reports/gallery-confirm.zip` contains the training and evaluation reports, per-job metadata and separate LaTeX tables and diagrams. With optional energy profiling the archive suffix is `-confirm-energy.zip`.
- `$SNN_OUT/reports/theory-gallery.zip` contains finite-case records, diagnostics and their ledger.
- Keep the run directory for model weights, per-example data and restart state. The report archives alone cannot resume training.

For optional board energy measurements on exclusive H100s with NVML counters, set `export SNN_ENERGY=1` **before setup** and keep it set through collection. Missing energy stays unavailable. Separate H100 NVL, SXM and PCIe timing results.

## Checks without benchmark training

```bash
sha256sum -c SHA256SUMS
python manifest.py
bash h100.sh test
```

Use a clean checkout for the integrity check. The test suite uses small fixtures and never enters the campaign. It checks seed restrictions, queue partitioning, checkpoint recovery, matched comparisons, theory identities and report formatting.
