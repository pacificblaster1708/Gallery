# Can a New Spiking Encoder Search an Old 3D Archive?

A query encoder changes while the archive stays fixed. Gallery tests whether delaying and rerouting spikes can recover old records and useful category rankings without re-encoding the archive.

[Illustrated paper](paper/gallery/main.pdf) · [LaTeX source](paper/gallery/main.tex) · [Editable TikZ](paper/gallery/figures/) · [SVG figures](paper/gallery/svg/) · [Figure index and build instructions](paper/gallery/README.txt)

## What runs

**Three seeds per configuration** (0, 1 and 2) across the main experiments and all ablations. Run the campaign once. It schedules **64 configurations × 3 seeds = 192 training jobs**, plus **600 theory cases** (200 seeded settings × 3). No extra pilot or replication stage runs.

Within a seed, compatible update strategies reuse the same frozen archive encoder. The 192 update runs share 120 archive fits, giving 312 distinct classifier fits in total.

The draft contains explanatory diagrams and blank result cells. The collector exports individual paired effects, means and sample standard deviations. With three pairs, even the smallest possible two-sided exact sign-flip p-value is 0.25. Interpret the comparisons descriptively.

| Inspect the queue | What it lists |
|---|---|
| [Training manifest](plans/confirm.csv) | Dataset, model, variant, seed, epochs, batch size and output path |
| [Theory manifest](plans/theory.csv) | Seeded cases and exact checks with their parameters |
| [Subsets](plans/tiers.csv) | Optional overlapping selections from the schedule. Run the campaign once. |

![How a new spiking query is translated into an old archive code](paper/gallery/svg/02-archive.svg)

## Run on one Linux host

Use one full H100 per worker. Run this block inside the cloned repository in a Python 3.11 environment with a compatible NVIDIA driver. The example creates a fresh environment. If your cluster already provides a CUDA build of PyTorch 2.8, activate that environment and start at the export line.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
export SNN_PYTHON="$(command -v python)"
bash h100.sh setup
python manifest.py
bash h100.sh links
bash h100.sh prepare confirm
```

Set N to the number of visible H100s. The launcher partitions the queue across them. Each experiment runs on one GPU.

```bash
N=1
bash h100.sh campaign "$N"
```

The command validates the cache, runs the training grid and theory checks, then collects both reports. To resume after an interruption, use the same command, software, inputs and output directory. Finished jobs are skipped. Keep the entire output directory, including hidden checkpoint folders.

## Run on Slurm

After setup and preparation on shared storage, use this block in place of the single-host campaign. Adjust the partition, account, wall time and GPU name to your cluster as described in [CLUSTER.md](CLUSTER.md).

```bash
N=4
bash submit.sh campaign "$N" plan
bash submit.sh campaign "$N" submit
```

After **all** array elements finish, collect once from the parent shell.

```bash
bash h100.sh finish
```

## Inspect progress and results

```bash
bash h100.sh status confirm
bash h100.sh theory-status
```

The two report archives default to [the output directory](CLUSTER.md#outputs) under `runs/reports/`. Use `gallery-confirm.zip` for the empirical results and `theory-gallery.zip` for finite checks. Each contains a ledger or source records for verifying the calculations. Report generation leaves the paper unchanged.

[Dataset sources and offline transfer](DATA.md) · [Experiment design](EXPERIMENTS.md) · [Proof checks](PROOFS.md) · [Tables and units](TABLES.md) · [Cluster, restart and checks](CLUSTER.md)
