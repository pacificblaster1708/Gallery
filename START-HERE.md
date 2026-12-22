# Meter and Gallery | H100 follow-up

Each study has its own RESEARCH.md with the problem, hypotheses, mathematical derivations, prior work and failure criteria. Both use the existing encoders and seeds 0, 1 and 2. The two studies test different outcomes.

| Study | Question | Primary contrast | Evidence against the idea |
|---|---|---|---|
| Meter | Which predictions should a technician check? | Absolute error of the timing versus count audit at 64 labels | Counts or count-preserving spike rearrangements perform equally well |
| Gallery | Which pulses should an upgraded sensor send to a frozen archive? | Mean AP@10 versus suppression under its per-query prefix ceiling at cap 64 | Gains disappear with the pulse ceiling or the coordinate control |

## On the cluster

Use absolute paths and activate the Python environment from the original experiments. Keep both repositories in the same parent directory. Run the commands below from that parent. The launcher in either repository will use both sibling directories. For a fresh Python 3.12 environment, the two studies share requirements.

~~~bash
git clone https://github.com/pacificblaster1708/Meter.git
git clone https://github.com/pacificblaster1708/Gallery.git
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r Meter/requirements.txt
bash Meter/both.sh check
~~~

Skip the clone commands for existing checkouts of the new version. Skip installation if already using the original environment. Run the check inside an H100 allocation for CUDA testing. Use the original Linux-prepared data. A newly packed archive can differ in its file metadata even when example values agree. Keep the original run and data folders read-only during replay.

~~~bash
export METER_RUNS=/shared/Meter/runs
export GALLERY_RUNS=/shared/Gallery/runs
export METER_DATA=/shared/Meter/data
export GALLERY_DATA=/shared/Gallery/data
export NEXT_ROOT="$PWD/next_work"
bash Meter/both.sh inventory
bash Meter/both.sh pilot 1
N=4
bash Meter/both.sh plan "$N"
bash Meter/both.sh full "$N"
~~~

Each run path directly contains benchmark. If both use the same prepared input directory, set SNN_DATA instead of the two data variables. The runner finishes Meter before launching Gallery. Set N to the number of visible GPUs on this host. There is no torchrun step. The full schedule consists of 30 Meter and 60 Gallery evaluation jobs with shared feature caches. Each job contains its comparisons and ablations. The pilot performs real evaluation on ModelNet40, seed 0. Check feasibility and errors there. Keep the design frozen before viewing outcomes.

Full reuse requires the underlying per-example traces or original checkpoints with matching data. Grouped Meter jobs need verified participant files. The December reports supply artifact hashes and aggregate results only. If the originals are gone, the following alternate path uses a fresh cache and prepares data on a host with internet access. Refit jobs can be expensive. Leave the run paths set when some original jobs survive. Never point a fresh data download at the original folders.

~~~bash
unset METER_RUNS GALLERY_RUNS METER_DATA GALLERY_DATA
export SNN_DATA="$PWD/data"
export NEXT_ROOT="$PWD/refit_work"
bash Meter/both.sh prepare
bash Meter/both.sh pilot 1 --train-missing
bash Meter/both.sh full 4 --train-missing
~~~

If interrupted, rerun the same command with the same paths. Each study automatically collects when its one-host jobs finish. For independent runs or sharded multi-node clusters use the README in the corresponding project and run next.py directly.

## Results

* `$NEXT_ROOT/Meter/results/full/meter-full-results.zip`
* `$NEXT_ROOT/Gallery/results/full/gallery-full-results.zip`

Each results archive includes report/primary.csv with equal-weight means, report/comparisons.csv with per-seed gains and detailed measurements. Positive gain favors the proposed method. Report the unfavorable settings too. Meter's fixed batch target and audit label cost must accompany every accuracy estimate. For Gallery report both actual pulses and synchronized timings. Feedback stops are simulated. Prior investigations used the same benchmark collections, so an independent follow-up on new recordings would add stronger evidence. Neither new empirical gains nor acceptance are established by the implementation.
