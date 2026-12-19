# Data preparation and transfer

Run `bash h100.sh prepare confirm` once in the repository root. The code selects only datasets needed by this package, excluding optional pilot inputs, from the catalogue below. The catalogue describes inputs, not model scores. No credentials are embedded. Download availability can change. Respect each dataset's access and redistribution terms. Use the downloaded data for your own authorized research.

## Check the network before requesting GPUs

Run `bash h100.sh links` after setup on a host that can reach the internet. It uses the same release URLs as the downloader. It tests the archive prefixes and expected file sizes and, for ScanObjectNN, opens the remote ZIP directory and checks the member sizes, CRC entries and HDF5 signatures. The live check reads only part of each release. Full-file integrity checks happen during preparation.

If cluster compute nodes are offline, run the link check and preparation on a networked transfer host and follow the staging steps below. The campaign itself checks the local cache without requiring the source servers.

## Sources

| ID | Release and access | Train / test | Use |
|---|---|---:|---|
| m10 | [ModelNet](https://modelnet.cs.princeton.edu/) via the [pinned resampled point files](https://huggingface.co/datasets/Pointcept/modelnet40_normal_resampled-compressed/resolve/e8c65cbfb3a8f38d291f26144a3c2d0b5b429616/modelnet40_normal_resampled.tar.gz) | 3,991 / 908 | Ten-class split reconstructed by official file IDs |
| m40 | [ModelNet40](https://modelnet.cs.princeton.edu/) using the same archive | 9,843 / 2,468 | Official lists in resampled release |
| objbg | [ScanObjectNN](https://hkust-vgd.ust.hk/scanobjectnn/) · [archive](https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip) | 2,309 / 581 | Main split with background |
| objonly | Same archive | 2,309 / 581 | Main split without background |
| pb | Same archive, PB_T50_RS | no fitting / 2,882 | Shifted queries only, where enabled |
| shd | [Heidelberg Spiking Digits](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) · [train](https://zenkelab.org/datasets/shd_train.h5.gz) · [test](https://zenkelab.org/datasets/shd_test.h5.gz) | 8,156 / 2,264 | Twenty classes |
| ssc | [Spiking Speech Commands](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) · [train](https://zenkelab.org/datasets/ssc_train.h5.gz) · [test](https://zenkelab.org/datasets/ssc_test.h5.gz) | 75,466 / 20,382 | Thirty-five classes, release validation file unused |
| dvs | [Segmented IBM DVS Gesture](https://zenodo.org/records/8060604) · [train](https://zenodo.org/api/records/8060604/files/ibmGestureTrain.tar.gz/content) · [test](https://zenodo.org/api/records/8060604/files/ibmGestureTest.tar.gz/content) · [alternate train](https://zenodo.org/records/8060604/files/ibmGestureTrain.tar.gz?download=1) · [alternate test](https://zenodo.org/records/8060604/files/ibmGestureTest.tar.gz?download=1) | 1,077 / 264 | Eleven gestures |

`sources.py` pins ModelNet archive size and SHA-256 and defines the ten-class file ranges. `scan.py` checks the ScanObjectNN directory entries, byte lengths, CRCs and extracted SHA-256 digests. `datasets.py` checks published compressed audio MD5 values. `gesture.py` checks byte lengths and MD5 and tries the Zenodo API and record download routes for the same files. The training identity additionally uses SHA-256 digests of prepared inputs.

## Reproducing inputs

- ModelNet uses a fixed prefix of the released sampled points. ScanObjectNN uses sampling without replacement with generator seed 704. Center xyz, divide by the farthest point's radius and exclude normals. The primary input has 1,024 points. The 48-point pilot is for execution checks only.
- The official ScanObjectNN ZIP is roughly 13.1 GB. The reader uses HTTP ranges to request selected members. If a proxy blocks byte ranges, save the full original ZIP at `$SNN_DATA/raw/h5_files.zip` or run `python scan.py --data "$SNN_DATA" --datasets objbg objonly pb --scan-zip /path/to/h5_files.zip` before prepare. This command is optional. The PB training partition is never used to fit a classifier.
- Audio uses 70 groups of ten input channels, a known 1.4 s clock and clipped boundary bins. The gesture loader counts both polarities in separate channels of a 16 by 16 grid for the first 2,048 ms. It aggregates 128 time bins into shorter clocks without changing the window.
- Count arrays use unsigned 16-bit storage. Speaker and subject files are cached separately. The main split is stratified within the training portion. Grouped controls assign whole training participants to roles. SHD contains shared speaker identities between released splits. Keep the unseen-speaker contrast separate. The SSC and gesture checks enforce disjoint released test identities.
- Pilot examples come exclusively from the training partition. The official test arrays can be present on disk during preparation. Fitting and policy selection never consult them. Never use test accuracy to pick alignments, hidden width, observer design or a retransmission policy after seeing these runs.

Plan for at least 50 GB of free storage for full raw preparation if the large ScanObjectNN archive is needed. Keep separate capacity for outputs. The combined prepared subset is about 4.01 GB before transfer compression. Installer caches and run artifacts are additional. A local copy of the selected arrays on each node can relieve repeated network reads. The prepared bytes must match. Avoid running prepare concurrently with workers.

## Cluster nodes without internet

Prepare on a networked Linux host using the same package. Build a transfer archive only for an authorized host. A new archive path is required.

```bash
export SNN_DATA="$PWD/data"
bash h100.sh prepare confirm
bash h100.sh cache-check confirm
bash h100.sh cache-pack confirm prepared.zip
sha256sum prepared.zip > prepared.zip.sha256
```

Copy both files and the release to cluster storage using your approved transfer channel. In the unpacked kit on the target, use a fresh folder.

```bash
sha256sum -c prepared.zip.sha256
export SNN_DATA="$PWD/staged"
mkdir -p "$SNN_DATA"
unzip -q prepared.zip -d "$SNN_DATA"
bash h100.sh cache-check confirm
```

The checker validates arrays and participant files and compares their SHA-256 digests against `prepared.json` when present. After this, proceed to smoke. Each worker needs read access. Write outputs and checkpoints to persistent storage. Repeat the check after node-local staging. Keep transfer files private. No training command needs an external API key or a tracking service.

For an interrupted source download rerun prepare. An invalid existing archive is preserved and preparation stops. If mirrors change the bytes, verify the release before replacing anything. Do not disable hash checks.
