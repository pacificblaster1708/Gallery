# Prepared inputs for Gallery

Run `python next.py prepare --tier full` once on a networked host if you need prepared data. Point SNN_DATA at the destination. Stage that directory intact on the cluster. Allow 50 GB for raw downloads and preparation plus separate space for caches and new fits. Only use datasets under their access and redistribution terms. The pilot in next.py also uses full-size inputs.

## Sources

| ID | Release and access | Train / test | Use |
|---|---|---:|---|
| m10 | [ModelNet](https://modelnet.cs.princeton.edu/) via the [pinned resampled point files](https://huggingface.co/datasets/Pointcept/modelnet40_normal_resampled-compressed/resolve/e8c65cbfb3a8f38d291f26144a3c2d0b5b429616/modelnet40_normal_resampled.tar.gz) | 3,991 / 908 | Ten-class split reconstructed by official file IDs |
| m40 | [ModelNet40](https://modelnet.cs.princeton.edu/) using the same archive | 9,843 / 2,468 | Official lists in resampled release |
| objbg | [ScanObjectNN](https://hkust-vgd.ust.hk/scanobjectnn/) · [archive](https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip) | 2,309 / 581 | Main split with background |
| objonly | Same archive | 2,309 / 581 | Main split without background |

`sources.py` pins ModelNet archive size and SHA-256 and defines the ten-class file ranges. `scan.py` checks the ScanObjectNN directory entries, byte lengths, CRCs and extracted SHA-256 digests.

## Reproducing inputs


- ModelNet uses a fixed prefix of the released sampled points. ScanObjectNN uses sampling without replacement with generator seed 704. Center xyz, divide by the farthest point's radius and exclude normals. The primary input has 1,024 points.
- The official ScanObjectNN ZIP is roughly 13.1 GB. The reader uses HTTP ranges to request selected members. If a proxy blocks byte ranges, save the full original ZIP at `$SNN_DATA/raw/h5_files.zip` or run `python scan.py --data "$SNN_DATA" --datasets objbg objonly --scan-zip /path/to/h5_files.zip` before prepare. This command is optional. The PB training partition is never used to fit a classifier.
