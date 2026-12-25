# Docker demo

Runs the experiments of the paper on the DELTA dataset with the code of this repository, and compares the
result files with Fig. 7 and Table II. CPU only. Tested on Linux.

## Data

```
bash docker/get_data.sh "$PWD/data"
```

downloads `DELTA.zip` (1.5 GB) from Zenodo, checks its md5 and unpacks it into `data/DELTA` (3 GB). The script needs
`curl` and `unzip`, and continues an interrupted download. The dataset is not part of the image.

DELTA is published under the Creative Commons Attribution 4.0 licence (CC BY 4.0; the text is in
`data/DELTA/license.txt`). If you use it, please cite:

> D. Di Domenico, "DELTA: Dense Electromyography for Long-Term Adaptive control", Zenodo, 2024,
> doi: [10.5281/zenodo.10801000](https://doi.org/10.5281/zenodo.10801000)

and the paper (see the README of the repository).

## Run

```
docker build -t incremg:demo .
mkdir -p out
docker run --rm --cpus=3 --user "$(id -u):$(id -g)" \
    -v "$PWD/data/DELTA:/data/DELTA:ro" -v "$PWD/out:/out" incremg:demo
```

| Option | Default | |
| --- | --- | --- |
| `-e SUBJECTS="P07"` | `P07` | `"P01 P02 P03 P04 P05 P06 P07"` for all |
| `-e N_PERMS=36` | 36 | day orders of the incremental runs; 720 = all, as in the paper |
| `-e WORKERS=3` | 3 | processes, one thread each; use the number given to `--cpus` |
| `-e EXTRAS=1` | 0 | also checks the fast RF-RLSC grid against `IL_classifier.py` and varies the number of random features |
| `-e STRICT=1` | 0 | the exit code covers all seven criteria |

The default run takes about 4 minutes. The full one (all subjects, `N_PERMS=720`, `EXTRAS=1`) took 83 minutes with
3 CPU cores. Use an empty `out` folder for each run, because the result files are appended to. Very few day orders
(for example 2) are not enough for the medians, and then C2 and C5 can fail.

If the default Docker runtime is `nvidia`, add `-e NVIDIA_VISIBLE_DEVICES=void`. Without the dataset the container
only runs a short check with synthetic data.

## Criteria

The demo prints the seven criteria C1 to C7 with the limits written before the first run. The exit code covers
C1 to C5, the accuracies. It leaves out C6 (incremental and batch weights equal within 1e-6), which is not met with
the float32 samples of the loader, and C7, which is a time measurement. See `REPLICATION_LOG.md`.

## Differences from running the scripts by hand

No file of the repository is changed. `demo.py` imports the modules and
- reads `parameters/*.yaml` with `/` instead of `\` in the file names;
- solves the 50 x 50 grid of RF-RLSC with one eigendecomposition per fold and gamma, which gives all lambdas at once;
- keeps the pre-processed data in memory.
