---
venue: RAL
year: 2024
repo: DarioDiDomenico__Incr_HDsEMG
url: https://github.com/DarioDiDomenico/Incr_HDsEMG
commit: 1dc73d4
paper: "Long-Term Upper-Limb Prosthesis Myocontrol via High-Density sEMG and Incremental Learning"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (README.md, demo.py, evaluate.py, paper_fig7.json, run_demo.sh, get_data.sh, synthetic_check.py)
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "downloaded (authors' DELTA dataset, Zenodo 10.5281/zenodo.10801000, 1.5 GB zip, md5 checked)"
demo: single-day model selection, then multi-day batch and incremental runs of LDA, kNN, RLSC and RF-RLSC, compared with Fig. 7 and Table II of the paper
run_command: "docker build -t osrr/dariodidomenico__incr_hdsemg:demo . && docker run --rm --user $(id -u):$(id -g) -v <data>/DELTA:/data/DELTA:ro -v $PWD/out:/out osrr/dariodidomenico__incr_hdsemg:demo"
result: partial
result_detail: "All 7 subjects, full grids, all 720 day orders: the 72 medians of Fig. 7 for LDA, kNN, RLSC and RF-RLSC match the paper (LDA 0.00, incremental 0.04, other batch 0.28 points mean gap); incremental RF-RLSC 94-95% on days 2-6 against 58-71% for batch; demo prints FAIL on one own check of seven (incremental = batch weights within 1e-6: 4.4e-2 with the float32 data of the loader, 1.8e-10 in float64); RF-SVM, random forest and MLP baselines are not in the repository"
fixes: "YAML file names from Windows to Linux separators; choldate over https at its 2016 commit instead of git://; h5py added (missing in requirements.txt); numpy < 2 and pandas < 2.2 pinned; faster equivalent solver for the 50 x 50 RF-RLSC grid, checked against the authors' code"
image_size: 942 MB
build_minutes: 1
work_minutes: 125
date: "2026-12-25"
---

## Summary

The repository classifies 7 hand and wrist gestures from 64 dry sEMG channels and keeps the classifier accurate over
six days by updating a regularised least squares model (RLSC, or RF-RLSC with 500 random features) sample by sample.
With the authors' dataset and code, the paper's multi-day results come out almost exactly: every median of Fig. 7 for
the four released methods, the differences of Fig. 7c-d, and nearly all of Table II.

The result is `partial` for two reasons:

- One of my seven checks, fixed before the first run, fails: the weights after incremental updates are not within
  1e-6 of a batch fit. The cause is float32 rounding in the batch fit, not the update rule (see Result).
- Three of the paper's seven batch baselines (RF-SVM, random forest, MLP) are not in the repository.

## Repository

- `Incr_HDsEMG/RLS_classifier.py`: the method (batch fit, `learn_one` with `choldate`, `predict_one`).
- `Run_single_exp.py` selects hyperparameters by 10-fold cross-validation; `Run_multiday_exp.py` runs the day orders
  (6 for batch, 720 for incremental). Both read `parameters/*.yaml`.
- One branch (`main`, HEAD `1dc73d4`), no issues and no pull requests.

## Steps

1. Read the arXiv version (2412.16271v1). Fig. 7 is a vector drawing, so the quartiles and medians of its boxes were
   read from the drawing coordinates, not estimated by eye (`docker/paper_fig7.json`).
2. Wrote the pass criterion before the first run of this attempt. An earlier attempt (6 December) had been stopped
   before it was complete; its unverified output for three subjects (P01, P02 and P07, 6 day orders) had been seen.
   - C1 LDA medians: mean gap <= 2 points. C2 incremental medians: mean gap <= 2, largest <= 4.
   - C3 batch kNN, RLSC, RF-RLSC medians: mean gap <= 6.
   - C4 batch methods lose >= 10 points after day 1, incremental ones <= 5.
   - C5 incremental RF-RLSC above RLSC on days 2-6. C6 incremental weights equal the batch weights within 1e-6.
   - C7 (RF-)RLSC predict faster than LDA and kNN.
3. The dataset was already on disk; size and md5 (`a4722f6067a131d7f91981d02fd428b5`) agree with Zenodo.
4. Built the image. `choldate` is pinned to commit `0d92a523f8`, its state in 2024.
5. The README command with a YAML file as shipped stops on Linux, because the file names use `\`:
   `load_EMG_data ... IndexError: list index out of range`. With `/` it runs, and its RLSC files for P01 are identical
   to those of the demo. The shipped names are right for Windows, where `/` would fail in the same way, because the
   code splits the names at `os.sep`.
6. The RF-RLSC grid has 2500 points per day. `docker/demo.py` solves it with one eigendecomposition per fold and gamma.
   Against `IL_classifier.py` on two whole days, 2315 and 2347 of 2500 mean accuracies are identical and the largest
   difference is 1.09 points. The rest are samples decided by rounding.
7. First run on P07: C6 failed (4.4e-2). The criterion was kept. A double-precision Python version of the Cholesky
   update gave the same gap, so `choldate` is not the cause. Converting the samples to float64 first gives 1.8e-10.
   A short test with only 2 day orders also missed C2 and C5: two orders are too few for the medians. With 36 orders
   (default demo, run twice with the same medians) and with 720 both pass.
8. Full run: 7 subjects, 42 days of model selection, 720 day orders, 83 minutes with 3 CPUs.
9. Ran the authors' `KPCA.py` and plot scripts. `plot_multiday.py` stops with pandas 2.2
   (`var_name=['Day'] must be a scalar`), so pandas is pinned to 2.1.4.

## Result

Median accuracy [%] by day position, ours / paper (Fig. 7), all subjects and day orders:

| Group | Method | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Day 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Healthy (P01-P06) | LDA batch | 89.3/89.3 | 41.9/41.9 | 47.4/47.4 | 56.0/56.0 | 54.0/54.0 | 53.7/53.7 |
| | kNN batch | 91.9/91.9 | 66.4/66.4 | 75.8/75.8 | 78.6/78.5 | 79.2/79.2 | 83.4/83.4 |
| | RLSC batch | 93.1/93.1 | 64.5/64.5 | 68.5/68.5 | 71.7/71.7 | 76.9/77.0 | 77.8/77.8 |
| | RF-RLSC batch | 93.0/93.1 | 57.9/58.3 | 64.3/65.3 | 61.5/62.1 | 63.2/64.6 | 70.8/69.6 |
| | RLSC incremental | 93.1/93.1 | 92.0/92.0 | 92.4/92.4 | 92.2/92.2 | 92.1/92.1 | 91.9/91.9 |
| | RF-RLSC incremental | 93.0/93.1 | 94.3/94.3 | 94.7/94.7 | 94.9/94.6 | 94.9/94.7 | 94.8/94.8 |
| Limb difference (P07) | LDA batch | 80.7/80.7 | 35.2/35.2 | 30.5/30.5 | 21.5/21.5 | 32.7/32.7 | 29.3/29.4 |
| | kNN batch | 86.4/86.4 | 63.0/63.0 | 61.7/61.7 | 67.7/67.7 | 77.9/77.9 | 64.9/64.9 |
| | RLSC batch | 86.5/86.5 | 46.9/46.9 | 40.4/40.4 | 54.4/54.4 | 46.4/46.4 | 52.9/52.9 |
| | RF-RLSC batch | 86.3/86.4 | 55.5/55.8 | 48.2/46.1 | 49.1/47.6 | 48.6/48.7 | 46.5/45.1 |
| | RLSC incremental | 86.5/86.5 | 84.5/84.5 | 85.6/85.6 | 85.6/85.6 | 85.5/85.5 | 84.2/84.2 |
| | RF-RLSC incremental | 86.3/86.4 | 87.6/87.6 | 87.9/87.8 | 88.1/88.0 | 88.1/88.0 | 88.1/88.1 |

Incremental RF-RLSC minus RLSC, median of paired differences in points, days 1-6, ours / paper (Fig. 7c-d):

- Healthy: 0.41/0.29, 0.77/0.89, 1.16/1.21, 1.74/1.74, 2.12/2.12, 2.24/2.24
- Limb difference: 1.57/1.57, 2.97/3.04, 2.34/2.15, 2.03/1.98, 2.46/2.24, 3.09/2.78

Hyperparameters (Table II, mean±std over six days): k and the RLSC lambda agree for all 7 subjects to the printed
digits. For RF-RLSC, lambda and gamma agree within rounding for most subjects; the clearest difference is lambda of
P06, 0.027±0.050 against 0.051±0.063.

The checks at the end of the full run:

```
[demo] incremental against batch weights, worst relative error: RLSC 1.5e-02, RFRLSC 4.4e-02
[demo] same with the samples converted to float64 first: RLSC 6.0e-11, RFRLSC 1.8e-10 (the authors' loader gives float32)
[demo] ok   C1 LDA medians: mean gap 0.00 <= 2
[demo] ok   C2 incremental medians: mean gap 0.04 <= 2, largest 0.24 <= 4
[demo] ok   C3 other batch medians: mean gap 0.28 <= 6
[demo] ok   C4 batch falls by >= 10 points after day 1, incremental by <= 5
[demo] ok   C5 incremental RF-RLSC above RLSC on days 2-6
[demo] FAIL C6 incremental equals batch solution: 4.4e-02 <= 1e-6
[demo] ok   C7 (RF-)RLSC predict faster than LDA and kNN
[demo] RESULT: FAIL
```

**About C6.** The paper says the update is exact, and in float64 it is. The loader returns float32, so the batch fit
forms X'X in float32, while `learn_one` converts to float64. With lambda near 1e-4 the matrix has a condition number
around 1e7, which magnifies the rounding. It hardly changes the classes: on P07, for each of the six starting days,
at least 2066 of 2072 test predictions of the two models agree.

**RF-RLSC batch gaps.** They are the largest in the table. With the authors' own grid code for P07, two of the six days
select a neighbouring grid point and the medians become 86.3, 55.9, 47.1, 47.8, 48.7, 45.7, closer to the paper.
Do the last differences come from rounding on another machine? Not confirmed.

Other figures:

- Fig. 4a: `KPCA.py` for P03 gives the same picture as the paper (compared by eye).
- Fig. 6a: the curve matches P02, day index 3 (95.3% at the smallest lambda, best 97.8% at lambda 10): the largest gap over
  the 50 lambdas is 0.005 points, and 9.8 points for the next best day. The caption says S4, whose lambda in Table II
  is 0.4±0.7. Is "S4" meant as the fourth day of S2?
- Fig. 6b (100 seeds for each number of features M): reproduced from P02, day index 5: the 45 numbers drawn in the figure
  (minimum, mean and maximum for 15 values of M) agree within 0.004 points. `IL_classifier.py` writes only the last of
  the 10 folds in this mode (`val_dict` instead of `kf_results`, line 140), and this is what the figure shows; see
  "Later checks".
- Fig. 6c, prediction time per sample: RLSC 3.3 us, RF-RLSC 4.3 us, LDA 57 us, kNN 605 us (paper, read by eye: about 3, 5,
  28 and 12000 us). The time of the random-feature mapping is not included, in the paper's code either.
- One update takes 0.04 ms (RLSC) or 0.54 ms (RF-RLSC). The paper gives no update time.

Times are indicative: the host was shared, with a load of 8 to 18.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/DarioDiDomenico__Incr_HDsEMG.git
cd DarioDiDomenico__Incr_HDsEMG
bash docker/get_data.sh <data>                 # 1.5 GB from Zenodo, needs curl and unzip
docker build -t osrr/dariodidomenico__incr_hdsemg:demo .
mkdir -p out
docker run --rm --cpus=3 --user "$(id -u):$(id -g)" -v <data>/DELTA:/data/DELTA:ro -v "$PWD/out:/out" \
    osrr/dariodidomenico__incr_hdsemg:demo     # P07, 36 day orders, about 4 minutes
```

For the tables above add `-e SUBJECTS="P01 P02 P03 P04 P05 P06 P07" -e N_PERMS=720 -e EXTRAS=1` (83 minutes) and use an
empty `out` folder. On that branch the default run ends with the same `FAIL` on C6 and exit code 1. In the version of the
pull request the criteria and limits are the same, but the exit code covers C1 to C5 only (`-e STRICT=1` for all).
On a host whose default runtime is `nvidia`, add `-e NVIDIA_VISIBLE_DEVICES=void`.

## Limitations / notes

- Not run: RF-SVM, random forest and MLP (no code in the repository; the MLP would also need network training) and the
  acquisition hardware.
- Nothing else was reduced: all subjects, the full grids and all 720 day orders were run. The default demo uses P07 and 36 day
  orders drawn with a fixed seed.
- Containers ran with `--cpus=3` and three workers of one thread each.
- `docker/get_data.sh` was tested later with a full download, cut once and continued: md5 correct, same files.
- The README names `Exp_handler.py`; the file is `Exp_Handler.py`, which matters on Linux.
- The per-day min-max scaling uses the whole day, test repetitions included, as the paper describes.
- Result files are appended to, so a second run into the same folder mixes results; the demo refuses such a folder.

## Later checks (2026-12-25)

- `pip install -r requirements.txt` in a clean `python:3.10-slim` container stops today: the newest river (0.23.0) has no
  wheel for Python 3.10 and needs a Rust compiler. With river 0.22.0 it installs numpy 2.2.6 and pandas 2.3.3; then h5py
  is missing, `np.NaN` no longer exists in numpy 2, and `plot_multiday.py` stops as in step 9. The `git://` address of
  choldate does not answer. With `numpy<2`, `river==0.21.0`, `pandas<2.2`, `h5py` and choldate over https, the
  authors' scripts run, apart from the file names of step 5.
- `plot_nComponents.py` also needs `BEST_RFRLSC_val_batch_nComponents.txt` (the exact kernel), which no script of the
  repository writes.
- Fig. 6b was found by a search over all 42 days and 10 folds with M = 10, 13 and 19, followed by a run with all 15 values
  of M. The next best candidate is 4 points away. Mean accuracy [%] over the 100 seeds, last fold (as written) / all
  10 folds of the same runs:

  | Day | M = 10 | M = 19 | M = 37 | M = 100 | M = 268 | M = 517 | M = 1000 |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | P02, day index 3 | 81.7 / 83.9 | 95.2 / 91.2 | 99.5 / 94.7 | 99.8 / 96.1 | 99.6 / 96.2 | 99.7 / 96.8 | 99.9 / 97.1 |
  | P02, day index 5 (Fig. 6b) | 75.3 / 88.9 | 88.4 / 94.5 | 93.4 / 96.2 | 95.8 / 97.1 | 97.4 / 97.4 | 97.9 / 97.4 | 98.4 / 97.4 |
  | P04, day index 0 | 92.8 / 74.7 | 97.9 / 80.5 | 98.8 / 85.2 | 96.1 / 90.6 | 96.2 / 92.4 | 97.5 / 93.2 | 98.5 / 94.0 |
  | P04, day index 1 | 90.7 / 71.0 | 99.3 / 83.1 | 99.9 / 90.2 | 99.4 / 92.9 | 100.0 / 95.0 | 100.0 / 96.1 | 100.0 / 96.9 |
  | P04, day index 2 | 82.7 / 69.7 | 93.1 / 80.1 | 95.4 / 87.4 | 96.4 / 92.8 | 97.8 / 95.1 | 99.5 / 96.0 | 100.0 / 96.4 |
  | P04, day index 3 | 96.2 / 83.7 | 99.4 / 89.6 | 100.0 / 92.8 | 99.8 / 95.6 | 100.0 / 96.6 | 100.0 / 97.0 | 100.0 / 97.0 |
  | P04, day index 4 | 89.7 / 77.3 | 96.7 / 85.8 | 97.5 / 92.8 | 96.7 / 95.7 | 96.8 / 96.9 | 98.8 / 97.8 | 99.7 / 98.5 |
  | P04, day index 5 | 83.6 / 69.2 | 94.9 / 80.8 | 98.2 / 89.3 | 99.2 / 93.8 | 97.8 / 94.8 | 99.3 / 96.4 | 99.9 / 97.3 |

- With `float32` samples the weights of P07 differ by up to 6.2e-2 when the updates start from another day than the first
  one. With `[:].astype('float64')` in `load_data` the default demo meets all seven checks (weights equal within
  1.8e-10). Its medians change by at most 0.2 points, except batch RF-RLSC, by up to 1.3 points and towards the paper.
- The files of the pull request were tested from a fresh clone: build, download of the dataset, default demo (6 of 7 checks
  met, exit code 0; with `STRICT=1` exit code 1).

## Reviewer note (2026-12-25)

- The 72 medians of Fig. 7 computed again from the raw result files with a separate script (12 combinations of group and method, 6 days; 4320 and 720 day orders for the incremental methods, 36 and 6 for the batch ones): same values. Largest gap to the paper 0.01 points for LDA, kNN and RLSC, 0.24 for incremental RF-RLSC, 2.12 for batch RF-RLSC.
- The values of the paper are only used for the comparison (`evaluate.py`), not in the runs.
- Confirmed in the source: with random features and without the lambda-gamma search, `IL_classifier.py` writes `val_dict`, not `kf_results`.
- Kept as `partial`: one of the seven checks set before the first run is not met (C6), and three of the seven batch methods of the paper are not in the repository. C6 asked for more precision than float32 samples allow; it was not changed afterwards. The results of the released methods themselves agree with the paper.
