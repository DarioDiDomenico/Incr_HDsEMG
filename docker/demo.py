#!/usr/bin/env python3
"""Single-day model selection and multi-day batch / incremental runs on DELTA.

Everything that is learnt or predicted goes through the authors' modules, read
with their own parameters/*.yaml. Three things are done here instead:
* the file names of the YAML files get '/' (they have Windows separators);
* the 50 x 50 grid of RF-RLSC is solved with one eigendecomposition per fold and
  gamma, which gives all lambdas at once; the text file it writes has the
  authors' format (--extras compares it with IL_classifier.py on whole days);
* the pre-processed data are kept in memory instead of being read again.
"""
import argparse
import contextlib
import functools
import itertools
import json
import multiprocessing
import os
import random
import re
import sys
import time

import numpy as np
import yaml
from river import metrics
from scipy.linalg import eigh
from sklearn.model_selection import KFold

CODE = os.environ.get('CODE_DIR', '/opt/Incr_HDsEMG')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import Data_Handler  # noqa: E402
import IL_classifier  # noqa: E402
import Multiday_batch  # noqa: E402
import Multiday_incr  # noqa: E402
import Multiday_kNN  # noqa: E402
import Multiday_LDA  # noqa: E402
import Run_single_exp  # noqa: E402
from RLS_classifier import rls_classifier  # noqa: E402

DATA = os.environ.get('DATA_DIR', '/data/DELTA')
OUT = os.environ.get('OUT_DIR', '/out')
RESULTS = os.path.join(OUT, 'Results')
SCRIPTS = {'Multiday_batch': Multiday_batch, 'Multiday_incr': Multiday_incr,
           'Multiday_kNN': Multiday_kNN, 'Multiday_LDA': Multiday_LDA}
MULTIDAY = ('LDA_batch', 'kNN_batch', 'RLSC_batch', 'RFRLSC_batch', 'RLSC_incr', 'RFRLSC_incr')
Data_Handler.load_EMG_data = functools.lru_cache(maxsize=6)(Data_Handler.load_EMG_data)


def day_files(subject):
    return [os.path.join('DELTA', subject, str(d), f'{subject}_{d:02d}.h5') for d in range(6)]


def parameters(name, files, folder=RESULTS):
    with open(os.path.join(CODE, 'parameters', f'params_{name}.yaml'), encoding='utf-8') as fh:
        par = yaml.safe_load(fh)
    par.update(file_name=list(files), save_folder=folder, save_fig=False)
    return par


def prepare(name):
    """Writable copy of the folder tree and the authors' pre-processing (cached pickle)."""
    folder = os.path.dirname(name)
    os.makedirs(folder, exist_ok=True)
    if not os.path.exists(name):
        os.symlink(os.path.join(DATA, os.path.relpath(name, 'DELTA')), name)
    Data_Handler.compute_save_pickle(name, 400, 100, filter_data=True)
    norm = Data_Handler.load_EMG_data(name, True)
    norm['data']['data'] = None  # the raw signal is not used any more: smaller pickle
    cache = [f for f in os.listdir(folder) if f.endswith('_filtered_pickle.p')]
    with open(os.path.join(folder, cache[0]), 'wb') as fh:
        Data_Handler.pickle.dump(norm, fh)


def rf_grid(name, folder, lambdas, gammas):
    """IL_classifier.main for RF-RLSC on a whole grid, solved by eigendecomposition."""
    par = parameters('RFRLSC', [name], folder)
    par.update(n_components=500, random_state=1)
    n_classes, scores = len(Data_Handler.label_map), {}
    for gamma in gammas:
        par['gamma'] = gamma
        train, _ = Data_Handler.create_dataloader_test(name, par)
        balance = round(round(len(train) / 10) / n_classes)
        train = Data_Handler.dataset_reashape(train, balance)
        x, y = train[:, :-1], train[:, -1]
        for fit, val in KFold(n_splits=10).split(x):
            order = list(dict.fromkeys(y[fit].tolist()))  # same class order as rls_classifier
            target = (y[fit][:, None] == np.array(order)[None, :]).astype(float)
            values, vectors = eigh(x[fit].T @ x[fit])
            left, right = x[val] @ vectors, vectors.T @ (x[fit].T @ target)
            for lamb in lambdas:
                pred = np.array(order)[np.argmax(left @ (right / (values + lamb)[:, None]), axis=1)]
                cm = metrics.ConfusionMatrix()
                for a, b in zip(y[val], pred):
                    cm.update(a, b)
                scores.setdefault((lamb, gamma), []).append(np.mean(IL_classifier.accuracy(cm)))
    for lamb, gamma in itertools.product(lambdas, gammas):
        IL_classifier.write_to_file_RFRLSC(name, lamb, gamma, {'mean_acc': scores[lamb, gamma]}, folder)


def grid(par):
    return (np.logspace(par['min_lamb'], par['max_lamb'], par['n_lamb']),
            np.logspace(np.log10(par['min_gamma']), np.log10(par['max_gamma']), par['n_gamma']))


def select(name):
    for model in ('RLSC', 'kNN'):
        Run_single_exp.main(parameters(model, [name]))
    rf_grid(name, RESULTS, *grid(parameters('RFRLSC', [name])))


def grid_reference(name, k, n):
    """Part k of n of the same grid with the authors' IL_classifier.py, unchanged."""
    par = parameters('RFRLSC', [name], os.path.join(OUT, f'Reference_{k}'))
    lambdas, gammas = grid(par)
    for lamb in lambdas[k::n]:
        for gamma in gammas:
            IL_classifier.main(lamb, gamma, name, par)


def multiday(subject, key, n_perms):
    files = day_files(subject)
    par = parameters(key + '_multiday', files)
    if key.endswith('incr'):
        orders = list(itertools.permutations(files))
        if n_perms < len(orders):
            orders = sorted(random.Random(0).sample(orders, n_perms))
    else:
        orders = [tuple(p) for p in Data_Handler.batch_comb(files)]
    for order in orders:
        SCRIPTS[par['ML_script']].main(par, order)


def components(subject, day):
    """Accuracy against the number of random features (Fig. 6b)."""
    par = parameters('RFRLSC', [day_files(subject)[day]])
    par['lambda_gamma_opt'] = False
    Run_single_exp.main(par)


def same_solution(subject):
    """Incremental model after five days of updates against one batch fit; update time."""
    report = {}
    for model in ('RLSC', 'RFRLSC'):
        par = parameters(model + '_incr_multiday', [])
        best = Data_Handler.hyperpar_selection(
            os.path.join(RESULTS, subject, '0', model, model + '_val_batch_kf.txt'), True, model)
        lamb, par['gamma'] = best if model == 'RFRLSC' else (best, None)
        par.update(n_components=500, random_state=1)
        days = [Data_Handler.create_dataloader_test(f, par)[0] for f in day_files(subject)]
        n = days[0].shape[1] - 1
        report[model] = {'dtype': str(days[0].dtype)}
        for label, data in (('', days), ('_float64', [d.astype('float64') for d in days])):
            incr = rls_classifier(lamb, n, data[0][:, :n], data[0][:, -1])
            times = []
            for row in np.concatenate(data[1:]):
                start = time.perf_counter()
                incr.learn_one(row[:n], row[-1])
                times.append(time.perf_counter() - start)
            every = np.concatenate(data)
            batch = rls_classifier(lamb, n, every[:, :n], every[:, -1])
            columns = [list(incr.T_seen).index(c) for c in batch.T_seen]
            error = np.linalg.norm(incr.Wk[:, columns] - batch.Wk) / np.linalg.norm(batch.Wk)
            report[model]['relative_error' + label] = float(error)
            report[model]['update_ms' + label] = 1e3 * float(np.median(times))
    with open(os.path.join(RESULTS, subject, 'same_solution.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh)


TASKS = {'prepare': prepare, 'select': select, 'grid_reference': grid_reference,
         'multiday': multiday, 'components': components, 'same_solution': same_solution}


def run_task(task):
    name, args = task[0], task[1:]
    start = time.time()
    log = os.path.join(OUT, 'logs', '_'.join(re.sub(r'\W', '-', str(a)) for a in task) + '.log')
    with open(log, 'w', encoding='utf-8') as fh, contextlib.redirect_stdout(fh):
        TASKS[name](*args)
    os.truncate(log, min(os.path.getsize(log), 200000))
    return task, time.time() - start


def run_all(pool, title, tasks):
    start = time.time()
    for task, seconds in pool.imap_unordered(run_task, tasks):
        print(f'[demo]   {" ".join(map(str, task))}: {seconds:.0f} s', flush=True)
    print(f'[demo] {title}: {time.time() - start:.0f} s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--subjects', nargs='+', default=['P07'])
    parser.add_argument('--perms', type=int, default=36, help='day orders of the incremental runs')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--extras', action='store_true')
    args = parser.parse_args()
    if os.path.exists(RESULTS):
        sys.exit(f'[demo] {RESULTS} exists: the authors\' code appends to its files, use an empty folder')
    for folder in ['logs', 'Results'] + [f'Reference_{k}' for k in range(args.workers)]:
        os.makedirs(os.path.join(OUT, folder), exist_ok=True)
    subjects = args.subjects
    files = [f for s in subjects for f in day_files(s)]
    with multiprocessing.get_context('spawn').Pool(args.workers) as pool:
        run_all(pool, 'pre-processing', [('prepare', f) for f in files])
        run_all(pool, 'model selection', [('select', f) for f in files])
        run_all(pool, 'incremental against batch solution', [('same_solution', s) for s in subjects])
        run_all(pool, 'multi-day batch', [('multiday', s, k, args.perms) for k in MULTIDAY
                                          if k.endswith('batch') for s in subjects])
        run_all(pool, f'multi-day incremental, {args.perms} day orders',
                [('multiday', s, k, args.perms) for k in ('RFRLSC_incr', 'RLSC_incr') for s in subjects])
        if args.extras:
            n = args.workers
            run_all(pool, 'reference grid', [('grid_reference', f, k, n)
                                             for f in (files[0], files[-1]) for k in range(n)])
            sweep = 'P04' if 'P04' in subjects else subjects[0]
            run_all(pool, 'number of random features', [('components', sweep, d) for d in range(6)])
    sys.path.insert(0, HERE)
    import evaluate
    if args.extras:
        evaluate.extras(OUT, (files[0], files[-1]), sweep, args.workers)
    sys.exit(evaluate.main(RESULTS, subjects))


if __name__ == '__main__':
    main()
