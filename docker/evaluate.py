#!/usr/bin/env python3
"""Compare the result files with Fig. 7, Fig. 6c and Table II of the paper.

paper_fig7.json holds first quartile, median and third quartile of each box of
Fig. 7, read from the vector drawing of the arXiv version (2412.16271v1).
Usage: evaluate.py <results folder> P01 [P02 ...]

C1 to C7 are the limits written before the first run. The exit code covers C1 to C5,
the accuracies. It leaves out C6, which float32 samples cannot meet, and C7, a time
that depends on the load of the computer. STRICT=1 asks for all seven.
"""
import ast
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get('CODE_DIR', '/opt/Incr_HDsEMG'))
from Data_Handler import hyperpar_selection, load_RFRLSC_results  # noqa: E402

BATCH = ('LDA_batch', 'kNN_batch', 'RLSC_batch', 'RFRLSC_batch')
INCR = ('RLSC_incr', 'RFRLSC_incr')
TABLE2 = {'kNN k': ('1.0±0.0', '1.7±1.5', '6.3±5.1', '1.0±0.0', '1.3±0.8', '9.3±17.8', '1.7±1.5'),
          'RLSC lambda': ('1.5±0.8', '31.7±39.4', '5.7±3.8', '0.4±0.7', '1.5±2.6', '3.1±3.0', '1.3±1.7'),
          'RFRLSC lambda': ('0.069±0.092', '0.003±0.001', '1.465±1.337', '0.002±0.002',
                            '0.026±0.051', '0.051±0.063', '0.017±0.037'),
          'RFRLSC gamma': ('0.2±0.2', '0.4±0.2', '0.5±0.2', '0.4±0.4', '1.0±1.3', '0.2±0.2', '0.2±0.3')}


def load(folder, subject, key):
    """Accuracy [%] per day order and day position (as in plot_multiday.py) and prediction times."""
    model, setting = key.split('_')
    rows, times = [], []
    path = os.path.join(folder, subject, 'multiday', model, f'{setting}_permutation_results.txt')
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            cell = dict(c.split(': ', 1) for c in line.strip().split('\t') if ': ' in c)
            acc = np.array(ast.literal_eval(cell['mean_acc'].replace('nan', 'None')), dtype=float)
            rows.append(100 * np.nanmean(acc.reshape(6, 10), axis=1))
            times.append(float(cell['mean_predict_time']))
    return np.array(rows), times


def table2(folder, subjects):
    print('\n[demo] Selected hyperparameters, mean±std over the six days (paper: Table II)')
    for i, subject in enumerate(f'P{k:02d}' for k in range(1, 8)):
        if subject not in subjects:
            continue
        best = {}
        for day in range(6):
            for model, names in (('kNN', ['k']), ('RLSC', ['lambda']), ('RFRLSC', ['lambda', 'gamma'])):
                path = os.path.join(folder, subject, str(day), model, model + '_val_batch_kf.txt')
                for name, value in zip(names, np.atleast_1d(hyperpar_selection(path, True, model))):
                    best.setdefault(f'{model} {name}', []).append(value)
        cells = [f'{k} {np.mean(v):.3g}±{np.std(v):.2g} ({TABLE2[k][i]})' for k, v in best.items()]
        print(f'[demo] {subject}: ' + ', '.join(cells))


def extras(out, days, sweep, workers):
    """Fast grid against the authors' grid code, and accuracy against the number of random features."""
    for name in days:
        subject, day = name.split(os.sep)[1:3]
        part = os.path.join(subject, day, 'RFRLSC', 'RFRLSC_val_batch_kf.txt')
        tables, merged = [], os.path.join(out, f'reference_{subject}_{day}.txt')
        lines = []
        for k in range(workers):
            with open(os.path.join(out, f'Reference_{k}', part), encoding='utf-8') as piece:
                lines.extend(piece)
        # hyperpar_selection expects the lambdas in ascending order, as the authors' loop writes them
        lines.sort(key=lambda line: [float(c.split(': ')[1]) for c in line.split('\t')[:2]])
        with open(merged, 'w', encoding='utf-8') as fh:
            fh.writelines(lines)
        for path in (os.path.join(out, 'Results', part), merged):
            (lambdas, gammas), mean, std = load_RFRLSC_results(path)
            order = np.lexsort((gammas, lambdas))
            tables.append((mean[order], std[order], hyperpar_selection(path, True, 'RFRLSC')))
        fast, ref = tables
        print(f'[demo] fast grid against IL_classifier.py, {subject} day {day}: {np.sum(fast[0] == ref[0])} of '
              f'{len(ref[0])} mean accuracies identical, largest difference {100 * np.max(np.abs(fast[0] - ref[0])):.2f} '
              f'points; selected (lambda, gamma) {tuple(map(float, fast[2]))} and {tuple(map(float, ref[2]))}')
    for day in range(6):
        cells = {}
        path = os.path.join(out, 'Results', sweep, str(day), 'RFRLSC', 'RFRLSC_val_batch_nComponents.txt')
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                cell = dict(c.split(': ', 1) for c in line.strip().split('\t') if ': ' in c)
                cells.setdefault(int(cell['n_components']), []).append(100 * float(cell['Mean_accuracy']))
        print(f'[demo] random features, {sweep} day {day}: '
              + ' '.join(f'{m}:{np.mean(v):.1f}' for m, v in cells.items()))


def main(folder, subjects):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper_fig7.json'),
              encoding='utf-8') as fh:
        paper = json.load(fh)
    groups = {'healthy': [s for s in subjects if s != 'P07'], 'LDS': [s for s in subjects if s == 'P07']}
    gap, drop, paired, times = {}, [], [], {}
    for group, members in groups.items():
        if not members:
            continue
        print(f'\n[demo] {group} ({" ".join(members)}): median accuracy [%] by day position, ours / paper Fig. 7')
        acc = {}
        for key in BATCH + INCR:
            data = [load(folder, s, key) for s in members]
            acc[key] = np.concatenate([d[0] for d in data])
            times.setdefault(key, []).extend(t for d in data for t in d[1])
            ours, ref = np.median(acc[key], axis=0), np.array([b[1] for b in paper[group][key]])
            gap.setdefault(key, []).extend(np.abs(ours - ref))
            fall = ours[0] - np.mean(ours[1:])
            drop.append(fall >= 10 if key in BATCH else fall <= 5)
            print(f'[demo] {key:13s}' + ' '.join(f'{a:5.1f}/{b:4.1f}' for a, b in zip(ours, ref))
                  + f'   day 1 minus days 2-6: {fall:5.1f}   n={len(acc[key])}')
        diff = np.median(acc['RFRLSC_incr'] - acc['RLSC_incr'], axis=0)
        paired.extend(diff[1:] > 0)
        print('[demo] RF-RLSC minus RLSC, incremental, paired: '
              + ' '.join(f'{a:5.2f}/{b[1]:4.2f}' for a, b in zip(diff, paper['diff_' + group])))
    table2(folder, subjects)
    same = {}
    for subject in subjects:
        with open(os.path.join(folder, subject, 'same_solution.json'), encoding='utf-8') as fh:
            for model, value in json.load(fh).items():
                same.setdefault(model, []).append(value)
    worst = {m: max(v['relative_error'] for v in r) for m, r in same.items()}
    print('\n[demo] incremental against batch weights, worst relative error: '
          + ', '.join(f'{m} {e:.1e}' for m, e in worst.items()))
    print('[demo] same with the samples converted to float64 first: '
          + ', '.join(f'{m} {max(v["relative_error_float64"] for v in r):.1e}' for m, r in same.items())
          + f' (the authors\' loader gives {same["RLSC"][0]["dtype"]})')
    print('[demo] time of one update (wall, median): '
          + ', '.join(f'{m} {np.median([v["update_ms"] for v in r]):.3f} ms' for m, r in same.items()))
    speed = {k: 1e6 * np.median(times[k]) for k in times}
    print('[demo] prediction time (CPU): ' + ', '.join(f'{k} {v:.1f} us' for k, v in speed.items()))
    linear = max(speed[k] for k in speed if 'RLSC' in k)
    incr = gap['RLSC_incr'] + gap['RFRLSC_incr']
    batch = gap['kNN_batch'] + gap['RLSC_batch'] + gap['RFRLSC_batch']
    checks = [
        (f'C1 LDA medians: mean gap {np.mean(gap["LDA_batch"]):.2f} <= 2', np.mean(gap['LDA_batch']) <= 2),
        (f'C2 incremental medians: mean gap {np.mean(incr):.2f} <= 2, largest {max(incr):.2f} <= 4',
         np.mean(incr) <= 2 and max(incr) <= 4),
        (f'C3 other batch medians: mean gap {np.mean(batch):.2f} <= 6', np.mean(batch) <= 6),
        ('C4 batch falls by >= 10 points after day 1, incremental by <= 5', all(drop)),
        ('C5 incremental RF-RLSC above RLSC on days 2-6', all(paired)),
        (f'C6 incremental equals batch solution: {max(worst.values()):.1e} <= 1e-6', max(worst.values()) <= 1e-6),
        ('C7 (RF-)RLSC predict faster than LDA and kNN', linear < min(speed['LDA_batch'], speed['kNN_batch']))]
    print()
    for text, passed in checks:
        print(f'[demo] {"ok  " if passed else "FAIL"} {text}')
    missed = [text[:2] for text, passed in checks if not passed]
    print(f'[demo] {len(checks) - len(missed)} of {len(checks)} criteria met'
          + (f', not met: {" ".join(missed)}' if missed else ''))
    strict = os.environ.get('STRICT', '0') == '1'
    failed = [m for m in missed if strict or m not in ('C6', 'C7')]
    print(f'[demo] exit code for {"C1 to C7 (STRICT=1)" if strict else "the accuracies, C1 to C5"}: {int(bool(failed))}')
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2:]))
