#!/usr/bin/env python3
"""Dataset-free check of the upstream incremental RLSC (RLS_classifier.rls_classifier):
1) incremental Cholesky updates (learn_one) reproduce the batch solution exactly;
2) on synthetic 7-class 64-ch "RMS" data with a per-day drift, a model updated
   incrementally on a few samples per day beats the frozen first-day model."""
import sys
import numpy as np
sys.path.insert(0, '/opt/Incr_HDsEMG')
from RLS_classifier import rls_classifier

rng = np.random.default_rng(0)
C, D, lam = 7, 64, 0.5
X = rng.random((300, D)); y = rng.integers(0, C, 300).astype(float)
y[:C] = np.arange(C)
m_batch = rls_classifier(lam, D, X, y)
m_inc = rls_classifier(lam, D, X[:100], y[:100])
for xi, yi in zip(X[100:], y[100:]):
    m_inc.learn_one(xi, yi)
order = [list(m_inc.T_seen).index(k) for k in m_batch.T_seen]
err = np.abs(m_batch.Wk - m_inc.Wk[:, order]).max()
print(f'[synthetic] max |W_batch - W_incremental| = {err:.2e}')

proto = rng.random((C, D))
def day(shift, n=40):
    yy = np.repeat(np.arange(C), n).astype(float)
    xx = proto[yy.astype(int)] + shift + 0.15 * rng.standard_normal((len(yy), D))
    return xx, yy
x0, y0 = day(0)
frozen = rls_classifier(lam, D, x0, y0); incr = rls_classifier(lam, D, x0, y0)
drift = np.zeros((C, D))
acc_f, acc_i = [], []
for d in range(1, 6):
    drift += 0.25 * rng.standard_normal((C, D))
    xu, yu = day(0, 8); xu = xu + drift[yu.astype(int)]
    for a, b in zip(xu, yu):
        incr.learn_one(a, b)
    xt, yt = day(0); xt = xt + drift[yt.astype(int)]
    acc_f.append(np.mean([frozen.predict_one(a) == b for a, b in zip(xt, yt)]))
    acc_i.append(np.mean([incr.predict_one(a) == b for a, b in zip(xt, yt)]))
print('[synthetic] frozen acc per day:', np.round(acc_f, 3))
print('[synthetic] incr   acc per day:', np.round(acc_i, 3))
ok = err < 1e-6 and np.mean(acc_i) > np.mean(acc_f)
print('[demo] synthetic check only, no DELTA data:', 'ok' if ok else 'FAIL')
sys.exit(0 if ok else 1)
