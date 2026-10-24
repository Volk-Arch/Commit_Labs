"""Д2б: локально ли ядро золотого дефекта в счёте порядка — сколько связей и малых интервалов меняет дефект, в зависимости от расстояния до вершины (журнал `track31-doc` §124)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bdcone31 import events, relation
if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '4')); L = float(os.environ.get('L', '18'))
    for kind in ('crystal', 'poisson'):
        Xf = events(kind, rho, L, 7, 0); Rf = relation(Xf, 0); Nf = Rf.astype(np.float32) @ Rf.astype(np.float32)
        X = events(kind, rho, L, 7, 1); R = relation(X, 1); N = R.astype(np.float32) @ R.astype(np.float32)
        key = {tuple(np.round(p, 9)): i for i, p in enumerate(Xf)}; idx = np.array([key.get(tuple(np.round(p, 9)), -1) for p in X]); ok = idx >= 0
        rad = np.hypot(X[:, 0], X[:, 1]); far = np.abs(X[:, 0]) + np.abs(X[:, 1]) < L - 4
        out = {}
        for kk in (0, 1, 2):
            diff = np.zeros(len(X))
            Ld = R & (N > kk - 0.5) & (N < kk + 0.5); Lf = Rf & (Nf > kk - 0.5) & (Nf < kk + 0.5)
            for j in np.nonzero(ok & far)[0]:
                a = set(idx[np.nonzero(Ld[:, j])[0]]); b = set(np.nonzero(Lf[:, idx[j]])[0]); diff[j] = len(a ^ b)
            edges = [0, 1, 2, 3, 4, 6, 8, 10, 12]; dens = []; cum = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = ok & far & (rad >= lo) & (rad < hi); dens.append(diff[m].mean() if m.any() else np.nan)
                cum.append(diff[ok & far & (rad < hi)].sum())
            out[kk] = (dens, cum)
            print('Д2б. %s, ρ = %g, L = %g: интервалы с %d внутри — изменено на событие по радиусу %s; накоплено в круге радиуса %s: %s   %.0f с'
                  % ('кристалл' if kind == 'crystal' else 'посев', rho, L, kk, ' '.join('%g–%g:%.2f' % (a, b, d) for a, b, d in zip(edges[:-1], edges[1:], dens)),
                     ' '.join(str(e) for e in edges[1:]), ' '.join('%.0f' % c for c in cum), time.time() - T0), flush=True)
