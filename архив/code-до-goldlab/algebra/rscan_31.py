"""Ш-r: зависит ли физика тонкой стенки от коэффициента Вильсона r (журнал `track31-doc` §134). k = 4 оси, кристалл ρ* = 0.24: скан массы стенки M ∈ [0, 12r], нули низшей |λ|(M) и кратности групп у нуля при r = 0.5, 1, 2."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.optimize as so
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
from k7a_31 import groups
if __name__ == '__main__':
    T0 = time.time(); r0 = 1.7654; c, cp = numbers(-r0, r0, -r0, r0); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c); k = 4
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r0 * r0; I = I[ok]; w = (r0 * r0 - Q[ok]) ** 2; w = w / w.sum()
    H0, G, d = dense_dirac(c, I, w, k, 0.0); Hw, _, _ = dense_dirac(c, I, w, k, 1.0); W = Hw - H0          # W — член Вильсона при r = 1 (линеен по r)
    for rw in [float(x) for x in os.environ.get('RW', '0.5,1,2').split(',')]:
        f = lambda M: np.sort(np.abs(la.eigvalsh(H0 + rw * W - M * G)))
        grid = np.arange(float(os.environ.get('MLO', '0')) * rw, float(os.environ.get('MHI', '12')) * rw + 1e-9, 0.15 * rw); low = np.array([f(M)[0] for M in grid]); zs = []
        for i in range(1, len(grid) - 1):
            if low[i] < low[i - 1] and low[i] <= low[i + 1] and low[i] < 0.06:
                res = so.minimize_scalar(lambda M: f(M)[0], bounds=(grid[i - 1], grid[i + 1]), method='bounded', options={'xatol': 1e-5})
                g = groups(f(res.x)[:30], 2e-3); zs.append((res.x, g[0]))
        print('Ш-r. r = %.2f: нули массы стенки (M, |λ|×кратность): %s; M/r: %s   %.0f с' % (rw, '; '.join('%.4f: %.1e×%d' % (z, g[0], g[1]) for z, g in zs), ' '.join('%.3f' % (z / rw) for z, g in zs), time.time() - T0), flush=True)
