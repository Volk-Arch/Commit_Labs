"""К7г: энергия вакуума тонких фермионов как функция массы стенки (журнал `track31-doc` §134). Если масса стенки — поле (модуль), мир сидит в минимуме E(M) = −½Σ|λ_i(M)| (море Дирака);
сравниваем положение минимумов с нуль-точками (M₁* — одно поколение, M₂* — тройка на 4 осях). k = 4, кристалл ρ* = 0.24, Вильсон r = 1."""
import os, sys, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
if __name__ == '__main__':
    T0 = time.time(); r0 = 1.7654; c, cp = numbers(-r0, r0, -r0, r0); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c); k = int(os.environ.get('K', '4'))
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r0 * r0; I = I[ok]; w = (r0 * r0 - Q[ok]) ** 2; w = w / w.sum()
    H0, G, d = dense_dirac(c, I, w, k, 1.0)
    Ms = np.arange(0.0, float(os.environ.get('MMAX', '14')) + 1e-9, float(os.environ.get('DM', '0.25'))); E = []
    for M in Ms:
        a = np.abs(la.eigvalsh(H0 - M * G)); E.append((-0.5 * a.sum(), np.sort(a)[0]))
    E = np.array(E); e = E[:, 0] - E[0, 0]
    mins = [i for i in range(1, len(Ms) - 1) if e[i] < e[i - 1] and e[i] < e[i + 1]]; maxs = [i for i in range(1, len(Ms) - 1) if e[i] > e[i - 1] and e[i] > e[i + 1]]
    print('К7г. k = %d: E(M) − E(0) (на моду) по сетке: %s' % (k, ' '.join('%.2f:%.4f' % (M, x / len(I) / d) for M, x in zip(Ms, e))), flush=True)
    print('К7г. минимумы E(M): %s; максимумы: %s; низшая |λ| в них: %s   %.0f с' % (', '.join('%.2f' % Ms[i] for i in mins), ', '.join('%.2f' % Ms[i] for i in maxs), ', '.join('%.3f' % E[i, 1] for i in mins), time.time() - T0), flush=True)
