"""Независимая проверка (26 окт., разбор): страты связей 4D-кристалла по Q(Δ) ∈ Z[τ] и сдвиг класса L(Δ) ∈ F₄ на каждой страте. Запуск: python checks/arith_links31.py RHO H (из папки goldlab)."""
"""Probe A2: F4 class shift L(Δ) per link stratum Q(Δ) ∈ Z[τ] (exact), bigger worlds."""
import sys, time, math, numpy as np
sys.path.insert(0, '.')
from goldlab.core import TAU, TAU_, S5, ST, crystal, r_for_density
from goldlab.causal import links_sparse
T0 = time.time()
rho = float(sys.argv[1]); H = float(sys.argv[2])
r = r_for_density(rho, 4); hh = H / 2
X = crystal([(-hh, hh)] * 4, r); X = X[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= hh]
n = len(X); print('rho=%g H=%g r=%.4f events %d  %.0fs' % (rho, H, r, n, time.time() - T0), flush=True)
def ab_of(v, rmax):
    out = np.empty((len(v), 2), int)
    for i, x in enumerate(v):
        for b in range(int(math.floor((x - rmax) / S5)) - 1, int(math.ceil((x + rmax) / S5)) + 2):
            a = int(round(x - b * TAU))
            if abs(a + b * TAU - x) < 1e-6 and abs(a + b * TAU_) <= rmax + 1e-6: out[i] = (a, b); break
        else: raise RuntimeError(x)
    return out
AB = [ab_of(X[:, 0] / ST, r / math.sqrt(-TAU_) + 1e-9)] + [ab_of(X[:, k], r + 1e-9) for k in range(1, 4)]
def ztm(u, v): a, b = u; c, d = v; return (a * c + b * d, a * d + b * c + b * d)
def f4(ab): return (ab[0] % 2, ab[1] % 2)
def f4_add(u, v): return ((u[0] + v[0]) % 2, (u[1] + v[1]) % 2)
def f4_mul(u, v): p, q = u; s, t = v; return ((p * s + q * t) % 2, (p * t + q * s + q * t) % 2)
Lx = f4_mul((np.ones(n, int), np.ones(n, int)), f4((AB[0][:, 0], AB[0][:, 1])))
for k in (1, 2, 3): Lx = f4_add(Lx, f4((AB[k][:, 0], AB[k][:, 1])))
code = Lx[0] + 2 * Lx[1]; names = {0: '0', 1: '1', 2: 'τ', 3: 'τ²'}
cnt = np.bincount(code, minlength=4); print('class populations: ' + ', '.join('%s: %.3f' % (names[k], cnt[k] / n) for k in range(4)))
# inner events only (to reduce boundary bias): |t|+|x| <= hh - 1.5
inner = np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= hh - 1.5
cnt = np.bincount(code[inner], minlength=4); print('class populations (inner %d): ' % inner.sum() + ', '.join('%s: %.3f' % (names[k], cnt[k] / inner.sum()) for k in range(4)))
I, J = links_sparse(X, rho); m = inner[I] & inner[J]; I, J = I[m], J[m]
print('links (both ends inner) %d (%.1f per inner event)  %.0fs' % (len(I), len(I) / inner.sum(), time.time() - T0), flush=True)
dL = f4_add((Lx[0][J], Lx[1][J]), (Lx[0][I], Lx[1][I])); dcode = dL[0] + 2 * dL[1]
# exact Q(Δ) in Z[τ]
dAB = [(AB[k][J] - AB[k][I]) for k in range(4)]
Qd = ztm((np.zeros(len(I), int), np.ones(len(I), int)), ztm((dAB[0][:, 0], dAB[0][:, 1]), (dAB[0][:, 0], dAB[0][:, 1])))
for k in (1, 2, 3):
    s = ztm((dAB[k][:, 0], dAB[k][:, 1]), (dAB[k][:, 0], dAB[k][:, 1])); Qd = (Qd[0] - s[0], Qd[1] - s[1])
Qv = Qd[0] + Qd[1] * TAU
from collections import Counter
strata = Counter(zip(Qd[0].tolist(), Qd[1].tolist()))
print('link strata Q(Δ) = a + bτ (value; count; L(Δ)):')
for (a, b), c_ in sorted(strata.items(), key=lambda kv: kv[0][0] + kv[0][1] * TAU):
    m_ = (Qd[0] == a) & (Qd[1] == b); cl = np.bincount(dcode[m_], minlength=4)
    # express as power of τ if unit
    v = a + b * TAU; k = round(math.log(v) / math.log(TAU)); unit = abs(TAU ** k - v) < 1e-9
    print('  Q = %3d %+3dτ = %.4f %s: %5d links; L(Δ) = %s' % (a, b, v, ('= τ^%d' % k) if unit else '      ', c_, ' '.join('%s:%.2f' % (names[q], cl[q] / c_) for q in range(4) if cl[q])))
print('done %.0fs' % (time.time() - T0))
