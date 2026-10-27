"""К7я: ямки окна и поколения (журнал `track31-doc` §156). Нули перекрытия живут в «карманах» наименьшей локальной массы Вильсона (W = 8.3 — 64 метки, W = 9.1 — 192 метки, §155).
Проверка: делятся ли 192 метки на три группы по 64 (по плоскостям) и сидит ли каждое поколение в своей; кто живёт на 64 метках W = 8.3. Для каждой метки ямки — плотность трёх видов
тройки и «прочих»; группировка по преобладающему виду; характеристика группы — средний квадрат тонкой координаты по плоскостям (y²_{2j} + y²_{2j+1})."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Hc = H0.tocsr(); g7d = G7[:d, :d].toarray()
Wl = np.array([np.real(np.trace(g7d @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 1)
yp = np.stack([Y[:, 2*j] ** 2 + Y[:, 2*j+1] ** 2 for j in range(3)], 1)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0:12.0,0.2:11.466,0:5.0').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); P = {j: np.zeros(n) for j in (0, 1, 2, -1)}
    for kk, (h0, g7, _) in blk.items():
        Hs = h0 - Mo * g7 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, U = la.eigh(Hs); Dv = np.eye(len(e)) + g7 @ ((U * np.sign(e)) @ U.conj().T)
        _, sv, Wh = la.svd(Dv); Z = Wh[sv < 1e-9].conj().T
        if Z.shape[1]: P[spec_j(kk)] += (np.abs(Bs[kk] @ Z) ** 2).reshape(n, d, -1).sum((1, 2))
    for j in P:
        if P[j].sum() > 0: P[j] = P[j] / P[j].sum()
    print('ρ = %.2f, M = %.3f:' % (rho, Mo), flush=True)
    for wv in (8.3, 9.1):
        lab = np.where(Wr == wv)[0]
        if len(lab) == 0: continue
        dens = np.stack([P[j][lab] for j in (0, 1, 2, -1)], 1)                                     # плотность на метку
        share = [P[j][lab].sum() for j in (0, 1, 2, -1)]
        print('  ямка W = %.1f (%d меток): доля каждого вида, живущая здесь — в0 %.2f, в1 %.2f, в2 %.2f, прочие %.2f' % (wv, len(lab), *share), flush=True)
        trip = dens[:, :3]; tot = trip.sum(1)
        if tot.max() > 0:
            dom = np.argmax(trip, 1); purity = trip.max(1) / np.maximum(tot, 1e-300)
            for j in range(3):
                g = (dom == j) & (tot > 1e-12)
                if g.any(): print('    метки, где преобладает вид %d: %d; чистота (доля этого вида на метке) %.2f; ⟨y²⟩ по плоскостям 0/1/2: %.2f / %.2f / %.2f'
                                  % (j, g.sum(), purity[g].mean(), *yp[lab[g]].mean(0)), flush=True)
        print('    ⟨y²⟩ по плоскостям у всей ямки: %.2f / %.2f / %.2f' % tuple(yp[lab].mean(0)), flush=True)
print('К7я-итог. готово   %.0f с' % (time.time() - T0))
