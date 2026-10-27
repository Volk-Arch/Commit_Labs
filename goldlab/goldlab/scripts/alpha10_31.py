"""Д1-связь-башня: связь на шаге, наведённая той же башней 10D-фермиона, что и G (журнал `track31-doc` §147). Безразмерное число — без линеек.
1/g² = Σ_Вейль T_k·π_D(μ_k)/2, средний индекс на вейлевское состояние полного поколения T = 2/16 (SU(4) и SU(2)_L одинаково — 16 = (4,2,1) + (4̄,1,2)) ⇒
α⁻¹ = (π/2)·Σ_пар π_D(μ_эфф); π_D(μ) — наведённая жёсткость единичного заряда для дираковского фермиона Вильсона (`vp4_31`; ниже μ = 0.4 — непрерывный логарифм);
лёгкие моды бегут ниже шага — у них μ_эфф = max(μ, μ_R), μ_R = 1 (масштаб шага; печать и для 0.5). Метрология — оба варианта §145: (U) один шаг слоя a = 0.849 для всех меток;
(W) шаг слоя метки a_ℓ = a·(w_max/w_ℓ)^{1/4}, вклад моды — Σ_ℓ p_kℓ π_D(m_k a_ℓ). Для сравнения — G из того же варианта (§144–145) и опыт α₄⁻¹ = 44.8 на шаге."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
T0 = time.time()
ms_, ps_ = np.load(os.path.join(_D, '..', '..', 'work', 'vp4_pd.npy'))
MV = np.array([0.4, 0.5, 0.8, 1, 1.5, 2, 3, 4, 6, 10]); PV = np.array([0.01510, 0.01141, 0.00683, 0.00495, 0.00259, 0.00154, 0.00067, 0.00035, 0.00012, 0.00003])
def piD(mu):
    mu = np.asarray(mu, float)
    lo = PV[0] + np.log(MV[0] / np.maximum(mu, 1e-9)) / (6 * math.pi ** 2)
    hi = np.exp(np.interp(np.minimum(mu, 10), MV, np.log(PV))) * np.where(mu > 10, (10 / np.maximum(mu, 1e-9)) ** 2, 1)
    return np.where(mu < MV[0], lo, hi)
from k10_31 import thin_set
r, c, cp, I, w = thin_set(0.24); n = len(I); AB = 0.178; a_c = AB * (w.sum() / w.max()) ** 0.25; al = a_c * (w.max() / w) ** 0.25
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
for M in [float(x) for x in os.environ.get('MS', '4.7653,11.7195').split(',')]:
    res = {}
    for muR in (1.0, 0.5):
        sU = 0.0; sW = 0.0
        for kk, (h0, g7, vp) in blk.items():
            Hs = h0 - M * g7 - eb * vp; e, Us = la.eigh((Hs + Hs.conj().T) / 2); Bk = Bs[kk]; lam = np.abs(e)
            sU += 0.5 * piD(np.maximum(lam * a_c, muR)).sum()
            for c0 in range(0, Us.shape[1], 128):
                V = Bk @ Us[:, c0:c0 + 128]; pv = (np.abs(V) ** 2).reshape(n, d, -1).sum(1)
                sW += 0.5 * (pv * piD(np.maximum(lam[None, c0:c0 + 128] * al[:, None], muR))).sum()
        res[muR] = (math.pi / 2 * sU, math.pi / 2 * sW)
        print('M = %.4f, μ_R = %.1f: α⁻¹ на шаге (U — один шаг слоя) = %.1f; (W — плотность по меткам) = %.1f   (опыт 44.8)   %.0f с' % (M, muR, res[muR][0], res[muR][1], time.time() - T0), flush=True)
print('Д1-связь-башня-итог. готово')
