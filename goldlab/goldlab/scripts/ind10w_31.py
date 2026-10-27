"""Д1-шаг-метрология: тонкая башня с настоящей плотностью событий по меткам (журнал `track31-doc` §145).
Метка ℓ тонкого окна — свой 4D-слой событий с плотностью ∝ весу окна w_ℓ = (r² − Q_ℓ)² (Σw/max w = 520 = N меток на ячейку слоя — проверено); шаг слоя метки a_ℓ = a·(w_max/w_ℓ)^{1/4},
a = ā₄·520^{1/4} = 0.849 (центральная метка), ā₄ = 0.178. Тонкая мода k (нормировка с мерой W: p_kℓ = w_ℓ|ψ_k(ℓ)|², Σ_ℓ p = 1) — 4D-поле массы m_k, живущее на смеси слоёв:
вклад в жёсткость Σ_ℓ p_kℓ·c(m_k·a_ℓ)/a_ℓ². Итог ā₄/ℓ_P = √(Σ_k Σ_ℓ p_kℓ c(m_k a_ℓ)(ā₄/a_ℓ)²). Скаляр — тонкий лапласиан; фермион — тонкий Дирак по 64 секторам (MS — массы стенки)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
T0 = time.time(); AB = 0.178
MF = np.array([0.05, 0.5, 1, 1.5, 2, 3, 4, 6, 10]); CF = np.array([0.362, 0.2353, 0.1492, 0.1019, 0.0733, 0.0422, 0.0267, 0.0128, 0.0044])
def cfun(mu): return np.where(mu <= 10, np.exp(np.interp(mu, MF, np.log(CF))), CF[-1] * (10 / np.maximum(mu, 1e-9)) ** 2)
mg, cg = np.load(os.path.join(_D, '..', '..', 'work', 'ind10_cg.npy'))
def cscal(mu): return np.interp(mu, mg, cg, right=0.0)
from k10_31 import thin_set, thin_laplacian
r, c, cp, I, w = thin_set(0.24); n = len(I); a_c = AB * (w.sum() / w.max()) ** 0.25; al = a_c * (w.max() / w) ** 0.25
print('меток %d; Σw/max w = %.1f; шаг слоя центральной метки a = %.3f; шаги слоёв меток: %.3f … %.3f (взвешенно по w: %.3f)' % (n, w.sum() / w.max(), a_c, al.min(), al.max(), (w * al).sum() / w.sum()), flush=True)
# скаляр
K, Wd = thin_laplacian(c, I, w); wd = Wd.diagonal(); Kn = (K.toarray() / np.sqrt(wd)[:, None]) / np.sqrt(wd)[None, :]
ev, U = la.eigh(Kn); m_th = np.sqrt(np.clip(ev, 0, None)); P = np.abs(U) ** 2                          # U — в базисе √w ψ: |U|² = p_kℓ
S = (P * cscal(m_th[None, :] * al[:, None]) * (AB / al[:, None]) ** 2).sum()
print('скаляр: Σ = %.3f ⇒ ā₄/ℓ_P = %.3f на 10D-скаляр   %.0f с' % (S, math.sqrt(S), time.time() - T0), flush=True)
# фермион
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
d8 = d
for M in [float(x) for x in os.environ.get('MS', '4.7653').split(',')]:
    tot = 0.0; nmodes = 0
    for kk, (h0, g7, vp) in blk.items():
        Hs = h0 - M * g7 - eb * vp; e, Us = la.eigh((Hs + Hs.conj().T) / 2); Bk = Bs[kk]
        for c0 in range(0, Us.shape[1], 128):
            V = Bk @ Us[:, c0:c0 + 128]; pv = (np.abs(V) ** 2).reshape(n, d8, -1).sum(1)          # вероятность по меткам (оператор эрмитизован мерой: базис уже √w-нормирован)
            lam = np.abs(e[c0:c0 + 128])
            tot += 0.5 * (pv * cfun(lam[None, :] * al[:, None]) * (AB / al[:, None]) ** 2).sum(); nmodes += len(lam)
    print('фермион, масса стенки M = %.4f: состояний %d (дираковских мод %d); Σ = %.2f ⇒ ā₄/ℓ_P = %.3f (Калуца — Клейн 4.43; ℓ_P/ℓ_P,КК = %.3f)   %.0f с'
          % (M, nmodes, nmodes // 2, tot, math.sqrt(tot), 4.43 / math.sqrt(tot), time.time() - T0), flush=True)
print('Д1-метрология-итог. готово')
