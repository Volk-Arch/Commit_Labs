"""Д1-шаг: наведённая G с полной тонкой башней — шаг кристалла в длинах Планка без выбора «какие моды считать» (журнал `track31-doc` §144).
Поле на (4D-решётка с шагом ā₄) × (тонкий граф кристалла): каждая тонкая мода массы m_k — 4D-поле массы m_k; 1/G = Σ_k c(m_k·ā₄)/ā₄², c(μ) — наведённая жёсткость одного 4D-поля
массы μ (конус из четвертей, §127). Тонкие массы: тонкий лапласиан K φ = m² W φ (5917 мод). Шаг 4D-решётки для башни — шаг слоя a = 4.77·ā₄ = 0.849 (на шаге всех событий ā₄
тонкие метки уже учтены как точки: башня на ā₄ — двойной счёт; при A4 = 0.178 печатается этот двойной счёт для сравнения). Итог: a/ℓ_P = √Σ, ā₄/ℓ_P = √Σ / 4.77 (Калуца — Клейн 4.43)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set, thin_laplacian
from cone31 import points, geometry, cone
T0 = time.time(); A4 = float(os.environ.get('A4', '0.849')); R = float(os.environ.get('R', '12')); Np = int(os.environ.get('NP', '48'))
# ---- c(μ) скаляра на решётке (конус) ----
P = points('square_c', R + 3); W, A = geometry(P); inner = np.hypot(P[:, 0], P[:, 1]) <= R
def spec(k):
    K, M, _ = cone(P, W, A, k, inner); s = 1 / np.sqrt(M); return la.eigvalsh(s[:, None] * K * s[None, :])
mu = {k: spec(k) for k in (3, 4, 5)}
p = 2 * np.pi * (np.arange(Np) + 0.5) / Np; lam = ((4 * np.sin(p / 2) ** 2)[:, None] + (4 * np.sin(p / 2) ** 2)[None, :]).ravel()
def Fk(k, m2): return 0.5 * np.mean(np.log(mu[k][:, None] + lam[None, :] + m2).sum(0))
def c_scalar(m):
    m2 = m * m; F4 = Fk(4, m2); d3 = Fk(3, m2) - 0.75 * F4; d5 = Fk(5, m2) - 1.25 * F4
    return 8 * math.pi * (-(d3 - d5) / (2 * (math.pi / 2)))
mg = np.concatenate([np.linspace(0, 1, 21), np.linspace(1.1, 4, 30), [5, 6, 8, 12]]); cg = np.array([c_scalar(x) for x in mg])
print('c(μ) скаляра (конус R = %g, сетка %d²): μ = 0 / 0.25 / 0.5 / 1 / 2 / 4: %s   %.0f с' % (R, Np, ' / '.join('%.4f' % np.interp(x, mg, cg) for x in (0, 0.25, 0.5, 1, 2, 4)), time.time() - T0), flush=True)
# ---- тонкая башня скаляра ----
r, c, cp, I, w = thin_set(0.24); K, Wd = thin_laplacian(c, I, w); wd = Wd.diagonal(); Kn = (K.toarray() / np.sqrt(wd)[:, None]) / np.sqrt(wd)[None, :]
m_th = np.sqrt(np.clip(la.eigvalsh(Kn), 0, None)); muk = m_th * A4
cs = np.interp(muk, mg, cg, right=0.0); tot_s = cs.sum()
print('тонкий лапласиан: %d мод; первая масса %.3f (ед. мира⁻¹) ⇒ μ = %.3f; мод с μ < 1: %d, < 2: %d; Σ c(μ_k) = %.3f = %.1f × c(0)   %.0f с'
      % (len(m_th), m_th[1], m_th[1] * A4, int((muk < 1).sum()), int((muk < 2).sum()), tot_s, tot_s / cg[0], time.time() - T0), flush=True)
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'ind10_cg.npy'), np.vstack([mg, cg]))
print('Д1-шаг-скаляр. один 10D-скаляр с тонкой башней (шаг решётки %.3f): Σ c = %.3f (нулевая мода — %.4f) ⇒ шаг/ℓ_P = %.2f; в шагах всех событий ā₄/ℓ_P = %.2f (Калуца — Клейн для всего состава — 4.43)' % (A4, tot_s, cg[0], math.sqrt(tot_s), math.sqrt(tot_s) * 0.178 / A4))
