"""Д2з: наведённая G из конического дефекта на полностью дискретном 4D (евклидовом) регуляторе (журнал `track31-doc` §127).
Конус из k четвертей в плоскости (x, y) (квадратная решётка, вершина в центре клетки — без контактного члена), две плоские оси (z, τ) — тоже решётка: свободная энергия скаляра
F_k = ½ ∫d²p/(2π)² Σ_i ln(μ_i + p̂² + m²), μ_i — спектр двумерного оператора конуса. Действие дефекта на единицу площади ΔF(k) = F_k − (k/4)F_4; Эйнштейн — Гильберт (евклидов):
S = −δ·A/(8πG) ⇒ 1/(8πG_нав) = −ΔF/δ. Линейная часть — полуразность дефицита и избытка (δ = ±π/2). Сравнение — с запутанностью гамильтоновой решётки (§92): 1/G = 4s, s = 0.0242."""
import os, sys, math, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cone31 import points, geometry, cone

def spectrum(P, W, A, inner, k):
    K, M, _ = cone(P, W, A, k, inner); s = 1 / np.sqrt(M); return la.eigvalsh(s[:, None] * K * s[None, :])

if __name__ == '__main__':
    T0 = time.time(); m = float(os.environ.get('MASS', '0.1')); Np = int(os.environ.get('NP', '48'))
    p = 2 * np.pi * (np.arange(Np) + 0.5) / Np; ph = (4 * np.sin(p / 2) ** 2)[:, None] + (4 * np.sin(p / 2) ** 2)[None, :]; lam = np.sort(ph.ravel())
    def F(mu):
        return 0.5 * np.mean(np.log(mu[:, None] + lam[None, :] + m * m).sum(0))
    res = []
    for R in [float(x) for x in os.environ.get('RS', '8,12,16').split(',')]:
        P = points(os.environ.get('KIND', 'square_c'), R + 3); W, A = geometry(P); inner = np.hypot(P[:, 0], P[:, 1]) <= R
        F4 = F(spectrum(P, W, A, inner, 4)); dF = {k: F(spectrum(P, W, A, inner, k)) - k / 4 * F4 for k in (3, 5, 8)}
        lin = -(dF[3] - dF[5]) / (2 * (math.pi / 2)); Ginv = 8 * math.pi * lin
        res.append((R, dF, Ginv))
        print('Д2з. R = %g (событий в сечении %d), m = %.2f, поперечная сетка %d²: ΔF(k = 3 / 5 / 8) = %+.5f / %+.5f / %+.5f на единицу площади; 1/(8πG) = −ΔF/δ (линейная часть) = %.5f ⇒ 1/G = %.4f; '
              'запутанность (§92): 4s = 0.0968 ⇒ отношение %.2f   %.0f с'
              % (R, int(inner.sum()), m, Np, dF[3], dF[5], dF[8], lin, Ginv, Ginv / 0.0968, time.time() - T0), flush=True)
    print('Д2з-итог. Полностью дискретный 4D-регулятор (евклидова решётка, вершина вне узла): 1/G_нав = %.4f на скаляр против 4s = 0.0968 из запутанности (отношение %.2f); '
          'двойной конус ΔF(8) = %.4f — евклидова энтропия Реньи-2 на площадь' % (res[-1][2], res[-1][2] / 0.0968, res[-1][1][8]), flush=True)
