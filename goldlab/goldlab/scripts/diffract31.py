"""ДИФРАКЦИЯ ОКНА (§607, §694–695): огибающая = |Фурье окна-шара тени|², счёт по ТЕНЯМ (шар тени = апертура,
без обрезки box; тени равномерны в шаре). Единый радиальный счёт F(q)=⟨Γ(d/2)(2/(qs))^{d/2−1}J_{d/2−1}(qs)⟩
по теневым событиям (точное изотропное угловое среднее, без сэмплирования направлений).
1) САМОПОДОБИЕ высот: F_r(q) = F_{r/τ}(qτ) (огибающая зависит от r·q). 2) НУЛИ d>1: F(q)=0 при q·r=j_{d/2,1}
(сферические нули Бесселя → окно шар; куб дал бы sinc-решётку q_i). Запуск: python diffract31.py."""
import os, sys, math, time
import numpy as np
from scipy.special import jn_zeros, jv, gamma
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.core import crystal, r_for_density, TAU
T0 = time.time()
BOX = {2: [(0, 30), (-15, 15)], 4: [(0, 30)] + [(-15, 15)] * 3,
       6: [(0, 10)] + [(-4.5, 4.5)] * 5, 10: [(0, 6)] + [(-2.6, 2.6)] * 9}
def shadows(d, r):
    _, S = crystal(BOX[d], r, shadow=True); return S
def env_rad(S, d, q):
    s = np.linalg.norm(S, axis=1); nu = d / 2 - 1; x = q * s
    return float(np.where(x > 1e-9, gamma(d / 2) * (2 / np.maximum(x, 1e-9)) ** nu * jv(nu, x), 1.0).mean())
# --- 1. самоподобие высот (d=4): F_r(q) против F_{r/τ}(qτ) ---
r1 = r_for_density(1.0, 4); r2 = r1 / TAU
S1 = shadows(4, r1); S2 = shadows(4, r2)
print('самоподобие высот (d=4, r=%.4f→%.4f, N1=%d N2=%d, N1/N2=%.3f≈τ⁴=%.3f):' % (r1, r2, len(S1), len(S2), len(S1) / len(S2), TAU ** 4), flush=True)
for q in (0.5, 1.0, 1.5):
    h1 = env_rad(S1, 4, q); h2 = env_rad(S2, 4, q * TAU)
    print('  q=%.2f: F_r=%.4f F_{r/τ}(qτ)=%.4f | h2/h1=%.4f   %.0f с' % (q, h1, h2, h2 / h1, time.time() - T0), flush=True)
del S1, S2
# --- 2. нули d>1: F(q)=0 при q·r=j_{d/2,1} (интерполяция пересечения) ---
print('нули d>1 (сферические нули Бесселя j_{d/2,1}/r; различитель куб/шар):', flush=True)
for d in (2, 4, 6, 10):
    r = r_for_density(1.0, d); S = shadows(d, r); N = len(S)
    q1 = jn_zeros(d // 2, 1)[0] / r; qs = np.linspace(0.9 * q1, 1.1 * q1, 21)
    F = np.array([env_rad(S, d, q) for q in qs])
    k = np.nonzero(np.sign(F[:-1]) != np.sign(F[1:]))[0]
    qz = qs[k[0]] - F[k[0]] * (qs[k[0] + 1] - qs[k[0]]) / (F[k[0] + 1] - F[k[0]]) if len(k) else qs[int(np.argmin(np.abs(F)))]
    print('  d=%2d N=%7d: нуль предсказ j_%d,1/r=%.5f | счёт q=%.5f | отн %.4f   %.0f с'
          % (d, N, d // 2, q1, qz, qz / q1, time.time() - T0), flush=True)
    del S
print('дифракция окна: готово', flush=True)
