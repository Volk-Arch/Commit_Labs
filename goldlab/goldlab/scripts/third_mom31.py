"""ТРЕТИЙ ЗАКОН ИМПУЛЬСОМ ПО МОДАМ (журнал track31-doc §589; к §525, §534). Тот же пролёт, что pairflight31 (лёгкая m = 1 из (−5, 1.5, 0) с импульсом 0.6 мимо тяжёлой m = 30 в центре,
α = 0.8, вся полоса разрешения среза), но отдача читается не по сдвигам мест, а прибором импульса: p_j = (i/2)[h², y_j] в полосе мод (h² = k² + m²).
Δp — разность «с взаимодействием» и «без»: третий закон ⟺ Δp₂ = −Δp₁. Запуск: python third_mom31.py; окружение WORLD (мир31 или мир31_h16_R13 — больший срез, строится при первом обращении), X1 (начало лёгкой по x)."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from goldlab.world.lab import Lab31

def run(ts=(0, 4, 8, 12, 16), a=0.8, K=None):
    L = Lab31(world=os.environ.get('WORLD', 'мир31')); K = float(L.W['Kres']) if K is None else K; ts = np.array(ts, float); x1, k1, x2 = (float(os.environ.get('X1', -5.0)), 1.5, 0.0), (0.6, 0.0, 0.0), (0.0, 0.0, 0.0)
    r1, p1 = L.pair_evolve(1.0, 30.0, a, x1, k1, x2, (0, 0, 0), ts, Kmax=K, mom=True); r0, p0 = L.pair_evolve(1.0, 30.0, 0.0, x1, k1, x2, (0, 0, 0), ts, Kmax=K, mom=True)
    dp = p1 - p0                                                                     # (T × частица × ось)
    return ts, dp, p1, p0, r1, r0

if __name__ == '__main__':
    t0 = time.time(); ts, dp, p1, p0, r1, r0 = run()
    for i, t in enumerate(ts):
        d1, d2 = dp[i, 0], dp[i, 1]
        print('t = %4.1f: Δp лёгкой (%+.4f %+.4f %+.4f), Δp тяжёлой (%+.4f %+.4f %+.4f); Δp₂y/(−Δp₁y) = %s; Δp₂x/(−Δp₁x) = %s; |Δp₁ + Δp₂| / |Δp₁| = %s' % (
            t, *d1, *d2, '%.3f' % (d2[1] / -d1[1]) if abs(d1[1]) > 1e-6 else '—', '%.3f' % (d2[0] / -d1[0]) if abs(d1[0]) > 1e-6 else '—',
            '%.3f' % (np.linalg.norm(d1 + d2) / np.linalg.norm(d1)) if np.linalg.norm(d1) > 1e-6 else '—'), flush=True)
    print('свободные: p лёгкой', np.round(p0[:, 0], 4).tolist(), 'p тяжёлой', np.round(p0[:, 1], 4).tolist())
    print('%.0f с' % (time.time() - t0))
