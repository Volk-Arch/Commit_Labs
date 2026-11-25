#!/usr/bin/env python3
"""ВОДОРОД (s-уровни) — финальный прогон: связь «уголок + вставка», ромб 56, источники по форме 1s и 2s.
u_1s ∝ r e^{−r/a₀}, u_2s ∝ r(1 − r/2a₀)e^{−r/2a₀}, a₀ = 1/(mα); нечётное продолжение на x < 0."""
import os, sys, math, numpy as np
os.environ['LW'] = '56'
import hydro_corner as HC
from corner import respond
t, x, X, m, rho, ts = HC.t, HC.x, HC.X, HC.m, HC.rho, HC.ts
al = 0.45; a0 = 1 / (m * al)
print(f'ромб 56: событий {HC.n}; α = {al}, a₀ = {a0:.2f}'); sys.stdout.flush()
srcs = {'1s': lambda s: s * np.exp(-np.abs(s) / a0), '2s': lambda s: s * (1 - np.abs(s) / (2 * a0)) * np.exp(-np.abs(s) / (2 * a0))}
for a in (0.1, 0.03):
    P_ = lambda s, a=a: -al * np.arcsinh(s / a); dU = lambda s, a=a: al * s / (s * s + a * a) ** 1.5
    kg = HC.kg_odd(al, a)
    for name, g in srcs.items():
        f = np.where(np.abs(t - ts) < 0.45, g(x), 0)
        Pw, T = HC.spectrum(respond(X, P_, dU, m, rho, f), g)
        print(f'a = {a}, источник {name}: окно {T:.0f} (разрешение {2 * math.pi / T:.3f}); пики E: ' + ' '.join(f'{e:.4f}({h:.2f})' for e, h in HC.peaks(Pw, 0.03)) + '   | КГ: ' + ' '.join(f'{e:.4f}' for e in kg[:3]))
        sys.stdout.flush()
dl = 0.5 - math.sqrt(0.25 - al ** 2)
print('Зоммерфельд (чистый 1/r): ' + ' '.join(f'{m / math.sqrt(1 + al ** 2 / (k - dl) ** 2):.4f}' for k in (1, 2, 3)) + ';  Бор: ' + ' '.join(f'{1 - al ** 2 / (2 * k * k):.4f}' for k in (1, 2, 3)))
