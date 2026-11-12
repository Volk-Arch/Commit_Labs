#!/usr/bin/env python3
"""Проверка «хвостового» объяснения эффекта ∝ q² — БЕЗ квантовой механики.
Облако классических релятивистских частиц с тем же разбросом, что у пакета (|ψ|²: σ_x = 1.2/√2; импульсы σ_p = 1/(√2·1.2)),
в потенциале U = ±F|x − Xc| (поле заряда, V-образное) и U = ±F x (однородное). Меряем ⟨x⟩: нечётную и чётную по знаку силы части.
Механизм: при отталкивании хвост, перебравшийся за заряд, толкается В ДРУГУЮ сторону и тянет центр к заряду; при притяжении
перебравшийся хвост просто возвращается. Если облако даёт ту же чётную часть, что кристалл (−0.175 при t = 8), загадки нет."""
import numpy as np
rng = np.random.default_rng(0); N = 400000; m = 1.0
sx, sp = 1.2 / np.sqrt(2), 1 / (np.sqrt(2) * 1.2)
def run(force, x0=1.0, T=8.0, dt=0.005):
    x = x0 + sx * rng.standard_normal(N); p = sp * rng.standard_normal(N); out = {}
    for k in range(int(T / dt) + 1):
        tt = k * dt
        if abs(tt - round(tt)) < dt / 2 and round(tt) in (2, 4, 6, 8): out[round(tt)] = x.mean()
        p += force(x) * dt; x += p / np.sqrt(m * m + p * p) * dt
    return np.array([out[s] for s in (2, 4, 6, 8)])
E = 0.42; q = 0.1; F = q * E
for name, fV in (('поле заряда (V-образное, заряд в −3)', lambda s: (lambda x: s * F * np.sign(x + 3.0))),
                 ('однородное поле', lambda s: (lambda x: s * F * np.ones_like(x)))):
    base = run(lambda x: 0 * x); rep = run(fV(+1)) - base; att = run(fV(-1)) - base
    print(f'{name}: нечётная ' + ' '.join(f'{v:+.3f}' for v in (rep - att) / 2) + ';  чётная ' + ' '.join(f'{v:+.3f}' for v in (rep + att) / 2))
print('кристалл (поле заряда):   нечётная +0.213 +0.277 +0.604 +1.180;  чётная +0.036 -0.017 +0.017 -0.175')
print('кристалл (однородное, центр): нечётная +0.134 +0.282 +0.425 +0.876;  чётная 0')
