"""Знак части 15 между ободами соседних подкристаллов (идея «знак чередуется с шагом инфляции, тень отражается»): море всего кристалла, 10 ровный (a), 15 на ободе мира 245
(оболочка 1.146) и на ободе мира 13 (оболочка 0.382) с относительной фазой ψ между двумя кусками: Δ = a·(1 ⊗ U) + i·β·a·(P₁.₁₄₆ + e^{iψ}·P₀.₃₈₂) ⊗ UJ (общая фаза 15 к 10 — 90°, §248).
Если E(ψ = 180°) < E(0°), море хочет противоположный знак 15 на соседних ободах ⇒ узор Дж. — Я. (μ/s = 3, e/d = 1/3) по знаку. Машина — seaphase31 (Намбу по секторам).
Запуск из goldlab: PYTHONUTF8=1 python checks/seaphase2_31.py   [A=0.3 BETAS=1,2 PSIS=0,90,180]"""
import os, sys, time, numpy as np
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'seaphase31.py'), encoding='utf-8').read(); src = src[:src.index("sea = Sea(np.arange(n), 'весь кристалл')")]
os.environ['CHECK'] = '0'; g = {'__file__': os.path.join(_H, 'seaphase31.py'), '__name__': 'sp'}; exec(compile(src, 'seaphase31.py', 'exec'), g)
Sea, n, y2, U, UJ, A, ones, t0 = g['Sea'], g['n'], g['y2'], g['U'], g['UJ'], g['A'], g['ones'], g['t0']
P1 = (np.abs(y2 - 1.146) < 1e-3).astype(float); P2 = (np.abs(y2 - 0.382) < 1e-3).astype(float)
print('метки: обод 245 (1.146): %d, обод 13 (0.382): %d' % (int(P1.sum()), int(P2.sum())), flush=True)
sea = Sea(np.arange(n), 'весь кристалл'); D10 = sea.pair_blocks(ones, U); Da = sea.pair_blocks(P1, UJ); Db = sea.pair_blocks(P2, UJ)
BETAS = [float(x) for x in os.environ.get('BETAS', '1,2').split(',')]; PSIS = [float(x) for x in os.environ.get('PSIS', '0,90,180').split(',')]
for beta in BETAS:
    vals = []
    for psi in PSIS:
        D15 = [None if (x is None or y is None) else x + np.exp(1j * np.deg2rad(psi)) * y for x, y in zip(Da, Db)]
        vals.append(sea.energy(D10, D15, A, 1j * beta * A))
        print('β = %.1f, ψ = %g°: ΔE = %.5f   %.0f с' % (beta, psi, vals[-1], time.time() - t0), flush=True)
    print('β = %.1f: E(0°) − E(180°) = %+.5f (%.3f %% от |E|); %s' % (beta, vals[0] - vals[-1], 100 * (vals[0] - vals[-1]) / abs(vals[-1]), 'море предпочитает ПРОТИВОПОЛОЖНЫЙ знак на соседних ободах' if vals[-1] < vals[0] else 'море предпочитает ОДИНАКОВЫЙ знак'), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)
