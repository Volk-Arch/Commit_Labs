"""Перенос levels31 (водород, сходимость по плотности) на кристалл — блок G (§648).
Решёточный оригинал (архив 86be9ac~1, scripts/levels31.py): атом на кубической решётке счёта, 1s → Ридберг как ā² при росте a₀/ā.
Кристалл-версия: тот же тест на срезе из порядка (world.slice.slice_build): моды — из оператора «общее будущее», k(λ) — по символу,
расстояние до ядра — из порядка; поле — юкава-счёт ΛJ₁(Λτ̂)/τ̂ (как slice3/atom31s). Эталон — Солпитер 3D с ТЕМ ЖЕ полем и стенкой
(physics/reference.salpeter_3d) и решётка счёта (physics/lattice_qm.hydrogen, тот же архивный прибор levels31).
Сходимость: кристалл 1s → эталон при росте a₀/ā (мельче шаг относительно атома). Запуск: python levels_crystal31.py [RHOS=1,2,4]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build
from goldlab.physics.reference import salpeter_3d
from goldlab.physics.lattice_qm import hydrogen as lat_hydrogen

T0 = time.time()
h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = float(os.environ.get('TS', '3'))
alpha = float(os.environ.get('AL', '0.5')); lamg = float(os.environ.get('LAMG', '0.5'))
a0s = [float(v) for v in os.environ.get('A0S', '1.25,2,3').split(',')]   # a₀/ā — как levels31 (атом в шагах решётки/среза)
rhos = [float(v) for v in os.environ.get('RHOS', '1,2').split(',')]      # ρ=4 — сборка мира O(n²) десятки минут; тренд виден на 1,2
print('перенос levels31 → кристалл: водород 1s, сходимость по плотности (α=%g, Λ·зерно=%g, срез R=%g, T=%g)' % (alpha, lamg, R, T), flush=True)
for rho in rhos:
    g = rho ** -0.25; lam = lamg / g
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'levels_crystal31_rho%g.npz' % rho)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    S = slice_build(rho, h, R, T, cache=cache)
    V = S['V']; kk = S['kk']; inb = kk <= S['Kres']; V = V[:, inb]; kk = kk[inb]
    Dord = S['Dord']; ic = S['ic']; rhA = S['rhA']; nA = S['nA']
    sig = Dord[:, ic]; far = ~np.isfinite(sig); sig = np.where(far, np.nanmax(np.where(far, np.nan, sig)), sig)
    Rw = R - 1.0; WW = 5.0; wall = np.where(rhA > Rw, WW, 0.0)
    print('ρ=%g: срез %d событий, мод в полосе K≤%.2f: %d; шаг ā=%.3f   %.0f с' % (rho, nA, S['Kres'], inb.sum(), g, time.time() - T0), flush=True)
    for a0 in a0s:
        m = 1.0 / (alpha * a0); Ry = m * alpha * alpha / 2
        E = np.sqrt(kk ** 2 + m * m)
        U = -alpha * (1 - np.exp(-lam * sig)) / np.maximum(sig, 1e-9); U[sig < 1e-9] = -alpha * lam
        Hb = V.T @ (np.diag(U + wall) @ V) + np.diag(E)
        ev = np.linalg.eigvalsh(Hb); e1 = ev[0] - m
        e3, _, _ = salpeter_3d(m, alpha, lam, Rw, WW); es1 = e3[0] - m
        Ng = int(round(24 * a0)); el = lat_hydrogen(Ng, m, alpha, k=4)[0]   # решётка счёта: p²/2m−κG, собственное = энергия связи (без m)
        print('   a₀/ā=%4.2f (ā=%.3f): кристалл E−m %.4f | Солпитер (то же юкава-поле) %.4f | кристалл/Солпитер %.3f | решётка счёта (кулон) %.4f   %.0f с'
              % (a0, g, e1, es1, e1 / es1, el, time.time() - T0), flush=True)
print('перенос levels31: готово', flush=True)