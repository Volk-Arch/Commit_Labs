"""Перенос levels31 (водород, сходимость по плотности) на кристалл — блок G (§648, переведён на резольвенту §663).
Решёточный оригинал (архив 86be9ac~1, scripts/levels31.py): атом на кубической решётке счёта, 1s → Ридберг как ā² при росте a₀/ā.
Кристалл-версия: тот же тест на срезе из порядка (world.slice.slice_build): моды — из оператора «общее будущее», k(λ) — по символу;
поле — РЕЗОЛЬВЕНТА лапласиана порядка K⁻² (моды/k из Q, БЕЗ расстояния и без 1/r руками, §660–662); эталон — ШАР НЕЙМАНА
(gC_ref, срез = шар R, конечные поправки), кинетика в той же полосе K≤Kres (геометрия согласована). Решётка счёта (lattice_qm.hydrogen,
кулон) — вторичное сравнение (архивный прибор levels31). Сходимость: кристалл 1s → эталон при росте a₀/ā (мельче шаг относительно атома);
недобор при малом a₀ — разрешение кинетики полосы K, не поле. Запуск: python levels_crystal31.py [RHOS=1,2,4]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build
from goldlab.instruments.slice import gC_ref
from goldlab.physics.reference import grid_xyz, grid_levels
from goldlab.physics.lattice_qm import hydrogen as lat_hydrogen

T0 = time.time()
h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = float(os.environ.get('TS', '3'))
alpha = float(os.environ.get('AL', '0.5'))
a0s = [float(v) for v in os.environ.get('A0S', '1.25,2,3').split(',')]   # a₀/ā — как levels31 (атом в шагах решётки/среза)
rhos = [float(v) for v in os.environ.get('RHOS', '1,2').split(',')]      # ρ=4 — сборка мира O(n²) десятки минут; тренд виден на 1,2
print('перенос levels31 → кристалл: водород 1s, резольвента K⁻² + шар Неймана, сходимость по плотности (α=%g, срез R=%g, T=%g)' % (alpha, R, T), flush=True)
Gx = grid_xyz(); rg = np.linalg.norm(Gx, axis=-1)
for rho in rhos:
    g = rho ** -0.25
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'levels_crystal31_rho%g.npz' % rho)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    S = slice_build(rho, h, R, T, cache=cache)
    V = S['V']; kk = S['kk']; inb = kk <= S['Kres']; V = V[:, inb]; kk = kk[inb]
    ic = S['ic']; rhA = S['rhA']; nA = S['nA']; rho_s = S['rho_s']; Kres = S['Kres']
    Rw = R - 1.0; WW = 5.0; wall = np.where(rhA > Rw, WW, 0.0)
    nz = kk > 0.05; G1 = (V[:, nz] / kk[nz] ** 2) @ V[:, nz].T          # K⁻² резольвента (без расстояния)
    Uc = -4 * math.pi * rho_s * G1[:, ic]                               # кулоновское поле из порядка (α=1)
    gC = gC_ref(Kres, R); wg = np.where(rg > Rw, WW, 0.0)
    EK = lambda P2, m_: np.where(P2 <= Kres ** 2, np.sqrt(P2 + m_ * m_), 50.0)   # та же полоса кинетики
    print('ρ=%g: срез %d событий, мод в полосе K≤%.2f: %d; шаг ā=%.3f   %.0f с' % (rho, nA, Kres, inb.sum(), g, time.time() - T0), flush=True)
    for a0 in a0s:
        m = 1.0 / (alpha * a0)
        E = np.sqrt(kk ** 2 + m * m)
        Hb = V.T @ ((alpha * Uc + wall)[:, None] * V) + np.diag(E)
        ev = np.linalg.eigvalsh(Hb); e1 = ev[0] - m
        eg, _ = grid_levels(lambda P2: EK(P2, m), alpha * (-4 * math.pi * gC(rg)) + wg, k=2); es1 = eg[0] - m
        Ng = int(round(24 * a0)); el = lat_hydrogen(Ng, m, alpha, k=4)[0]   # решётка счёта (кулон) — вторичное сравнение
        print('   a₀/ā=%4.2f (ā=%.3f): кристалл E−m %.4f | шар Неймана (та же полоса) %.4f | кристалл/Нейман %.3f | решётка счёта (кулон) %.4f   %.0f с'
              % (a0, g, e1, es1, e1 / es1, el, time.time() - T0), flush=True)
print('перенос levels31: готово', flush=True)