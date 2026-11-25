"""Перенос levels31 (водород, сходимость по плотности) на кристалл — блок G (§648, переведён на резольвенту §663).
Решёточный оригинал (архив 86be9ac~1, scripts/levels31.py): атом на кубической решётке счёта, 1s → Ридберг как ā² при росте a₀/ā.
Кристалл-версия: тот же тест на срезе из порядка (world.slice.slice_build): моды — из оператора «общее будущее», k(λ) — по символу;
поле — РЕЗОЛЬВЕНТА лапласиана порядка K⁻² (моды/k из Q, БЕЗ расстояния и без 1/r руками, §660–662); эталон — ШАР НЕЙМАНА
(gC_ref, срез = шар R, конечные поправки), кинетика в той же полосе K≤Kres (геометрия согласована). Решётка счёта (lattice_qm.hydrogen,
кулон) — вторичное сравнение (архивный прибор levels31). Сходимость: кристалл 1s → эталон при росте a₀/ā (мельче шаг относительно атома);
недобор при малом a₀ — разрешение кинетики полосы K, не поле. ПОРОГ (§668): резольвента исключает нулевую моду, эталон вычитает среднее
по шару m0 — это сдвиг ВСЕГО потенциала на +4πα·m0 (~1.44/R), он двигает уровни и порог ионизации одинаково. Сырое «2p не связан при R=9»
(§667) — отсчёт от неверного нуля: от порога 2p связан уже при R=9. Показываем 1s И 2p, сырые и от порога.
Запуск: python levels_crystal31.py [RHOS=1,2] [RR=9] [A0S=1.25] [KTEST=2.5]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build, slice_cache
from goldlab.instruments.slice import gC_ref, gC_mean
from goldlab.physics.reference import grid_xyz, grid_levels
from goldlab.physics.lattice_qm import hydrogen as lat_hydrogen

T0 = time.time()
h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = float(os.environ.get('TS', '3'))
alpha = float(os.environ.get('AL', '0.5'))
a0s = [float(v) for v in os.environ.get('A0S', '1.25,2,3').split(',')]   # a₀/ā — как levels31 (атом в шагах решётки/среза)
rhos = [float(v) for v in os.environ.get('RHOS', '1,2').split(',')]
kt_env = os.environ.get('KTEST', '')                                      # полоса сравнения: пусто — Kres по Вейлю; 2.5 — протокол §667 (явно, не подгонка)
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work')
DX = 26.0 / 64                                                            # шаг эталонной сетки — канонический (levels31/slice4)
Ng = int(2 * round((R + 4) / DX)); Lb = Ng * DX                           # ящик эталона ВМЕЩАЕТ шар R + стенку R−1 + запас (иначе периодические зеркала)
Gx = grid_xyz(Lb, Ng); rg = np.linalg.norm(Gx, axis=-1)
print('перенос levels31 → кристалл: водород 1s/2p, резольвента K⁻² + шар Неймана (α=%g, срез R=%g, T=%g, h=%g; эталон Lb=%.1f Ng=%d)'
      % (alpha, R, T, h, Lb, Ng), flush=True)
for rho in rhos:
    g = rho ** -0.25
    S = slice_build(rho, h, R, T, cache=slice_cache(WORK, rho, h, R, T), dist=False)   # атому из резольвенты расстояние не нужно (§660)
    Kres = S['Kres']; Kb = float(kt_env) if kt_env else Kres            # одна полоса на кристалл И эталон (геометрия согласована)
    ic = int(S['ic']); rhA = S['rhA']; nA = int(S['nA']); rho_s = float(S['rho_s'])
    inb = S['kk'] <= Kb; V = S['V'][:, inb]; kk = S['kk'][inb]; del S    # полный V (n²) больше не нужен — освобождаем память под резольвенту
    Rw = R - 1.0; WW = 5.0; wall = np.where(rhA > Rw, WW, 0.0)
    nz = kk > 0.05; G1 = (V[:, nz] / kk[nz] ** 2) @ V[:, nz].T          # K⁻² резольвента (без расстояния)
    Uc = -4 * math.pi * rho_s * G1[:, ic]; del G1                       # кулоновское поле из порядка (α=1); резольвента целиком дальше не нужна
    gC = gC_ref(Kb, R); wg = np.where(rg > Rw, WW, 0.0)
    EK = lambda P2, m_: np.where(P2 <= Kb ** 2, np.sqrt(P2 + m_ * m_), 50.0)   # та же полоса кинетики
    print('ρ=%g: срез %d событий, Kres по Вейлю %.2f, полоса сравнения K≤%.2f: %d мод; шаг ā=%.3f   %.0f с' % (rho, nA, Kres, Kb, inb.sum(), g, time.time() - T0), flush=True)
    for a0 in a0s:
        m = 1.0 / (alpha * a0)
        E = np.sqrt(kk ** 2 + m * m)
        Hb = V.T @ ((alpha * Uc + wall)[:, None] * V) + np.diag(E)
        ev = np.linalg.eigvalsh(Hb) - m
        eg, _ = grid_levels(lambda P2: EK(P2, m), alpha * (-4 * math.pi * gC(rg)) + wg, Lb=Lb, Ng=Ng, k=4); eg = eg - m
        NgL = int(round(24 * a0)); el = lat_hydrogen(NgL, m, alpha, k=4)[0]   # решётка счёта (кулон, p²/2m) — вторичное сравнение, уже E−m
        print('   a₀/ā=%4.2f (ā=%.3f, m=%.3f): кристалл 1s %.4f 2p %.4f (%.4f %.4f), связано %d | Нейман 1s %.4f 2p %.4f, связано %d | 1s кристалл/Нейман %.3f | решётка счёта %.4f | континуум 1s %.4f 2p %.4f   %.0f с'
              % (a0, g, m, ev[0], ev[1], ev[2], ev[3], int((ev < 0).sum()), eg[0], eg[1], int((eg < 0).sum()),
                 ev[0] / eg[0], el, -m * alpha ** 2 / 2, -m * alpha ** 2 / 8, time.time() - T0), flush=True)
        thr = 4 * math.pi * alpha * gC_mean(Kb, R)                  # константа нулевой моды: сдвигает уровни И порог одинаково (§668)
        print('      энергии связи от порога (E − %.4f): кристалл 1s %.4f, 2p %.4f (центроид триплета %.4f) | Нейман 1s %.4f, 2p %.4f'
              % (thr, ev[0] - thr, ev[1] - thr, ev[1:4].mean() - thr, eg[0] - thr, eg[1] - thr), flush=True)
print('перенос levels31: готово', flush=True)
