"""Трек 3+1, блок 8: прибор γ — пространственная метрика из расстояний порядка на изогнутом срезе (журнал `track31-doc` §21).
Мир — тот же кристалл, срез изогнут в объемлющем R^{1,7}: внешность Шварцшильда (instruments31.bent_world; масса M — условие опыта). Порядок — то же правило
«разность в конусе», в объемлющем пространстве (хорда). Читаем ТЕМ ЖЕ прибором, что плоский срез (slice_build: антицепь, общее будущее, расстояния из порядка).
Шварцшильд в площадных координатах: радиальный элемент растянут, касательный — нет: D/|Δx| − 1 ≈ γ·(M/r)·cos²α (α — угол пары к радиусу), ОТО: γ = 1.
Подгонка по парам: δ = a(длина) + β·M/r + γ·(M/r)cos²α; контроль — плоский мир (M = 0) с той же «ложной» M: коэффициент обязан быть ≈ 0.
TUBE = a: плоский срез со сбоем — трубка радиуса a вдоль оси времени без событий (масса — только то, что есть в ядре): гнёт ли она пространство на срезе?"""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import slice_build
from goldlab.instruments.bent import bent_world, pairs_fit

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '8')); h = float(os.environ.get('HH', '6')); r0 = float(os.environ.get('R0', '8')); R = float(os.environ.get('RR', '3.5'))
    Ms = [float(v) for v in os.environ.get('MS', '0,0.5').split(',')]; seeds = [int(v) for v in os.environ.get('SEEDS', '0,1').split(',')]; Mfit = float(os.environ.get('MFIT', max(Ms)))
    for M in Ms:
        gs = []
        for sd in seeds:
            X = bent_world(M, r0, h, rho, sd)
            tube = float(os.environ.get('TUBE', '0'))
            if tube > 0: X = X[np.linalg.norm(X[:, 1:4], axis=1) > tube]                      # сбой: трубка вдоль оси времени, где событий нет («ячейке запрещено делиться»)
            Xc = X.copy(); Xc[:, 1] -= r0; Xc.sigma = X.sigma.moved([0, r0, 0, 0]) if getattr(X, 'sigma', None) is not None else None                                                                        # для счёта «относительно мира» — ромб с центром в нуле
            B = slice_build(rho, h, R, 3.0 * rho ** -0.25, None, X=Xc); B = dict(B); XA = np.array(B['XA']); XA[:, 1] += r0; B['XA'] = XA
            g, dg, beta, db, npair, sres = pairs_fit(B, M if M > 0 else Mfit, R)          # контроль — с «ложной» M = наибольшей
            gs.append((g, dg)); print('M = %g, мир %d (событий %d, срез %d, d̂ = %.3f): γ-коэффициент %.3f ± %.3f; изотропный %.3f ± %.3f; пар %d, разброс %.3f   %.0f с'
                                      % (M, sd, int(B['n']), int(B['nA']), float(B['dh']), g, dg, beta, db, npair, sres, time.time() - T0), flush=True)
        gv = np.array([g for g, _ in gs]); gm = gv.mean(); ge = max(gv.std(ddof=1) / math.sqrt(len(gv)) if len(gv) > 1 else 0, np.sqrt(np.mean([e * e for _, e in gs]) / len(gv)))   # ошибка — по разбросу миров (пары коррелированы)
        print('== M = %g: γ = %.3f ± %.3f (%s; ОТО → 1, контроль M = 0 → 0)' % (M, gm, ge, 'контроль: та же «ложная» M = %g' % Mfit if M == 0 else 'изогнутый срез'), flush=True)
