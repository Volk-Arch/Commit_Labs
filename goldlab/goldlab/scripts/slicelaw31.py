"""Трек 3+1, блок 8, шаг 4: закон среза — читается ли из порядка, Эйнштейн или Редже — Тейтельбойм (журнал `track31-doc` §23).
Закон среза из действия по форме вложения (Р–Т, `slice-doc`) шире Эйнштейна: кроме решений Эйнштейна он допускает «материю вложения» τ — свободную функцию,
которая в винтовом классе меняет ход часов (временная часть, M_Φ(r) = r(1 − f)/2), почти не трогая пространство (m_eff(r) = r(1 − 1/h)/2 ≈ M).
Миры: тот же кристалл, срез — решение Р–Т (instruments31.rt_cut: начальные данные Шварцшильда при r = 1.8 с отклонением δA/A, интегрирование наружу);
δA = 0 — Шварцшильд (Эйнштейн, τ = 0). Читаем ТЕМИ ЖЕ приборами: часы (clock31, κ_Φ) и растяжение пространства (gamma31, γ).
Эталон тем же прибором: та же подгонка на точном ходе часов √f(r) в положениях тех же часов. γ_PPN = (γ/κ_Φ), нормировано на мир δA = 0."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import slice_build
from goldlab.instruments.bent import bent_world, split_cut
from goldlab.physics.slice_law import rt_cut
from goldlab.instruments.bent import clock_at as clock, pairs_fit

def kfit(r, y, M):
    u = M / r; A = np.stack([np.ones(len(u)), -u], 1); co, *_ = np.linalg.lstsq(A, y, rcond=None); return co[1] / co[0]

if __name__ == '__main__':
    T0 = time.time(); M = float(os.environ.get('M', '0.5')); rho = float(os.environ.get('RHO', '8'))
    if 'BODY' in os.environ:                                                     # тело — частицы, M — из G мира (§538)
        from goldlab.instruments.bent import body_from_env
        (NB, M), = body_from_env(rho); print('тело: %.3g частиц %s → M = %.4f (G мира)' % (NB, os.environ.get('SORT', 'e'), M), flush=True)
    h = float(os.environ.get('HH', '6')); r0 = float(os.environ.get('R0', '8'))
    Dt = float(os.environ.get('DT', '3')); Rs = float(os.environ.get('RS', '2.5')); R = float(os.environ.get('RR', '3.5'))
    das = [v if ':' in v else float(v) for v in os.environ.get('DAS', '0,-0.04,0.02').split(',')]     # число — срез Р–Т с δA; 'Mf:Mh' — развязанный срез (калибровка)
    seeds = [int(v) for v in os.environ.get('SEEDS', '0,1').split(',')]
    gseeds = [int(v) for v in os.environ.get('GSEEDS', '0').split(',') if v != '']
    res = {}
    for dA in das:
        cut = rt_cut(M, 0.4, dA) if not isinstance(dA, str) else split_cut(*[float(v) for v in dA.split(':')]); ri = [np.argmin(abs(cut['r'] - x)) for x in (5, 8, 11)]
        print('== %s: срез; M_Φ(r = 5, 8, 11) = %s, m_eff = %s   %.0f с' % ('δA/A = %+g (Р–Т)' % dA if not isinstance(dA, str) else 'развязанный M_f:M_h = ' + dA, ' '.join('%.3f' % (cut['r'][j] * (1 - cut['f'][j]) / 2) for j in ri),
              ' '.join('%.3f' % (cut['r'][j] * (1 - 1 / cut['h'][j]) / 2) for j in ri), time.time() - T0), flush=True)
        ks, kr, gs = [], [], []
        for sd in seeds:
            X = bent_world(M, r0, h, rho, sd, cut=cut); X = X[np.argsort(X[:, 0])]; c = clock(X, rho, r0, Dt, Rs)
            k = kfit(c[:, 0], c[:, 1], M); kref = kfit(c[:, 0], np.sqrt(np.interp(c[:, 0], cut['r'], cut['f'])), M); ks.append(k); kr.append(kref)
            print('   мир %d (событий %d, часов %d): κ_Φ = %.3f (эталон тем же прибором %.3f)   %.0f с' % (sd, len(X), len(c), k, kref, time.time() - T0), flush=True)
        for sd in gseeds:
            X = bent_world(M, r0, h, rho, sd, cut=cut); Xc = X.copy(); Xc[:, 1] -= r0
            B = dict(slice_build(rho, h, R, 3.0 * rho ** -0.25, None, X=Xc)); XA = np.array(B['XA']); XA[:, 1] += r0; B['XA'] = XA
            g, dg, *_ = pairs_fit(B, M, R); gs.append(g)
            print('   мир %d: γ-коэффициент %.3f ± %.3f   %.0f с' % (sd, g, dg, time.time() - T0), flush=True)
        ks = np.array(ks); res[dA] = (ks.mean(), ks.std(ddof=1) / math.sqrt(len(ks)), np.mean(kr), np.array(gs))
        print('   итог δA = %s: κ_Φ = %.3f ± %.3f (эталон %.3f)%s' % (dA if isinstance(dA, str) else '%+g' % dA, res[dA][0], res[dA][1], res[dA][2],
              '; γ = %.3f ± %.3f' % (np.mean(gs), np.std(gs, ddof=1) / math.sqrt(len(gs))) if len(gs) > 1 else ''), flush=True)
    if 0.0 in res:
        k0 = res[0.0][0]; g0 = res[0.0][3]
        print('== сводка (нормировано на Шварцшильд δA = 0; γ_PPN = (γ/γ₀)/(κ_Φ/κ_Φ₀), ОТО → 1):')
        for dA, (k, dk, kref, gs) in res.items():
            gr = (gs.mean() / g0.mean()) if len(gs) and len(g0) else float('nan')
            print('   δA = %s: κ_Φ/κ_Φ₀ = %.3f ± %.3f (эталон %.3f); γ/γ₀ = %.3f; γ_PPN = %.2f' % (dA if isinstance(dA, str) else '%+g' % dA, k / k0, dk / k0, kref / res[0.0][2], gr, gr / (k / k0)), flush=True)
