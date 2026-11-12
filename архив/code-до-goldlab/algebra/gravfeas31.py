"""Трек 3+1, блок 8, шаг 0: хватит ли точности расстояний из порядка для решающего опыта γ = Ψ/Φ (журнал `track31-doc` §21).
Сигнал гравитации на срезе — относительное изменение длин ~ M/R; прибор — расстояния из порядка (slice_build: обращение «общего будущего» через объём линзы + кратчайший путь).
Вопрос: убывает ли ошибка расстояния из порядка с плотностью при неизменном физическом мире (ромб высоты 2h, срез радиуса R)? Если ∝ зерну ρ^{−1/4} — опыт γ
достижим густым миром; если нет — сначала новый прибор расстояний. Настоящие координаты — только прибор сверки."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import slice_build, lattice_check

if __name__ == '__main__':
    T0 = time.time(); h = float(os.environ.get('HH', '7')); R = float(os.environ.get('RR', '4.5')); sp = os.environ.get('SCR', '')
    for rho in [float(v) for v in os.environ.get('RHOS', '1,2,4,8').split(',')]:
        cache = os.path.join(sp, 'gf_r%g_h%g_R%g.npz' % (rho, h, R)) if sp else ''
        B = slice_build(rho, h, R, 3.0 * rho ** -0.25, cache); n = int(B['nA']); D = np.array(B['Dord'], float); X = B['XA'][:, 1:]
        Dt = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1); iu = np.triu_indices(n, 1); d, t = D[iu], Dt[iu]; ok = np.isfinite(d)
        g = rho ** -0.25; a = float(B['rho_s']) ** (-1 / 3); rows = []
        for lo, hi in [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5), (5, 7)]:
            m = ok & (t >= lo) & (t < hi)
            if m.sum() > 20:
                r = d[m] / t[m]; sc = np.median(d[ok & (t > 2)] / t[ok & (t > 2)])
                rows.append(((lo + hi) / 2, np.median(r) / sc, np.sqrt(np.mean((d[m] / sc - t[m]) ** 2))))
        c = lattice_check(B)
        print('ρ = %g (зерно %.3f, шаг среза ā = %.3f): срез %d событий, мир %d; расстояния из порядка против настоящих — относительная форма / разброс (абс.) по диапазонам r: %s; '
              'решётка счёта: узел ↔ место %.3f ā = %.3f абс.   %.0f с'
              % (rho, g, a, n, int(B['n']), '; '.join('r≈%.1f: %.3f / %.3f' % x for x in rows), c['dev2'][0], c['dev2'][0] * a, time.time() - T0), flush=True)
