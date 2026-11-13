"""Д2ж: жёсткость среза на самом кристалле — энергия вакуума у статического конического дефекта против энтропии запутанности (журнал `track31-doc` §126).
Зачем: §124 взял действие ядра дефекта из конического соотношения S_ядра = (δ/2π)·s (наведённая гравитация); §125 показал, что координатная решётка его не проверяет (регулятор).
Теневой кристалл с точным поворотом на 128.17° не существует (поворот бесконечного порядка: окно в мире пришлось бы взять гиперболическим — бесконечно много событий в ячейке).
Зато пространственный срез золотого мира 2+1 — квазикристалл Z[τ]² с круглым окном — точно симметричен поворотом на 90° вокруг центра окна ⇒ конусы из k четвертей (угол kπ/2)
строятся без шва (§125: шов невидим ровно у центра). Поле — скаляр с геометрической (котангенсной) кинетикой на триангуляции Делоне событий: H = ½Σπ²/A + ½Σw(Δφ)² + ½Σm²Aφ².
Проверка: ΔE(k) = E(k четвертей) − (k/4)E(круга) против −(1 − n)·s_n, n = k/4, s_n — коэффициент закона площади энтропии Реньи полукруга (тот же кристалл, то же поле).
Равенство означает, что регулятор кристалла ковариантен (пространство и евклидово время — заодно), и коническое соотношение §124 — проверено, а не допущено. Контроль — квадратная решётка."""
import os, sys, math, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.cone import points, geometry, quadrant, cone, vac, renyi

if __name__ == '__main__':
    T0 = time.time(); m = float(os.environ.get('MASS', '0.1')); Rs = [float(x) for x in os.environ.get('RS', '14,20,26').split(',')]; ks = (3, 5, 8); ns = [k / 4 for k in ks]
    for kind in os.environ.get('KINDS', 'square,crystal').split(','):
        rows = []
        for R in Rs:
            P = points(kind, R + 3); W, A = geometry(P); inner = np.hypot(P[:, 0], P[:, 1]) <= R; inner &= ~((np.hypot(P[:, 0], P[:, 1]) < 1e-9) & (os.environ.get('PIN', '0') == '1')); K4, M4, bad = cone(P, W, A, 4, inner); E4, Kt = vac(K4, M4, m)
            # проверка: k = 4 — это сам круг (Дирихле снаружи)
            ii = np.nonzero(inner)[0]; mp = -np.ones(len(P), int); mp[ii] = np.arange(len(ii)); Kd = np.zeros((len(ii), len(ii)))
            for (i, j), w in W.items():
                if inner[i] and inner[j]: a_, b_ = mp[i], mp[j]; Kd[a_, a_] += w; Kd[b_, b_] += w; Kd[a_, b_] -= w; Kd[b_, a_] -= w
                elif inner[i]: Kd[mp[i], mp[i]] += w
                elif inner[j]: Kd[mp[j], mp[j]] += w
            Ed, Ktd = vac(Kd, A[ii], m)
            dE = {}
            for k in ks:
                Kk, Mk, _ = cone(P, W, A, k, inner); dE[k] = vac(Kk, Mk, m)[0] - k / 4 * E4
            S = renyi(Ktd, np.nonzero(P[ii, 0] > 1e-9)[0], ns); P = P[ii]
            rows.append((R, dE, S)); print('Д2ж. %s, R = %g: событий %d (рёбер через вершину напротив: %d); проверка k = 4: %.2e; ΔE(k = 3/5/8) = %s; S_n полукруга (n = 3/4, 5/4, 2) = %s   %.0f с'
                  % ({'square': 'квадратная решётка', 'square_c': 'квадратная, вершина в центре клетки', 'crystal': 'кристалл', 'crystal_c': 'кристалл, окно сдвинуто на (½, ½) — вершина вне события'}[kind], R, len(P), bad, abs(E4 - Ed), ' / '.join('%+.4f' % dE[k] for k in ks), ' / '.join('%.3f' % S[n] for n in ns), time.time() - T0), flush=True)
        # s_n — наклон по 2R (длина разреза); ΔE — значение при наибольшем R
        L = np.array([2 * r[0] for r in rows]); out = []
        for k, n in zip(ks, ns):
            sn = np.polyfit(L, [r[2][n] for r in rows], 1)[0]; pred = -(1 - n) * sn; got = rows[-1][1][k]
            out.append('n = %.2f: ΔE = %+.4f, −(1−n)s_n = %+.4f (s_n = %.4f), отношение %.2f' % (n, got, pred, sn, got / pred))
        print('Д2ж-итог %s: %s' % ({'square': 'квадратная решётка', 'square_c': 'квадратная, вершина в центре клетки', 'crystal': 'кристалл', 'crystal_c': 'кристалл, окно сдвинуто на (½, ½) — вершина вне события'}[kind], '; '.join(out)), flush=True)
