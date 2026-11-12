"""Д2ж: жёсткость среза на самом кристалле — энергия вакуума у статического конического дефекта против энтропии запутанности (журнал `track31-doc` §126).
Зачем: §124 взял действие ядра дефекта из конического соотношения S_ядра = (δ/2π)·s (наведённая гравитация); §125 показал, что координатная решётка его не проверяет (регулятор).
Теневой кристалл с точным поворотом на 128.17° не существует (поворот бесконечного порядка: окно в мире пришлось бы взять гиперболическим — бесконечно много событий в ячейке).
Зато пространственный срез золотого мира 2+1 — квазикристалл Z[τ]² с круглым окном — точно симметричен поворотом на 90° вокруг центра окна ⇒ конусы из k четвертей (угол kπ/2)
строятся без шва (§125: шов невидим ровно у центра). Поле — скаляр с геометрической (котангенсной) кинетикой на триангуляции Делоне событий: H = ½Σπ²/A + ½Σw(Δφ)² + ½Σm²Aφ².
Проверка: ΔE(k) = E(k четвертей) − (k/4)E(круга) против −(1 − n)·s_n, n = k/4, s_n — коэффициент закона площади энтропии Реньи полукруга (тот же кристалл, то же поле).
Равенство означает, что регулятор кристалла ковариантен (пространство и евклидово время — заодно), и коническое соотношение §124 — проверено, а не допущено. Контроль — квадратная решётка."""
import os, sys, math, time, numpy as np, scipy.linalg as la
from scipy.spatial import Delaunay
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.core import numbers

def points(kind, R, rho=1.0):
    if kind in ('square', 'square_c'):
        g = np.arange(-int(R) - 1, int(R) + 2, dtype=float) + (0.5 if kind == 'square_c' else 0.0); P = np.array([(x, y) for x in g for y in g])
    elif kind == 'crystal_c':
        # окно в тени с центром (½, ½): кристалл симметричен поворотом на 90° вокруг точки (½, ½) мира — она не событие (½ ∉ Z[τ]) ⇒ вершина конуса вне узла
        r = math.sqrt(5 * rho / math.pi); c, cp = numbers(-R - 2, R + 2, 0.5 - r, 0.5 + r)
        I, J = np.nonzero((cp[:, None] - 0.5) ** 2 + (cp[None, :] - 0.5) ** 2 <= r * r); P = np.column_stack([c[I] - 0.5, c[J] - 0.5])
    else:
        r = math.sqrt(5 * rho / math.pi); c, cp = numbers(-R - 1, R + 1, -r, r)
        I, J = np.nonzero(cp[:, None] ** 2 + cp[None, :] ** 2 <= r * r); P = np.column_stack([c[I], c[J]])
    return P[np.hypot(P[:, 0], P[:, 1]) <= R]

def geometry(P):
    """котангенсные веса рёбер и площади ячеек (круговая двойственная) — из триангуляции Делоне."""
    tri = Delaunay(P); W = {}
    for s in tri.simplices:
        for a in range(3):
            i, j, o = s[a], s[(a + 1) % 3], s[(a + 2) % 3]
            u, v = P[i] - P[o], P[j] - P[o]; cot = (u @ v) / abs(u[0] * v[1] - u[1] * v[0])
            key = (min(i, j), max(i, j)); W[key] = W.get(key, 0.0) + 0.5 * cot
    A = np.zeros(len(P))
    for (i, j), w in W.items():
        d2 = ((P[i] - P[j]) ** 2).sum(); A[i] += 0.25 * w * d2; A[j] += 0.25 * w * d2
    return W, A

def quadrant(P):
    th = np.mod(np.arctan2(P[:, 1], P[:, 0]), 2 * np.pi); q = np.floor(th / (np.pi / 2) + 1e-9).astype(int) % 4
    q[np.hypot(P[:, 0], P[:, 1]) < 1e-9] = -1; return q

def cone(P, W, A, k, inner=None):
    """конус из k копий первой четверти: внутри копии — рёбра Q1–Q1; между копиями a, a+1 — рёбра Q1–Q2 (Q2 = R·Q1); центр — с каждой копией; масса центра ×k/4."""
    q = quadrant(P); idx = {tuple(np.round(p, 9)): i for i, p in enumerate(P)}; Q1 = np.nonzero((q == 0) & inner)[0]; pos = {s: n for n, s in enumerate(Q1)}
    rot_inv = lambda p: np.array([p[1], -p[0]])                                 # R⁻¹: Q2 → Q1
    c0 = np.nonzero(q == -1)[0]; has0 = len(c0) == 1; n1 = len(Q1); N = k * n1 + (1 if has0 else 0); K = np.zeros((N, N)); M = np.zeros(N)
    def add(i, j, w):
        K[i, i] += w; K[j, j] += w; K[i, j] -= w; K[j, i] -= w
    bad = 0
    for (i, j), w in W.items():
        qi, qj = q[i], q[j]
        if not (inner[i] and inner[j]):                                         # ребро к внешнему событию — граничное условие Дирихле (φ = 0 снаружи)
            if inner[i] or inner[j]:
                s_ = i if inner[i] else j
                if q[s_] == 0:
                    for a in range(k): K[a * n1 + pos[s_], a * n1 + pos[s_]] += w
            continue
        if qi == 0 and qj == 0:
            for a in range(k): add(a * n1 + pos[i], a * n1 + pos[j], w)
        elif {qi, qj} == {0, 1}:
            s1, s2 = (i, j) if qi == 0 else (j, i); t = idx[tuple(np.round(rot_inv(P[s2]), 9))]
            for a in range(k): add(a * n1 + pos[s1], ((a + 1) % k) * n1 + pos[t], w)
        elif -1 in (qi, qj) and 0 in (qi, qj):
            s = i if qi == 0 else j
            for a in range(k): add(N - 1, a * n1 + pos[s], w)
        elif qi >= 0 and qj >= 0 and (qi - qj) % 4 == 2:
            bad += 1
    for a in range(k): M[a * n1:(a + 1) * n1] = A[Q1]
    if has0: M[N - 1] = A[c0[0]] * k / 4
    return K, M, bad

def vac(K, M, m):
    s = 1 / np.sqrt(M); Kt = s[:, None] * (K + np.diag(m * m * M)) * s[None, :]
    return 0.5 * np.sqrt(np.clip(la.eigvalsh(Kt), 0, None)).sum(), Kt

def renyi(Kt, region, ns):
    ev, U = la.eigh(Kt); ev = np.clip(ev, 1e-14, None)
    X = (U * (0.5 / np.sqrt(ev))) @ U.T; Pm = (U * (0.5 * np.sqrt(ev))) @ U.T
    nu = np.sqrt(np.clip(la.eigvals(X[np.ix_(region, region)] @ Pm[np.ix_(region, region)]).real, 0.25, None))
    out = {}
    for n in ns:
        out[n] = float(np.sum(np.log((nu + 0.5) ** n - (nu - 0.5) ** n)) / (n - 1)) if n != 1 else float(np.sum((nu + 0.5) * np.log(nu + 0.5) - (nu - 0.5) * np.log(np.clip(nu - 0.5, 1e-300, None))))
    return out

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
