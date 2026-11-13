"""КОНИЧЕСКИЙ ДЕФЕКТ НА СРЕЗЕ — прибор наведённой G из конуса (бывшая библиотечная часть сценария cone31, §126–§130; им пользуются cone31, cone4_31, cone4cr_31).
Срез — квазикристалл Z[τ]² с круглым окном (или квадратная решётка для сравнения): points; геометрия Делоне и котангенсная кинетика: geometry; четверти и конус из k четвертей: quadrant, cone;
вакуум массивного скаляра и энтропия Реньи области: vac, renyi; спектр оператора конуса в нормировке массами: spectrum."""
import os, math, numpy as np, scipy.linalg as la
from scipy.spatial import Delaunay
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

def spectrum(P, W, A, inner, k):
    K, M, _ = cone(P, W, A, k, inner); s = 1 / np.sqrt(M); return la.eigvalsh(s[:, None] * K * s[None, :])

