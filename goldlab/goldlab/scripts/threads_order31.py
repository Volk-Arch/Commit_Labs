"""§396: нити из порядка — полнота. Срез t = 0 куска 3+1 (только для выбора антицепи); расстояние между событиями среза — из счёта общего будущего: доля общих потомков
q = |J⁺(a) ∩ J⁺(b)| / √(|J⁺(a)|·|J⁺(b)|) до глубины T, обращённая через объём линзы двух конусов (d̂ — «расстояние по счёту»). Дальше только d̂:
  (1′) затравка — у каждого события ближайшее по счёту;
  (2)  достраивание по прямой — от звена a→b следующее c за b: «b между a и c» (d̂(a,b) + d̂(b,c) − d̂(a,c) < tol), из таких — ближайшее к b;
  (5)  прямой угол — у события с найденными звеньями новое звено a–c, перпендикулярное им (теорема Пифагора по d̂), если прямая продолжается ещё на одно событие; затем снова (2).
Настоящие места событий — только для сверки (соседи по нити: одна ось, между ними событий среза нет). Наблюдение: все пары среза на «золотых» расстояниях (0.382, 0.618, 1, 1.618) — осевые.
Окружение: T (4), C (3.5 — полуребро куба среза), TOL (0.15), CAP (2.8)."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_D, '..', '..'))
from goldlab.world.core import crystal, r_for_density
from scipy.integrate import quad
from scipy.interpolate import interp1d
T, c, tol, CAP = (float(os.environ.get(k, v)) for k, v in (('T', 4), ('C', 3.5), ('TOL', 0.15), ('CAP', 2.8)))
X = crystal([(-1e-9, T)] + [(-(c + T + 0.3), c + T + 0.3)] * 3, r_for_density(1.0, 4))
S = np.nonzero((np.abs(X[:, 0]) < 1e-9) & np.all(np.abs(X[:, 1:]) <= c, 1))[0]; F = X[X[:, 0] > 1e-9]; P = X[S, 1:]; n = len(S)
D = np.zeros((n, len(F)), bool)
for s in range(0, n, 100): D[s:s + 100] = F[None, :, 0] ** 2 - ((F[None, :, 1:] - P[s:s + 100, None, :]) ** 2).sum(2) > 1e-12      # порядок ядра: потомки
N = D.sum(1).astype(float); Q = (D.astype(np.float32) @ D.T.astype(np.float32)) / np.sqrt(np.outer(N, N))
lens = lambda d, t: np.pi * (4 * t + d) * (2 * t - d) ** 2 / 12 if 2 * t > d else 0.0
dg = np.linspace(0, 2 * T * 0.999, 400); qg = np.array([quad(lambda t: lens(d, t), d / 2, T)[0] for d in dg]) / (np.pi * T ** 4 / 3)
Dh = interp1d(qg[::-1], dg[::-1], bounds_error=False, fill_value=(2 * T, 0))(np.clip(Q, 0, 1)); np.fill_diagonal(Dh, 0); ar = np.arange(n)
truth = set()                                                                                       # сверка: настоящие соседи по нити
for a in range(n):
    for ax in range(3):
        o = [i for i in range(3) if i != ax]; m = np.nonzero((np.abs(P[:, o[0]] - P[a, o[0]]) < 1e-9) & (np.abs(P[:, o[1]] - P[a, o[1]]) < 1e-9) & (P[:, ax] > P[a, ax] + 1e-9))[0]
        if len(m): b = m[np.argmin(P[m, ax])]; truth.add((min(a, b), max(a, b)))
inner = np.all(np.abs(P) <= c - 1.7, 1); TR = {e for e in truth if inner[e[0]] or inner[e[1]]}
def score(E, nm):
    E = {e for e in E if inner[e[0]] or inner[e[1]]}; tp = len(E & TR)
    print('%-44s найдено %4d верных %4d | точность %.3f полнота %.3f' % (nm, len(E), tp, tp / max(len(E), 1), tp / len(TR)))
def extend(E, fr):
    while fr:
        new = []
        for u, v in fr:
            for a, b in ((u, v), (v, u)):
                k = np.nonzero((Dh[a, b] + Dh[b] - Dh[a] < tol) & (Dh[b] < CAP) & (ar != a) & (ar != b) & (Dh[a] > Dh[a, b]))[0]
                if len(k):
                    cc = k[np.argmin(Dh[b, k])]; e = (min(b, cc), max(b, cc))
                    if e not in E: E.add(e); new.append(e)
        fr = new
    return E
iu = np.triu_indices(n, 1); dd = np.linalg.norm(P[iu[0]] - P[iu[1]], axis=1)
print('T = %g, срез %d событий (куб ±%g), событий в куске %d; пар-соседей по нити (внутри) %d' % (T, n, c, len(X), len(TR)))
gold = np.isclose(dd[:, None], [0.381966, 0.618034, 1.0, 1.618034], atol=1e-4).any(1)
nz = (np.abs(P[iu[0]] - P[iu[1]]) > 1e-9).sum(1); print('пары на золотых расстояниях: %d, из них осевых %d' % (gold.sum(), (nz[gold] == 1).sum()))
nn = np.argmin(Dh + np.diag(np.full(n, np.inf)), 1); E1 = {(min(a, nn[a]), max(a, nn[a])) for a in range(n)}; score(E1, '(1′) ближайший по счёту')
E2 = extend(set(E1), list(E1)); score(E2, '(2) + достраивание по прямой')
miss = TR - E2; dm = np.round([np.linalg.norm(P[a] - P[b]) for a, b in miss], 3); u_, k_ = np.unique(dm, return_counts=True)
print('   пропущены (настоящий шаг: число):', ', '.join('%.3f: %d' % x for x in zip(u_, k_)))
def cont(a, b):
    for x, y in ((a, b), (b, a)):
        k = np.nonzero((Dh[x, y] + Dh[y] - Dh[x] < tol) & (Dh[y] < CAP) & (Dh[x] > Dh[x, y]))[0]
        if len(k[(k != x) & (k != y)]): return True
    return False
E5 = set(E2)
for it in range(2):
    nb = {a: set() for a in range(n)}
    for u, v in E5: nb[u].add(v); nb[v].add(u)
    new = []
    for a in range(n):
        if len(nb[a]) >= 6 or not nb[a]: continue
        ok = Dh[a] < CAP; ok[a] = False; ok[list(nb[a])] = False
        for b2 in nb[a]: ok &= np.abs(Dh[b2] ** 2 - Dh[a, b2] ** 2 - Dh[a] ** 2) / np.maximum(2 * Dh[a, b2] * Dh[a], 1e-9) < tol
        k = np.nonzero(ok)[0]
        for cc in k[np.argsort(Dh[a, k])][:2]:
            if cont(a, cc):
                e = (min(a, cc), max(a, cc))
                if e not in E5: E5.add(e); new.append(e)
                break
    E5 = extend(E5, new)
score(E5, '(5) + прямой угол с третьим событием')
print('нити из порядка: готово')
