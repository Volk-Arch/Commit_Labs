"""§396: нити из порядка — полнота. Срез t = 0 куска 3+1 (только для выбора антицепи); расстояние между событиями среза — из счёта общего будущего: доля общих потомков
q = |J⁺(a) ∩ J⁺(b)| / √(|J⁺(a)|·|J⁺(b)|) до глубины T, обращённая через объём линзы двух конусов (d̂ — «расстояние по счёту»). Дальше только d̂:
  (1′) затравка — у каждого события ближайшее по счёту;
  (2)  достраивание по прямой — от звена a→b следующее c за b: «b между a и c» (d̂(a,b) + d̂(b,c) − d̂(a,c) < tol), из таких — ближайшее к b;
  (5)  прямой угол — у события с найденными звеньями новое звено a–c, перпендикулярное им (теорема Пифагора по d̂), если прямая продолжается ещё на одно событие; затем снова (2);
  (7)  то же, но звено принимается, только если его шаг — «золотой» (класс шага надёжных цепочек (2), старший класс ещё ×τ, ×τ²), между a и c нет события среза, и a–c не гипотенуза
       прямоугольного треугольника из найденных звеньев; (8) в конце убираются диагонали найденных квадратов. Итог (§398): при T ≥ 5.5 — все соседи по нити и ни одной ошибки.
Настоящие места событий — только для сверки (соседи по нити: одна ось, между ними событий среза нет). Наблюдение: все пары среза на «золотых» расстояниях (0.382, 0.618, 1, 1.618) — осевые.
Окружение: T (7), C (3.5 — полуребро куба среза), TOL (0.15), CAP (2.8)."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_D, '..', '..'))
from goldlab.world.core import crystal, r_for_density
from scipy.integrate import quad
from scipy.interpolate import interp1d
T, c, tol, CAP = (float(os.environ.get(k, v)) for k, v in (('T', 7), ('C', 3.5), ('TOL', 0.15), ('CAP', 2.8)))
X = crystal([(-1e-9, T)] + [(-(c + T + 0.3), c + T + 0.3)] * 3, r_for_density(float(os.environ.get('RHO', '1.0')), 4))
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
def stage5(TWO_, iters):
  global TWO; TWO = TWO_
  E5 = set(E2)
  for it in range(iters):
      nb = {a: set() for a in range(n)}
      for u, v in E5: nb[u].add(v); nb[v].add(u)
      new = []
      for a in range(n):
          if len(nb[a]) >= 6 or not nb[a]: continue
          if TWO:                                                                     # (6): у события уже есть звенья по двум разным прямым (не на одной прямой по «между»)
              L_ = list(nb[a]); two = any(abs(Dh[L_[i], L_[j]] - Dh[a, L_[i]] - Dh[a, L_[j]]) > tol for i in range(len(L_)) for j in range(i + 1, len(L_)))
              if not two: continue
          ok = Dh[a] < CAP; ok[a] = False; ok[list(nb[a])] = False
          for b2 in nb[a]: ok &= np.abs(Dh[b2] ** 2 - Dh[a, b2] ** 2 - Dh[a] ** 2) / np.maximum(2 * Dh[a, b2] * Dh[a], 1e-9) < tol
          k = np.nonzero(ok)[0]
          for cc in k[np.argsort(Dh[a, k])][:2]:
              if cont(a, cc):
                  e = (min(a, cc), max(a, cc))
                  if e not in E5: E5.add(e); new.append(e)
                  break
      E5 = extend(E5, new)
  return E5
score(stage5(False, 2), '(5) + прямой угол с третьим событием')
score(stage5(True, 6), '(6) прямой угол только при двух известных прямых')

# (7) золотые шаги и «между»: классы шага нити по счёту берутся из надёжных цепочек (2); шаг нити — τⁿ × шаг класса (самоподобие); звено a–c принимается, только если
#     d̂(a,c) попадает в класс (среднее ± 2σ), умноженный на τⁿ, при некотором n = 0, 1, 2 и между a и c нет события среза («b между a и c» по счёту)
g_ = np.sort([Dh[a, b] for a, b in E2]); cut_ = np.nonzero(np.diff(g_) > 0.05)[0]; CL = [(c_.mean() - 2 * c_.std(), c_.mean() + 2 * c_.std()) for c_ in np.split(g_, cut_ + 1) if len(c_) > 10 and c_.std() > 0]   # класс: среднее ± 2σ
print('   классы шага по счёту из (2):', ', '.join('%.3f–%.3f' % c_ for c_ in CL))
TAU = (1 + 5 ** .5) / 2
def golden(dv): return any(lo <= dv <= hi for lo, hi in CL) or any(CL[-1][0] * TAU ** k <= dv <= CL[-1][1] * TAU ** k for k in (1, 2))   # свои классы как есть; старший — ещё ×τ, ×τ²
def clean(a, c): return not np.any((Dh[a] + Dh[c] - Dh[a, c] < tol / max(Dh[a, c], 1.0)) & (ar != a) & (ar != c) & (Dh[a] < Dh[a, c]) & (Dh[c] < Dh[a, c]))   # «между» = на прямой: допуск — смещение поперёк, общее для всех длин (§433)
def hyp(a, c, E):
    """звено a–c — гипотенуза прямоугольного треугольника из уже найденных звеньев a–b, b–c (диагональ квадрата), а не нить"""
    nbA = {v for u, v in E if u == a} | {u for u, v in E if v == a}; nbC = {v for u, v in E if u == c} | {u for u, v in E if v == c}
    return any(abs(Dh[a, c] ** 2 - Dh[a, b] ** 2 - Dh[b, c] ** 2) < 2 * tol * Dh[a, b] * Dh[b, c] for b in nbA & nbC)
def stage7(iters):
    E = set(E2)
    for it in range(iters):
        nb = {a: set() for a in range(n)}
        for u, v in E: nb[u].add(v); nb[v].add(u)
        new = []
        for a in range(n):
            if len(nb[a]) >= 6 or not nb[a]: continue
            ok = Dh[a] < CAP; ok[a] = False; ok[list(nb[a])] = False
            for b2 in nb[a]: ok &= np.abs(Dh[b2] ** 2 - Dh[a, b2] ** 2 - Dh[a] ** 2) / np.maximum(2 * Dh[a, b2] * Dh[a], 1e-9) < tol
            k = np.nonzero(ok)[0]
            for cc in k[np.argsort(Dh[a, k])]:
                if golden(Dh[a, cc]) and clean(a, cc) and not hyp(a, cc, E):
                    e = (min(a, cc), max(a, cc))
                    if e not in E: E.add(e); new.append(e)
                    break
        # достраивание с теми же фильтрами
        fr = new
        while fr:
            nw = []
            for u, v in fr:
                for a, b in ((u, v), (v, u)):
                    kk = np.nonzero((Dh[a, b] + Dh[b] - Dh[a] < tol) & (Dh[b] < CAP) & (ar != a) & (ar != b) & (Dh[a] > Dh[a, b]))[0]
                    kk = [x for x in kk[np.argsort(Dh[b, kk])] if golden(Dh[b, x]) and clean(b, x) and not hyp(b, x, E)]
                    if kk:
                        e = (min(b, kk[0]), max(b, kk[0]))
                        if e not in E: E.add(e); nw.append(e)
            fr = nw
    return E
E7 = stage7(6); score(E7, '(7) + золотые шаги, «между», не диагональ')
E8 = {e for e in E7 if not hyp(e[0], e[1], E7 - {e})}; score(E8, '(8) итог: убраны диагонали найденных квадратов')
print('нити из порядка: готово')
