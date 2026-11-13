"""СРЕЗ 1+1 ЦЕЛИКОМ ИЗ ПОРЯДКА — антицепь, упорядочение вдоль среза, сборка (бывшие функции сценария slice_order; ими пользуются slice_order, chiral0, cov_slice).
Срез целиком из порядка (лёгкие кварки, шаг 3; dirac-doc §65). Без координат кристалла:"""
import os, math, time, functools, numpy as np
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.physics import gap11 as G
from goldlab.instruments.vacuum11 import coords_from_counts
def antichain_from_order(C, rho, t0=0.0):
    th, _ = coords_from_counts(C, rho); rel = C | C.T; order = np.argsort(np.abs(th - t0)); chosen = []; blocked = np.zeros(len(th), bool)
    for i in order:
        if not blocked[i]: chosen.append(i); blocked |= rel[i]; blocked[i] = True
    return np.array(chosen), th
def sort_along(C, A, rho):
    """порядок событий антицепи A вдоль среза — только из отношения «раньше»."""
    Cp = C[:, A]                                              # Cp[z, k] = z ≺ A[k]: прошлое каждого
    common = lambda i, k: Cp[:, i] & Cp[:, k]
    def between(b, a, c): cm = common(a, c); return not (cm & ~Cp[:, b]).any()
    nA = len(A); P = Cp.sum(0)
    # крайнее: у кого общее прошлое с остальными в сумме наименьшее
    ov = np.array([(Cp[:, i][:, None] & Cp).sum() for i in range(nA)]); e = int(np.argmin(ov))
    Pe = Cp[:, e]; Pij = (Pe[:, None] & Cp).sum(0)
    with np.errstate(divide='ignore', invalid='ignore'): D = P[e] * P / np.maximum(Pij, 1) - P[e] - P + Pij
    D[e] = 0; idx = list(np.argsort(-Pij.astype(float) + 1e-6 * D))   # по общему прошлому с крайним: чем дальше, тем оно меньше (в 1+1 монотонно)
    # уточнение «между»: соседние перестановки, пока есть нарушения
    swaps = 0
    for sweep in range(20):
        ch = 0
        for k in range(1, nA - 1):
            a, b, c = idx[k - 1], idx[k], idx[k + 1]
            if not between(b, a, c) and between(c, a, b): idx[k], idx[k + 1] = c, b; ch += 1
        swaps += ch
        if ch == 0: break
    bad = sum(0 if between(idx[k], idx[k - 1], idx[k + 1]) else 1 for k in range(1, nA - 1))
    sig = math.sqrt(2 * max(D[idx[-1]], 0) / rho)
    return np.array(idx), sig, bad, swaps
def build(rho, L, scale, eta=0.0):
    """срез из порядка: антицепь по t̂; ранг вдоль среза — по координате x̂ из порядка (§57, coords_order: t̂ — счёты прошлого/будущего, x̂ — корни +
    шкалирование по всем отношениям); проверка ранга — свойство «между» (только порядок); длина — размах x̂, шаг ā = размах/(n − 1)."""
    from goldlab.instruments.vacuum11 import coords_order
    w = Wd.gold11(rho, L); X = w.X; C = causal(X); os.environ.setdefault('SMTH', '1'); tt, xx = coords_order(C, rho)
    if eta != 0.0:                                         # срез в бустованной системе: t' = (e^{−η}u + e^{η}v)/2, u, v — из координат порядка
        u, v = tt - xx, tt + xx; tt, xx = 0.5 * (np.exp(-eta) * u + np.exp(eta) * v), 0.5 * (np.exp(eta) * v - np.exp(-eta) * u)
    rel = C | C.T; order = np.argsort(np.abs(tt)); chosen = []; blocked = np.zeros(len(tt), bool); tcut = float(os.environ.get('TCUT', '1.5'))
    for i in order:
        if abs(tt[i]) > tcut: break                         # только у линии среза: дальше — углы ромба-мира, не срез
        if not blocked[i]: chosen.append(i); blocked |= rel[i]; blocked[i] = True
    A = np.array(chosen); o = np.argsort(xx[A]); A = A[o]; n = len(A)
    Cp = C[:, A]; bad = sum(0 if not (Cp[:, k - 1] & Cp[:, k + 1] & ~Cp[:, k]).any() else 1 for k in range(1, n - 1))
    span = xx[A[-1]] - xx[A[0]]; abar = span / (n - 1); ch, sh = math.cosh(eta), math.sinh(eta)
    sgn = min((1, -1), key=lambda q: np.std(ch * X[A, 0] + q * sh * X[A, 1]))          # зеркало x̂ из порядка неразличимо — сверка с обоими знаками
    xtrue = ch * X[A, 1] + sgn * sh * X[A, 0]; ttrue = ch * X[A, 0] + sgn * sh * X[A, 1]   # настоящие координаты в бустованной системе (для сверки)
    info = dict(n=n, events=len(X), sig=span, abar=abar, bad=bad, swaps=0, tspread=np.std(ttrue), xspan=np.ptp(xtrue),
                mono=max(np.mean(np.diff(xtrue) > 0), np.mean(np.diff(xtrue) < 0)), maxerr=np.abs(xx[A] - xtrue).max(), dmin=np.diff(np.sort(xtrue)).min(), dmax=np.diff(np.sort(xtrue)).max())
    return np.arange(n) * abar * scale, xtrue * scale, info
