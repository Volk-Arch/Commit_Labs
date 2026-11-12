"""Вакуум из порядка (узел перед 3+1, dirac-doc §56). Вакуум Минковского зависит только от интервала s² двух событий; интервал даёт сам порядок — счётом:
  • сравнимые i ≺ j: N_ij = |{k : i ≺ k ≺ j}| (события внутри интервала), τ² = 2(N + a)/ρ;
  • несравнимые: объём ромба «встреча — слияние» |D| = P_i·P_j / P_ij − P_i − P_j + P_ij, где P_i = |прошлое i|, P_ij = |общее прошлое|
    (в ромбовом мире это точное тождество площадей; одни счёты), σ² = 2(|D| + a)/ρ.
Затем W₊ = K0(mσ)/2π вне конуса, −¼Y0(mτ) + (i/4)·sgn(Δt)·J0(mτ) внутри. a — сдвиг счёта для ближайших пар (0 или 1; проверяется, что не важен).
Масса m — та же, что в пропагаторе Джонстона (остановки −m²/ρ). Единственная «координата» — знак Δt, то есть само отношение «раньше»."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.special import k0, y0, j0
def counts(C):
    """C[a, b] = a ≺ b. Возвращает N (интервалы), D (ромбы для несравнимых), timelike-маску и знак."""
    Cf = C.astype(np.float32); N = Cf @ Cf; P = Cf.sum(0); Pij = Cf.T @ Cf; F = Cf.sum(1); Fij = Cf @ Cf.T
    with np.errstate(divide='ignore', invalid='ignore'):
        Dp = P[:, None] * P[None, :] / np.maximum(Pij, 1) - P[:, None] - P[None, :] + Pij      # ромб через прошлое
        Df = F[:, None] * F[None, :] / np.maximum(Fij, 1) - F[:, None] - F[None, :] + Fij      # то же через будущее
    import os
    D = {'past': Dp, 'fut': Df}.get(os.environ.get('OD', 'both'), 0.5 * (Dp + Df))
    return N, D, P, Pij
EXACT_TAU = None
AMP = [1.0]
def coords_from_counts(C, rho):
    """ромбовый мир 1+1: 2P/ρ = (L + u)(L + v), 2F/ρ = (L − u)(L − v) → t = (u + v)/2 и |x| = |u − v|/2 (знак x — зеркало, неразличим одним событием)."""
    import math
    n = C.shape[0]; P = C.sum(0).astype(float); F = C.sum(1).astype(float); Lh = math.sqrt(n / (2 * rho))
    A = 2 * (P + 0.5) / rho; B = 2 * (F + 0.5) / rho; p = (A - B) / (2 * Lh); q = (A + B) / 2 - Lh ** 2
    return p / 2, np.sqrt(np.maximum(p * p - 4 * q, 0)) / 2
def embed_from_counts(C, rho, cnt=None):
    """координаты из порядка: t — из счётов прошлого/будущего (точно до 0.01), x — классическим многомерным шкалированием (одна ось) квадратов
    Δx² = Δt² − 2N/ρ (сравнимые, N — счёт интервала) и Δt² + 2|D|/ρ (несравнимые, |D| — ромб «встреча–слияние»). Каждое x — по тысячам отношений."""
    N, D, P, Pij = counts(C) if cnt is None else cnt
    th, _ = coords_from_counts(C, rho); dt2 = (th[None, :] - th[:, None]) ** 2
    import os; ae = float(os.environ.get('EA', '1')); rel = C | C.T; d2 = np.where(rel, dt2 - 2 * (np.where(C, N, N.T) + ae) / rho, dt2 + 2 * (np.maximum(D, 0) + ae) / rho); d2 = np.maximum(d2, 0); np.fill_diagonal(d2, 0)
    n = C.shape[0]; J = np.eye(n) - 1.0 / n; Bm = -0.5 * J @ d2 @ J; w, V = np.linalg.eigh(Bm); xs = V[:, -1] * np.sqrt(max(w[-1], 0))
    import os
    d = np.sqrt(d2); Wt = np.ones_like(d); np.fill_diagonal(Wt, 0)
    for it in range(int(os.environ.get('SMIT', '60'))):   # уточнение (1D SMACOF): x_i ← среднее (x_j + d_ij·знак(x_i − x_j))
        sg = np.sign(xs[:, None] - xs[None, :])
        thr = float(os.environ.get('SMTH', '1.0'))   # пары, где знак разности ещё не ясен (|Δx| < thr), в шаг не входят — иначе в центре «щель»
        Wq = Wt * (np.abs(xs[:, None] - xs[None, :]) > thr) if thr > 0 else Wt
        xs = ((Wq * (xs[None, :] + d * sg)).sum(1)) / np.maximum(Wq.sum(1), 1e-9)
    return th, xs, w[-1], w[-2]
def lightcone_coords(C, rho, cnt=None, iters=None, margin=None):
    """световые координаты из порядка: граница будущего конуса события — это световые лучи. Для событий k с v_k заметно больше v_i:
    k в будущем i ⟺ u_k > u_i — значит u_i между наибольшим u «не в будущем» и наименьшим u «в будущем»; так же для v. Начало — счёты (t) и шкалирование (x)."""
    import os
    th, xs, _, _ = embed_from_counts(C, rho, cnt); u = th - xs; v = th + xs
    iters = int(os.environ.get('LCIT', '12')) if iters is None else iters; mg = float(os.environ.get('LCMG', '0.3')) if margin is None else margin
    for it in range(iters):
        un, vn = u.copy(), v.copy()
        for which in (0, 1):
            a, b = (u, v) if which == 0 else (v, u)          # уточняем a по событиям с b_k > b_i + mg
            ok = b[None, :] > b[:, None] + mg                 # [i, k]
            fut = C & ok; nf = ok & ~C
            lo = np.where(nf, a[None, :], -np.inf).max(1); hi = np.where(fut, a[None, :], np.inf).min(1)
            good = np.isfinite(lo) & np.isfinite(hi) & (lo < hi); new = np.where(good, 0.5 * (lo + hi), a)
            if which == 0: un = new
            else: vn = new
        u, v = un, vn
    return 0.5 * (u + v), 0.5 * (v - u)
def coords_order(C, rho, cnt=None):
    """координаты из порядка (§57): t — по счётам прошлого/будущего; |x| — двумя оценками, у каждой своя сильная сторона: корни (точны вдали от центра,
    ошибка ~0.5/|x|) и шкалирование по всем отношениям (точно у центра); смешение плавное, вес корней |x|²/(|x|² + 16); знак — по шкалированию."""
    th, xa = coords_from_counts(C, rho); _, xs, _, _ = embed_from_counts(C, rho, cnt)
    w = xs ** 4 / (xs ** 4 + 5.5 ** 4); xm = (1 - w) * np.abs(xs) + w * xa   # вес — по шкалированию: у центра корни шумят
    return th, np.sign(xs) * xm
def tau2_refined(C, rho, N, floor):
    """τ² сравнимых пар: Δt и |x| из счётов; из двух вариантов |Δx| (те же / разные стороны) — тот, что сравним и ближе к счёту интервала."""
    th, xa = coords_from_counts(C, rho); dt = th[None, :] - th[:, None]
    o1 = dt ** 2 - (xa[None, :] - xa[:, None]) ** 2; o2 = dt ** 2 - (xa[None, :] + xa[:, None]) ** 2; tgt = 2 * (N + 0.5) / rho
    ch = np.where((o2 > 0) & (np.abs(o2 - tgt) < np.abs(o1 - tgt)), o2, o1)
    return np.maximum(ch, floor)
def form_from_commutator(C, rho, m, tau, K=None):
    """форма вакуума из порядка (§57): коммутатор порядка — запаздывающий пропагатор Джонстона K (сумма цепочек) — на сравнимых парах как функция интервала;
    по ней (A, m′) в K ≈ A·½J0(m′τ). Дальше форма W₊ однозначна: функция интервала, Im W₊ = K/2, положительная частота (дисперсионное соотношение
    W₊(σ²) = (1/π)∫dτ² Im W₊(τ²)/(τ² + σ²) даёт ровно K0 вне конуса и Y0 внутри)."""
    from scipy.linalg import solve_triangular
    from scipy.optimize import least_squares
    n = C.shape[0]
    if K is None: Phi = 0.5 * C.astype(float); K = solve_triangular(np.eye(n) + (m * m / rho) * Phi, Phi, lower=False, unit_diagonal=True)
    tv = tau[C]; kv = K[C]; bins = np.linspace(0, tv.max() * 0.7, 60); idx = np.digitize(tv, bins); mid, mk = [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() > 50: mid.append(tv[sel].mean()); mk.append(kv[sel].mean())
    mid, mk = np.array(mid), np.array(mk); sol = least_squares(lambda p: p[0] * 0.5 * j0(p[1] * mid) - mk, [1.0, m])
    return sol.x[0], sol.x[1]
def wplus_order(C, rho, m, a=1.0, cnt=None, Kord=None):
    N, D, P, Pij = counts(C) if cnt is None else cnt
    n = C.shape[0]; fut = C; past = C.T; inc = ~(fut | past); np.fill_diagonal(inc, False); W = np.zeros((n, n), complex)
    tau = np.sqrt(2 * (N + a) / rho)
    if EXACT_TAU is not None:
        import os
        NX = float(os.environ.get('NEXACT', '1e9')); tau = np.where(N < NX, EXACT_TAU, tau)   # контроль: точный τ только для пар с N < NEXACT
    import os
    if os.environ.get('OREF'): tau = np.sqrt(tau2_refined(C, rho, N, float(os.environ.get('OFL', '0.5')) / rho))
    if os.environ.get('OCOORD'):   # интервал по координатам из порядка (§57)
        th, xo = coords_order(C, rho, cnt); s2o = (xo[None, :] - xo[:, None]) ** 2 - (th[None, :] - th[:, None]) ** 2
        fl = float(os.environ.get('OFL', '0.5')) / rho
        tau = np.sqrt(np.maximum(-s2o, fl)); D = np.maximum(s2o, fl) * rho / 2 - a
        if os.environ.get('OKFORM'):
            A_, m_ = form_from_commutator(C, rho, m, tau, Kord); print('   форма из коммутатора порядка: A = %.4f, m′ = %.4f (m = %.4f)' % (A_, m_, m), flush=True)
            m = m_; AMP[0] = A_ if os.environ.get('OKFORM') == 'A' else 1.0
    W[fut] = -0.25 * y0(m * tau[fut]) + 0.25j * j0(m * tau[fut])
    tauT = tau.T; W[past] = -0.25 * y0(m * tauT[past]) - 0.25j * j0(m * tauT[past])
    sg = np.sqrt(2 * (np.maximum(D, 0) + a) / rho); W[inc] = k0(m * sg[inc]) / (2 * np.pi)
    W[np.eye(n, dtype=bool)] = k0(m * np.sqrt(2 * a / rho)) / (2 * np.pi)   # совпадение: как ближайшая пара
    return W * AMP[0]
