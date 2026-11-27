# Геометрия причинного порядка 3+1: наблюдатели-цепочки, радар, GPS, часы из счёта (вынесено из rules31, §812/G14).
# Движок-НЕзависимые функции: принимают координаты X + цепи, не зависят от World/ExchangeWorld. Активный frame_symmetry31 (§779).
import math, numpy as np, numba

def retina_world(H, R, r1, rho_in, rho_out=1.0, shift=None):
    """сетчатка: внутри шара r1 — кристалл плотности rho_in (то же окно тени, больше радиус), снаружи — rho_out. Возвращает X и местную плотность."""
    from . import regions as Wd
    A = Wd.gold31(rho_out, 'cylinder', H=H, Rc=R, Rs=99.0, shift=shift).X; A = A[np.linalg.norm(A[:, 1:], axis=1) >= r1]
    B = Wd.gold31(rho_in, 'cylinder', H=H, Rc=r1, Rs=99.0, shift=shift).X; B = B[np.linalg.norm(B[:, 1:], axis=1) < r1]
    X = np.vstack([A, B]); rev = np.r_[np.full(len(A), rho_out), np.full(len(B), rho_in)]; return X, rev



# ---------------- атом из порядка (dirac-doc §36, роадмап п. 3а) ----------------
def nucleus(X, r_n=1.0):
    """Ф1: ядро — события в трубке r < r_n; заряд — их число: g = ρ̄·T/N на каждом событии ядра (Σg за единицу времени = ρ̄ — единица заряда)."""
    r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; nuc = r < r_n; T = np.ptp(t)
    g = np.where(nuc, 1.0, 0.0); g *= (len(X) / (np.pi * 4 / 3 * (r.max() ** 3) * T)) * T / max(nuc.sum(), 1)   # ρ̄ — средняя плотность мира (счёт)
    return g, nuc

def kick(X, r_k=2.0, t_k=1.0):
    """Ф2: пинок — горстка событий у начала (t < t_k, r < r_k), каждому по единице."""
    r = np.linalg.norm(X[:, 1:], axis=1); m = (X[:, 0] < t_k) & (r < r_k)
    f = np.zeros((len(X), 2), complex); f[m, 0] = 1.0; return f

def axis_chain(X, r_c=0.2):
    """цепочка ядра: события на оси (одинаковое место — все сравнимы); номер в цепочке — тик часов ядра."""
    r = np.linalg.norm(X[:, 1:], axis=1); idx = np.nonzero(r < r_c)[0]; idx = idx[np.argsort(X[idx, 0])]
    keep = [idx[0]]
    for i in idx[1:]:
        d = X[i] - X[keep[-1]]
        if d[0] > 0 and d[0] ** 2 - (d[1:] ** 2).sum() > 1e-12: keep.append(i)
    return np.array(keep)

@numba.njit(parallel=True)
def _radar(X, chain):
    n = X.shape[0]; L = len(chain); P = np.full(n, -1.0); Q = np.full(n, -1.0)
    for x in numba.prange(n):
        p = -1; q = -1
        for k in range(L):
            c = chain[k]; dt = X[x, 0] - X[c, 0]; d2 = (X[x, 1] - X[c, 1]) ** 2 + (X[x, 2] - X[c, 2]) ** 2 + (X[x, 3] - X[c, 3]) ** 2
            if dt > 0 and dt * dt > d2: p = k
            if dt < 0 and dt * dt > d2 and q < 0: q = k
        P[x] = p; Q[x] = q
    return P, Q

def radar(X, chain):
    """Ф3: радар по цепочке ядра (только порядок): p — последний тик в прошлом x, q — первый в будущем. Время T = (p + q)/2, расстояние D = (q − p)/2 (в тиках)."""
    P, Q = _radar(np.ascontiguousarray(X, np.float64), chain); ok = (P >= 0) & (Q >= 0)
    return np.where(ok, (P + Q) / 2, np.nan), np.where(ok, (Q - P) / 2, np.nan)

def order_channels(phi, T, D, nsh=6, Dmax=None, t0=2.0):
    """каналы прибора из порядка: слои по радарному расстоянию, отсчёты — тики часов ядра."""
    ok = np.isfinite(T); Dmax = Dmax or np.nanpercentile(D, 70); edges = np.linspace(0, Dmax, nsh + 1)
    sh = np.digitize(D, edges) - 1; Tb = np.floor(T * 2) / 2; ts = np.arange(max(t0, np.nanmin(Tb)), np.nanmax(Tb) - 1, 0.5); Y = []
    for c in range(nsh):
        row = []
        for tt in ts:
            m = ok & (sh == c) & (Tb == tt); row.append(phi[m].mean() * (edges[c + 1] ** 3 - edges[c] ** 3) if m.any() else np.nan)
        Y.append(row)
    Y = np.array(Y, complex); good = np.all(np.isfinite(Y), axis=0); return Y[:, good], 0.5

def modes_any(Y, dt, K=8):
    from goldlab.instruments import hinv as Hv
    om, ga, w = Hv.pencil(Y, dt, K); return om, ga, w

def dt_stencil(X, tmax=2.5, T=None, order=1):
    """трафарет производной по времени в x по прошлым сравнимым соседям с dt < tmax: МНК φ_y ≈ φ_x − ∂tφ·Δt − ∇φ·Δx (T — своё время, если задано)."""
    from scipy.spatial import cKDTree
    t = X[:, 0] if T is None else T; tree = cKDTree(X[:, 1:]); n = len(X); P = [0]; I = []; Wt = []
    for x in range(n):
        cand = np.array(tree.query_ball_point(X[x, 1:], tmax)); 
        if len(cand) == 0: P.append(len(I)); continue
        d = X[x] - X[cand]; ok = (d[:, 0] > 0) & (d[:, 0] < tmax) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 0)
        ys = cand[ok]
        if len(ys) >= (5 if order == 1 else 10):
            dtv = t[x] - t[ys]; dxv = X[ys, 1:] - X[x, 1:]
            A = np.c_[dtv, -dxv] if order == 1 else np.c_[dtv, -dxv, -dtv ** 2 / 2, dtv[:, None] * dxv, -(dxv ** 2).sum(1)[:, None] / 2]   # второй порядок: Δt², Δt·Δx, |Δx|²
            pinv = np.linalg.pinv(A); I.extend(ys.tolist()); Wt.extend(pinv[0].tolist())
        P.append(len(I))
    return np.array(P, np.int64), np.array(I, np.int64), np.array(Wt)

def nv_of(n, tab):
    """ρV по числу событий в интервале: таблица кристалла (n ≤ 20000), дальше — тот же наклон (счёт ≈ объём, поправка < 1.3 %)."""
    L = len(tab) - 1
    return tab[n] if n <= L else n * tab[L] / L

# ---------------- Ф3/Ф7: GPS по четырём цепям (как в gps-doc: радар по цепи — счётом; положение — пересечение сфер) ----------------
def observer_chain(X, a, r_t=0.8):
    """цепочка наблюдателя у точки a: события в трубке |x − a| < r_t по времени, каждое следующее — в будущем предыдущего."""
    d = np.linalg.norm(X[:, 1:] - np.asarray(a, float), axis=1); idx = np.nonzero(d < r_t)[0]; idx = idx[np.argsort(X[idx, 0])]
    keep = [idx[0]]
    for i in idx[1:]:
        e = X[i] - X[keep[-1]]
        if e[0] > 0 and e[0] ** 2 - (e[1:] ** 2).sum() > 1e-12: keep.append(i)
    return np.array(keep)

def _tau_count(X, a, b, rho, tab):
    e1 = X - X[a]; e2 = X[b] - X
    n = int(((e1[:, 0] > 0) & (e1[:, 0] ** 2 - (e1[:, 1:] ** 2).sum(1) > 1e-12) & (e2[:, 0] > 0) & (e2[:, 0] ** 2 - (e2[:, 1:] ** 2).sum(1) > 1e-12)).sum())
    return float((24 * nv_of(n, tab) / (math.pi * rho)) ** 0.25) if n > 0 else 0.0

def chain_clock(X, chain, rho=1.0, m=8):
    """собственное время тиков цепочки из счёта интервалов. Ограниченный мир режет длинные интервалы (их ромб шире мира), поэтому часы
    складываются из коротких отрезков: τ(k) = τ(опорный тик) + τ(опорный, k), опорные тики через m (ромб отрезка внутри мира)."""
    import os
    tab = np.load(os.path.join(os.path.dirname(__file__), 'data', 'nv_table_gold31.npy')); out = np.zeros(len(chain)); base = 0
    for k in range(1, len(chain)):
        out[k] = out[base] + _tau_count(X, chain[base], chain[k], rho, tab)
        if k - base == m: base = k
    return np.maximum.accumulate(out)

def radar_dist(X, chain, clk):
    """радарные показания цепи в её собственных часах: t = (τ_p + τ_f)/2, r = (τ_f − τ_p)/2 (нуль часов — первый тик, сдвиг на r не влияет)."""
    P, Q = _radar(np.ascontiguousarray(X, np.float64), chain); ok = (P >= 0) & (Q >= 0)
    p = np.where(ok, clk[np.maximum(P, 0).astype(int)], np.nan); q = np.where(ok, clk[np.maximum(Q, 0).astype(int)], np.nan)
    return (p + q) / 2, (q - p) / 2, ok

def cos_theta_order(X, chain, clk, pairs, rho=1.0, tab=None):
    """КИРПИЧ СПИНА (§38, dirac-doc): cos угла ПРИ ЯДРЕ между сравнимыми парами (j≺i) ИЗ ПОРЯДКА — радар (T,D) по цепи
    ядра с часами из счёта + τ² интервала из счёта: cos θ = (D_i²+D_j²−(T_i−T_j)²+τ²_ji)/(2D_iD_j) (закон косинусов +
    интервал σ²=ΔT²−|Δr|²). Замена координатного r̂_x·r̂_y для спин-орбиты (вес 2-го порядка dU_x·dU_y·cos θ_xy на парах).
    Корреляция с истинным ~0.949 (§38); точность ограничена грубостью радара (тик ядра) и шумом счёта интервала, есть
    систематический сдвиг ~0.1 (калибровка для количественного спина — открыто). nan если радар/интервал недоступны.
    pairs — массив (i,j), j≺i (сравнимы); возвращает массив cos θ по парам."""
    T, D, ok = radar_dist(X, chain, clk)
    if tab is None:
        import os
        tab = np.load(os.path.join(os.path.dirname(__file__), 'data', 'nv_table_gold31.npy'))
    out = np.full(len(pairs), np.nan)
    for k, (i, j) in enumerate(pairs):
        if not (ok[i] and ok[j]) or D[i] <= 0 or D[j] <= 0: continue
        tau = _tau_count(X, j, i, rho, tab)
        if tau <= 0: continue
        out[k] = (D[i] ** 2 + D[j] ** 2 - (T[i] - T[j]) ** 2 + tau ** 2) / (2 * D[i] * D[j])
    return out

def anchor_frame(X, chains, Rs):
    """стоянки цепей из порядка: расстояние d_ij — радар цепи i по событиям цепи j (медиана); кадр: цепь 0 в нуле, 1 на оси x, 2 в плоскости xy, 3 сверху.
    Выбор осей — калибровка (поворот), не данные."""
    k = len(chains); D = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i != j: D[i, j] = np.nanmedian(Rs[i][chains[j][len(chains[j]) // 4: 3 * len(chains[j]) // 4]])
    D = (D + D.T) / 2; A = np.zeros((k, 3)); A[1, 0] = D[0, 1]
    for j in range(2, k):
        x = (D[0, j] ** 2 - D[1, j] ** 2 + D[0, 1] ** 2) / (2 * D[0, 1])
        if j == 2: A[2, :2] = x, math.sqrt(max(D[0, 2] ** 2 - x * x, 0)); continue
        y = (D[0, j] ** 2 - D[2, j] ** 2 + A[2, 0] ** 2 + A[2, 1] ** 2 - 2 * x * A[2, 0]) / (2 * A[2, 1])
        z = math.sqrt(max(D[0, j] ** 2 - x * x - y * y, 0))
        if j > 3 and abs(np.linalg.norm(np.array([x, y, z]) - A[3]) - D[3, j]) > abs(np.linalg.norm(np.array([x, y, -z]) - A[3]) - D[3, j]): z = -z
        A[j] = x, y, z
    return A, D

def gps(X, chains, clocks, kmin=4):
    """положение событий по цепям только из порядка: радар каждой цепи → сферы; стоянки — anchor_frame; пересечение — МНК по разностям
    по тем цепям, что видят событие (не меньше kmin). Возвращает (T по часам цепи 0, Xyz в кадре цепей, невязка |X − a_0| − r_0, маска, стоянки)."""
    out = [radar_dist(X, c, k) for c, k in zip(chains, clocks)]; Ts = [o[0] for o in out]; Rs = np.stack([o[1] for o in out], 1)
    seen = np.stack([o[2] for o in out], 1); A, D = anchor_frame(X, chains, [o[1] for o in out])
    ok = seen[:, 0] & (seen.sum(1) >= kmin); Xyz = np.full((len(X), 3), np.nan)
    codes = seen @ (1 << np.arange(seen.shape[1]))
    for cde in np.unique(codes[ok]):
        rows = np.nonzero(ok & (codes == cde))[0]; use = np.nonzero(seen[rows[0]])[0]; a0 = use[0]; rest = use[1:]
        M = 2 * (A[rest] - A[a0]); R2 = Rs[np.ix_(rows, use)] ** 2
        rhs = (R2[:, :1] - R2[:, 1:]) + ((A[rest] ** 2).sum(1) - (A[a0] ** 2).sum())[None, :]
        Xyz[rows] = np.linalg.lstsq(M, rhs.T, rcond=None)[0].T
    res = np.linalg.norm(Xyz - A[0], axis=1) - Rs[:, 0]
    return Ts[0], Xyz, res, ok, A

def procrustes_check(P, Q):
    """ТОЛЬКО ДЛЯ ПРОВЕРКИ: наилучший поворот кадра цепей на истинные оси (Q — координаты кристалла)."""
    U, _, Vt = np.linalg.svd(P.T @ Q); Rm = U @ Vt
    if np.linalg.det(Rm) < 0: U[:, -1] *= -1; Rm = U @ Vt
    return Rm

def radar_channels(phi, T, D, H, R, nsh=6, dtb=0.5):
    """Ф3 прибор из порядка: слои по радарному расстоянию до ядра, отсчёты по часам ядра; отсчёт канала — СУММА φ по событиям слоя
    (число событий само несёт объём: ρ·dV — счёт вместо формулы объёма)."""
    ok = np.isfinite(T) & np.isfinite(D); shells = np.linspace(0, R, nsh + 1); sh = np.digitize(np.nan_to_num(D, nan=-1), shells) - 1
    ed = np.arange(1.5, H - 0.3 + 1e-9, dtb); kb = np.digitize(np.nan_to_num(T, nan=-1), ed) - 1; Y = []
    for c in range(nsh):
        m = ok & (sh == c) & (kb >= 0) & (kb < len(ed) - 1)
        Y.append(np.bincount(kb[m], phi[m].real, minlength=len(ed) - 1) + 1j * np.bincount(kb[m], phi[m].imag, minlength=len(ed) - 1))
    return np.array(Y), dtb
