# СТАТУС: КАНОН (язык) — алгебра причинного порядка: инцидентная алгебра, «свет в квадрате = счёт», дефект света D(n), область прошлого (docs/algebra-doc.md).
"""Алгебра порядка в коде. Объекты — функции на парах (y ≺ x): ζ — все сравнимые, L — связи, ∗ — сумма по промежуточным событиям.
light_squared: (L∗L)(y,x) = число путей из двух связей; канон требует 3π на любой паре (первый порядок массы через связи = внутренний вес).
defect_growth: рост локального правила (связи + остановки) без и с поправкой счётом путей −(m²/ρ)c²(3π − N2) на парах n ≤ n_max.
domain_level: уровень атома на мирах разного радиуса (нужно лишь прошлое области чтения)."""
import math, numpy as np
from . import atom31f as Af, rules31 as Ru, worlds as Wd, propagate as Pr

def light_squared(rho=1.0, nx=25, H=16.0, R=8.0, dtmax=6.5, seed=2):
    X = Af.make_world(rho, H, R); X = X[np.argsort(X[:, 0], kind='stable')]; ptr, lk = Ru.links(X, rho)
    r = np.linalg.norm(X[:, 1:], axis=1); cand = np.nonzero((r < 1.5) & (X[:, 0] > H / 2 + 3) & (X[:, 0] < H / 2 + 5))[0]
    xs = np.random.default_rng(seed).choice(cand, min(nx, len(cand)), replace=False); rows = []
    for x in xs:
        N2 = {}
        for z in lk[ptr[x]:ptr[x + 1]]:
            for y in lk[ptr[z]:ptr[z + 1]]: N2[y] = N2.get(y, 0) + 1
        e = X[x] - X; past = (e[:, 0] > 0) & (e[:, 0] ** 2 - (e[:, 1:] ** 2).sum(1) > 1e-12) & (e[:, 0] < dtmax)
        W = np.nonzero((X[:, 0] > X[x, 0] - dtmax - 0.1) & (X[:, 0] < X[x, 0]))[0]; XW = X[W]
        for y in np.nonzero(past)[0]:
            a = XW - X[y]; n = int(((a[:, 0] > 0) & (a[:, 0] ** 2 - (a[:, 1:] ** 2).sum(1) > 1e-12) & past[W]).sum()); rows.append((n, N2.get(y, 0)))
    return np.array(rows)

def _growth(phi, t, prof, H):
    ed = np.arange(0, H + 1e-9, 1.0); kk = np.digitize(t, ed) - 1; ok = (kk >= 0) & (kk < len(ed) - 1); cnt = np.bincount(kk[ok], minlength=len(ed) - 1)
    amp = np.sqrt(np.bincount(kk[ok], np.abs(prof * phi)[ok] ** 2, minlength=len(ed) - 1) / np.maximum(cnt, 1)); tc = 0.5 * (ed[1:] + ed[:-1]); s = (tc > 2) & (tc < H - 1) & (cnt > 0)
    return float(np.polyfit(tc[s], np.log(amp[s] + 1e-300), 1)[0])

def defect_growth(rho=1.0, m=1.0, nmax=30, H=12.0, Rc=5.0, Rs=3.0):
    c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6)); X = Wd.gold31(rho, 'cylinder', H=H, Rc=Rc, Rs=Rs).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X)
    dt = X[None, :, 0] - X[:, None, 0]; U = dt * dt - ((X[None, :, 1:] - X[:, None, 1:]) ** 2).sum(2); C = ((dt > 0) & (U > 1e-12)).astype(np.float32); del dt, U
    Nn = C @ C; L = ((C > 0) & (Nn == 0)).astype(np.float32); N2 = L @ L
    r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; prof = np.exp(-0.45 * r); f = np.where(t < 0.45, prof, 0).astype(complex)
    Il, Jl = np.nonzero(L); gA = _growth(Pr.johnston31_respond(n, Il, Jl, rho, m, f), t, prof, H)
    Ic, Jc = np.nonzero((C > 0) & (Nn >= 1) & (Nn <= nmax)); D = 3 * math.pi - N2[Ic, Jc]
    gB = _growth(Pr.johnston31_respond(n, np.r_[Il, Ic], np.r_[Jl, Jc], rho, m, f, phase=np.r_[np.ones(len(Il)), -(m * m / rho) * c * D]), t, prof, H)
    return gA, gB, n

def domain_level(R, M, alpha=0.6, H=20.0, R_read=7.0):
    X = Af.make_world(1.0, H, R); W = Ru.World(X, 1.0, M, H, R).order_setup(alpha); W.at.R = R_read
    U = W.U_order; lev = lambda phi: Af.level_hinv(W.at, phi) if np.all(np.isfinite(phi)) else np.nan
    return Af._fixed_point(lambda e: lev(W.run(-(2 * e * U - U * U), f=W.f_order)), 0.85 * M, tol=1e-4, it=8), len(W.X)

def exact_local(rho=1.0, m=1.0, nmax=30, H=12.0, Rc=5.0, Rs=3.0):
    """K = G(I+bG)⁻¹: точный пропагатор локального правила, дающего канон. Таблица f(n) = среднее ΔK = K − cL по n ≤ nmax; частоты и рост:
    канон / связи + f(n) + остановки / Джонстон."""
    from scipy.special import j1
    from scipy.linalg import solve_triangular
    from . import hinv as Hv
    c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6)); b = -m * m / rho
    X = Wd.gold31(rho, 'cylinder', H=H, Rc=Rc, Rs=Rs).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X)
    dt = X[:, None, 0] - X[None, :, 0]; U = dt * dt - ((X[:, None, 1:] - X[None, :, 1:]) ** 2).sum(2); C = (dt > 0) & (U > 1e-12); del dt
    Nn = C.astype(np.float32) @ C.astype(np.float32); L = (C & (Nn == 0)).astype(np.float64); tau = np.sqrt(np.maximum(U, 0)); del U
    G = c * L + np.where(C, -m * j1(m * tau) / (4 * np.pi * np.maximum(tau, 1e-12)), 0.0); del tau
    dK = solve_triangular((np.eye(n) + b * G).T, G.T, lower=False, unit_diagonal=True).T - c * L
    r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; inner = r < Rc - 1.5; Q = C & inner[:, None] & inner[None, :]
    fn = np.array([dK[Q & (Nn == k)].mean() if (Q & (Nn == k)).sum() > 20 else 0.0 for k in range(nmax + 1)]); del dK
    prof = np.exp(-0.45 * r); f = np.where(t < 0.45, prof, 0).astype(complex); Il, Jl = np.nonzero(L.T)
    Ic, Jc = np.nonzero((C & (Nn <= nmax)).T); ph = np.r_[np.ones(len(Il)), fn[Nn.T[Ic, Jc].astype(int)] / c]
    def freq(phi):
        sh = np.linspace(0, Rc, 5); s = np.digitize(r, sh) - 1; ed = np.arange(1.0, H - 0.3, 0.4); kb = np.digitize(t, ed) - 1; Y = []
        for ch in range(4):
            ok = (s == ch) & (kb >= 0) & (kb < len(ed) - 1); cnt = np.bincount(kb[ok], minlength=len(ed) - 1)
            Y.append((np.bincount(kb[ok], phi[ok].real, minlength=len(ed) - 1) + 1j * np.bincount(kb[ok], phi[ok].imag, minlength=len(ed) - 1)) / np.maximum(cnt, 1))
        om, ga, w = Hv.pencil(np.array(Y), 0.4, 8); k = (np.abs(om) > 0.15) & (np.abs(om) < 3)
        return float(abs(om[np.nonzero(k)[0][0]])) if k.any() else np.nan
    out = {}
    for nm, phi in (('канон', G @ f), ('локальное', Pr.johnston31_respond(n, np.r_[Il, Ic], np.r_[Jl, Jc], rho, m, f, phase=ph)), ('джонстон', Pr.johnston31_respond(n, Il, Jl, rho, m, f))):
        out[nm] = (freq(phi), _growth(phi, t, prof, H))
    return out, fn / c

def phase_vs_E(M, field='links', rho=1.0, R=7.5, H=20.0, alpha=0.6, pre=8.0):
    """Развилка 3+1: уровень 1s БЕЗ энергии E (поле — фаза на каждом шаге канона по часам ядра) против канона со вставкой E.
    Ядро существует за `pre` единиц до пинка (поле включено заранее). Возвращает (E_cont, E_канон+E, E_без_E частица, E_без_E античастица)."""
    Af.AL = alpha; Af.A = 0.5
    XF = Af.make_world(rho, H + pre, R); WF = Ru.World(XF, rho, M, H + pre, R).order_setup(alpha); XF = WF.X
    rF = np.linalg.norm(XF[:, 1:], axis=1); UF = WF.U_order if field == 'links' else -alpha / np.sqrt(rF ** 2 + 0.25); del WF
    sub = XF[:, 0] >= pre; Xs = XF[sub].copy(); Xs[:, 0] -= Xs[:, 0].min(); Us = UF[sub]
    W = Ru.World(Xs, rho, M, H, R).order_setup(alpha); o = np.argsort(Xs[:, 0]); U = Us[o]; t = W.X[:, 0]
    lev = lambda phi: Af.level_hinv(W.at, phi) if np.all(np.isfinite(phi)) else np.nan
    E_A = Af._fixed_point(lambda E: lev(W.run(-(2 * E * U - U * U), f=W.f_order)), 0.85 * M, tol=3e-5, it=10)
    phi = Ru.run_phase(W, U, t); Ep = lev(np.conj(phi)); Ea = lev(phi)
    return Af.cont_level_hinv(M, R, H), E_A, Ep, Ea

def spin_flip(rho=2.0, M=None, R=7.5):
    """Ф7 первым порядком: поле «спин вниз», рождённое членом Паули из пинка «спин вверх». Эталон — r̂ по координатам и наклон самого поля связей по
    истинному r; из порядка — r̂ из GPS и наклон по радару ядра. Возвращает словарь {случай: (совпадение, отношение норм)}."""
    M = M or 1 / ((1 + 5 ** 0.5) / 2) ** 2; Af.AL = 0.6; Af.A = 0.5
    SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)
    sr = lambda v: v[:, 0, None, None] * SX + v[:, 1, None, None] * SY + v[:, 2, None, None] * SZ
    def slope(U, dist):
        e = np.linspace(0, 8, 33); c = (e[1:] + e[:-1]) / 2
        prof = np.array([U[(dist >= e[i]) & (dist < e[i + 1])].mean() if ((dist >= e[i]) & (dist < e[i + 1])).sum() > 20 else np.nan for i in range(32)]); q = np.isfinite(prof)
        dp = np.gradient(np.interp(c, c[q], prof[q]), c); dp = np.convolve(np.r_[dp[0], dp, dp[-1]], np.ones(3) / 3, 'valid'); return np.interp(np.nan_to_num(dist), c, np.maximum(dp, 0))
    W, obs = Ru.observed_world(M, 0.6, R, rho=rho); X = W.X; rr = np.linalg.norm(X[:, 1:], axis=1); ok = obs['ok']; m8 = ok & (rr > 1.5) & (rr < 6); U = W.U_order
    Rm = Ru.procrustes_check(obs['P'][m8], X[m8, 1:]); rg = (obs['P'] / np.maximum(np.linalg.norm(obs['P'], axis=1), 1e-9)[:, None]) @ Rm; rc = X[:, 1:] / np.maximum(rr, 1e-9)[:, None]
    lev = lambda phi: Af.level_hinv(W.at, phi) if np.all(np.isfinite(phi)) else np.nan
    E = Af._fixed_point(lambda e: lev(W.run(-(2 * e * U - U * U), f=W.f_order)), 0.85 * M, tol=3e-5, it=10); b = -(2 * E * U - U * U)
    def down(rhat, dUv):
        W.at.sr = sr(rhat); Bm = np.ascontiguousarray((b[:, None, None] * W.at.eye + 1j * dUv[:, None, None] * W.at.sr) / W.rev[:, None, None], dtype=np.complex128)
        f = np.ascontiguousarray(W.f_order * (W.rev.min() / W.rev)[:, None], dtype=np.complex128)
        return Ru._sweep(W.X, W.ptr, W.lk, W.lw, W.ug, W.wg, W.du, f, Bm)[:, 1]
    mask = (X[:, 0] > 4) & (rr < 6); dT = slope(U, rr); ref = down(rc, dT)[mask]; out = {'E': E}
    for nm, rh_, dv in (('gps_true', rg, dT), ('order', rg, slope(U, obs['D'])), ('formula', rc, W.at.dU)):
        a = down(rh_, dv)[mask]; out[nm] = (float(abs(np.vdot(ref, a)) / np.linalg.norm(ref) / np.linalg.norm(a)), float(np.linalg.norm(a) / np.linalg.norm(ref)))
    Af.AL = 0.45; return out

def moving_nucleus(v, M=0.618, H=20.0, R=8.5, alpha=0.6):
    """Ф8, первый шаг: ядро движется со скоростью v (заданный путь). Поле — фаза на шагах по часам ядра (A = U′u), без E. Уровень читается радаром
    движущейся цепочки ядра (по её часам) и по лабораторному времени. Возвращает (E по часам ядра, E по лаб. времени, γ)."""
    import math
    from . import hinv as Hv
    Af.AL = alpha; Af.A = 0.5
    X = Af.make_world(1.0, H, R); W = Ru.World(X, 1.0, M, H, R).order_setup(alpha); X = W.X; t = X[:, 0]; n = len(X)
    g = 1 / math.sqrt(1 - v * v); x0 = -v * H / 2
    par = g * (X[:, 1] - x0 - v * t); rp = np.sqrt(par ** 2 + X[:, 2] ** 2 + X[:, 3] ** 2); U = -alpha / np.sqrt(rp ** 2 + 0.25); Tn = g * (t - v * X[:, 1])
    f = np.zeros((n, 2), complex); f[:, 0] = np.where(t < 0.45, np.exp(-alpha * M * np.sqrt((X[:, 1] - x0) ** 2 + X[:, 2] ** 2 + X[:, 3] ** 2)), 0)
    phi = np.conj(Ru.run_phase(W, U, Tn, f=f))
    d = np.sqrt((X[:, 1] - (x0 + v * t)) ** 2 + X[:, 2] ** 2 + X[:, 3] ** 2); idx = np.nonzero(d < 0.5)[0]; idx = idx[np.argsort(t[idx])]; ch = [idx[0]]
    for i in idx[1:]:
        e = X[i] - X[ch[-1]]
        if e[0] > 0 and e[0] ** 2 - (e[1:] ** 2).sum() > 1e-12: ch.append(i)
    ch = np.array(ch); clk = Ru.chain_clock(X, ch); Tr, D, ok = Ru.radar_dist(X, ch, clk)
    def lv(T, Dd, span):
        Y, dtb = Ru.radar_channels(phi, T, Dd, span, 6.0); om, ga, w = Hv.pencil(Y, dtb, 8); k = (om > 0.05) & (om < M) & (np.abs(ga) < 0.12)
        return float(om[np.nonzero(k)[0][0]]) if k.any() else np.nan
    E_own = lv(Tr - np.nanmin(Tr), D, np.nanmax(Tr) - np.nanmin(Tr)); E_lab = lv(t, d, H); Af.AL = 0.45
    return E_own, E_lab, g
