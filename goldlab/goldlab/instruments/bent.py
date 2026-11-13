"""ИЗОГНУТЫЙ СРЕЗ — приборы (журнал track31-doc §21–§23, §511): срезы по закону (Шварцшильд снаружи, звезда постоянной плотности внутри и снаружи), мир на срезе
(world.bent) и линейка из порядка — расстояния на срезе (instruments.slice.slice_build) против площадных координат. Линейка видит пространственную часть метрики:
D/|Δx| − 1 ≈ ½(h − 1)·cos²α (α — угол пары к радиусу); у Эйнштейна h − 1 = 2m(r)/r, m(r) — масса внутри r ⇒ подгонка δ = a(L) + β·u + γ·u·cos²α, u = m(r)/r: γ = 1."""
import math, os, numpy as np
from goldlab.world import bent as WB
from goldlab.world.core import r_for_density

def schwarzschild(M, omega=0.4, r_in=1.8, r_out=20.0, n=2000):
    r = np.linspace(r_in, r_out, n); return WB.embed(r, 1 - 2 * M / r, 1 / (1 - 2 * M / r), omega, M)
def star(M, Rs, omega=0.25, r_out=20.0, n=4000):
    """звезда постоянной плотности (внутренний Шварцшильд): m(r) = M·r³/Rs³ внутри; √f = 3/2·√(1 − 2M/Rs) − 1/2·√(1 − 2Mr²/Rs³); снаружи — Шварцшильд."""
    r = np.linspace(0.0, r_out, n); m = np.where(r < Rs, M * r ** 3 / Rs ** 3, M); h = 1 / (1 - 2 * m / np.maximum(r, 1e-12)); h[0] = 1.0
    sf = np.where(r < Rs, 1.5 * math.sqrt(1 - 2 * M / Rs) - 0.5 * np.sqrt(1 - 2 * M * r ** 2 / Rs ** 3), np.sqrt(1 - 2 * M / np.maximum(r, 1e-12)))
    tab = WB.embed(r, sf ** 2, h, omega, M); tab['m'] = m; tab['Rs'] = Rs; return tab
def world(tab, omega, c, h, rho, seed=0, disp=0.75):
    """события на срезе в ромбе полувысоты h около c (4 числа: t, x, y, z): объемлющие 7D координаты."""
    rs = np.random.default_rng(seed); cut = WB.Cut(tab, omega); Lm = WB.lattice_iso(rs); sh = np.concatenate([rs.uniform(0, 400, 4), rs.uniform(-3, 3, 4)])
    rc = np.linalg.norm(c[1:]); return WB.points(cut, np.asarray(c, float), h, Lm, sh, r_for_density(rho, 4), max(rc - h - 1, 0.0), rc + h + 1, disp=disp)
def ruler_fit(B, mfun, R, lo=1.5, hi=4.0):
    """подгонка линейки по парам событий среза: δ = D/|Δx| − 1 = a(L) + β·u + γ·u·cos²α, u = m(r)/r в середине пары. (γ, ошибка, β, ошибка, пар, разброс)."""
    X = np.array(B['XA'])[:, 1:4]; D = np.array(B['Dord'], float); n = len(X); iu = np.triu_indices(n, 1)
    dx = X[iu[1]] - X[iu[0]]; L = np.linalg.norm(dx, axis=1); mid = 0.5 * (X[iu[1]] + X[iu[0]]); rm = np.linalg.norm(mid, axis=1)
    c = np.abs((dx * mid).sum(1)) / np.maximum(L * rm, 1e-12); d = D[iu]; cen = np.median(X, 0); inner = np.linalg.norm(X - cen, axis=1) < R - 0.6
    ok = np.isfinite(d) & (L > lo) & (L < hi) & inner[iu[0]] & inner[iu[1]] & (rm > 0.3)
    dl = d[ok] / L[ok] - 1; u = mfun(rm[ok]) / rm[ok]; c2 = c[ok] ** 2; Lb = np.digitize(L[ok], np.linspace(lo, hi, 6))
    A = np.stack([(Lb == k).astype(float) for k in np.unique(Lb)] + [u, u * c2], 1); coef, *_ = np.linalg.lstsq(A, dl, rcond=None); res = dl - A @ coef
    cov = np.linalg.inv(A.T @ A) * res.var(); return coef[-1], math.sqrt(cov[-1, -1]), coef[-2], math.sqrt(cov[-2, -2]), int(ok.sum()), float(res.std())

def split(Mf, Mh, omega=0.4, r_in=1.8, r_out=20.0, n=2000):
    """развязанный срез (калибровка приборов, §23): ход часов f = 1 − 2M_f/r и пространство h = 1/(1 − 2M_h/r) задаются независимо. Не решение уравнений."""
    r = np.linspace(r_in, r_out, n); return WB.embed(r, 1 - 2 * Mf / r, 1 / (1 - 2 * Mh / r), omega, max(Mf, Mh))

# ---------- часы из счёта (§21, clock31): собственное время неподвижного наблюдателя — счётом интервала ----------
def clock(X, rho, c, Dt, Rs, tol0=0.3, tolD=0.3, dx=0.8):
    """часы у точки c (x, y, z): событие a около t = 0 в шаре Rs и события b на слое t ≈ Dt; τ̂(a, b) = (24N/πρ)^{1/4}, N = |{z: a ≺ z ≺ b}|;
    неподвижный наблюдатель — максимум τ̂ по b. Возвращает строки (r, τ̂/Δt, x, y, z)."""
    from goldlab.instruments.slice import rel_rows
    t = X[:, 0]; xs = X[:, 1:4]; c = np.asarray(c, float); A = np.nonzero((np.abs(t) < tol0) & (np.linalg.norm(xs - c, axis=1) < Rs))[0]; Bc = np.nonzero(np.abs(t - Dt) < tolD)[0]; out = []
    for a in A:
        bb = Bc[np.linalg.norm(xs[Bc] - xs[a], axis=1) < dx]
        if len(bb) < 3: continue
        fa = rel_rows(X, np.array([a]))[0]; pb = rel_rows(X, np.arange(len(X)), bb); N = (pb & fa[:, None]).sum(0); tau = (24 * N / (math.pi * rho)) ** 0.25
        j = int(np.argmax(tau)); out.append((np.linalg.norm(xs[a]), tau[j] / (t[bb[j]] - t[a]), *xs[a]))
    return np.array(out)

# ---------- правило вакуума — закон среза, сказанный счётом (golden-doc, horizon-two-doc §2, §512) ----------
def diamonds(X, cut, centers, tau, rho, boost=None):
    """причинные ромбы на срезе: вершины p, q — точки среза (cut.surf), центр — (t0, x0); в покое — по времени Киллинга с собственной высотой tau,
    с бустом — быстрота boost = (v, n̂) в местной ортонормированной рамке (радиальная масштабируется на √h, время на √f). Порядок — «разность в конусе» в объемлющем.
    δ = N/(ρπτ⁴/24) − 1 на каждый ромб (по Гиббонсу — Солодухину δ = −Rτ²/180 + R_uu·τ²/30)."""
    out = []; Xs = X
    for (t0, x0) in centers:
        x0 = np.asarray(x0, float); r0 = np.linalg.norm(x0); f0 = float(np.interp(r0, cut.c['r'], cut.c['f'])); h0 = float(np.interp(r0, cut.c['r'], cut.c['h']))
        u = np.array([1 / math.sqrt(f0), 0, 0, 0]) * tau / 2                                  # половина собственной высоты по времени Киллинга
        if boost is not None:
            v, nh = boost; g = 1 / math.sqrt(1 - v * v); nh = np.asarray(nh, float); rh = x0 / max(r0, 1e-12)
            par = (nh @ rh) * rh; per = nh - par; sp = par / math.sqrt(h0) + per                     # в координатах: радиальная единица = 1/√h
            u = np.concatenate([[g / math.sqrt(f0)], g * v * sp]) * tau / 2
        pp = np.concatenate([[t0], x0]) - u; qq = np.concatenate([[t0], x0]) + u
        P = cut.surf(np.array([pp[0]]), pp[None, 1:])[0]; Q = cut.surf(np.array([qq[0]]), qq[None, 1:])[0]
        d1 = Xs - P; d2 = Q - Xs
        ins = (d1[:, 0] > 0) & (d1[:, 0] ** 2 - (d1[:, 1:] ** 2).sum(1) > 0) & (d2[:, 0] > 0) & (d2[:, 0] ** 2 - (d2[:, 1:] ** 2).sum(1) > 0)
        dq = Q - P; tau_ch = math.sqrt(max(dq[0] ** 2 - (dq[1:] ** 2).sum(), 0))                # собственная высота по хорде (сверка)
        out.append((r0, ins.sum() / (rho * math.pi * tau ** 4 / 24) - 1, tau_ch))
    return np.array(out)

# ---------- приборы §21 (gamma31, clock31) в прежней записи: тело в начале координат, мир — около (0, r0, 0, 0) ----------
split_cut = split
def bent_world(M, r0, h, rho, seed=0, omega=0.4, cut=None):
    """мир около c = (0, r0, 0, 0): срез Шварцшильда массы M (или таблица cut), при M = 0 и без cut — плоский (то же правило окна)."""
    if cut is None:
        if M > 0: cut = schwarzschild(M, omega, r_in=max(1.02 * 2 * M, 0.05), r_out=r0 + h + 6)
        else: rr = np.linspace(0.0, r0 + h + 6, 400); cut = WB.embed(rr, np.ones_like(rr), np.ones_like(rr), omega)
    return world(cut, omega, np.array([0.0, r0, 0.0, 0.0]), h, rho, seed=seed)
def pairs_fit(B, Mfit, R, lo=1.5, hi=4.0):
    X = np.array(B['XA'])[:, 1:4]; D = np.array(B['Dord'], float); n = len(X); iu = np.triu_indices(n, 1)
    dx = X[iu[1]] - X[iu[0]]; L = np.linalg.norm(dx, axis=1); mid = 0.5 * (X[iu[1]] + X[iu[0]]); rm = np.linalg.norm(mid, axis=1)
    c = np.abs((dx * mid).sum(1)) / np.maximum(L * rm, 1e-12); d = D[iu]
    cen = np.median(X, 0); inner = np.linalg.norm(X - cen, axis=1) < R - 0.6
    ok = np.isfinite(d) & (L > lo) & (L < hi) & inner[iu[0]] & inner[iu[1]]
    dl = d[ok] / L[ok] - 1; u = Mfit / rm[ok]; c2 = c[ok] ** 2; Lb = np.digitize(L[ok], np.linspace(lo, hi, 6))
    cols = [(Lb == k).astype(float) for k in np.unique(Lb)] + [u, u * c2]
    A = np.stack(cols, 1); coef, *_ = np.linalg.lstsq(A, dl, rcond=None); res = dl - A @ coef
    cov = np.linalg.inv(A.T @ A) * res.var()
    if os.environ.get('PROFILE', '0') == '1':                                                                  # профиль по r: δ после поправок по длине, радиальные (cos² > ½) и касательные пары
        A0 = A[:, :-2]; c0, *_ = np.linalg.lstsq(A0, dl, rcond=None); r0_ = dl - A0 @ c0; rr = rm[ok]; prof = []
        for a_, b_ in [(0.8, 1.4), (1.4, 2.0), (2.0, 2.6), (2.6, 3.2)]:
            m = (rr >= a_) & (rr < b_); prof.append((0.5 * (a_ + b_), r0_[m & (c2 > 0.5)].mean() if (m & (c2 > 0.5)).any() else np.nan, r0_[m & (c2 < 0.5)].mean() if (m & (c2 < 0.5)).any() else np.nan))
        print('   профиль δ(r) (радиальные / касательные пары): ' + '; '.join('r≈%.1f: %+.4f / %+.4f' % p for p in prof), flush=True)
    return coef[-1], math.sqrt(cov[-1, -1]), coef[-2], math.sqrt(cov[-2, -2]), ok.sum(), res.std()

def clock_at(X, rho, r0, Dt, Rs, tol0=0.3, tolD=0.3, dx=0.8):
    from goldlab.instruments.slice import rel_rows
    t = X[:, 0]; xs = X[:, 1:4]; c = np.array([r0, 0, 0])
    A = np.nonzero((np.abs(t) < tol0) & (np.linalg.norm(xs - c, axis=1) < Rs))[0]
    Bc = np.nonzero(np.abs(t - Dt) < tolD)[0]
    out = []
    for a in A:
        bb = Bc[np.linalg.norm(xs[Bc] - xs[a], axis=1) < dx]
        if len(bb) < 3: continue
        fa = rel_rows(X, np.array([a]))[0]                                                                      # будущее a
        pb = rel_rows(X, np.arange(len(X)), bb)                                                                # [z, b]: z ≺ b
        N = (pb & fa[:, None]).sum(0); tau = (24 * N / (math.pi * rho)) ** 0.25
        j = int(np.argmax(tau)); out.append((np.linalg.norm(xs[a]), tau[j] / (t[bb[j]] - t[a]), *xs[a]))   # по времени Киллинга между a и лучшим b; дальше — место часов (для показа)
    return np.array(out)

