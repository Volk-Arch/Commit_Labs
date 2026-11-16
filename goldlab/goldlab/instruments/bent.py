"""ИЗОГНУТЫЙ СРЕЗ — приборы (журнал track31-doc §21–§23, §511): срезы по закону (Шварцшильд снаружи, звезда постоянной плотности внутри и снаружи), мир на срезе
(world.bent) и линейка из порядка — расстояния на срезе (instruments.slice.slice_build) против площадных координат. Линейка видит пространственную часть метрики:
D/|Δx| − 1 ≈ ½(h − 1)·cos²α (α — угол пары к радиусу); у Эйнштейна h − 1 = 2m(r)/r, m(r) — масса внутри r ⇒ подгонка δ = a(L) + β·u + γ·u·cos²α, u = m(r)/r: γ = 1."""
import math, os, numpy as np
from goldlab.world import bent as WB
from goldlab.world.core import r_for_density

# ---------- G в мире: масса тела → форма среза (§538) ----------
def planck(rho):
    """длина Планка в единицах мира плотности ρ: ℓ_P = ā₄/(ā₄/ℓ_P); ā₄ = ρ^(−1/4) — шаг всех событий 4D, ā₄/ℓ_P — наведённая G башни (цена вакуума за кривизну, instruments.unit)."""
    from goldlab.instruments.unit import unit
    return rho ** -0.25 / unit()['a']

def body_mass(N, sort='e'):
    """масса тела из N частиц сорта sort (ГэВ) — массы с кристалла (instruments.masses → world.particle)."""
    from goldlab.instruments import masses; from goldlab.world import particle
    masses.use_in_world(); return N * particle.crystal_mass(sort)

def body_M(N, sort='e', rho=1.0):
    """гравитационный радиус тела /2 в единицах мира: M = G·m = ℓ_P·m/M_P (ħ = c = 1; M_P = 1.22·10¹⁹ ГэВ — перевод ГэВ ↔ ℓ_P, тот же, что у зерна)."""
    from goldlab.physics.sm_running import MP
    return planck(rho) * body_mass(N, sort) / MP

def body_from_env(rho, var='BODY', sort_var='SORT'):
    """тела опыта из окружения: BODY = «N₁,N₂,…» — числа частиц сорта SORT (по умолчанию e); 0 — мир без массы. Возвращает [(N, M)] — M из G мира (body_M)."""
    import os
    sort = os.environ.get(sort_var, 'e'); out = []
    for v in os.environ[var].split(','):
        N = float(v); out.append((N, 0.0 if N == 0 else body_M(N, sort, rho)))
    return out

def schwarzschild(M, omega=0.4, r_in=1.8, r_out=20.0, n=2000):
    r = np.linspace(r_in, r_out, n); return WB.embed(r, 1 - 2 * M / r, 1 / (1 - 2 * M / r), omega, M)
def star(M, Rs, omega=0.25, r_out=20.0, n=4000):
    """звезда постоянной плотности (внутренний Шварцшильд): m(r) = M·r³/Rs³ внутри; √f = 3/2·√(1 − 2M/Rs) − 1/2·√(1 − 2Mr²/Rs³); снаружи — Шварцшильд."""
    r = np.linspace(0.0, r_out, n); m = np.where(r < Rs, M * r ** 3 / Rs ** 3, M); h = 1 / (1 - 2 * m / np.maximum(r, 1e-12)); h[0] = 1.0
    sf = np.where(r < Rs, 1.5 * math.sqrt(1 - 2 * M / Rs) - 0.5 * np.sqrt(1 - 2 * M * r ** 2 / Rs ** 3), np.sqrt(1 - 2 * M / np.maximum(r, 1e-12)))
    tab = WB.embed(r, sf ** 2, h, omega, M); tab['m'] = m; tab['Rs'] = Rs; return tab
world = WB.world_on_cut                 # события на изогнутом срезе строит мир сверки (world/bent), прибор только читает
def ruler_fit(B, mfun, R, lo=1.5, hi=4.0, tab=None):
    """подгонка линейки по парам событий среза: δ = ln(D/|Δx|) = a(L) + β·u + γ·u·cos²α, u = m(r)/r в середине пары. (γ, ошибка, β, ошибка, пар, разброс)."""
    X = np.array(B['XA'])[:, 1:4]; D = np.array(B['Dord'], float); n = len(X); iu = np.triu_indices(n, 1)
    dx = X[iu[1]] - X[iu[0]]; L = np.linalg.norm(dx, axis=1); mid = 0.5 * (X[iu[1]] + X[iu[0]]); rm = np.linalg.norm(mid, axis=1)
    c = np.abs((dx * mid).sum(1)) / np.maximum(L * rm, 1e-12); d = D[iu]; cen = np.median(X, 0); inner = np.linalg.norm(X - cen, axis=1) < R - 0.6
    ok = np.isfinite(d) & (L > lo) & (L < hi) & inner[iu[0]] & inner[iu[1]] & (rm > 0.3)
    dl = np.log(d[ok] / L[ok]);          # ln(D/L): общий масштаб линейки (калибровка по r̂) уходит в a(L), а не множителем в γ (§536)
    u = mfun(rm[ok]) / rm[ok]; c2 = c[ok] ** 2; Lb = np.digitize(L[ok], np.linspace(lo, hi, 6))
    if tab is not None: c2 = exact_aniso(X[iu[0]][ok], X[iu[1]][ok], tab) / np.maximum(u, 1e-12)   # точная собственная длина пары по таблице среза (вместо u·cos²α в середине): γ = 1 у Эйнштейна, §536
    A = np.stack([(Lb == k).astype(float) for k in np.unique(Lb)] + [u, u * c2], 1); coef, *_ = np.linalg.lstsq(A, dl, rcond=None); res = dl - A @ coef
    cov = np.linalg.inv(A.T @ A) * res.var(); return coef[-1], math.sqrt(cov[-1, -1]), coef[-2], math.sqrt(cov[-2, -2]), int(ok.sum()), float(res.std())

def exact_aniso(a, b, tab, k=16, chunk=200000):
    """ln(собственная длина / |Δx|) прямого отрезка a → b по таблице среза: ds² = h(r)(r̂·dx)² + |dx|² − (r̂·dx)² (r — площадной; кривизна пути — второй порядок)."""
    u = (np.arange(k) + 0.5) / k; out = np.zeros(len(a))
    for q in range(0, len(a), chunk):
        A, D = a[q:q + chunk], b[q:q + chunk] - a[q:q + chunk]; L = np.linalg.norm(D, axis=1); P = A[:, None, :] + u[None, :, None] * D[:, None, :]; rr = np.linalg.norm(P, axis=2)
        cr = (P * D[:, None, :]).sum(2) / np.maximum(rr * L[:, None], 1e-12); hh = np.interp(rr, tab['r'], tab['h']); out[q:q + chunk] = np.log(np.sqrt(hh * cr ** 2 + 1 - cr ** 2).mean(1))
    return out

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

# ---------- приборы §21 (gamma31, clock31) в прежней записи: тело в начале координат, мир — около (0, r0, 0, 0) ----------
split_cut = split
def bent_world(M, r0, h, rho, seed=0, omega=0.4, cut=None):
    """мир около c = (0, r0, 0, 0): срез Шварцшильда массы M (или таблица cut), при M = 0 и без cut — плоский (то же правило окна)."""
    if cut is None:
        if M > 0: cut = schwarzschild(M, omega, r_in=max(1.02 * 2 * M, 0.05), r_out=r0 + h + 6)
        else: rr = np.linspace(0.0, r0 + h + 6, 400); cut = WB.embed(rr, np.ones_like(rr), np.ones_like(rr), omega)
    c = np.array([0.0, r0, 0.0, 0.0]); return world(cut, omega, c, WB.diamond_size(cut, c, h), rho, seed=seed, diamond=True)   # ромб порядка того же собственного размера, что плоский ромб h (§536)
def pairs_fit(B, Mfit, R, lo=1.5, hi=4.0):
    X = np.array(B['XA'])[:, 1:4]; D = np.array(B['Dord'], float); n = len(X); iu = np.triu_indices(n, 1)
    dx = X[iu[1]] - X[iu[0]]; L = np.linalg.norm(dx, axis=1); mid = 0.5 * (X[iu[1]] + X[iu[0]]); rm = np.linalg.norm(mid, axis=1)
    c = np.abs((dx * mid).sum(1)) / np.maximum(L * rm, 1e-12); d = D[iu]
    cen = np.median(X, 0); inner = np.linalg.norm(X - cen, axis=1) < R - 0.6
    ok = np.isfinite(d) & (L > lo) & (L < hi) & inner[iu[0]] & inner[iu[1]]
    dl = np.log(d[ok] / L[ok]);          # ln(D/L): общий масштаб линейки (калибровка по r̂) уходит в a(L), а не множителем в γ (§536)
    u = Mfit / rm[ok]; c2 = c[ok] ** 2; Lb = np.digitize(L[ok], np.linspace(lo, hi, 6))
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


# ---------- правило вакуума ромбами (§528): события в малом ромбе, «внутри» — по порядку мира (путь по срезу), против собственного 4-объёма ----------
def diamonds(X, tab, centers, tau, rho):
    """X — места событий на срезе (t, x, y, z); ромб в покое (по времени Киллинга) около (t0, x0) с собственной высотой tau: вершины p, q — точки среза
    (t0 ∓ Δ, x0), Δ = tau/(2√f). z внутри ⟺ p ≺ z ≺ q по пути по срезу (WB.Optic, точно). δ = N/(ρπτ⁴/24) − 1; ждём −Rτ²/180 + R_uu·τ²/30 (Гиббонс — Солодухин)."""
    O = WB.Optic(tab); X = np.asarray(X)[:, :4]; P3 = X[:, 1:]; rz = np.linalg.norm(P3, axis=1); out = []
    def T(pp, idx):
        rp = np.linalg.norm(pp); rr = rz[idx]; c = (P3[idx] @ pp) / np.maximum(rr * rp, 1e-300); ph = np.arccos(np.clip(c, -1, 1))
        return O.time(np.full(len(idx), rp), rr, ph) if rp > 1e-9 else O.time(np.zeros(len(idx)), rr, np.zeros(len(idx)))
    for (t0, x0) in centers:
        x0 = np.asarray(x0, float); f0 = float(np.interp(np.linalg.norm(x0), O.r, O.f)); D = tau / (2 * math.sqrt(f0))
        cand = np.nonzero((np.abs(X[:, 0] - t0) < D) & (np.linalg.norm(P3 - x0, axis=1) < 1.3 * D))[0]
        if len(cand) == 0: out.append(np.nan); continue
        ins = (X[cand, 0] - (t0 - D) > T(x0, cand)) & ((t0 + D) - X[cand, 0] > T(x0, cand))
        out.append(ins.sum() / (rho * math.pi * tau ** 4 / 24) - 1)
    return np.array(out)
