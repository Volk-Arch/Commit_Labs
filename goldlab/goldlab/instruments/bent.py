"""ИЗОГНУТЫЙ СРЕЗ — приборы (журнал track31-doc §21–§23, §511): срезы по закону (Шварцшильд снаружи, звезда постоянной плотности внутри и снаружи), мир на срезе
(world.bent) и линейка из порядка — расстояния на срезе (instruments.slice.slice_build) против площадных координат. Линейка видит пространственную часть метрики:
D/|Δx| − 1 ≈ ½(h − 1)·cos²α (α — угол пары к радиусу); у Эйнштейна h − 1 = 2m(r)/r, m(r) — масса внутри r ⇒ подгонка δ = a(L) + β·u + γ·u·cos²α, u = m(r)/r: γ = 1."""
import math, numpy as np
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
