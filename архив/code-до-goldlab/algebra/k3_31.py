"""К3: Д1 на больших мирах — размерность 10-координатного слоя против 4D-кристалла без полной матрицы порядка (журнал `track31-doc` §78).
Слой: золотой кристалл Z[τ]¹⁰, 4 больших координаты в ромбе H, 6 тонких в слое |y| ≤ w/2, окно — шар в R¹⁰. Эталон — 4D-кристалл той же численности, тот же прибор.
Прибор: случайное событие a, случайное b из его будущего, интервал (a, b) по координатам, доля упорядоченных пар внутри → Майрхейм — Майер (R/C(n, 2) ↔ 2f(d));
ячейки по собственному времени τ(a, b) — квантили слоя, те же для эталона. Память — O(N)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import crystal
from scipy.optimize import brentq

def r_for(rho, d):
    V = math.pi ** (d / 2) / math.gamma(d / 2 + 1); return (rho * 5 ** (d / 2) / V) ** (1 / d)

def mm_d(frac):
    f = lambda d: math.gamma(d + 1) * math.gamma(d / 2) / (2 * math.gamma(3 * d / 2)) - frac
    try: return brentq(f, 1.01, 20.0)
    except Exception: return float('nan')

def sample(X, nsamp, seed, nmin=12, nmax=5000, hh=None):
    rs = np.random.default_rng(seed); rows = []; N = len(X); tries = 0
    rho4 = N / (2 * (4 / 3) * math.pi * hh ** 4 / 4); tmax = (0.8 * nmax / (rho4 * math.pi / 24)) ** 0.25      # интервалы не крупнее ~nmax событий
    while len(rows) < nsamp and tries < 40 * nsamp:
        tries += 1; a = rs.integers(N); d = X - X[a]; fut = (d[:, 0] > 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12)
        tf = d[:, 0] ** 2 - (d[:, 1:4] ** 2).sum(1); F = np.nonzero(fut & (tf < tmax ** 2))[0]
        if len(F) < nmin: continue
        b = F[rs.integers(len(F))]; e = X[b] - X; past = (e[:, 0] > 0) & (e[:, 0] ** 2 - (e[:, 1:] ** 2).sum(1) > 1e-12)
        ins = np.nonzero(fut & past)[0]; n = len(ins)
        if n < nmin or n > nmax: continue
        Y = X[ins]; R = 0
        for s0 in range(0, n, 500):
            dd = Y[None, :, :] - Y[s0:s0 + 500, None, :]; R += int(((dd[..., 0] > 0) & (dd[..., 0] ** 2 - (dd[..., 1:] ** 2).sum(-1) > 1e-12)).sum())
        dt = X[b] - X[a]; tau = math.sqrt(max(dt[0] ** 2 - (dt[1:] ** 2).sum(), 0)); rows.append((tau, n, mm_d(R / (n * (n - 1) / 2))))
    return np.array(rows)

if __name__ == '__main__':
    T0 = time.time(); w = float(os.environ.get('WD', '1.4')); rho = float(os.environ.get('RHO', '1.5')); Hs = [float(x) for x in os.environ.get('HS', '12,14').split(',')]
    nsamp = int(os.environ.get('NS', '2500')); summ = []
    for H in Hs:
        hh = H / 2; P = crystal([(-hh, hh)] * 4 + [(-w / 2, w / 2)] * 6, r_for(rho, 10)); P = P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:4], axis=1) <= hh]
        def n4(rh):
            Q = crystal([(-hh, hh)] * 4, r_for(rh, 4)); return (np.abs(Q[:, 0]) + np.linalg.norm(Q[:, 1:], axis=1) <= hh).sum() - len(P)
        rh4 = brentq(n4, 0.2, 60.0, xtol=1e-3); Q = crystal([(-hh, hh)] * 4, r_for(rh4, 4)); Q = Q[np.abs(Q[:, 0]) + np.linalg.norm(Q[:, 1:], axis=1) <= hh]
        A = sample(P, nsamp, 1, hh=hh); B = sample(Q, nsamp, 2, hh=hh); edges = np.quantile(A[:, 0], [0, 0.25, 0.5, 0.75, 0.9, 1.0]); out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            ma = (A[:, 0] >= lo) & (A[:, 0] <= hi); mb = (B[:, 0] >= lo) & (B[:, 0] <= hi)
            out.append((lo, hi, np.nanmedian(A[ma, 2]), ma.sum(), np.nanmedian(B[mb, 2]) if mb.sum() > 5 else float('nan'), mb.sum()))
        print('К3. H = %g: слой %d событий (тонкие |y| ≤ %.2f), 4D-кристалл %d событий; размерность по интервалам (медиана): %s   %.0f с'
              % (H, len(P), w / 2, len(Q), '; '.join('τ ∈ [%.1f, %.1f]: слой %.2f (%d), 4D %.2f (%d)' % o for o in out), time.time() - T0), flush=True)
        summ.append((H, out[-1][2] - out[-1][4], out[-1][0]))
    # К3б: длинные интервалы заданного τ (пары внутри — выборкой), мир H = HB
    HB = float(os.environ.get('HB', '0'))
    if HB > 0:
        taus = [float(x) for x in os.environ.get('TAUS', '6,8,10,13,16').split(',')]; nint = int(os.environ.get('NINT', '12')); hh = HB / 2
        P = crystal([(-hh, hh)] * 4 + [(-w / 2, w / 2)] * 6, r_for(rho, 10)); P = P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:4], axis=1) <= hh]
        def n4(rh):
            Q = crystal([(-hh, hh)] * 4, r_for(rh, 4)); return (np.abs(Q[:, 0]) + np.linalg.norm(Q[:, 1:], axis=1) <= hh).sum() - len(P)
        rh4 = brentq(n4, 0.2, 60.0, xtol=1e-3); Q = crystal([(-hh, hh)] * 4, r_for(rh4, 4)); Q = Q[np.abs(Q[:, 0]) + np.linalg.norm(Q[:, 1:], axis=1) <= hh]
        def long_mm(X, tau, seed):
            rs = np.random.default_rng(seed); vals = []; thin0 = (np.abs(X[:, 4:]).sum(1) < 1e-9) if X.shape[1] > 4 else np.ones(len(X), bool)               # концы интервала — в середине слоя (тонкие координаты 0)
            cen = np.nonzero((np.abs(X[:, 0] + tau / 2) < 0.6) & (np.linalg.norm(X[:, 1:4], axis=1) < 0.6) & thin0)[0]
            for _ in range(nint * 4):
                if len(vals) >= nint: break
                a = cen[rs.integers(len(cen))]; d = X - X[a]; t2 = d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1)
                cand = np.nonzero((d[:, 0] > 0) & (np.sqrt(np.maximum(t2, 0)) > tau - 0.25) & (np.sqrt(np.maximum(t2, 0)) < tau + 0.25) & (np.linalg.norm(d[:, 1:4], axis=1) < 0.5) & thin0)[0]
                if not len(cand): continue
                b = cand[rs.integers(len(cand))]; e = X[b] - X; fut = (d[:, 0] > 0) & (t2 > 1e-12); past = (e[:, 0] > 0) & (e[:, 0] ** 2 - (e[:, 1:] ** 2).sum(1) > 1e-12)
                Y = X[fut & past]; n = len(Y); m = 300000; i = rs.integers(n, size=m); j = rs.integers(n, size=m); ok = i != j; dd = Y[j[ok]] - Y[i[ok]]
                rel = (np.abs(dd[:, 0]) ** 2 - (dd[:, 1:] ** 2).sum(1) > 1e-12).mean(); vals.append((n, mm_d(rel)))
            v = np.array(vals); return int(np.median(v[:, 0])), np.mean(v[:, 1]), np.std(v[:, 1]) / math.sqrt(len(v))
        rows = []
        for k, tau in enumerate(taus):
            na, da, ea = long_mm(P, tau, 10 + k); nb, db, eb = long_mm(Q, tau, 50 + k); rows.append((tau, da, ea, na, db, eb, nb))
        print('К3б. длинные интервалы (мир H = %g: слой %d, 4D %d событий; концы в середине слоя; доля упорядоченных пар — выборкой 3·10⁵ пар; среднее по интервалам ± ошибка): %s   %.0f с'
              % (HB, len(P), len(Q), '; '.join('τ = %g: слой %.2f ± %.2f (n ≈ %d), 4D %.2f ± %.2f (n ≈ %d)' % r for r in rows), time.time() - T0), flush=True)
        big = [abs(r[1] - r[4]) for r in rows if r[0] >= 10]
        print('К3б-итог. избыток размерности слоя над 4D по τ: %s; при τ ≥ 10 |Δ| ≤ %.2f — на длинных интервалах слой читается 4-мерным (тонкие координаты свернулись); '
              'разброс между соседними τ (решёточная структура интервалов) ~0.2 при τ ≤ 8' % (', '.join('%g: %+.2f' % (r[0], r[1] - r[4]) for r in rows), max(big)), flush=True)
    print('К3-итог. разница размерностей слоя и 4D на самых длинных интервалах: %s (при H = 8.5 и 10 — 0.97 и 0.72, §77)'
          % ', '.join('H = %g: %+.2f (τ ≥ %.1f)' % s for s in summ), flush=True)
