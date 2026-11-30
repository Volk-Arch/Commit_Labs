"""КОНФОРМНО-ПЛОСКАЯ КОСМОЛОГИЯ (Фридман FRW) И ОБЩАЯ ПРОЕКЦИЯ НА ВЛОЖЕННЫЙ СРЕЗ (§528, §535).
Отделено от Шварцшильд-стенда `world/bent.py` (G28, §896): здесь порядок = ровно правило ядра в конформных
координатах (без `Optic` и без кэша порядка). НЕ мишень архива G28."""
import math
import numpy as np
from goldlab.world.core import numbers, ST, SI, r_for_density

ETA7 = np.array([1, -1, -1, -1, -1, -1, -1.0])


def project(cut, P, iters=6, check=True):
    """ближайшая по нормали точка Σ: (t, X, |нормаль|²)."""
    t, X = cut.guess(P); bad = np.zeros(len(t), bool)
    for _ in range(iters):
        S = cut.surf(t, X); D = cut.tangents(t, X); d = P - S; DE = D * ETA7; g = DE @ D.transpose(0, 2, 1)
        b = ~(np.abs(np.linalg.det(g)) > 1e-8) | ~np.isfinite(g).all((1, 2)); bad |= b; g[b] = np.diag([1.0, -1, -1, -1]); d[b] = 0; DE[b] = 0
        du = np.linalg.solve(g, DE @ d[..., None])[..., 0]; t += du[:, 0]; X += du[:, 1:]
    d = P - cut.surf(t, X); D = cut.tangents(t, X); res = np.abs(((D * ETA7) @ d[..., None])[..., 0]).max(1); tol = 1e-3 * (1 + np.abs(P).max(1))
    slow = np.nonzero(~bad & ~(res < tol))[0]
    if len(slow):
        tt, XX = t[slow].copy(), X[slow].copy(); Ps = P[slow]; bb = np.zeros(len(slow), bool)
        for _ in range(60 - iters):
            S = cut.surf(tt, XX); Dd = cut.tangents(tt, XX); dd = Ps - S; DE = Dd * ETA7; g = DE @ Dd.transpose(0, 2, 1)
            b = ~(np.abs(np.linalg.det(g)) > 1e-8) | ~np.isfinite(g).all((1, 2)); bb |= b; g[b] = np.diag([1.0, -1, -1, -1]); dd[b] = 0; DE[b] = 0
            du = np.linalg.solve(g, DE @ dd[..., None])[..., 0]; tt += du[:, 0]; XX += du[:, 1:]
        t[slow], X[slow] = tt, XX; bad[slow] |= bb; d = P - cut.surf(t, X); D = cut.tangents(t, X); res = np.abs(((D * ETA7) @ d[..., None])[..., 0]).max(1)
    n2 = -((d * d) @ ETA7)
    n2[bad | ~np.isfinite(n2) | (check & ~(res < tol))] = np.inf
    return t, X, n2


def lattice_iso(rs):
    """случайный буст (до 0.6) и поворот решётки относительно среза."""
    from scipy.linalg import expm
    Gm = np.zeros((4, 4)); bv = rs.normal(size=3); bv *= 0.6 / np.linalg.norm(bv); Gm[0, 1:] = Gm[1:, 0] = bv
    R = np.zeros((4, 4)); r3 = rs.normal(0, 1.5, 3); R[1, 2], R[2, 1], R[1, 3], R[3, 1], R[2, 3], R[3, 2] = r3[0], -r3[0], r3[1], -r3[1], r3[2], -r3[2]
    return expm(Gm) @ expm(R)


def points(cut, c, h, Lm, sh, rw, rlo, rhi, disp=0.75, chunk=40, coords='ambient'):
    """события Σ в ромбе |t| + |X − c| ≤ h около c. Lm — изометрия решётки, sh — сдвиг (8 чисел), rw — радиус окна."""
    def pref(Xa, mg): return np.abs(Xa[:, 0]) + np.linalg.norm(Xa[:, 1:4] - c[1:], axis=1) <= h + mg
    dirs = np.random.default_rng(0).normal(size=(400, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    Va = np.concatenate([np.array([[h, 0, 0, 0], [-h, 0, 0, 0]]), np.concatenate([np.zeros((400, 1)), h * dirs], 1)])
    ca = cut.surf(np.array([0.0]), np.asarray(c, float)[None, 1:4])[0][:4]
    Li = np.linalg.inv(Lm); Yc = cut.amb_box(c, h, Va) @ Li.T; marg = disp * np.linalg.norm(Li, 2); lo, hi = Yc.min(0) - marg + sh[:4], Yc.max(0) + marg + sh[:4]
    sb = cut.shadow_box(c, h, rlo, rhi); (ax_, bx_), (ay_, by_), (az_, bz_) = sb
    shr = [(-rw, rw), (ax_ - rw, bx_ + rw), (ay_ - rw, by_ + rw), (az_ - rw, bz_ + rw)]; shr = [(a + sh[4 + k], b + sh[4 + k]) for k, (a, b) in enumerate(shr)]
    t, tq = numbers(lo[0] / ST, hi[0] / ST, shr[0][0] / SI, shr[0][1] / SI); t, tq = t * ST, tq * SI
    ax = [numbers(lo[k], hi[k], shr[k][0], shr[k][1]) for k in range(1, 4)]; (x, xq), (y, yq), (z, zq) = ax
    tq, xq, yq, zq = tq - sh[4], xq - sh[5], yq - sh[6], zq - sh[7]
    def dint(v, a, b): return np.maximum(0, np.maximum(a - v, v - b))
    r2 = rw * rw * 1.02; dx, dy, dz = dint(xq, ax_, bx_) ** 2, dint(yq, ay_, by_) ** 2, dint(zq, az_, bz_) ** 2; ok_t = np.nonzero(tq ** 2 <= r2)[0]; outs = []
    for k0 in range(0, len(ok_t), chunk):
        it0 = ok_t[k0:k0 + chunk]; W = tq[it0] ** 2; cols = [it0]
        for dq, n in ((dx, len(x)), (dy, len(y)), (dz, len(z))):
            n0 = len(W); B = max(1, 4_000_000 // max(n, 1)); II, JJ, WW = [], [], []
            for b0 in range(0, n0, B):
                ii = np.repeat(np.arange(b0, min(n0, b0 + B)), n); jj = np.tile(np.arange(n), len(ii) // n); Wn = W[ii] + dq[jj]; kk = Wn <= r2
                II.append(ii[kk]); JJ.append(jj[kk]); WW.append(Wn[kk])
            ii, jj = np.concatenate(II), np.concatenate(JJ); cols = [c_[ii] for c_ in cols] + [jj]; W = np.concatenate(WW)
        it, ix, iy, iz = cols
        if len(it) == 0: continue
        for q0 in range(0, len(it), 100_000):
            it_, ix_, iy_, iz_ = it[q0:q0 + 100_000], ix[q0:q0 + 100_000], iy[q0:q0 + 100_000], iz[q0:q0 + 100_000]
            Yp = np.stack([t[it_], x[ix_], y[iy_], z[iz_]], 1); Ys = np.stack([tq[it_], xq[ix_], yq[iy_], zq[iz_]], 1); Xp = (Yp - sh[:4]) @ Lm.T + ca
            Q = Xp if cut.flatguess else np.concatenate([a_[:, None] if a_.ndim == 1 else a_ for a_ in cut.guess(np.concatenate([Xp, Ys[:, 1:]], 1))], 1); m = pref(Q, disp)
            if not m.any(): continue
            Xp, Ys = Xp[m], Ys[m]; P = np.concatenate([Xp, Ys[:, 1:]], 1); t2, X2, n2 = project(cut, P, iters=2, check=False)
            m = (n2 + Ys[:, 0] ** 2 <= 1.05 * rw * rw) & pref(np.concatenate([t2[:, None], X2], 1), 0.05); P, Ys = P[m], Ys[m]
            tt, XX, n2 = project(cut, P); acc = n2 + Ys[:, 0] ** 2 <= rw * rw; o = np.concatenate([tt[acc, None], XX[acc]], 1); outs.append(o[pref(o, 0.0)])
    Xa = np.concatenate(outs) if outs else np.zeros((0, 4))
    return Xa if coords == 'cut' else cut.surf(Xa[:, 0], Xa[:, 1:4])



class CutFRW:
    """срез ds² = a(t)²(dt² − dx²) (t — конформное время, x — сопутствующие места), вложенный точно в объемлющее (§528).
    Порядок = ровно правило ядра «разность в конусе» в (t, x) — без Optic и без кэша. kind: 'deSitter' | 'matter'."""
    flatguess = False
    def __init__(s, kind, H):
        s.kind, s.H = kind, H
        if kind == 'deSitter': s.a = lambda t: 1 / (1 - H * t); s.ap = lambda t: H / (1 - H * t) ** 2; s.G = lambda t: 1 / H ** 2 + t / H
        elif kind == 'matter': s.a = lambda t: (1 + H * t / 2) ** 2; s.ap = lambda t: H * (1 + H * t / 2); s.G = lambda t: ((1 + H * t / 2) ** 4 + 1) / (2 * H * H)
        else: raise ValueError(kind)
    def surf(s, t, X):
        H = s.H; a = s.a(t); U = a / H; V = H * (a * (X * X).sum(-1) + s.G(t)); Y = a[..., None] * X; z = np.zeros_like(U)
        return np.concatenate([(0.5 * (U + V))[..., None], Y, z[..., None], z[..., None], (0.5 * (U - V))[..., None]], -1)
    def tangents(s, t, X):
        H = s.H; a, ap = s.a(t), s.ap(t); D = np.zeros((len(t), 4, 7)); x2 = (X * X).sum(-1)
        dU, dV = ap / H, H * (ap * x2 + a * a / ap); D[:, 0, 0] = 0.5 * (dU + dV); D[:, 0, 6] = 0.5 * (dU - dV); D[:, 0, 1:4] = ap[:, None] * X
        for i in range(3): D[:, 1 + i, 0] = H * a * X[:, i]; D[:, 1 + i, 6] = -H * a * X[:, i]; D[:, 1 + i, 1 + i] = a
        return D
    def ainv(s, a):
        if s.kind == 'deSitter': return (1 - 1 / a) / s.H
        return (np.sqrt(np.maximum(a, 1e-12)) - 1) * 2 / s.H
    def guess(s, P):
        t = s.ainv(np.maximum(s.H * (P[:, 0] + P[:, 6]), 1e-9)); return t, P[:, 1:4] / s.a(t)[:, None]
    def _sample(s, c, h, n=6000):
        rs = np.random.default_rng(0); t = rs.uniform(-h, h, n); v = rs.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        X = np.asarray(c, float)[1:] + v * ((h - np.abs(t)) * rs.uniform(0, 1, n) ** (1 / 3))[:, None]
        t = np.r_[t, h, -h, np.zeros(400)]; X = np.r_[X, [c[1:]], [c[1:]], np.asarray(c, float)[1:] + h * v[:400]]; return s.surf(t, X)
    def amb_box(s, c, h, Va):
        A = s._sample(c, h); return A[:, :4] - s.surf(np.array([0.0]), np.asarray(c, float)[None, 1:4])[0][:4]
    def shadow_box(s, c, h, rlo, rhi):
        A = s._sample(c, h); zl, zh = A[:, 6].min(), A[:, 6].max(); m = 0.02 * (zh - zl) + 0.1; return [(0.0, 0.0), (0.0, 0.0), (zl - m, zh + m)]


def frw_world(kind, H, h, rho, seed=0, disp=0.75):
    """расширяющийся мир 3+1: места событий на срезе (t — конформное время, x — сопутствующие), порядок — правило ядра."""
    rs = np.random.default_rng(seed); cut = CutFRW(kind, H); Lm = lattice_iso(rs); sh = np.concatenate([rs.uniform(0, 400, 4), rs.uniform(-3, 3, 4)])
    X = points(cut, np.zeros(4), h, Lm, sh, r_for_density(rho, 4), 0.0, h + 1, disp=disp, coords='cut'); return X[np.argsort(X[:, 0], kind='stable')]


def frw_world11(H, X0, T0, rho, seed=0, iters=40):
    """де Ситтер 1+1: ds² = a(t)²(dt² − dx²), a = 1/(1 − Ht), вложен точно в (T, X, X′) (§535)."""
    r = r_for_density(rho, 2); ETA3 = np.array([1.0, -1.0, -1.0]); rs = np.random.default_rng(seed)
    a = lambda t: 1 / (1 - H * t); ap = lambda t: H / (1 - H * t) ** 2; G = lambda t: 1 / H ** 2 + t / H
    def surf(t, x): A = a(t); U = A / H; V = H * (A * x * x + G(t)); return np.stack([(U + V) / 2, A * x, (U - V) / 2], -1)
    def tang(t, x):
        A, Ap = a(t), ap(t); dU, dV = Ap / H, H * (Ap * x * x + A * A / Ap); D = np.zeros((len(t), 2, 3))
        D[:, 0] = np.stack([(dU + dV) / 2, Ap * x, (dU - dV) / 2], -1); D[:, 1] = np.stack([H * A * x, A, -H * A * x], -1); return D
    eta = rs.uniform(-0.5, 0.5); ch, shh = math.cosh(eta), math.sinh(eta); Lt = np.array([[ch, shh], [shh, ch]]); sh = rs.uniform(0, 300, 2); shw = rs.uniform(-2, 2, 2)
    tt, xx = np.meshgrid(np.linspace(-T0 - 1, T0 + 1, 80), np.linspace(-X0 - 2, X0 + 2, 240)); Am = surf(tt.ravel(), xx.ravel())
    c0 = surf(np.array([0.0]), np.array([0.0]))[0]; lo_w, hi_w = Am[:, 2].min() - r, Am[:, 2].max() + r
    C = (Am[:, :2] - c0[:2]) @ np.linalg.inv(Lt).T + sh; lo, hi = C.min(0) - 2, C.max(0) + 2
    tl, tq = numbers(lo[0] / ST, hi[0] / ST, (shw[0] - r) / SI, (shw[0] + r) / SI); tl, tq = tl * ST, tq * SI - shw[0]
    xl, xq = numbers(lo[1], hi[1], lo_w + shw[1], hi_w + shw[1]); xq = xq - shw[1]
    ii = np.repeat(np.arange(len(tl)), len(xl)); jj = np.tile(np.arange(len(xl)), len(tl)); m = tq[ii] ** 2 <= r * r; ii, jj = ii[m], jj[m]
    Pph = (np.stack([tl[ii], xl[jj]], 1) - sh) @ Lt.T + c0[:2]; P = np.concatenate([Pph, xq[jj][:, None]], 1); Tq = tq[ii]
    U = P[:, 0] + P[:, 2]; ok = H * U > 0.05; tg = np.where(ok, (1 - 1 / np.maximum(H * U, 1e-9)) / H, 0.0); xg = P[:, 1] / a(tg)
    k = ok & (np.abs(tg) < T0 + 4) & (np.abs(xg) < X0 + 4); P, Tq, t, x = P[k], Tq[k], tg[k], xg[k]
    for _ in range(iters):
        S = surf(t, x); D = tang(t, x); d = P - S; DE = D * ETA3; g = DE @ D.transpose(0, 2, 1); det = np.linalg.det(g); bad = ~(np.abs(det) > 1e-12); g[bad] = np.eye(2)
        du = np.linalg.solve(g, (DE @ d[..., None]))[..., 0]; du[bad] = 0; t = np.clip(t + du[:, 0], -1 / H + 0.5, 0.95 / H); x = x + du[:, 1]
    d = P - surf(t, x); res = np.abs(((tang(t, x) * ETA3) @ d[..., None])[..., 0]).max(1); n2 = -((d * d) @ ETA3)
    acc = (res < 1e-9) & (n2 + Tq ** 2 <= r * r) & (np.abs(t) < T0) & (np.abs(x) < X0); X = np.stack([t[acc], x[acc]], 1); return X[np.argsort(X[:, 0], kind='stable')]
