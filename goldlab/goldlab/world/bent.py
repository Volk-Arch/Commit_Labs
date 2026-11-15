"""ИЗОГНУТЫЙ СРЕЗ 3+1 — тот же кристалл, гнётся не решётка, а срез (журнал track31-doc §21–§23, §511; `bentcut-doc`; перенесено из архивной ветки, `ext/blackcut.py`).
Объемлющее пространство — след золотой решётки R^{1,7}: одно время T, оси x, y, z и тени x′, y′, z′ (пространственные; T′ — четвёртая тень).
Срез Σ — сферически симметричное статическое пространство-время, вложенное винтом (вариант Фронсдала с поворотом):
    T = t,  (x, y, z) = r·n̂,  x′ + iy′ = A(r)·e^{iωt},  z′ = B(r)
индуцированная метрика (1 − ω²A²)dt² − (1 + A′² + B′²)dr² − r²dΩ², то есть f = 1 − ω²A², h = 1 + A′² + B′². Шварцшильд: A = √(2M/r)/ω.
Правило то же, что в ядре: событие есть ⟺ |смещение от Σ по нормали|² + T′² в шаре окна; положение — проекция на Σ. Порядок — «разность в конусе» в объемлющем (хорда), как в ядре. Проверено (§526): порядок «дальняя пара — цепочкой ближних по длине» (chain_order) не годится в порядок
мира — он теряет у плоского мира 19 % пар (ℓ = 4) / 8 % (ℓ = 6), почти световые с τ до 3–4 ā, и свет в нём идёт медленнее 1 (отставание фронта растёт с расстоянием).
Ближние пары лоренцева мира — звенья (между ними нет событий), а они длинные; «дальнее цепочкой звеньев» — это и есть транзитивность, она у хорды есть.
Открытый вопрос — как решается длинное звено в мире с массой. order='chain' оставлен для сверки."""
import math, numpy as np
from goldlab.world.core import numbers, ST, SI, r_for_density

ETA7 = np.array([1, -1, -1, -1, -1, -1, -1.0])
ELL = 4.0                                                                     # сверка §526: ближняя пара — длина в объемлющем < ELL·ā (ā = ρ^{−1/4})

class ChainOrdered(np.ndarray):
    """события мира на срезе (объемлющие 7D, по времени) вместе с его порядком: bits[j] — упакованное множество всех i ≺ j (цепочки ближних пар).
    Порядок привязан к этому массиву и его копиям того же порядка строк (проверка — по столбцу времени); выборки и перестановки его теряют."""
    def __new__(cls, X, bits): o = np.asarray(X).view(cls); o.bits = bits; o.key = hash(np.asarray(X)[:, 0].tobytes()); return o
    def __array_finalize__(self, obj): self.bits = getattr(obj, 'bits', None); self.key = getattr(obj, 'key', None)
    def ok(self): return self.bits is not None and len(self) == len(self.bits) and hash(np.asarray(self)[:, 0].tobytes()) == self.key

def chain_order(Y, rho, ell=None, chunk=2000):
    """порядок мира из ближних пар: Y — события по времени (7D). Ближняя пара — длина в объемлющем (евклидова, 7D) < ell·ā; для неё «раньше» — разность в конусе.
    Дальние — транзитивным замыканием (цепочки ближних). Возвращает bits (n × ⌈n/8⌉, uint8, little): бит i в строке j — i ≺ j."""
    from scipy.spatial import cKDTree
    Y = np.ascontiguousarray(Y, float); n = len(Y); ell = (ELL if ell is None else ell) * rho ** -0.25; bits = np.zeros((n, (n + 7) // 8), np.uint8); tr = cKDTree(Y)
    for a in range(0, n, chunk):
        NB = tr.query_ball_point(Y[a:a + chunk], ell)
        for j in range(a, min(n, a + chunk)):
            nbr = np.asarray(NB[j - a]); nbr = nbr[nbr < j]
            if len(nbr) == 0: continue
            d = Y[j] - Y[nbr]; pr = nbr[(d[:, 0] > 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 0)]
            if len(pr) == 0: continue
            row = np.bitwise_or.reduce(bits[pr], axis=0); np.bitwise_or.at(row, pr >> 3, (1 << (pr & 7)).astype(np.uint8)); bits[j] = row
    return bits

def rel_bits(bits, n, rows, cols):
    """C[rows][:, cols] (a ≺ b) из упакованного порядка."""
    U = np.unpackbits(bits[cols], axis=1, count=n, bitorder='little').astype(bool); return U[:, rows].T

class Cut:
    """срез по таблице r → A, A′, B′, B (любое f, h; Шварцшильд, звезда, Р — Т)."""
    def __init__(s, tab, omega): s.c = tab; s.w = omega; s.M = tab.get('M', 0.0)
    def A(s, r): return np.interp(r, s.c['r'], s.c['A'])
    def Ap(s, r): return np.interp(r, s.c['r'], s.c['Ap'])
    def Bp(s, r): return np.interp(r, s.c['r'], s.c['Bp'])
    def B(s, r): return np.interp(r, s.c['r'], s.c['B'])
    def surf(s, t, X):
        r = np.linalg.norm(X, axis=-1); A = s.A(r)
        return np.concatenate([t[..., None], X, (A * np.cos(s.w * t))[..., None], (A * np.sin(s.w * t))[..., None], s.B(r)[..., None]], -1)
    def tangents(s, t, X):
        r = np.maximum(np.linalg.norm(X, axis=-1), 1e-12); nh = X / r[..., None]; A, Ap, Bp = s.A(r), s.Ap(r), s.Bp(r); c, sn = np.cos(s.w * t), np.sin(s.w * t)
        D = np.zeros((len(t), 4, 7)); D[:, 0, 0] = 1; D[:, 0, 4] = -A * s.w * sn; D[:, 0, 5] = A * s.w * c
        for i in range(3):
            D[:, 1 + i, 1 + i] = 1; D[:, 1 + i, 4] = Ap * nh[:, i] * c; D[:, 1 + i, 5] = Ap * nh[:, i] * sn; D[:, 1 + i, 6] = Bp * nh[:, i]
        return D

def embed(r, f, h, omega, M=0.0):
    """таблица вложения по f(r), h(r): A = √(1 − f)/ω, B′ = √(h − 1 − A′²) (нужно h − 1 ≥ A′² — иначе ω слишком велика)."""
    A = np.sqrt(np.maximum(1 - f, 0)) / omega; Ap = np.gradient(A, r); q = h - 1 - Ap ** 2
    if q.min() < -1e-6: raise ValueError('вложение невозможно: A′² > h − 1 (увеличить ω)')
    Bp = np.sqrt(np.maximum(q, 0)); B = np.concatenate([[0.0], np.cumsum(0.5 * (Bp[1:] + Bp[:-1]) * np.diff(r))])
    return dict(r=r, A=A, Ap=Ap, Bp=Bp, B=B, f=1 - omega ** 2 * A ** 2, h=1 + Ap ** 2 + Bp ** 2, M=M)

def project(cut, P, iters=6):
    """ближайшая по нормали точка Σ: (t, X, |нормаль|²)."""
    t = P[:, 0].copy(); X = P[:, 1:4].copy(); bad = np.zeros(len(t), bool)
    for _ in range(iters):
        S = cut.surf(t, X); D = cut.tangents(t, X); d = P - S; DE = D * ETA7; g = DE @ D.transpose(0, 2, 1)
        b = ~(np.abs(np.linalg.det(g)) > 1e-8) | ~np.isfinite(g).all((1, 2)); bad |= b; g[b] = np.diag([1.0, -1, -1, -1]); d[b] = 0; DE[b] = 0
        du = np.linalg.solve(g, DE @ d[..., None])[..., 0]; t += du[:, 0]; X += du[:, 1:]
    d = P - cut.surf(t, X); n2 = -((d * d) @ ETA7); n2[bad | ~np.isfinite(n2)] = np.inf
    return t, X, n2

def lattice_iso(rs):
    """случайный буст (до 0.6) и поворот решётки относительно среза."""
    from scipy.linalg import expm
    Gm = np.zeros((4, 4)); bv = rs.normal(size=3); bv *= 0.6 / np.linalg.norm(bv); Gm[0, 1:] = Gm[1:, 0] = bv
    R = np.zeros((4, 4)); r3 = rs.normal(0, 1.5, 3); R[1, 2], R[2, 1], R[1, 3], R[3, 1], R[2, 3], R[3, 2] = r3[0], -r3[0], r3[1], -r3[1], r3[2], -r3[2]
    return expm(Gm) @ expm(R)

def points(cut, c, h, Lm, sh, rw, rlo, rhi, disp=0.75, chunk=40):
    """события Σ в ромбе |t| + |X − c| ≤ h около c (объемлющие координаты 7D). Lm — изометрия решётки, sh — сдвиг (8 чисел), rw — радиус окна;
    rlo, rhi — пределы r на Σ (для оценки размаха тени A, B)."""
    def pref(Xa, mg): return np.abs(Xa[:, 0]) + np.linalg.norm(Xa[:, 1:4] - c[1:], axis=1) <= h + mg
    dirs = np.random.default_rng(0).normal(size=(400, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    Va = np.concatenate([np.array([[h, 0, 0, 0], [-h, 0, 0, 0]]), np.concatenate([np.zeros((400, 1)), h * dirs], 1)])
    Li = np.linalg.inv(Lm); Yc = Va @ Li.T; marg = disp * np.linalg.norm(Li, 2); lo, hi = Yc.min(0) - marg + sh[:4], Yc.max(0) + marg + sh[:4]
    rr = np.linspace(max(rlo, 0.0), rhi, 400); Amax = float(np.max(cut.A(rr))); Bmin, Bmax = float(np.min(cut.B(rr))), float(np.max(cut.B(rr)))
    shr = [(-rw, rw), (-Amax - rw, Amax + rw), (-Amax - rw, Amax + rw), (Bmin - rw, Bmax + rw)]; shr = [(a + sh[4 + k], b + sh[4 + k]) for k, (a, b) in enumerate(shr)]
    t, tq = numbers(lo[0] / ST, hi[0] / ST, shr[0][0] / SI, shr[0][1] / SI); t, tq = t * ST, tq * SI
    ax = [numbers(lo[k], hi[k], shr[k][0], shr[k][1]) for k in range(1, 4)]; (x, xq), (y, yq), (z, zq) = ax
    tq, xq, yq, zq = tq - sh[4], xq - sh[5], yq - sh[6], zq - sh[7]
    def dint(v, a, b): return np.maximum(0, np.maximum(a - v, v - b))
    r2 = rw * rw * 1.02; dx, dy, dz = dint(xq, -Amax, Amax) ** 2, dint(yq, -Amax, Amax) ** 2, dint(zq, Bmin, Bmax) ** 2; ok_t = np.nonzero(tq ** 2 <= r2)[0]; outs = []
    for k0 in range(0, len(ok_t), chunk):
        it0 = ok_t[k0:k0 + chunk]; W = tq[it0] ** 2; cols = [it0]
        for dq, n in ((dx, len(x)), (dy, len(y)), (dz, len(z))):
            n0 = len(W); ii = np.repeat(np.arange(n0), n); jj = np.tile(np.arange(n), n0); Wn = W[ii] + dq[jj]; kk = Wn <= r2
            cols = [c_[ii[kk]] for c_ in cols] + [jj[kk]]; W = Wn[kk]
        it, ix, iy, iz = cols
        if len(it) == 0: continue
        Yp = np.stack([t[it], x[ix], y[iy], z[iz]], 1); Ys = np.stack([tq[it], xq[ix], yq[iy], zq[iz]], 1); Xp = (Yp - sh[:4]) @ Lm.T + c[:4]
        m = pref(Xp, disp)
        if not m.any(): continue
        Xp, Ys = Xp[m], Ys[m]; P = np.concatenate([Xp, Ys[:, 1:]], 1); t2, X2, n2 = project(cut, P, iters=2)
        m = (n2 + Ys[:, 0] ** 2 <= 1.05 * rw * rw) & pref(np.concatenate([t2[:, None], X2], 1), 0.05); P, Ys = P[m], Ys[m]
        tt, XX, n2 = project(cut, P); acc = n2 + Ys[:, 0] ** 2 <= rw * rw; o = np.concatenate([tt[acc, None], XX[acc]], 1); outs.append(o[pref(o, 0.0)])
    Xa = np.concatenate(outs) if outs else np.zeros((0, 4))
    return cut.surf(Xa[:, 0], Xa[:, 1:4])                 # объемлющие координаты (T, x, y, z, x′, y′, z′)

def world_on_cut(tab, omega, c, h, rho, seed=0, disp=0.75, order='chord', ell=None):
    """события на срезе в ромбе полувысоты h около c (4 числа: t, x, y, z): объемлющие 7D координаты, по времени. order='chord' — порядок мира (хорда объемлющего);
    order='chain' — с порядком «цепочки ближних по длине» (ChainOrdered, только для сверки, §526)."""
    rs = np.random.default_rng(seed); cut = Cut(tab, omega); Lm = lattice_iso(rs); sh = np.concatenate([rs.uniform(0, 400, 4), rs.uniform(-3, 3, 4)])
    rc = np.linalg.norm(c[1:]); Y = points(cut, np.asarray(c, float), h, Lm, sh, r_for_density(rho, 4), max(rc - h - 1, 0.0), rc + h + 1, disp=disp)
    Y = Y[np.argsort(Y[:, 0], kind='stable')]
    return ChainOrdered(Y, chain_order(Y, rho, ell)) if order == 'chain' else Y
