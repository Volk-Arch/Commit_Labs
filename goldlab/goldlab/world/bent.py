"""ИЗОГНУТЫЙ СРЕЗ 3+1 — тот же кристалл, гнётся не решётка, а срез (журнал track31-doc §21–§23, §511; `bentcut-doc`; перенесено из архивной ветки, `ext/blackcut.py`).
Объемлющее пространство — след золотой решётки R^{1,7}: одно время T, оси x, y, z и тени x′, y′, z′ (пространственные; T′ — четвёртая тень).
Срез Σ — сферически симметричное статическое пространство-время, вложенное винтом (вариант Фронсдала с поворотом):
    T = t,  (x, y, z) = r·n̂,  x′ + iy′ = A(r)·e^{iωt},  z′ = B(r)
индуцированная метрика (1 − ω²A²)dt² − (1 + A′² + B′²)dr² − r²dΩ², то есть f = 1 − ω²A², h = 1 + A′² + B′². Шварцшильд: A = √(2M/r)/ω.
Правило то же, что в ядре: событие есть ⟺ |смещение от Σ по нормали|² + T′² в шаре окна; положение — проекция на Σ. Порядок — СВОЙ КОНУС СРЕЗА (правило 13 октября, bentcut-doc; §522): «раньше» — разность в конусе мировых направлений, а тело поворачивает мировые оси в их тень,
и конус поворачивается вместе с ними. Для близких пар это касательный конус среза, для дальних — транзитивность, то есть причинность самой метрики среза
f dt² − h dr² − r²dΩ²: b позже a ⟺ Δt ≥ время света a → b по срезу (Ферма: минимум по путям). До §522 порядок брался хордой объемлющего R^{1,7} — места изогнуты,
а конус плоский; это давало половину задержки Шапиро, γ* = 1.89 у правила вакуума и завышение звезды. Хорда осталась только как сверка (SigmaOrder.chord)."""
import math, numpy as np
from goldlab.world.core import numbers, ST, SI, r_for_density

ETA7 = np.array([1, -1, -1, -1, -1, -1, -1.0])

class SigmaOrder:
    """порядок на срезе по его собственному конусу. Точки — места на срезе (t, x, y, z) или объемлющие 7D (берутся первые четыре столбца: T = t, (x, y, z) = r·n̂).
    rel(A, B)[i, j] = A_i ≺ B_j. Время света по срезу — минимум по путям (прямая и прогибы в плоскости «пара — центр»): оптическая длина ∫√((h·(ẋ·r̂)² + |ẋ|² − (ẋ·r̂)²)/f) ds.
    Границы: показатель преломления ≥ 1 (f ≤ 1, h ≥ 1) ⇒ при Δt ≤ |Δx| — не раньше; при Δt ≥ |Δx|·n_max(r_мин) — раньше. Между ними — прямая (время по ней — верхняя граница),
    а прогибы — только там, где прямая не успевает, но выигрыш прогиба (≤ 40 % избытка над |Δx|) мог бы успеть."""
    BOW = (0.04, -0.04, 0.1, -0.1, 0.2, -0.2, 0.35)
    def __init__(s, tab, k=6, dr=0.004):
        r = np.asarray(tab['r'], float); f = np.asarray(tab['f'], float); h = np.asarray(tab['h'], float)
        s.flat = bool(np.allclose(f, 1) and np.allclose(h, 1)); s.dr = dr; s.ru = np.arange(0, r[-1] + dr, dr)
        s.fu = np.interp(s.ru, r, f).astype(np.float32); s.hu = np.interp(s.ru, r, h).astype(np.float32)
        nr = np.sqrt(np.maximum(s.hu, 1.0) / np.maximum(s.fu, 1e-12)); s.nenv = np.maximum.accumulate(nr[::-1])[::-1].astype(np.float32)
        s.gx, s.gw = np.polynomial.legendre.leggauss(k); s.gx = (0.5 * (s.gx + 1)).astype(np.float32); s.gw = (0.5 * s.gw).astype(np.float32); s.N = len(s.ru) - 1
        s.o = np.zeros(4, np.float32)                                                  # где центр тела в координатах массива (сдвиг для счёта «относительно ромба»)
    def moved(s, d):
        """тот же порядок для массива, сдвинутого на −d (X[:, :4] −= d): центр тела теперь в −d."""
        import copy; o = copy.copy(s); o.o = s.o - np.asarray(d, np.float32); return o
    def _ix(s, r): return np.minimum((r / s.dr).astype(np.int32), s.N)
    def _path(s, A, d, L, e, c):
        tot = np.zeros(len(A), np.float32)
        for x, w in zip(s.gx, s.gw):
            if c: P = A + x * d + (c * L * 4 * x * (1 - x))[:, None] * e; V = d + (c * L * 4 * (1 - 2 * x))[:, None] * e
            else: P = A + x * d; V = d
            r = np.sqrt((P * P).sum(1)); vr = (V * P).sum(1) / np.maximum(r, 1e-12); v2 = (V * V).sum(1); k = s._ix(r)
            tot += w * np.sqrt(np.maximum(s.hu[k] * vr * vr + v2 - vr * vr, 0) / s.fu[k])
        return tot
    def topt(s, A, B):
        """время света A → B по срезу (места x, y, z; массивы одной длины): минимум по прямой и прогибам."""
        A = np.asarray(A, np.float32); d = np.asarray(B, np.float32) - A; L = np.sqrt((d * d).sum(1)); mid = A + 0.5 * d
        e = -(mid - ((mid * d).sum(1) / np.maximum(L * L, 1e-24))[:, None] * d); en = np.sqrt((e * e).sum(1)); e = e / np.maximum(en, 1e-12)[:, None]
        best = s._path(A, d, L, e, 0.0)
        for c in s.BOW: best = np.minimum(best, s._path(A, d, L, e, c))
        return best
    def rel(s, A, B):
        A = np.asarray(A)[:, :4].astype(np.float32) - s.o; B = np.asarray(B)[:, :4].astype(np.float32) - s.o; dt = B[None, :, 0] - A[:, None, 0]
        dX = B[None, :, 1:] - A[:, None, 1:]; D = np.sqrt((dX * dX).sum(-1)); out = (dt > 0) & (dt > D)
        if s.flat: return out
        ii, jj = np.nonzero(out); a3 = A[ii, 1:]; d3 = dX[ii, jj]; DD = D[ii, jj]; tt = dt[ii, jj]
        tp = np.clip(-(a3 * d3).sum(1) / np.maximum(DD * DD, 1e-12), 0, 1); rmin = np.sqrt(((a3 + tp[:, None] * d3) ** 2).sum(1))
        need = tt < DD * s.nenv[s._ix(rmin)]                                          # прямая с худшим показателем может не успеть
        if need.any():
            k = np.nonzero(need)[0]; e = np.zeros_like(d3[k]); T0 = s._path(a3[k], d3[k], DD[k], e, 0.0); ok = tt[k] >= T0
            bow = ~ok & (tt[k] > DD[k] + 0.6 * (T0 - DD[k]))                           # прогиб может выиграть ≤ 40 % избытка
            if bow.any():
                kb = k[bow]; ok[bow] = tt[kb] >= s.topt(a3[kb], a3[kb] + d3[kb])
            bad = k[~ok]; out[ii[bad], jj[bad]] = False
        return out
    @staticmethod
    def chord(A, B):
        """прежний порядок — хорда в объемлющем R^{1,7} (только для сверки)."""
        d = np.asarray(B)[None] - np.asarray(A)[:, None]; return (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 0)

class SigmaPoints(np.ndarray):
    """события мира на срезе (объемлющие 7D) вместе с его порядком: .sigma — SigmaOrder; срезы и выборки массива его сохраняют."""
    def __new__(cls, X, sigma): o = np.asarray(X).view(cls); o.sigma = sigma; return o
    def __array_finalize__(self, obj): self.sigma = getattr(obj, 'sigma', None)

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

def world_on_cut(tab, omega, c, h, rho, seed=0, disp=0.75):
    """события на срезе в ромбе полувысоты h около c (4 числа: t, x, y, z): объемлющие 7D координаты."""
    rs = np.random.default_rng(seed); cut = Cut(tab, omega); Lm = lattice_iso(rs); sh = np.concatenate([rs.uniform(0, 400, 4), rs.uniform(-3, 3, 4)])
    rc = np.linalg.norm(c[1:]); X = points(cut, np.asarray(c, float), h, Lm, sh, r_for_density(rho, 4), max(rc - h - 1, 0.0), rc + h + 1, disp=disp)
    return SigmaPoints(X, SigmaOrder(tab))
