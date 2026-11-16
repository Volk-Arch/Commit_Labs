"""ИЗОГНУТЫЙ СРЕЗ 3+1 — тот же кристалл, гнётся не решётка, а срез (журнал track31-doc §21–§23, §511; `bentcut-doc`; перенесено из архивной ветки, `ext/blackcut.py`).
Объемлющее пространство — след золотой решётки R^{1,7}: одно время T, оси x, y, z и тени x′, y′, z′ (пространственные; T′ — четвёртая тень).
Срез Σ — сферически симметричное статическое пространство-время, вложенное винтом (вариант Фронсдала с поворотом):
    T = t,  (x, y, z) = r·n̂,  x′ + iy′ = A(r)·e^{iωt},  z′ = B(r)
индуцированная метрика (1 − ω²A²)dt² − (1 + A′² + B′²)dr² − r²dΩ², то есть f = 1 − ω²A², h = 1 + A′² + B′². Шварцшильд: A = √(2M/r)/ω.
Правило то же, что в ядре: событие есть ⟺ |смещение от Σ по нормали|² + T′² в шаре окна; положение — проекция на Σ.
Порядок (§527): «разность в конусе» по самому срезу — j позже i, если по Σ есть путь в конусе, то есть t_j − t_i больше времени света по срезу (Optic: геодезическая
оптической метрики (h/f)dr² + (r²/f)dΩ², точно). Влияние идёт по миру — не напрямик через объемлющее пространство и не перескоками по событиям. Плоский срез — ровно правило ядра."""
import math, numpy as np
from goldlab.world.core import numbers, ST, SI, r_for_density

ETA7 = np.array([1, -1, -1, -1, -1, -1, -1.0])
# ---------- порядок мира с массой: путь по срезу (§527) ----------
_GL = {}
def gl(k):
    if k not in _GL: x, w = np.polynomial.legendre.leggauss(k); _GL[k] = (0.5 * (x + 1), 0.5 * w)
    return _GL[k]

class Optic:
    """оптическая метрика среза dl² = (h/f)dr² + (r²/f)dφ² по таблице среза (линейно, как сам срез)."""
    def __init__(s, tab):
        r, f, h = (np.asarray(tab[k], float) for k in ('r', 'f', 'h')); C = r ** 2 / f; bad = np.nonzero(np.diff(C) <= 0)[0]
        i0 = bad[-1] + 1 if len(bad) else 0                                                               # у дыры: только снаружи фотонной сферы (там r²/f растёт и путь один)
        s.r, s.f, s.h, s.C = r[i0:], f[i0:], h[i0:], C[i0:]; s.r0 = s.r[0]
        s.brk = float(tab['Rs']) if 'Rs' in tab else np.inf                                              # край тела: излом метрики — граница кусков интеграла
    def AC(s, r): f = np.interp(r, s.r, s.f); return np.interp(r, s.r, s.h) / f, r * r / f

    def _leg(s, ra, re, b2, k):
        """∫ от ra до re (ra — нижний конец; особенность 1/√(C − b²) у ra снята заменой r = ra + κu² на [ra, ra + κ], κ = min(L, ra),
        дальше — геометрическая замена r = r₁·(re/r₁)^u: так разрешаются и поворот у самого центра, и хвост b/r²): (Δφ, длина)."""
        u, w = gl(k); L = re - ra; kap = np.where(ra > 0, np.minimum(L, ra), L); kap = np.where(s.brk > ra * (1 + 1e-12), np.minimum(kap, s.brk - ra), kap); b = np.sqrt(b2)[:, None]; P = np.zeros(len(ra)); T = np.zeros(len(ra))
        r = ra[:, None] + kap[:, None] * u[None] ** 2; J = 2 * kap[:, None] * u[None] * w[None]
        A, C = s.AC(r); q2 = C - b * b; du = kap[:, None] * u[None] ** 2; sc = np.maximum(ra, 1e-3)
        lin = du < 1e-7 * sc[:, None]                                                                     # у самого поворота r − ra тонет в округлении ra: C(r) − b² = C′·(r − ra) + (C(ra) − b²)
        if lin.any():
            d = 1e-6 * sc; Ca = s.AC(ra)[1]; Cp = (s.AC(ra + d)[1] - Ca) / d; ql = Cp[:, None] * du + np.maximum(Ca - b2, 0)[:, None]; q2 = np.where(lin, ql, q2)
        q = np.sqrt(np.maximum(q2, 1e-300)); P += (b * np.sqrt(A / C) / q * J).sum(1); T += (np.sqrt(A * C) / q * J).sum(1)
        r1 = np.where(kap >= L, re, ra + kap); m = np.clip(s.brk, r1, re)
        for a_, e_ in ((r1, m), (m, re)):
            o = e_ - a_ > 1e-12 * np.maximum(e_, 1e-3)
            if o.any():
                lg = np.log(e_[o] / a_[o])[:, None]; r = a_[o][:, None] * np.exp(u[None] * lg); J = r * lg * w[None]; bo = b[o]
                A, C = s.AC(r); q = np.sqrt(np.maximum(C - bo * bo, 1e-300)); P[o] += (bo * np.sqrt(A / C) / q * J).sum(1); T[o] += (np.sqrt(A * C) / q * J).sum(1)
        return P, T

    def _at(s, sp, rl, rh, k):
        """параметр пути sp ∈ [0, 2]. [0, 1] — без поворота: b² = sp²·C(rl); если есть точка C(r*) = b² на таблице, путь — разность ветвей от r*
        (особенность снята там же, где у настоящего поворота), иначе — прямо. [1, 2] — с поворотом в rm = rl − (sp − 1)(rl − r0)."""
        P = np.zeros(len(sp)); T = np.zeros(len(sp)); a = sp <= 1
        if a.any():                                                                                       # без поворота: мнимая точка поворота r* ∈ [r0, rl] (b² = C(r*)),
            sa, rla, rha = sp[a], rl[a], rh[a]; pa, ta = np.zeros(len(sa)), np.zeros(len(sa))           # при r0 > 0 ниже неё — прямо по b² ≤ C(r0)
            if s.r0 > 0: d = sa < 0.5; rs_ = s.r0 + np.clip(2 * sa - 1, 0, 1) * (rla - s.r0)
            else: d = np.zeros(len(sa), bool); rs_ = sa * rla
            v = ~d
            if v.any():
                bb = s.AC(rs_[v])[1]; p1, t1 = s._leg(rs_[v], rha[v], bb, k); p2, t2 = s._leg(rs_[v], rla[v], bb, k); pa[v], ta[v] = p1 - p2, t1 - t2
            if d.any(): pa[d], ta[d] = s._leg(rla[d], rha[d], (2 * sa[d]) ** 2 * s.C[0], k)
            P[a], T[a] = pa, ta
        c = ~a
        if c.any():
            rm = rl[c] - (sp[c] - 1) * (rl[c] - s.r0); b2 = s.AC(rm)[1]; p1, t1 = s._leg(rm, rl[c], b2, k); p2, t2 = s._leg(rm, rh[c], b2, k)
            P[c], T[c] = p1 + p2, t1 + t2
        return P, T

    def time(s, r1, r2, phi, k=128, it=60, strict=True, batch=6000):
        """время света по срезу между местами с радиусами r1, r2 и углом phi между ними: геодезическая оптической метрики, параметр пути — корень
        Δφ(sp) = phi (метод Иллинойс, до 10⁻¹³ по углу; ошибка времени ≈ b·δφ). strict=False — недостижимое без края таблицы даёт ∞."""
        r1, r2, phi = np.broadcast_arrays(np.asarray(r1, float), np.asarray(r2, float), np.asarray(phi, float)); sh = r1.shape
        r1, r2, phi = r1.ravel(), r2.ravel(), phi.ravel(); T = np.zeros(len(r1))
        for q in range(0, len(r1), batch): T[q:q + batch] = s._time(r1[q:q + batch], r2[q:q + batch], phi[q:q + batch], k, it, strict)
        return T.reshape(sh)

    def _time(s, r1, r2, phi, k, it, strict):
        rl, rh = np.minimum(r1, r2), np.maximum(r1, r2); T = np.zeros(len(r1)); rad = rl < 1e-9                   # через центр: путь радиальный
        if rad.any(): T[rad] = s._leg(rl[rad], rh[rad], np.zeros(rad.sum()), k)[1]
        m = ~rad
        if not m.any(): return T
        rl_, rh_, ph = rl[m], rh[m], phi[m]; nm = len(ph); far = np.zeros(nm, bool)
        if s.r0 > 0:
            far = ph > s._at(np.full(nm, 2.0), rl_, rh_, k)[0] + 1e-12
            if far.any() and strict: raise ValueError('путь света уходит за край таблицы среза')
        a, b = np.zeros(nm), np.full(nm, 2.0); fa = -ph.copy(); fb = np.where(far, 1.0, (s._at(b, rl_, rh_, k)[0] if s.r0 > 0 else np.pi) - ph); side = np.zeros(nm, int)   # r0 = 0: при sp → 2 путь через центр, Δφ → π
        x = a.copy(); act = ~far & (np.abs(fa) > 1e-13)
        for _ in range(it):
            if not act.any(): break
            i = np.nonzero(act)[0]; xi = (a[i] * fb[i] - b[i] * fa[i]) / (fb[i] - fa[i]); fx = s._at(xi, rl_[i], rh_[i], k)[0] - ph[i]; x[i] = xi
            lft = fx * fb[i] > 0                                                                                    # корень в [a, x]: x становится b
            b[i[lft]], fb[i[lft]] = xi[lft], fx[lft]; fa[i[lft & (side[i] == -1)]] *= 0.5; side[i[lft]] = -1
            rt = ~lft; a[i[rt]], fa[i[rt]] = xi[rt], fx[rt]; fb[i[rt & (side[i] == 1)]] *= 0.5; side[i[rt]] = 1
            act[i] = np.abs(fx) > 1e-13
        T[m] = np.where(far, np.inf, s._at(x, rl_, rh_, k)[1]); return T

class Ordered(np.ndarray):
    """события мира на срезе (объемлющие 7D, по времени) вместе с его порядком: bits[j] — упакованное множество всех i ≺ j.
    Порядок привязан к этому массиву и его копиям того же порядка строк (проверка — по столбцу времени); выборки и перестановки его теряют."""
    def __new__(cls, X, bits): o = np.asarray(X).view(cls); o.bits = bits; o.key = hash(np.asarray(X)[:, 0].tobytes()); return o
    def __array_finalize__(self, obj): self.bits = getattr(obj, 'bits', None); self.key = getattr(obj, 'key', None); self.diamond = getattr(obj, 'diamond', False)
    def ok(self): return self.bits is not None and len(self) == len(self.bits) and hash(np.asarray(self)[:, 0].tobytes()) == self.key
    def sub(self, idx, chunk=2048):
        """подмир: события idx (по возрастанию) вместе с их порядком — тот же порядок, только строки и столбцы idx."""
        idx = np.sort(np.asarray(idx)); n, m = len(self), len(idx); B = np.zeros((m, (m + 7) // 8), np.uint8)
        for a in range(0, m, chunk):
            U = np.unpackbits(self.bits[idx[a:a + chunk]], axis=1, count=n, bitorder='little')[:, idx]; B[a:a + chunk] = np.packbits(U, axis=1, bitorder='little')
        return Ordered(np.asarray(self)[idx], B)

def rel_bits(bits, n, rows, cols):
    """C[rows][:, cols] (a ≺ b) из упакованного порядка."""
    U = np.unpackbits(bits[cols], axis=1, count=n, bitorder='little').astype(bool); return U[:, rows].T

def _flat(tab): return np.abs(np.asarray(tab['f']) - 1).max() < 1e-14 and np.abs(np.asarray(tab['h']) - 1).max() < 1e-14

_GTAB = {}

def cut_order(Y, tab, k=128, E0=3.0, NR=72, NP=96, chunk=64, verbose=False):
    """порядок мира на срезе: i ≺ j ⟺ t_j − t_i > T(i → j), T — время света по самому срезу (Optic, точно). Срез плоский — T = |Δx|, правило ядра «разность в конусе».
    Иначе: отношение g = T/|Δx| по таблице (r₁, r₂, φ) с проверенной ошибкой ε; пары ближе ε к конусу и короткие пары (|Δx| < E0 шагов таблицы) — точным счётом.
    Таблица — только способ быстро решить далёкие от конуса пары: решения проверены точным счётом (0 расхождений) и не зависят от E0 и размера таблицы. Возвращает bits."""
    import time
    X = np.asarray(Y)[:, :4]; n = len(X); t = X[:, 0]; P3 = X[:, 1:]; bits = np.zeros((n, (n + 7) // 8), np.uint8); T0 = time.time()
    if _flat(tab):
        for a in range(0, n, chunk):
            j = np.arange(a, min(n, a + chunk)); d = X[j][:, None, :] - X[None, :, :]; R = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 0)
            bits[j] = np.packbits(R, axis=1, bitorder='little')
        return bits
    O = Optic(tab); rr = np.linalg.norm(P3, axis=1); rmin = float(O.r0)
    if rr.min() < rmin: raise ValueError('события внутри фотонной сферы: путь света по срезу неоднозначен')
    rmax = float(np.ceil(rr.max() + 1e-9)); rg = np.linspace(rmin, rmax, NR); pg = np.linspace(0.0, np.pi, NP)
    key = (hash(O.f.tobytes()), hash(O.h.tobytes()), hash(O.r.tobytes()), rmax, NR, NP, k)
    import hashlib, os
    fg = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'order', 'g_' + hashlib.md5(repr(key).encode()).hexdigest()[:16] + '.npy')
    if key not in _GTAB and os.path.exists(fg): _GTAB.clear(); _GTAB[key] = np.load(fg)
    if key not in _GTAB:                                                                                  # таблица g одна на срез: миры с разными сдвигами решётки её делят
        i1, i2 = np.triu_indices(NR); R1 = np.repeat(rg[i1], NP); R2 = np.repeat(rg[i2], NP); PH = np.tile(pg, len(i1)); EE = np.sqrt(np.maximum(R1 ** 2 + R2 ** 2 - 2 * R1 * R2 * np.cos(PH), 0))
        ok = EE > 1e-9; Tg = np.zeros(len(R1)); Tg[ok] = O.time(R1[ok], R2[ok], PH[ok], k=k, strict=False); gg = np.where(ok, Tg / np.maximum(EE, 1e-300), 1.0)
        G = np.ones((NR, NR, NP)); G[i1, i2] = gg.reshape(-1, NP); G[i2, i1] = gg.reshape(-1, NP); _GTAB.clear(); _GTAB[key] = G
        os.makedirs(os.path.dirname(fg), exist_ok=True); np.save(fg, G)
    G = _GTAB[key]
    dr, dp = rg[1] - rg[0], pg[1] - pg[0]
    def gint(r1, r2, ph):
        x, y, z = (r1 - rmin) / dr, (r2 - rmin) / dr, ph / dp; ix = np.minimum(x.astype(int), NR - 2); iy = np.minimum(y.astype(int), NR - 2); iz = np.minimum(z.astype(int), NP - 2)
        fx, fy, fz = x - ix, y - iy, z - iz; out = 0.0
        for ax, wx in ((0, 1 - fx), (1, fx)):
            for ay, wy in ((0, 1 - fy), (1, fy)):
                for az, wz in ((0, 1 - fz), (1, fz)): out = out + wx * wy * wz * G[ix + ax, iy + ay, iz + az]
        return out
    E0 = E0 * dr                                                                                          # короче E0 шагов таблицы — точным счётом (у совпадения точек g зависит от направления)
    def geo(ia, ib):
        ra, rb = rr[ia], rr[ib]; c = (P3[ia] * P3[ib]).sum(1) / np.maximum(ra * rb, 1e-300); return ra, rb, np.arccos(np.clip(c, -1, 1)), np.linalg.norm(P3[ib] - P3[ia], axis=1)
    rs = np.random.default_rng(0); m = 8000; pa = P3[rs.integers(n, size=m)]; nv = rs.normal(size=(m, 3)); nv /= np.linalg.norm(nv, axis=1)[:, None]
    pb = pa + nv * np.exp(rs.uniform(np.log(E0), np.log(2 * rmax), m))[:, None]; rb_ = np.linalg.norm(pb, axis=1); kk = (rb_ <= rmax) & (rb_ >= rmin)   # проверка таблицы: пары от мест мира
    pa, pb = pa[kk], pb[kk]; ra, rb = np.linalg.norm(pa, axis=1), rb_[kk]; ph = np.arccos(np.clip((pa * pb).sum(1) / (ra * rb), -1, 1)); E = np.linalg.norm(pb - pa, axis=1)   # на всех длинах ≥ E0
    ge = gint(ra, rb, ph); fin = np.isfinite(ge); err = np.abs(ge[fin] - O.time(ra[fin], rb[fin], ph[fin], k=k) / E[fin]); Ef = E[fin]
    eb = np.geomspace(E0, 2 * rmax, 13); ib = np.clip(np.digitize(Ef, eb) - 1, 0, 11); emax = np.array([err[ib == q].max() if (ib == q).any() else np.inf for q in range(12)])
    emax = np.maximum.accumulate(emax[::-1])[::-1]                                                        # огибающая сверху: на длине e ошибка не больше, чем на любой меньшей
    epsb = 3 * emax + 1e-7; epsf = lambda e: epsb[np.clip(np.digitize(e, eb) - 1, 0, 11)]; eps = float(epsb.max())
    Gf = G[np.isfinite(G)]; glo, ghi = Gf.min() - eps, Gf.max() + eps
    if verbose: print('   путь по срезу: таблица %d×%d×%d, ошибка g ≤ %.1e (коротких) … %.1e (длинных), g ∈ [%.4f, %.4f], %.0f с' % (NR, NR, NP, epsb[0], epsb[-1], glo, ghi, time.time() - T0), flush=True)
    ex_i, ex_j = [], []
    for a in range(0, n, chunk):
        j = np.arange(a, min(n, a + chunk)); jm = j[-1]; D = X[j][:, None, :] - X[None, :jm, :]; dt = D[..., 0]; E = np.sqrt((D[..., 1:] ** 2).sum(-1)); R = dt > ghi * E   # раньше — только i < j (по времени)
        band = (dt > 0) & (dt > glo * E) & ~R; jj, ii = np.nonzero(band)
        if len(jj):
            e = E[jj, ii]; short = e < E0; lo = ~short; jl, il = jj[lo], ii[lo]
            if len(jl):
                c = (P3[j[jl]] * P3[il]).sum(1) / np.maximum(rr[j[jl]] * rr[il], 1e-300); g = gint(rr[j[jl]], rr[il], np.arccos(np.clip(c, -1, 1))); el = E[jl, il]; d_ = dt[jl, il] - g * el
                ep = epsf(el); R[jl, il] = d_ > ep * el; un = (np.abs(d_) <= ep * el) | ~np.isfinite(g); ex_i.append(il[un]); ex_j.append(j[jl[un]])
            ex_i.append(ii[short]); ex_j.append(j[jj[short]])
        pk = np.packbits(R, axis=1, bitorder='little'); bits[j, :pk.shape[1]] = pk
    ex_i = np.concatenate(ex_i) if ex_i else np.zeros(0, int); ex_j = np.concatenate(ex_j) if ex_j else np.zeros(0, int)
    for a in range(0, len(ex_i), 20000):
        ia, ib = ex_i[a:a + 20000], ex_j[a:a + 20000]; ra, rb, ph, E = geo(ia, ib); yes = (t[ib] - t[ia]) > O.time(ra, rb, ph, k=k)
        np.bitwise_or.at(bits, (ib[yes], ia[yes] >> 3), (1 << (ia[yes] & 7)).astype(np.uint8))
    if verbose: print('   порядок: %d событий, точным счётом %d пар, %.0f с' % (n, len(ex_i), time.time() - T0), flush=True)
    return bits


class Cut:
    """срез по таблице r → A, A′, B′, B (любое f, h; Шварцшильд, звезда, Р — Т)."""
    flatguess = True
    def __init__(s, tab, omega): s.c = tab; s.w = omega; s.M = tab.get('M', 0.0)
    def A(s, r): return np.interp(r, s.c['r'], s.c['A'])
    def Ap(s, r): return np.interp(r, s.c['r'], s.c['Ap'])
    def Bp(s, r): return np.interp(r, s.c['r'], s.c['Bp'])
    def B(s, r): return np.interp(r, s.c['r'], s.c['B'])
    def surf(s, t, X):
        r = np.linalg.norm(X, axis=-1); A = s.A(r)
        return np.concatenate([t[..., None], X, (A * np.cos(s.w * t))[..., None], (A * np.sin(s.w * t))[..., None], s.B(r)[..., None]], -1)
    def guess(s, P): return P[:, 0].copy(), P[:, 1:4].copy()                                             # объемлющие (T, x, y, z) = места на срезе
    def amb_box(s, c, h, Va): return Va                                                                   # объемлющие физические точки ромба (относительно центра)
    def shadow_box(s, c, h, rlo, rhi):
        rr = np.linspace(max(rlo, 0.0), rhi, 400); Am = float(np.max(s.A(rr))); return [(-Am, Am), (-Am, Am), (float(np.min(s.B(rr))), float(np.max(s.B(rr))))]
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

def project(cut, P, iters=6, check=True):
    """ближайшая по нормали точка Σ: (t, X, |нормаль|²)."""
    t, X = cut.guess(P); bad = np.zeros(len(t), bool)
    for _ in range(iters):
        S = cut.surf(t, X); D = cut.tangents(t, X); d = P - S; DE = D * ETA7; g = DE @ D.transpose(0, 2, 1)
        b = ~(np.abs(np.linalg.det(g)) > 1e-8) | ~np.isfinite(g).all((1, 2)); bad |= b; g[b] = np.diag([1.0, -1, -1, -1]); d[b] = 0; DE[b] = 0
        du = np.linalg.solve(g, DE @ d[..., None])[..., 0]; t += du[:, 0]; X += du[:, 1:]
    d = P - cut.surf(t, X); D = cut.tangents(t, X); res = np.abs(((D * ETA7) @ d[..., None])[..., 0]).max(1); tol = 1e-3 * (1 + np.abs(P).max(1))
    slow = np.nonzero(~bad & ~(res < tol))[0]
    if len(slow):                                                                    # не сошлись за iters шагов — дожать (до 60): молча выкинуть точку — потерять событие (§536)
        tt, XX = t[slow].copy(), X[slow].copy(); Ps = P[slow]; bb = np.zeros(len(slow), bool)
        for _ in range(60 - iters):
            S = cut.surf(tt, XX); Dd = cut.tangents(tt, XX); dd = Ps - S; DE = Dd * ETA7; g = DE @ Dd.transpose(0, 2, 1)
            b = ~(np.abs(np.linalg.det(g)) > 1e-8) | ~np.isfinite(g).all((1, 2)); bb |= b; g[b] = np.diag([1.0, -1, -1, -1]); dd[b] = 0; DE[b] = 0
            du = np.linalg.solve(g, DE @ dd[..., None])[..., 0]; tt += du[:, 0]; XX += du[:, 1:]
        t[slow], X[slow] = tt, XX; bad[slow] |= bb; d = P - cut.surf(t, X); D = cut.tangents(t, X); res = np.abs(((D * ETA7) @ d[..., None])[..., 0]).max(1)
    n2 = -((d * d) @ ETA7)
    n2[bad | ~np.isfinite(n2) | (check & ~(res < tol))] = np.inf              # не сошлась проекция — не событие (иначе ложно в окне)
    return t, X, n2

def lattice_iso(rs):
    """случайный буст (до 0.6) и поворот решётки относительно среза."""
    from scipy.linalg import expm
    Gm = np.zeros((4, 4)); bv = rs.normal(size=3); bv *= 0.6 / np.linalg.norm(bv); Gm[0, 1:] = Gm[1:, 0] = bv
    R = np.zeros((4, 4)); r3 = rs.normal(0, 1.5, 3); R[1, 2], R[2, 1], R[1, 3], R[3, 1], R[2, 3], R[3, 2] = r3[0], -r3[0], r3[1], -r3[1], r3[2], -r3[2]
    return expm(Gm) @ expm(R)

def points(cut, c, h, Lm, sh, rw, rlo, rhi, disp=0.75, chunk=40, coords='ambient'):
    """события Σ в ромбе |t| + |X − c| ≤ h около c (объемлющие координаты 7D). Lm — изометрия решётки, sh — сдвиг (8 чисел), rw — радиус окна;
    rlo, rhi — пределы r на Σ (для оценки размаха тени A, B)."""
    def pref(Xa, mg): return np.abs(Xa[:, 0]) + np.linalg.norm(Xa[:, 1:4] - c[1:], axis=1) <= h + mg
    dirs = np.random.default_rng(0).normal(size=(400, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    Va = np.concatenate([np.array([[h, 0, 0, 0], [-h, 0, 0, 0]]), np.concatenate([np.zeros((400, 1)), h * dirs], 1)])
    ca = cut.surf(np.array([0.0]), np.asarray(c, float)[None, 1:4])[0][:4]                               # центр ромба в объемлющих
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
            n0 = len(W); B = max(1, 4_000_000 // max(n, 1)); II, JJ, WW = [], [], []               # кусками строк: память ~4·10⁶ пар, не n0·n (большие ромбы)
            for b0 in range(0, n0, B):
                ii = np.repeat(np.arange(b0, min(n0, b0 + B)), n); jj = np.tile(np.arange(n), len(ii) // n); Wn = W[ii] + dq[jj]; kk = Wn <= r2
                II.append(ii[kk]); JJ.append(jj[kk]); WW.append(Wn[kk])
            ii, jj = np.concatenate(II), np.concatenate(JJ); cols = [c_[ii] for c_ in cols] + [jj]; W = np.concatenate(WW)
        it, ix, iy, iz = cols
        if len(it) == 0: continue
        for q0 in range(0, len(it), 100_000):                                   # кусками кандидатов: проекция держит N×4×7 матриц
            it_, ix_, iy_, iz_ = it[q0:q0 + 100_000], ix[q0:q0 + 100_000], iy[q0:q0 + 100_000], iz[q0:q0 + 100_000]
            Yp = np.stack([t[it_], x[ix_], y[iy_], z[iz_]], 1); Ys = np.stack([tq[it_], xq[ix_], yq[iy_], zq[iz_]], 1); Xp = (Yp - sh[:4]) @ Lm.T + ca
            Q = Xp if cut.flatguess else np.concatenate([a_[:, None] if a_.ndim == 1 else a_ for a_ in cut.guess(np.concatenate([Xp, Ys[:, 1:]], 1))], 1); m = pref(Q, disp)   # грубо: в ромбе ли (места на срезе)
            if not m.any(): continue
            Xp, Ys = Xp[m], Ys[m]; P = np.concatenate([Xp, Ys[:, 1:]], 1); t2, X2, n2 = project(cut, P, iters=2, check=False)
            m = (n2 + Ys[:, 0] ** 2 <= 1.05 * rw * rw) & pref(np.concatenate([t2[:, None], X2], 1), 0.05); P, Ys = P[m], Ys[m]
            tt, XX, n2 = project(cut, P); acc = n2 + Ys[:, 0] ** 2 <= rw * rw; o = np.concatenate([tt[acc, None], XX[acc]], 1); outs.append(o[pref(o, 0.0)])
    Xa = np.concatenate(outs) if outs else np.zeros((0, 4))
    return Xa if coords == 'cut' else cut.surf(Xa[:, 0], Xa[:, 1:4])                 # места на срезе (t, x, y, z) или объемлющие (T, x, y, z, x′, y′, z′)

def events_on_cut(tab, omega, c, h, rho, seed=0, disp=0.75):
    """события на срезе в ромбе полувысоты h около c (4 числа: t, x, y, z): объемлющие 7D координаты, по времени — без порядка (для счёта событий)."""
    rs = np.random.default_rng(seed); cut = Cut(tab, omega); Lm = lattice_iso(rs); sh = np.concatenate([rs.uniform(0, 400, 4), rs.uniform(-3, 3, 4)])
    rc = np.linalg.norm(c[1:]); Y = points(cut, np.asarray(c, float), h, Lm, sh, r_for_density(rho, 4), max(rc - h - 1, 0.0), rc + h + 1, disp=disp)
    return Y[np.argsort(Y[:, 0], kind='stable')]

ORDER_VER = 'путь-по-срезу-2'                                                                        # 2: проекция дожимается до сходимости (§536)                                                                        # меняется — старый кэш порядка не читается

def world_on_cut(tab, omega, c, h, rho, seed=0, disp=0.75, verbose=False, cache=True, diamond=False):
    """мир на срезе: события (events_on_cut) с порядком мира (Ordered, cut_order — путь по срезу). Порядок считается минуты — кэш на диске
    (work/order, ключ — таблица среза, ω, место, размер, ρ, сдвиг решётки и версия правила; не в git)."""
    import hashlib, os
    key = hashlib.md5(b''.join([np.ascontiguousarray(tab[k], float).tobytes() for k in ('r', 'f', 'h', 'A', 'B') if k in tab] +
                               [repr((omega, tuple(np.asarray(c, float)), h, rho, seed, disp, ORDER_VER)).encode()])).hexdigest()[:16]
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'order'); fy, fb = os.path.join(d, key + '_Y.npy'), os.path.join(d, key + '_bits.npy')
    if cache and os.path.exists(fy) and os.path.exists(fb): W = Ordered(np.load(fy), np.load(fb))
    else:
        Y = events_on_cut(tab, omega, c, h, rho, seed, disp); bits = cut_order(Y, tab, verbose=verbose)
        if cache:
            os.makedirs(d, exist_ok=True); np.save(fy, Y); np.save(fb, bits)
        W = Ordered(Y, bits)
    return order_diamond(W, tab, c, h) if diamond and not _flat(tab) else W          # diamond — ромб порядка (для приборов счёта, читающих t̂, r̂ из P, F: slice_build), §536

def diamond_size(tab, c, h, n=40000):
    """полувысота ромба координат, ромб порядка которого имеет тот же собственный 4-объём, что плоский ромб полувысоты h: тот же размер мира в его собственной мере
    (с телом свет медленнее, ромб порядка уже — мир строится выше). Объём — ∫√(f·h) по ромбу порядка (r — площадной), выборка точек фиксирована."""
    if _flat(tab): return h
    key = (hash(np.asarray(tab['f']).tobytes()), hash(np.asarray(tab['h']).tobytes()), tuple(np.asarray(c, float)), h, n)
    if key in _DSIZE: return _DSIZE[key]
    from scipy.optimize import brentq
    rng = np.random.default_rng(12345); U = rng.uniform(-1, 1, (4 * n, 4)); U = U[np.abs(U[:, 0]) + np.linalg.norm(U[:, 1:], axis=1) < 1][:n]
    c = np.asarray(c, float); O = Optic(tab); V0 = 2 * np.pi / 3                     # объём ромба |t| + |x| < 1
    fr = lambda r: np.sqrt(np.interp(r, O.r, O.f) * np.interp(r, O.r, O.h))
    def V(hw):
        X = c[None, :] + hw * U; r1 = np.linalg.norm(c[1:]); r2 = np.linalg.norm(X[:, 1:], axis=1)
        cosv = (X[:, 1:] @ c[1:]) / np.maximum(r1 * r2, 1e-300) if r1 > 0 else np.ones(len(X)); T = O.time(np.full(len(X), r1), r2, np.arccos(np.clip(cosv, -1, 1)), strict=False)
        dt = X[:, 0] - c[0]; ins = (dt + hw > T) & (hw - dt > T); return V0 * hw ** 4 * np.mean(ins * fr(r2))
    _DSIZE[key] = brentq(lambda hw: V(hw) - V0 * h ** 4, h, 2 * h, xtol=1e-3); return _DSIZE[key]
_DSIZE = {}

def order_diamond(W, tab, c, h):
    """ромб мира — ромб его порядка: события между точками среза p = c − h·t̂ и q = c + h·t̂ (вершины — места среза, не события: срез есть и там, где событий нет),
    t − t_p > T(p → x) и t_q − t > T(x → q), T — время света по срезу (Optic). Плоский срез — ровно ромб |t| + |x − c| < h; с телом свет медленнее, и ромб порядка уже ромба координат."""
    X = np.asarray(W)[:, :4]; c = np.asarray(c, float); c3 = c[1:]; x3 = X[:, 1:]; r1 = np.linalg.norm(c3); r2 = np.linalg.norm(x3, axis=1)
    cosv = (x3 @ c3) / np.maximum(r1 * r2, 1e-300) if r1 > 0 else np.ones(len(X)); phi = np.arccos(np.clip(cosv, -1, 1))
    T = Optic(tab).time(np.full(len(X), r1), r2, phi, strict=False); dt = X[:, 0] - c[0]
    D = W.sub(np.nonzero((dt + h > T) & (h - dt > T))[0]); D.diamond = True; return D

# ---------- однородно расширяющийся срез (§528): Фридман, вложенный точно в объемлющее ----------
class CutFRW:
    """срез ds² = a(t)²(dt² − dx²) (t — конформное время от середины, x — сопутствующие места). Вложение — точное, в плоскость (T, z′) и оси x, y, z:
    U = a/H, V = H·(a·|x|² + G(t)), G′ = a²/a′, G(0) = 1/H², Y = a·x; T = (U + V)/2, z′ = (U − V)/2 ⇒ dU dV − dY² = a²(dt² − dx²). Множители H и 1/H — буст объемлющего
    (изометрия): без него срез почти светоподобен в (T, z′) и тянется на 1/H; с ним T ≈ t, z′ ≈ H(t² − |x|²)/2 — кривизна вложения ~ H, много меньше окна.
    Порядок такого среза — путь в конусе по самому срезу: срез конформно плоский, так что это ровно правило ядра «разность в конусе» в (t, x) — без разложения
    на время и пространство. kind: 'deSitter' — a = 1/(1 − Ht); 'matter' — a = (1 + Ht/2)² (пыль); H — темп расширения в середине (a′/a² при t = 0)."""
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
    """расширяющийся мир: места событий на срезе (t — конформное время, x — сопутствующие), по t. Порядок — правило ядра на (t, x) (срез конформно плоский)."""
    rs = np.random.default_rng(seed); cut = CutFRW(kind, H); Lm = lattice_iso(rs); sh = np.concatenate([rs.uniform(0, 400, 4), rs.uniform(-3, 3, 4)])
    X = points(cut, np.zeros(4), h, Lm, sh, r_for_density(rho, 4), 0.0, h + 1, disp=disp, coords='cut'); return X[np.argsort(X[:, 0], kind='stable')]

# ---------- мир 1+1 на расширяющемся срезе (§535): та же постройка в двух измерениях — окно-круг (q = 2) ----------
def frw_world11(H, X0, T0, rho, seed=0, iters=40):
    """де Ситтер 1+1: ds² = a(t)²(dt² − dx²), a = 1/(1 − Ht), вложен точно в (T, X, X′): U = a/H, V = H(a x² + G), G = 1/H² + t/H, Y = a·x; T = (U + V)/2, X′ = (U − V)/2.
    События — правило окна ядра 1+1 (круг радиуса r в тени: нормаль к срезу в (T, X, X′) и T′), места — (t, x) на срезе; |t| < T0, |x| < X0 (сопутствующие).
    Проекция на срез — Гаусс — Ньютон до остатка < 10⁻⁹ (не сошлось — не событие)."""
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
