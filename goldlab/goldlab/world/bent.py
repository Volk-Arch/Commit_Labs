"""ИЗОГНУТЫЙ СРЕЗ 3+1 — Шварцшильд-стенд (legacy-мишень архива G28, §896).
Общее представление упакованного порядка (`Ordered`, `rel_bits`) вынесено в `world/order.py`,
конформно-плоская космология (`CutFRW`, `frw_world`, `frw_world11`, `project`, `points`, `lattice_iso`) — в `world/frw.py`
(реэкспортируются здесь для обратной совместимости; после архива G28 этот файл удаляется чисто, без влияния на ядро и FRW)."""
import math, numpy as np
from goldlab.world.core import r_for_density
from goldlab.world.order import Ordered, rel_bits
from goldlab.world.frw import ETA7, project, lattice_iso, points, CutFRW, frw_world, frw_world11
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

