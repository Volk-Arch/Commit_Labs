# СТАРЫЙ движок World + канон-марши со вставкой/фазой (вынесено из rules31, §812/G14). Используют ТОЛЬКО архивные опыты.
# Активный код полностью на ExchangeWorld (rules31). Вставка-при-E — диагностический прибор чтения (§708/§709), не механизм;
# чистый механизм — фаза на всех шагах (ExchangeWorld.single / cleanatom31). Общие numba-ядра (links/_sweep/_acc) — в rules31.
import math, numpy as np, numba
from goldlab.instruments import contref
from goldlab.instruments.hinv import _fixed_point
from goldlab.world.regions import make_world
from goldlab.world.rules31 import links, _sweep, _acc, SX, SY, SZ
from goldlab.world.orderobs import (nucleus, axis_chain, nv_of, dt_stencil, radar_channels,
                                    observer_chain, chain_clock, gps, radar_dist)

class World:
    """мир, связи, таблица внутреннего веса; марш с вставками."""
    def __init__(self, X, rho, M, H, R, rho_ev=None):
        """rho_ev — местная плотность у каждого события (сетчатка); веса знают её: связь c = (ρ_x ρ_y)^¼/(2π√6), вставки и источник ∝ 1/ρ."""
        from scipy.special import j1
        o = np.argsort(X[:, 0]); self.X = np.ascontiguousarray(X[o]); self.rho, self.M, self.H, self.R = rho, M, H, R
        self.rev = np.full(len(X), float(rho)) if rho_ev is None else np.asarray(rho_ev, float)[o]
        self.ptr, self.lk = links(self.X, float(self.rev.min())); self.c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6))
        xs = np.repeat(np.arange(len(self.X)), np.diff(self.ptr)); self.lw = np.ascontiguousarray((self.rev[xs] * self.rev[self.lk]) ** 0.25 / (2 * math.pi * math.sqrt(6)))
        umax = (self.X[:, 0].max() - self.X[:, 0].min()) ** 2 + 1; self.du = umax / 200000; ug = np.arange(200001) * self.du; tau = np.sqrt(ug) + 1e-9
        self.ug = ug; self.wg = -M * j1(M * tau) / (4 * np.pi * tau)
        self.at = Atom(self.X, rho, M, H, R)
    def run(self, b, pauli=0.0, f=None, dU=None):
        at = self.at; dUv = at.dU if dU is None else dU
        Bm = np.ascontiguousarray((b[:, None, None] * at.eye + pauli * 1j * dUv[:, None, None] * at.sr) / self.rev[:, None, None], dtype=np.complex128)
        f = np.ascontiguousarray((at.src() if f is None else f) * (self.rev.min() / self.rev)[:, None], dtype=np.complex128)
        return _sweep(self.X, self.ptr, self.lk, self.lw, self.ug, self.wg, self.du, f, Bm)[:, 0]
    def field_links(self, g, alpha):
        """правило 5: U(x) = −α·4πc/ρ·Σ_{y ⋖ x} g(y), g — плотность заряда источника (∫g d³x = 1)."""
        s = np.zeros(len(self.X))
        for x in range(len(self.X)): s[x] = g[self.lk[self.ptr[x]:self.ptr[x + 1]]].sum()
        return -alpha * 4 * math.pi * self.c / self.rho * s   # (для однородного мира)
    # ---------- канон «атом из порядка» (§36): ядро — события у оси, поле — счёт по связям, пинок — минимальные события ----------
    def order_setup(self, alpha, r_n=1.0):
        """основная сборка атома: всё, что уже выращено из порядка. Формулы (аналитическое поле, гладкий пинок) — только для сравнения."""
        g, self.nuc = nucleus(self.X, r_n); self.U_order = self.field_links(g, alpha)
        f = np.zeros((len(self.X), 2), complex); f[np.diff(self.ptr) == 0, 0] = 1.0; self.f_order = f
        self.chain = axis_chain(self.X); return self
    def level_order(self, pauli=0.0, E0=None, dU=None):
        """уровень по канону: поле из связей, пинок по начальному срезу; энергия — собственная частота (неподвижная точка ω(E) = E)."""
        U = self.U_order; lev = lambda phi: level_hinv(self.at, phi) if np.all(np.isfinite(phi)) else np.nan
        return _fixed_point(lambda E: lev(self.run(-(2 * E * U - U * U), pauli, f=self.f_order, dU=dU)), E0 or 0.85 * self.M, tol=3e-4, it=6)
    def clock(self):
        """часы ядра из порядка: собственное время k-го тика = τ из числа событий в интервале (тик 0, тик k), таблица кристалла."""
        import os
        tab = np.load(os.path.join(os.path.dirname(__file__), 'data', 'nv_table_gold31.npy')); c0 = self.chain[0]; out = [0.0]
        for k in self.chain[1:]:
            a = self.X - self.X[c0]; b = self.X[k] - self.X
            n = ((a[:, 0] > 0) & (a[:, 0] ** 2 - (a[:, 1:] ** 2).sum(1) > 1e-12) & (b[:, 0] > 0) & (b[:, 0] ** 2 - (b[:, 1:] ** 2).sum(1) > 1e-12)).sum()
            out.append(float((24 * nv_of(n, tab) / (math.pi * self.rho)) ** 0.25) if n > 0 else 0.0)
        return np.array(out)
    def level(self, U, pauli=0.0, E0=None):
        lev = lambda phi: level_hinv(self.at, phi) if np.all(np.isfinite(phi)) else np.nan
        return _fixed_point(lambda E: lev(self.run(-(2 * E * U - U * U), pauli)), E0 or 0.85 * self.M, tol=3e-4, it=6)



# ---------------- event sourcing (ПРОТОТИП, §34: точен до 0.1–2 %, пока медленнее полной суммы — нужна иерархия ячеек) ----------------
# Журнал событий не перечитывается целиком: каждая пройденная точка добавляет свой источник в агрегат своей ячейки (S0 = Σs, S1 = Σs·(y − центр)).
# Ячейка целиком внутри конуса прошлого — берётся агрегатом (вес в центре + градиент веса × S1), целиком вне — пропускается,
# режущая конус — поштучно. Линейность распространения делает свёртку законной; точность — по гладкости веса Бесселя.
@numba.njit
def _wfun(u, wg, du):
    f = u / du; i = int(f)
    if i >= len(wg) - 1: return wg[-1]
    return wg[i] + (f - i) * (wg[i + 1] - wg[i])

@numba.njit(parallel=True)
def _acc_es(X, x, src, wg, du, cell_of, cstart, cevents, cbox, S0, S1, S2, ncell):
    a0r = 0.0; a0i = 0.0; a1r = 0.0; a1i = 0.0; tx = X[x, 0]
    for c in numba.prange(ncell):
        t0 = cbox[c, 0]; t1 = cbox[c, 1]
        if t0 >= tx: continue
        # расстояния от x до бокса ячейки
        dmin2 = 0.0; dmax2 = 0.0
        for k in range(3):
            lo = cbox[c, 2 + 2 * k]; hi = cbox[c, 3 + 2 * k]; p = X[x, 1 + k]
            dl = lo - p; dh = p - hi; dd = max(dl, dh, 0.0); dmin2 += dd * dd
            dm = max(abs(p - lo), abs(hi - p)); dmax2 += dm * dm
        dtmin = tx - t1; dtmax = tx - t0
        if dtmin > 0 and dtmin * dtmin > dmax2:      # целиком внутри: агрегат
            cx = 0.5 * (t0 + t1); cy = 0.5 * (cbox[c, 2] + cbox[c, 3]); cz = 0.5 * (cbox[c, 4] + cbox[c, 5]); cw = 0.5 * (cbox[c, 6] + cbox[c, 7])
            e0 = tx - cx; e1 = X[x, 1] - cy; e2 = X[x, 2] - cz; e3 = X[x, 3] - cw; u = e0 * e0 - e1 * e1 - e2 * e2 - e3 * e3
            h = du * 8; w = _wfun(u, wg, du); wm = _wfun(max(u - h, 0.0), wg, du); wpl = _wfun(u + h, wg, du)
            wp = (wpl - wm) / (2 * h); wpp = (wpl - 2 * w + wm) / (h * h)
            # u(y) = u + Σ 2E_a δ_a + (δt² − δx²), E = (−e0, e1, e2, e3): Тейлор до второго порядка по моментам ячейки
            E0 = -e0; E1 = e1; E2 = e2; E3 = e3
            for comp in range(2):
                v = w * S0[c, comp] + wp * (2 * (E0 * S1[c, comp, 0] + E1 * S1[c, comp, 1] + E2 * S1[c, comp, 2] + E3 * S1[c, comp, 3])
                                             + S2[c, comp, 0, 0] - S2[c, comp, 1, 1] - S2[c, comp, 2, 2] - S2[c, comp, 3, 3])
                q = 0j; Ev = (E0, E1, E2, E3)
                for i in range(4):
                    for j in range(4): q += Ev[i] * Ev[j] * S2[c, comp, i, j]
                v += 0.5 * wpp * 4 * q
                if comp == 0: a0r += v.real; a0i += v.imag
                else: a1r += v.real; a1i += v.imag
            continue
        if dtmax <= 0 or dtmax * dtmax < dmin2: continue   # целиком вне конуса
        for e in range(cstart[c], cstart[c + 1]):
            y = cevents[e]
            if y >= x: continue
            dt = tx - X[y, 0]; d2 = (X[x, 1] - X[y, 1]) ** 2 + (X[x, 2] - X[y, 2]) ** 2 + (X[x, 3] - X[y, 3]) ** 2; u = dt * dt - d2
            if u <= 0 or dt <= 0: continue
            w = _wfun(u, wg, du)
            a0r += w * src[y, 0].real; a0i += w * src[y, 0].imag; a1r += w * src[y, 1].real; a1i += w * src[y, 1].imag
    return a0r, a0i, a1r, a1i

@numba.njit
def _sweep_es(X, ptr, lk, lw, wg, du, f, Bm, cell_of, cstart, cevents, cbox, ncell):
    n = X.shape[0]; phi = np.zeros((n, 2), np.complex128); src = f.copy()
    S0 = np.zeros((ncell, 2), np.complex128); S1 = np.zeros((ncell, 2, 4), np.complex128); S2 = np.zeros((ncell, 2, 4, 4), np.complex128)
    for x in range(n):
        a0r, a0i, a1r, a1i = _acc_es(X, x, src, wg, du, cell_of, cstart, cevents, cbox, S0, S1, S2, ncell)
        a0 = complex(a0r, a0i); a1 = complex(a1r, a1i)
        for e in range(ptr[x], ptr[x + 1]):
            y = lk[e]; a0 += lw[e] * src[y, 0]; a1 += lw[e] * src[y, 1]
        phi[x, 0] = a0; phi[x, 1] = a1
        src[x, 0] += Bm[x, 0, 0] * a0 + Bm[x, 0, 1] * a1; src[x, 1] += Bm[x, 1, 0] * a0 + Bm[x, 1, 1] * a1
        # событие записано в журнал: добавить в агрегат своей ячейки
        cc = cell_of[x]; ct = 0.5 * (cbox[cc, 0] + cbox[cc, 1]); d = (X[x, 0] - ct, X[x, 1] - 0.5 * (cbox[cc, 2] + cbox[cc, 3]), X[x, 2] - 0.5 * (cbox[cc, 4] + cbox[cc, 5]), X[x, 3] - 0.5 * (cbox[cc, 6] + cbox[cc, 7]))
        for comp in range(2):
            S0[cc, comp] += src[x, comp]
            for k in range(4):
                S1[cc, comp, k] += src[x, comp] * d[k]
                for l in range(4): S2[cc, comp, k, l] += src[x, comp] * d[k] * d[l]
    return phi

def cells(X, dt=2.0, dx=3.0):
    t0 = X[:, 0].min(); lo = X[:, 1:].min(0)
    it = ((X[:, 0] - t0) // dt).astype(np.int64); ix = ((X[:, 1:] - lo) // dx).astype(np.int64)
    nt = it.max() + 1; nx = ix.max(0) + 1; key = ((it * nx[0] + ix[:, 0]) * nx[1] + ix[:, 1]) * nx[2] + ix[:, 2]
    uk, cell_of = np.unique(key, return_inverse=True); o = np.argsort(cell_of, kind='stable'); cstart = np.searchsorted(cell_of[o], np.arange(len(uk) + 1))
    box = np.empty((len(uk), 8))
    kt = uk // (nx[0] * nx[1] * nx[2]); r_ = uk % (nx[0] * nx[1] * nx[2]); kx = r_ // (nx[1] * nx[2]); r_ = r_ % (nx[1] * nx[2]); ky = r_ // nx[2]; kz = r_ % nx[2]
    box[:, 0] = t0 + kt * dt; box[:, 1] = box[:, 0] + dt
    for j, k_ in enumerate((kx, ky, kz)): box[:, 2 + 2 * j] = lo[j] + k_ * dx; box[:, 3 + 2 * j] = box[:, 2 + 2 * j] + dx
    return cell_of.astype(np.int64), cstart.astype(np.int64), o.astype(np.int64), box

def run_es(W, b, pauli=0.0, dt=2.0, dx=3.0):
    """то же, что World.run, но далёкое прошлое — агрегатами ячеек."""
    at = W.at; Bm = np.ascontiguousarray((b[:, None, None] * at.eye + pauli * 1j * at.dU[:, None, None] * at.sr) / W.rev[:, None, None], dtype=np.complex128)
    if getattr(W, '_cells', None) is None or W._cells[0] != (dt, dx): W._cells = ((dt, dx), cells(W.X, dt, dx))
    cell_of, cstart, cev, box = W._cells[1]
    return _sweep_es(W.X, W.ptr, W.lk, W.lw, W.wg, W.du, np.ascontiguousarray(at.src() * (W.rev.min() / W.rev)[:, None], dtype=np.complex128), Bm, cell_of, cstart, cev, box, len(box))[:, 0]



@numba.njit
def _sweep_dyn(X, ptr, lk, lw, ug, wg, du, f, U, U2, sptr, sidx, sw, rho_e):
    """Ф6: «живая» связь — без энергии E: вставка (−2iU·∂_tφ + U²φ)/ρ, ∂_tφ — по прошлым соседям (трафарет sidx/sw)."""
    n = X.shape[0]; phi = np.zeros(n, np.complex128); src = f.copy()
    for x in range(n):
        a = 0j
        for y in range(x):
            dt = X[x, 0] - X[y, 0]
            if dt <= 0: continue
            u = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
            if u <= 0: continue
            fi = u / du; i = int(fi)
            w = wg[-1] if i >= len(wg) - 1 else wg[i] + (fi - i) * (wg[i + 1] - wg[i])
            a += w * src[y]
        for e in range(ptr[x], ptr[x + 1]): a += lw[e] * src[lk[e]]
        phi[x] = a
        d = 0j
        for e in range(sptr[x], sptr[x + 1]): d += sw[e] * (a - phi[sidx[e]])
        src[x] += (-2j * U[x] * d + U2[x] * a) / rho_e[x]
    return phi

def run_dyn(W, U, f=None, T=None, tmax=2.5, order=1):
    if getattr(W, '_st', None) is None or W._st[0] != (tmax, T is None, order): W._st = ((tmax, T is None, order), dt_stencil(W.X, tmax, T, order))
    sp, si, sw = W._st[1]; f = W.at.src()[:, 0] if f is None else f
    f = np.ascontiguousarray(f * (W.rev.min() / W.rev), dtype=np.complex128)
    return _sweep_dyn(W.X, W.ptr, W.lk, W.lw, W.ug, W.wg, W.du, f, np.ascontiguousarray(U, np.float64), np.ascontiguousarray(U * U, np.float64), sp, si, sw, W.rev)



# ---------------- длинный мир с наблюдателями (Ф3/Ф5/Ф7): атом в под-мире «радарное время ядра ∈ [t0+margin, t0+margin+H]», цепи видят прошлое и будущее ----------------
def observed_world(M, alpha=0.6, R=11.0, sep=6.0, Hbig=56.0, H=20.0, rho=1.0, margin=18.0):
    """возвращает (W, obs): W — канон атома из порядка на под-мире; obs — по событиям W: T, D (радар ядра, часы из счёта), P (GPS в кадре цепей),
    ok (GPS определён), A (стоянки из порядка). Срез под-мира — одновременность по часам ядра (понятие порядка)."""
    XB = make_world(rho, Hbig, R); XB = XB[np.argsort(XB[:, 0], kind='stable')]
    anch = [(0, 0, 0), (sep, 0, 0), (0, sep, 0), (0, 0, sep), (-sep, 0, 0), (0, -sep, 0), (0, 0, -sep)]
    chs = [axis_chain(XB)] + [observer_chain(XB, a, 0.8) for a in anch[1:]]; clks = [chain_clock(XB, c, rho) for c in chs]
    Tn, P, res, ok, A = gps(XB, chs, clks); _, D0, _ = radar_dist(XB, chs[0], clks[0])
    t0 = np.nanmin(Tn); sub = np.isfinite(Tn) & (Tn >= t0 + margin) & (Tn < t0 + margin + H)
    Xs = XB[sub].copy(); Xs[:, 0] -= Xs[:, 0].min(); o = np.argsort(Xs[:, 0])
    W = World(Xs, rho, M, H, R).order_setup(alpha)
    obs = dict(T=(Tn[sub] - t0 - margin)[o], D=D0[sub][o], P=(P[sub] - A[0])[o], ok=ok[sub][o], A=A - A[0], nbig=len(XB))
    return W, obs


def level_radar(W, phi, obs):
    from goldlab.instruments import hinv as Hv
    Y, dtb = radar_channels(phi, obs['T'], obs['D'], W.H, W.R); return Hv.level(Y, dtb, 0.05, W.M)[0]



# ---------------- Ф5: τ внутренних пар из эмерджентных координат (GPS по цепям — следствие порядка), сравнимость — из самого порядка ----------------
@numba.njit(parallel=True)
def _acc_g(X, G, x, src, ug, wg, du, ucut):
    a0r = 0.0; a0i = 0.0; a1r = 0.0; a1i = 0.0
    for y in numba.prange(x):
        dt = X[x, 0] - X[y, 0]
        if dt <= 0: continue
        u0 = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
        if u0 <= 0: continue   # сравнимость — порядок
        gt = G[x, 0] - G[y, 0]; u = gt * gt - (G[x, 1] - G[y, 1]) ** 2 - (G[x, 2] - G[y, 2]) ** 2 - (G[x, 3] - G[y, 3]) ** 2   # τ² — GPS
        if u < ucut: u = u0     # ближние к конусу пары — τ по счёту (здесь: стоять за счёт — τ кристалла); ucut = 0 — всё по GPS
        if u < 0: u = 0.0
        f = u / du; i = int(f)
        if i >= len(wg) - 1: w = wg[-1]
        else: w = wg[i] + (f - i) * (wg[i + 1] - wg[i])
        a0r += w * src[y, 0].real; a0i += w * src[y, 0].imag; a1r += w * src[y, 1].real; a1i += w * src[y, 1].imag
    return a0r, a0i, a1r, a1i

@numba.njit
def _sweep_g(X, G, ptr, lk, lw, ug, wg, du, f, Bm, ucut):
    n = X.shape[0]; phi = np.zeros((n, 2), np.complex128); src = f.copy()
    for x in range(n):
        a0r, a0i, a1r, a1i = _acc_g(X, G, x, src, ug, wg, du, ucut); a0 = complex(a0r, a0i); a1 = complex(a1r, a1i)
        for e in range(ptr[x], ptr[x + 1]):
            y = lk[e]; a0 += lw[e] * src[y, 0]; a1 += lw[e] * src[y, 1]
        phi[x, 0] = a0; phi[x, 1] = a1
        src[x, 0] += Bm[x, 0, 0] * a0 + Bm[x, 0, 1] * a1; src[x, 1] += Bm[x, 1, 0] * a0 + Bm[x, 1, 1] * a1
    return phi

def run_gps(W, G, b, f=None, ucut=-1e30):
    """прогон канона, но τ² внутренних пар — из эмерджентных координат G = (T, X) (по цепям-наблюдателям); сравнимость и связи — порядок."""
    at = W.at; Bm = np.ascontiguousarray((b[:, None, None] * at.eye) / W.rev[:, None, None], dtype=np.complex128)
    f = np.ascontiguousarray((W.f_order if f is None else f) * (W.rev.min() / W.rev)[:, None], dtype=np.complex128)
    return _sweep_g(W.X, np.ascontiguousarray(G, np.float64), W.ptr, W.lk, W.lw, W.ug, W.wg, W.du, f, Bm, float(ucut))[:, 0]


# ---------------- развилка 3+1 (algebra-doc §7): поле без энергии E — фаза на каждом шаге по часам ядра ----------------
@numba.njit(parallel=True)
def _acc_phase(X, x, src, ug, wg, du, U, T):
    a0r = 0.0; a0i = 0.0; a1r = 0.0; a1i = 0.0
    for y in numba.prange(x):
        dt = X[x, 0] - X[y, 0]
        if dt <= 0: continue
        u = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
        if u <= 0: continue
        f = u / du; i = int(f)
        if i >= len(wg) - 1: w = wg[-1]
        else: w = wg[i] + (f - i) * (wg[i + 1] - wg[i])
        ph = -0.5 * (U[x] + U[y]) * (T[x] - T[y]); cr = w * math.cos(ph); ci = w * math.sin(ph)
        a0r += cr * src[y, 0].real - ci * src[y, 0].imag; a0i += cr * src[y, 0].imag + ci * src[y, 0].real
        a1r += cr * src[y, 1].real - ci * src[y, 1].imag; a1i += cr * src[y, 1].imag + ci * src[y, 1].real
    return a0r, a0i, a1r, a1i

@numba.njit
def _sweep_phase(X, ptr, lk, lw, ug, wg, du, f, Bm, U, T):
    n = X.shape[0]; phi = np.zeros((n, 2), np.complex128); src = f.copy()
    for x in range(n):
        a0r, a0i, a1r, a1i = _acc_phase(X, x, src, ug, wg, du, U, T); a0 = complex(a0r, a0i); a1 = complex(a1r, a1i)
        for e in range(ptr[x], ptr[x + 1]):
            y = lk[e]; z = lw[e] * np.exp(-0.5j * (U[x] + U[y]) * (T[x] - T[y])); a0 += z * src[y, 0]; a1 += z * src[y, 1]
        phi[x, 0] = a0; phi[x, 1] = a1
        src[x, 0] += Bm[x, 0, 0] * a0 + Bm[x, 0, 1] * a1; src[x, 1] += Bm[x, 1, 0] * a0 + Bm[x, 1, 1] * a1
    return phi

def run_phase(W, U, T, f=None, pauli=0.0, dU=None):
    """канон, но поле — фаза e^{−iŪΔT} на каждом шаге (связи и внутренность), ΔT — по часам ядра; вставки E нет (остановок с полем нет).
    Связанное состояние частицы — на ветви ω < 0 (читать conj); ветвь ω > 0 — античастица."""
    at = W.at; dUv = at.dU if dU is None else dU
    Bm = np.ascontiguousarray((pauli * 1j * dUv[:, None, None] * at.sr) / W.rev[:, None, None], dtype=np.complex128)
    f = np.ascontiguousarray((W.f_order if f is None else f) * (W.rev.min() / W.rev)[:, None], dtype=np.complex128)
    return _sweep_phase(W.X, W.ptr, W.lk, W.lw, W.ug, W.wg, W.du, f, Bm, np.ascontiguousarray(U, np.float64), np.ascontiguousarray(T, np.float64))[:, 0]


# ---------------- гибрид algebra §7 / §709–710: свободный полёт каноном + поле фазой ТОЛЬКО на связях, без E ----------------
@numba.njit
def _sweep_hybrid(X, ptr, lk, lw, ug, wg, du, f, Bm, U, T):
    """внутренность = канон-Бессель из счёта БЕЗ фазы (свободный полёт, вершина устойчива §703); поле = фаза e^{−iŪΔT} только на связях (короткие шаги)."""
    n = X.shape[0]; phi = np.zeros((n, 2), np.complex128); src = f.copy()
    for x in range(n):
        a0r, a0i, a1r, a1i = _acc(X, x, src, ug, wg, du); a0 = complex(a0r, a0i); a1 = complex(a1r, a1i)
        for e in range(ptr[x], ptr[x + 1]):
            y = lk[e]; z = lw[e] * np.exp(-0.5j * (U[x] + U[y]) * (T[x] - T[y])); a0 += z * src[y, 0]; a1 += z * src[y, 1]
        phi[x, 0] = a0; phi[x, 1] = a1
        src[x, 0] += Bm[x, 0, 0] * a0 + Bm[x, 0, 1] * a1; src[x, 1] += Bm[x, 1, 0] * a0 + Bm[x, 1, 1] * a1
    return phi

def run_hybrid(W, U, T, f=None, pauli=0.0, dU=None):
    """✗ ОПРОВЕРГНУТЫЙ вариант (§711): гибрид algebra §7 «фаза ТОЛЬКО на связях + свободная внутренность» НЕ связывает атом
    (мода выше M) — фаза на длинных шагах внутренности нужна для связи (несёт ∫U dt полёта). Оставлен как документация отрицательного результата.
    Чистый механизм = run_phase (фаза на ВСЕХ шагах, без E): связывает + Уорд ≈1 (§711). Масса в весе Бесселя wg; Bm — только Паули."""
    at = W.at; dUv = at.dU if dU is None else dU
    Bm = np.ascontiguousarray((pauli * 1j * dUv[:, None, None] * at.sr) / W.rev[:, None, None], dtype=np.complex128)
    f = np.ascontiguousarray((W.f_order if f is None else f) * (W.rev.min() / W.rev)[:, None], dtype=np.complex128)
    return _sweep_hybrid(W.X, W.ptr, W.lk, W.lw, W.ug, W.wg, W.du, f, Bm, np.ascontiguousarray(U, np.float64), np.ascontiguousarray(T, np.float64))[:, 0]



class Atom:
    """Спинорная структура атома (eye/sr/dU/src) для канона World; fuzzy-марш убран (§813/G27)."""
    def __init__(self, X, rho, M, H, R):
        self.X, self.rho, self.M, self.H, self.R = X, rho, M, H, R; n = self.n = len(X)
        self.r = np.linalg.norm(X[:, 1:], axis=1); self.t = X[:, 0]
        rh = np.where(self.r[:, None] > 1e-9, X[:, 1:] / np.maximum(self.r, 1e-9)[:, None], 0)
        self.sr = rh[:, 0, None, None] * SX + rh[:, 1, None, None] * SY + rh[:, 2, None, None] * SZ
        self.dU = contref.AL * self.r / (self.r ** 2 + contref.A * contref.A) ** 1.5; self.eye = np.broadcast_to(np.eye(2), (n, 2, 2))
    def src(self, x0=0.0, spin=0):
        rr = np.linalg.norm(self.X[:, 1:] - np.array([x0, 0, 0]), axis=1)
        return np.ascontiguousarray(np.where((self.t < 0.45)[:, None], np.exp(-contref.AL * self.M * rr)[:, None] * np.eye(2)[spin][None, :], 0).astype(np.complex128))


def shell_channels(at, phi, nsh=6, dtb=0.5):
    """каналы — шаровые слои по r; среднее φ в слое и шаге времени × объём слоя (на кристалле — по числу событий: гребёнка)."""
    from goldlab.instruments import hinv as Hv
    shells = np.linspace(0, at.R, nsh + 1); sh = np.digitize(at.r, shells) - 1; ed = np.arange(1.5, at.H - 0.3 + 1e-9, dtb); kb = np.digitize(at.t, ed) - 1; Y = []
    for c in range(nsh):
        ok = (sh == c) & (kb >= 0) & (kb < len(ed) - 1); cnt = np.bincount(kb[ok], minlength=len(ed) - 1)
        v = (np.bincount(kb[ok], phi[ok].real, minlength=len(ed) - 1) + 1j * np.bincount(kb[ok], phi[ok].imag, minlength=len(ed) - 1)) / np.maximum(cnt, 1)
        Y.append(v * (4 / 3 * np.pi * (shells[c + 1] ** 3 - shells[c] ** 3)))
    return np.array(Y), dtb

def level_hinv(at, phi):
    from goldlab.instruments import hinv as Hv
    Y, dtb = shell_channels(at, phi); return Hv.level(Y, dtb, 0.05, at.M)[0]
