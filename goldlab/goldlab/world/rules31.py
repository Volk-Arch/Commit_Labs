# СТАТУС: КАНОН 3+1 — единые правила и атом из порядка (dirac-doc §33–39; наблюдатели-цепочки, GPS, прибор и спин из порядка — §39).
"""Единые правила 3+1 одним кодом (dirac-doc §33; канон «атом из порядка» — World.order_setup / level_order, §36). Только сравнимые пары.
 1. Свет (край конуса) — один шаг по связям: y ⋖ x (в интервале пусто), вес c = √ρ/(2π√6).
 2. Частица — вес пары = край + внутренность −m J1(mτ)/(4πτ) по всем y ≺ x (масса в весе, а не повторением шага).
 3. Остановка — вставка V = 2EU − U² при энергии E (энергия в полюсе), цепочка только по V.
 4. Спин — σ·∇U на остановках (член Паули).
 5. Поле — счёт событий источника по связям: U(x) = −α·4πc/ρ·Σ_{y ⋖ x} g(y) (тот же шаг, что свет).
Связи ищутся точно по порядку (пустой интервал); координаты — только для ускорения поиска (ячейки по направлению) и, ПОКА, для τ
внутренних пар (τ из объёма = средний счёт; поштучный счёт для 10⁵ событий дорог — см. §32–33)."""
import math, numpy as np, numba
from goldlab.instruments import atom31f as Af

@numba.njit(parallel=True)
def _links(X, uc, s0, h, cnt_only, ptr, out):
    n = X.shape[0]; tot = np.zeros(n, np.int64); G = int(2.0 / h) + 1
    for x in numba.prange(n):
        # кандидаты: y ≺ x, τ² < uc
        cy = np.empty(x, np.int64); cu = np.empty(x); q = 0
        for y in range(x):
            dt = X[x, 0] - X[y, 0]
            if dt <= 0: continue
            dx = X[y, 1] - X[x, 1]; dy = X[y, 2] - X[x, 2]; dz = X[y, 3] - X[x, 3]; u = dt * dt - dx * dx - dy * dy - dz * dz
            if u > 1e-12 and u < uc: cy[q] = y; cu[q] = u; q += 1
        o = np.argsort(cu[:q]); cy = cy[:q][o]
        # ячейки по направлению (для далёких) и ближний список
        head = np.full(G * G * G, -1, np.int64); nxt = np.full(q, -1, np.int64); cell = np.empty(q, np.int64); s = np.empty(q)
        near = np.empty(q, np.int64); nn = 0; w = 0
        for p in range(q):
            y = cy[p]; dx = X[y, 1] - X[x, 1]; dy = X[y, 2] - X[x, 2]; dz = X[y, 3] - X[x, 3]; d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            s[p] = d; a = min(G - 1, int((dx / d + 1) / h)); b = min(G - 1, int((dy / d + 1) / h)); c = min(G - 1, int((dz / d + 1) / h)); cell[p] = (a * G + b) * G + c
            # проверка «пусто ли между y и x»: k среди уже пройденных (τ²(k, x) < τ²(y, x))
            found = False
            for r in range(nn):
                k = near[r]; dtk = X[k, 0] - X[y, 0]
                if dtk > 0 and dtk * dtk - (X[k, 1] - X[y, 1]) ** 2 - (X[k, 2] - X[y, 2]) ** 2 - (X[k, 3] - X[y, 3]) ** 2 > 1e-12: found = True; break
            if not found:
                for da in range(-2, 3):
                    if found: break
                    aa = a + da
                    if aa < 0 or aa >= G: continue
                    for db in range(-2, 3):
                        if found: break
                        bb = b + db
                        if bb < 0 or bb >= G: continue
                        for dc in range(-2, 3):
                            cc = c + dc
                            if cc < 0 or cc >= G: continue
                            e = head[(aa * G + bb) * G + cc]
                            while e >= 0:
                                k = cy[e]; dtk = X[k, 0] - X[y, 0]
                                if dtk > 0 and dtk * dtk - (X[k, 1] - X[y, 1]) ** 2 - (X[k, 2] - X[y, 2]) ** 2 - (X[k, 3] - X[y, 3]) ** 2 > 1e-12: found = True; break
                                e = nxt[e]
                            if found: break
            if not found:
                if not cnt_only: out[ptr[x] + w] = y
                w += 1
            # занести y в структуры
            if d < s0: near[nn] = y; nn += 1
            else: nxt[p] = head[cell[p]]; head[cell[p]] = p
        tot[x] = w
    return tot

def links(X, rho=1.0, vmax=4.0, s0=3.0, h=0.2):
    """CSR связей: для каждого x — все y ⋖ x (ρV(y, x) < vmax = 4: на кристалле связей с бóльшим объёмом нет — сверено с плотным счётом)."""
    X = np.ascontiguousarray(X, np.float64); n = len(X); uc = math.sqrt(24 * vmax / (math.pi * rho))
    tot = _links(X, uc, s0, h, True, np.zeros(1, np.int64), np.zeros(1, np.int32))
    ptr = np.zeros(n + 1, np.int64); ptr[1:] = np.cumsum(tot); out = np.empty(ptr[-1], np.int32); _links(X, uc, s0, h, False, ptr, out); return ptr, out

@numba.njit(parallel=True)
def _acc(X, x, src, ug, wg, du):
    """внутренность: Σ по всем сравнимым y ≺ x веса Бесселя (таблица по τ²)."""
    a0r = 0.0; a0i = 0.0; a1r = 0.0; a1i = 0.0
    for y in numba.prange(x):
        dt = X[x, 0] - X[y, 0]
        if dt <= 0: continue
        u = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
        if u <= 0: continue
        f = u / du; i = int(f)
        if i >= len(wg) - 1: w = wg[-1]
        else: w = wg[i] + (f - i) * (wg[i + 1] - wg[i])
        a0r += w * src[y, 0].real; a0i += w * src[y, 0].imag; a1r += w * src[y, 1].real; a1i += w * src[y, 1].imag
    return a0r, a0i, a1r, a1i

@numba.njit
def _sweep(X, ptr, lk, lw, ug, wg, du, f, Bm):
    """марш по порядку: φ(x) = Σ край (связи) + Σ внутренность; затем вставка в источник x (масса уже в весе)."""
    n = X.shape[0]; phi = np.zeros((n, 2), np.complex128); src = f.copy()
    for x in range(n):
        a0r, a0i, a1r, a1i = _acc(X, x, src, ug, wg, du); a0 = complex(a0r, a0i); a1 = complex(a1r, a1i)
        for e in range(ptr[x], ptr[x + 1]):
            y = lk[e]; a0 += lw[e] * src[y, 0]; a1 += lw[e] * src[y, 1]
        phi[x, 0] = a0; phi[x, 1] = a1
        src[x, 0] += Bm[x, 0, 0] * a0 + Bm[x, 0, 1] * a1; src[x, 1] += Bm[x, 1, 0] * a0 + Bm[x, 1, 1] * a1
    return phi

@numba.njit(parallel=True)
def _count_sweep(X, nuc, gn, kg, du, al, rho):
    """Счётное поле matrix-free/numba (§765): U(x)=−α/ρ·Σ_{y≺x, y∈ядра} g(y)·ΛJ₁(Λτ)/τ, ядро — таблица по τ².
    Сумма по МАЛОЙ трубке ядра (не N²), память O(N); тот же паттерн таблицы/интерполяции, что _acc/_sweep."""
    n = X.shape[0]; U = np.zeros(n); nn = len(nuc)
    for x in numba.prange(n):
        s = 0.0
        for k in range(nn):
            y = nuc[k]
            dt = X[x, 0] - X[y, 0]
            if dt <= 0: continue
            u = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
            if u <= 1e-12: continue
            f = u / du; i = int(f)
            if i >= len(kg) - 1: w = kg[-1]
            else: w = kg[i] + (f - i) * (kg[i + 1] - kg[i])
            s += gn[k] * w
        U[x] = -al / rho * s
    return U

@numba.njit(parallel=True)
def _prop_apply(X, sup, source, wg, du, ptr, lk, lw):
    """Matrix-free применение пропагатора G к источнику (§766): out(x)=Σ_{y≺x} wg(τ²)·source[y]+Σ_{y⋖x} lw·source[y].
    G — функция интервала, по таблице на лету (паттерн _acc), N²-матрица G НЕ хранится. Внутренность — только по
    НОСИТЕЛЮ источника sup (band+связи, мало), не по всем y: O(N·|sup|). Память O(N)."""
    n = X.shape[0]; out = np.zeros(n, np.complex128); ns = len(sup)
    for x in numba.prange(n):
        a = 0.0j
        for k in range(ns):
            y = sup[k]
            dt = X[x, 0] - X[y, 0]
            if dt <= 0: continue
            u = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
            if u <= 0: continue
            f = u / du; i = int(f)
            w = wg[-1] if i >= len(wg) - 1 else wg[i] + (f - i) * (wg[i + 1] - wg[i])
            a += w * source[y]
        for e in range(ptr[x], ptr[x + 1]):
            a += lw[e] * source[lk[e]]
        out[x] = a
    return out

@numba.njit
def _grow_row(X, x1, wg, du, ptr, lk, lw):
    """Matrix-free СТРОКА пропагатора G[x1,:] (§766): вес по таблице интервала для y1≺x1 + связи.
    Одна строка O(N), N²-матрица G НЕ хранится; произведение row@Vm идёт через BLAS (быстро)."""
    n = X.shape[0]; row = np.zeros(n, np.complex128)
    for y in range(x1):
        dt = X[x1, 0] - X[y, 0]
        if dt <= 0: continue
        u = dt * dt - (X[x1, 1] - X[y, 1]) ** 2 - (X[x1, 2] - X[y, 2]) ** 2 - (X[x1, 3] - X[y, 3]) ** 2
        if u <= 0: continue
        f = u / du; i = int(f)
        row[y] = wg[-1] if i >= len(wg) - 1 else wg[i] + (f - i) * (wg[i + 1] - wg[i])
    for e in range(ptr[x1], ptr[x1 + 1]):
        row[lk[e]] += lw[e]
    return row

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
        self.at = Af.Atom(self.X, rho, M, H, R)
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
        U = self.U_order; lev = lambda phi: Af.level_hinv(self.at, phi) if np.all(np.isfinite(phi)) else np.nan
        return Af._fixed_point(lambda E: lev(self.run(-(2 * E * U - U * U), pauli, f=self.f_order, dU=dU)), E0 or 0.85 * self.M, tol=3e-4, it=6)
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
        lev = lambda phi: Af.level_hinv(self.at, phi) if np.all(np.isfinite(phi)) else np.nan
        return Af._fixed_point(lambda E: lev(self.run(-(2 * E * U - U * U), pauli)), E0 or 0.85 * self.M, tol=3e-4, it=6)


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


def retina_world(H, R, r1, rho_in, rho_out=1.0, shift=None):
    """сетчатка: внутри шара r1 — кристалл плотности rho_in (то же окно тени, больше радиус), снаружи — rho_out. Возвращает X и местную плотность."""
    from . import regions as Wd
    A = Wd.gold31(rho_out, 'cylinder', H=H, Rc=R, Rs=99.0, shift=shift).X; A = A[np.linalg.norm(A[:, 1:], axis=1) >= r1]
    B = Wd.gold31(rho_in, 'cylinder', H=H, Rc=r1, Rs=99.0, shift=shift).X; B = B[np.linalg.norm(B[:, 1:], axis=1) < r1]
    X = np.vstack([A, B]); rev = np.r_[np.full(len(A), rho_out), np.full(len(B), rho_in)]; return X, rev


# ---------------- атом из порядка (dirac-doc §36, роадмап п. 3а) ----------------
def nucleus(X, r_n=1.0):
    """Ф1: ядро — события в трубке r < r_n; заряд — их число: g = ρ̄·T/N на каждом событии ядра (Σg за единицу времени = ρ̄ — единица заряда)."""
    r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; nuc = r < r_n; T = np.ptp(t)
    g = np.where(nuc, 1.0, 0.0); g *= (len(X) / (np.pi * 4 / 3 * (r.max() ** 3) * T)) * T / max(nuc.sum(), 1)   # ρ̄ — средняя плотность мира (счёт)
    return g, nuc

def kick(X, r_k=2.0, t_k=1.0):
    """Ф2: пинок — горстка событий у начала (t < t_k, r < r_k), каждому по единице."""
    r = np.linalg.norm(X[:, 1:], axis=1); m = (X[:, 0] < t_k) & (r < r_k)
    f = np.zeros((len(X), 2), complex); f[m, 0] = 1.0; return f

def axis_chain(X, r_c=0.2):
    """цепочка ядра: события на оси (одинаковое место — все сравнимы); номер в цепочке — тик часов ядра."""
    r = np.linalg.norm(X[:, 1:], axis=1); idx = np.nonzero(r < r_c)[0]; idx = idx[np.argsort(X[idx, 0])]
    keep = [idx[0]]
    for i in idx[1:]:
        d = X[i] - X[keep[-1]]
        if d[0] > 0 and d[0] ** 2 - (d[1:] ** 2).sum() > 1e-12: keep.append(i)
    return np.array(keep)

@numba.njit(parallel=True)
def _radar(X, chain):
    n = X.shape[0]; L = len(chain); P = np.full(n, -1.0); Q = np.full(n, -1.0)
    for x in numba.prange(n):
        p = -1; q = -1
        for k in range(L):
            c = chain[k]; dt = X[x, 0] - X[c, 0]; d2 = (X[x, 1] - X[c, 1]) ** 2 + (X[x, 2] - X[c, 2]) ** 2 + (X[x, 3] - X[c, 3]) ** 2
            if dt > 0 and dt * dt > d2: p = k
            if dt < 0 and dt * dt > d2 and q < 0: q = k
        P[x] = p; Q[x] = q
    return P, Q

def radar(X, chain):
    """Ф3: радар по цепочке ядра (только порядок): p — последний тик в прошлом x, q — первый в будущем. Время T = (p + q)/2, расстояние D = (q − p)/2 (в тиках)."""
    P, Q = _radar(np.ascontiguousarray(X, np.float64), chain); ok = (P >= 0) & (Q >= 0)
    return np.where(ok, (P + Q) / 2, np.nan), np.where(ok, (Q - P) / 2, np.nan)

def order_channels(phi, T, D, nsh=6, Dmax=None, t0=2.0):
    """каналы прибора из порядка: слои по радарному расстоянию, отсчёты — тики часов ядра."""
    ok = np.isfinite(T); Dmax = Dmax or np.nanpercentile(D, 70); edges = np.linspace(0, Dmax, nsh + 1)
    sh = np.digitize(D, edges) - 1; Tb = np.floor(T * 2) / 2; ts = np.arange(max(t0, np.nanmin(Tb)), np.nanmax(Tb) - 1, 0.5); Y = []
    for c in range(nsh):
        row = []
        for tt in ts:
            m = ok & (sh == c) & (Tb == tt); row.append(phi[m].mean() * (edges[c + 1] ** 3 - edges[c] ** 3) if m.any() else np.nan)
        Y.append(row)
    Y = np.array(Y, complex); good = np.all(np.isfinite(Y), axis=0); return Y[:, good], 0.5

def modes_any(Y, dt, K=8):
    from goldlab.instruments import hinv as Hv
    om, ga, w = Hv.pencil(Y, dt, K); return om, ga, w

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

def dt_stencil(X, tmax=2.5, T=None, order=1):
    """трафарет производной по времени в x по прошлым сравнимым соседям с dt < tmax: МНК φ_y ≈ φ_x − ∂tφ·Δt − ∇φ·Δx (T — своё время, если задано)."""
    from scipy.spatial import cKDTree
    t = X[:, 0] if T is None else T; tree = cKDTree(X[:, 1:]); n = len(X); P = [0]; I = []; Wt = []
    for x in range(n):
        cand = np.array(tree.query_ball_point(X[x, 1:], tmax)); 
        if len(cand) == 0: P.append(len(I)); continue
        d = X[x] - X[cand]; ok = (d[:, 0] > 0) & (d[:, 0] < tmax) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 0)
        ys = cand[ok]
        if len(ys) >= (5 if order == 1 else 10):
            dtv = t[x] - t[ys]; dxv = X[ys, 1:] - X[x, 1:]
            A = np.c_[dtv, -dxv] if order == 1 else np.c_[dtv, -dxv, -dtv ** 2 / 2, dtv[:, None] * dxv, -(dxv ** 2).sum(1)[:, None] / 2]   # второй порядок: Δt², Δt·Δx, |Δx|²
            pinv = np.linalg.pinv(A); I.extend(ys.tolist()); Wt.extend(pinv[0].tolist())
        P.append(len(I))
    return np.array(P, np.int64), np.array(I, np.int64), np.array(Wt)

def run_dyn(W, U, f=None, T=None, tmax=2.5, order=1):
    if getattr(W, '_st', None) is None or W._st[0] != (tmax, T is None, order): W._st = ((tmax, T is None, order), dt_stencil(W.X, tmax, T, order))
    sp, si, sw = W._st[1]; f = W.at.src()[:, 0] if f is None else f
    f = np.ascontiguousarray(f * (W.rev.min() / W.rev), dtype=np.complex128)
    return _sweep_dyn(W.X, W.ptr, W.lk, W.lw, W.ug, W.wg, W.du, f, np.ascontiguousarray(U, np.float64), np.ascontiguousarray(U * U, np.float64), sp, si, sw, W.rev)


def nv_of(n, tab):
    """ρV по числу событий в интервале: таблица кристалла (n ≤ 20000), дальше — тот же наклон (счёт ≈ объём, поправка < 1.3 %)."""
    L = len(tab) - 1
    return tab[n] if n <= L else n * tab[L] / L

# ---------------- Ф3/Ф7: GPS по четырём цепям (как в gps-doc: радар по цепи — счётом; положение — пересечение сфер) ----------------
def observer_chain(X, a, r_t=0.8):
    """цепочка наблюдателя у точки a: события в трубке |x − a| < r_t по времени, каждое следующее — в будущем предыдущего."""
    d = np.linalg.norm(X[:, 1:] - np.asarray(a, float), axis=1); idx = np.nonzero(d < r_t)[0]; idx = idx[np.argsort(X[idx, 0])]
    keep = [idx[0]]
    for i in idx[1:]:
        e = X[i] - X[keep[-1]]
        if e[0] > 0 and e[0] ** 2 - (e[1:] ** 2).sum() > 1e-12: keep.append(i)
    return np.array(keep)

def _tau_count(X, a, b, rho, tab):
    e1 = X - X[a]; e2 = X[b] - X
    n = int(((e1[:, 0] > 0) & (e1[:, 0] ** 2 - (e1[:, 1:] ** 2).sum(1) > 1e-12) & (e2[:, 0] > 0) & (e2[:, 0] ** 2 - (e2[:, 1:] ** 2).sum(1) > 1e-12)).sum())
    return float((24 * nv_of(n, tab) / (math.pi * rho)) ** 0.25) if n > 0 else 0.0

def chain_clock(X, chain, rho=1.0, m=8):
    """собственное время тиков цепочки из счёта интервалов. Ограниченный мир режет длинные интервалы (их ромб шире мира), поэтому часы
    складываются из коротких отрезков: τ(k) = τ(опорный тик) + τ(опорный, k), опорные тики через m (ромб отрезка внутри мира)."""
    import os
    tab = np.load(os.path.join(os.path.dirname(__file__), 'data', 'nv_table_gold31.npy')); out = np.zeros(len(chain)); base = 0
    for k in range(1, len(chain)):
        out[k] = out[base] + _tau_count(X, chain[base], chain[k], rho, tab)
        if k - base == m: base = k
    return np.maximum.accumulate(out)

def radar_dist(X, chain, clk):
    """радарные показания цепи в её собственных часах: t = (τ_p + τ_f)/2, r = (τ_f − τ_p)/2 (нуль часов — первый тик, сдвиг на r не влияет)."""
    P, Q = _radar(np.ascontiguousarray(X, np.float64), chain); ok = (P >= 0) & (Q >= 0)
    p = np.where(ok, clk[np.maximum(P, 0).astype(int)], np.nan); q = np.where(ok, clk[np.maximum(Q, 0).astype(int)], np.nan)
    return (p + q) / 2, (q - p) / 2, ok

def anchor_frame(X, chains, Rs):
    """стоянки цепей из порядка: расстояние d_ij — радар цепи i по событиям цепи j (медиана); кадр: цепь 0 в нуле, 1 на оси x, 2 в плоскости xy, 3 сверху.
    Выбор осей — калибровка (поворот), не данные."""
    k = len(chains); D = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i != j: D[i, j] = np.nanmedian(Rs[i][chains[j][len(chains[j]) // 4: 3 * len(chains[j]) // 4]])
    D = (D + D.T) / 2; A = np.zeros((k, 3)); A[1, 0] = D[0, 1]
    for j in range(2, k):
        x = (D[0, j] ** 2 - D[1, j] ** 2 + D[0, 1] ** 2) / (2 * D[0, 1])
        if j == 2: A[2, :2] = x, math.sqrt(max(D[0, 2] ** 2 - x * x, 0)); continue
        y = (D[0, j] ** 2 - D[2, j] ** 2 + A[2, 0] ** 2 + A[2, 1] ** 2 - 2 * x * A[2, 0]) / (2 * A[2, 1])
        z = math.sqrt(max(D[0, j] ** 2 - x * x - y * y, 0))
        if j > 3 and abs(np.linalg.norm(np.array([x, y, z]) - A[3]) - D[3, j]) > abs(np.linalg.norm(np.array([x, y, -z]) - A[3]) - D[3, j]): z = -z
        A[j] = x, y, z
    return A, D

def gps(X, chains, clocks, kmin=4):
    """положение событий по цепям только из порядка: радар каждой цепи → сферы; стоянки — anchor_frame; пересечение — МНК по разностям
    по тем цепям, что видят событие (не меньше kmin). Возвращает (T по часам цепи 0, Xyz в кадре цепей, невязка |X − a_0| − r_0, маска, стоянки)."""
    out = [radar_dist(X, c, k) for c, k in zip(chains, clocks)]; Ts = [o[0] for o in out]; Rs = np.stack([o[1] for o in out], 1)
    seen = np.stack([o[2] for o in out], 1); A, D = anchor_frame(X, chains, [o[1] for o in out])
    ok = seen[:, 0] & (seen.sum(1) >= kmin); Xyz = np.full((len(X), 3), np.nan)
    codes = seen @ (1 << np.arange(seen.shape[1]))
    for cde in np.unique(codes[ok]):
        rows = np.nonzero(ok & (codes == cde))[0]; use = np.nonzero(seen[rows[0]])[0]; a0 = use[0]; rest = use[1:]
        M = 2 * (A[rest] - A[a0]); R2 = Rs[np.ix_(rows, use)] ** 2
        rhs = (R2[:, :1] - R2[:, 1:]) + ((A[rest] ** 2).sum(1) - (A[a0] ** 2).sum())[None, :]
        Xyz[rows] = np.linalg.lstsq(M, rhs.T, rcond=None)[0].T
    res = np.linalg.norm(Xyz - A[0], axis=1) - Rs[:, 0]
    return Ts[0], Xyz, res, ok, A

def procrustes_check(P, Q):
    """ТОЛЬКО ДЛЯ ПРОВЕРКИ: наилучший поворот кадра цепей на истинные оси (Q — координаты кристалла)."""
    U, _, Vt = np.linalg.svd(P.T @ Q); Rm = U @ Vt
    if np.linalg.det(Rm) < 0: U[:, -1] *= -1; Rm = U @ Vt
    return Rm

# ---------------- длинный мир с наблюдателями (Ф3/Ф5/Ф7): атом в под-мире «радарное время ядра ∈ [t0+margin, t0+margin+H]», цепи видят прошлое и будущее ----------------
def observed_world(M, alpha=0.6, R=11.0, sep=6.0, Hbig=56.0, H=20.0, rho=1.0, margin=18.0):
    """возвращает (W, obs): W — канон атома из порядка на под-мире; obs — по событиям W: T, D (радар ядра, часы из счёта), P (GPS в кадре цепей),
    ok (GPS определён), A (стоянки из порядка). Срез под-мира — одновременность по часам ядра (понятие порядка)."""
    XB = Af.make_world(rho, Hbig, R); XB = XB[np.argsort(XB[:, 0], kind='stable')]
    anch = [(0, 0, 0), (sep, 0, 0), (0, sep, 0), (0, 0, sep), (-sep, 0, 0), (0, -sep, 0), (0, 0, -sep)]
    chs = [axis_chain(XB)] + [observer_chain(XB, a, 0.8) for a in anch[1:]]; clks = [chain_clock(XB, c, rho) for c in chs]
    Tn, P, res, ok, A = gps(XB, chs, clks); _, D0, _ = radar_dist(XB, chs[0], clks[0])
    t0 = np.nanmin(Tn); sub = np.isfinite(Tn) & (Tn >= t0 + margin) & (Tn < t0 + margin + H)
    Xs = XB[sub].copy(); Xs[:, 0] -= Xs[:, 0].min(); o = np.argsort(Xs[:, 0])
    W = World(Xs, rho, M, H, R).order_setup(alpha)
    obs = dict(T=(Tn[sub] - t0 - margin)[o], D=D0[sub][o], P=(P[sub] - A[0])[o], ok=ok[sub][o], A=A - A[0], nbig=len(XB))
    return W, obs

def radar_channels(phi, T, D, H, R, nsh=6, dtb=0.5):
    """Ф3 прибор из порядка: слои по радарному расстоянию до ядра, отсчёты по часам ядра; отсчёт канала — СУММА φ по событиям слоя
    (число событий само несёт объём: ρ·dV — счёт вместо формулы объёма)."""
    ok = np.isfinite(T) & np.isfinite(D); shells = np.linspace(0, R, nsh + 1); sh = np.digitize(np.nan_to_num(D, nan=-1), shells) - 1
    ed = np.arange(1.5, H - 0.3 + 1e-9, dtb); kb = np.digitize(np.nan_to_num(T, nan=-1), ed) - 1; Y = []
    for c in range(nsh):
        m = ok & (sh == c) & (kb >= 0) & (kb < len(ed) - 1)
        Y.append(np.bincount(kb[m], phi[m].real, minlength=len(ed) - 1) + 1j * np.bincount(kb[m], phi[m].imag, minlength=len(ed) - 1))
    return np.array(Y), dtb

def level_radar(W, phi, obs):
    from . import hinv as Hv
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


# ---------------- ЕДИНЫЙ ОБМЕННЫЙ ДВИЖОК (§727, унификация G4/A7): плотный порядок + пропагатор + марш 1..N частиц ----------------
from scipy.special import j1
from dataclasses import dataclass

# ---------------- ЗАПУСК ЮЗКЕЙСА (§761): все параметры в одном месте, физика — галочки/модули ----------------
@dataclass
class Run:
    """Юзкейс запуска (§761): параметры мира/частицы/физики в одном месте. Опыт задаёт начальные данные
    (мир через regions/core, сорт/место/импульс) и галочки физики; движок и приборы — модули, работают независимо.
    Мир работает от ядра и без поля/спина/цвета — это способы читать/считать мир, не требования для его работы."""
    rho: float = 1.0          # плотность событий
    H: float = 12.0           # высота мира (длинная история нужна полю count, чтобы установиться §759)
    R: float = 5.0            # радиус мира
    shape: str = 'cylinder'   # форма окна regions
    m: float = 1.0            # масса частицы
    sort: str = ''            # сорт → спин/цвет (spin_of/has_color); пусто — скалярный пробник
    field: bool = False     # ГАЛОЧКА: поле ядра count_field (True — дороже, длинная история; False — без поля, дёшево)
    al: float = 0.8           # связь
    TAU_COUNT: bool = False   # интервал из счёта (иначе координатный)
    LAMG: float = 0.75        # масштаб счётного поля
    LS: float = 1.0           # сила обмена на связях
    Dl: float = 0.4           # полоса одновременности пары

def spin_of(sort):
    """Спин из сорта (§761): фермионы (все SORTS) — спин 1/2 (pauli=1), бозоны γ/D и пустой пробник — 0.
    Спин — свойство сорта (биты тени), не ручка опыта: опыт кладёт сорт, движок применяет спин сам."""
    from goldlab.world import particle
    if sort in ('', particle.LIGHT, particle.DARK): return 0.0
    return 1.0

def has_color(sort):
    """Цвет из сорта (§761): кварки u/c/t/d/s/b — цветные (SU(3) из нормального расслоения), лептоны/бозоны — бесцветные.
    Цвет — свойство сорта (цветовые биты), не ручка опыта: опыт кладёт сорт, движок применяет цвет сам."""
    return sort in ('u', 'c', 't', 'd', 's', 'b')

def gluon_vtx(m, alpha_s, CF=4.0 / 3):
    """ЕДИНАЯ глюонная вершина (§802): цветной обмен = C_F·α_s·m² (замена EM me·mp·α). Один механизм цвета для
    всех опытов (pair/helium/lithium): вершина одна, марши разные по числу частиц. Цвет по сорту (has_color),
    не отдельные _color методы — единый подход (§761 single_by_sort)."""
    return CF * alpha_s * m * m

def launch(run):
    """Запуск юзкейса (§761): мир из regions по параметрам run → единый движок ExchangeWorld (галочки физики).
    Опыт = юзкейс: задаёт параметры мира и частицы, импортирует приборы; физику не конфигурирует вручную."""
    from goldlab.world import regions
    X = regions.gold31(run.rho, run.shape, H=run.H, Rc=run.R, Rs=50.0).X
    return ExchangeWorld(X, run.rho, run.al, LS=run.LS, Dl=run.Dl, TAU_COUNT=run.TAU_COUNT, LAMG=run.LAMG, field=run.field)

class ExchangeWorld:
    """КАНОНИЧЕСКИЙ обменный движок (перенос марша из two_body_wc.py, §727 — чтобы не было других реализаций).
    Плотный причинный порядок Cb, интервал TAU (счёт TAU_COUNT/координата), связи L, пропагатор Gm (хвост+конус),
    поле ядра — каноническое счётное count_field (ρ-ковариантно §724/728; костыль field_links ∝1/√ρ убран §760),
    марш single (1 частица, спин pauli) / pair (2) / helium (2e+ядро) / lithium / single_color (цвет/КХД).
    Обмен светом по связям K=λ·½c·([x2⋖x1]+[x1⋖x2])/ρ², λ=16π·m1·m2·α (Вик–Каткоски). Все опыты обмена вызывают ЭТОТ движок.
    ФИЗИКА — МОДУЛЬ (§760/§761): поле/спин/цвет — свойства движка; опыт — юзкейс (задаёт мир через regions/core, импортирует
    приборы hinv). Поле/спин/цвет — ГАЛОЧКИ запуска (§761): field=True считает поле ядра (count, дороже — длинная история),
    field=False — без поля (дёшево); спин/цвет следуют из сорта частицы (spin_of/has_color). Мир работает от ядра и без них."""
    def __init__(self, X, rho, al, LS=1.0, Dl=0.4, TAU_COUNT=False, LAMG=0.75, field=False):
        from goldlab.instruments.field import nucleus, count_field
        # ЕДИНЫЙ БЭКЕНД (§734): постоянное хранилище — ПОРЯДОК O(N) (координаты + разреженные связи; изогнутый — упакованные bits n²/8).
        # N²-матрицы Cb/TAU/L/G постоянно НЕ хранятся — по требованию (_dense_order/Gm). single — matrix-free O(N);
        # pair/helium/lithium — точный марш, временная G для BLAS (освобождается). Флага matrix_free нет (§733 развилка убрана).
        self.rho = rho; self.al = al; self.LS = LS; self.Dl = Dl; self.TAU_COUNT = TAU_COUNT; self.LAMG = LAMG; self.field = field
        self.c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6))
        _bits = getattr(X, 'bits', None)
        if _bits is not None and getattr(X, 'ok', lambda: False)():
            # ИЗОГНУТЫЙ path-order (§527): порядок = упакованные bits, события по времени НЕ пересортировывать (порядок привязан к массиву).
            X4 = np.ascontiguousarray(np.asarray(X)[:, :4]); self.X = X4; self.n = len(X4); self._path_order = True; self._bits = _bits
            self.t = X4[:, 0] - X4[:, 0].min(); self.r = np.linalg.norm(X4[:, 1:], axis=1); self.ptr = self.lk = None
        else:
            X = np.ascontiguousarray(X[np.argsort(X[:, 0], kind='stable')]); self.X = X; self.n = len(X); self._path_order = False; self._bits = None
            self.t = X[:, 0] - X[:, 0].min(); self.r = np.linalg.norm(X[:, 1:], axis=1)
            self.ptr, self.lk = links(X, rho)   # разреженный CSR связей y⋖x, O(N)
        # ПОЛЕ — ГАЛОЧКА (§761): field=True → каноническое счётное count_field (ρ-ковариантен §724/728; запаздывание
        # снимается длинной историей §759). field=False → поля нет (UL=0, дёшево): мир/обмен работают и без него.
        if not field:
            self.UL = np.zeros(self.n)
        elif self._path_order or TAU_COUNT:
            g, _ = nucleus(self.X, 1.0)
            Cb, L, TAU = self._dense_order(); self.UL = count_field(self.X, Cb, TAU, rho, al, LAMG); del Cb, L, TAU   # поле из порядка (временные матрицы)
        else:
            g, _ = nucleus(self.X, 1.0)
            self.UL = self._count_field_mf(g, LAMG)   # O(N) счётное поле по трубке ядра, интервал из координат
    def _dense_order(self):
        """Cb/L/TAU ПО ТРЕБОВАНИЮ (временные N², не хранятся): плоский — конус из координат, изогнутый — rel_bits(bits).T.
        TAU координатный √(dt²−dx²) / счётный (TAU_COUNT: (24(Ncnt+0.5)/(πρ))^¼). Возвращает (Cb, L, TAU)."""
        from goldlab.world import bent
        n = self.n; X = self.X; rho = self.rho
        if self._path_order:
            Cb = bent.rel_bits(self._bits, n, np.arange(n), np.arange(n)).T   # rel_bits[a,b]=a≺b → транспон Cb[x,y]=y≺x (нижне, как марш)
        else:
            Cb = np.zeros((n, n), bool)
            for i0 in range(0, n, 2000):
                d = X[i0:i0+2000, None, :] - X[None, :, :]; Cb[i0:i0+2000] = ((d[..., 0] > 0) & (d[..., 0]**2 - (d[..., 1:]**2).sum(-1) > 1e-12))
        Cf = Cb.astype(np.float32); L = Cb & ((Cf @ Cf) == 0); del Cf
        TAU = np.zeros((n, n), np.float32)
        for i0 in range(0, n, 2000):
            d = X[i0:i0+2000, None, :] - X[None, :, :]; TAU[i0:i0+2000] = np.sqrt(np.maximum(d[..., 0]**2 - (d[..., 1:]**2).sum(-1), 0))
        if self.TAU_COUNT:
            Ncnt = (Cb.astype(np.float32) @ Cb.astype(np.float32)); TAU = (24 * (Ncnt + 0.5) / (math.pi * rho))**0.25; TAU[~Cb] = 0; del Ncnt
        return Cb, L, TAU
    def _Gm_from(self, m, Cb, L, TAU):
        G = np.where(Cb, -m * j1(m * TAU) / (4 * np.pi * np.maximum(TAU, 1e-12)), 0.0); G[L] += self.c; return G
    def Gm(self, m):
        """Пропагатор ПО ТРЕБОВАНИЮ (временная N²-матрица, не хранится): хвост Бесселя + конус c на связях."""
        Cb, L, TAU = self._dense_order(); return self._Gm_from(m, Cb, L, TAU)
    def _count_field_mf(self, g, lamg, r_n=1.0):
        """Каноническое счётное поле count_field (§724/728) БЕЗ N²-матриц: сумма по трубке ядра r<r_n (мало событий),
        интервал τ̂ из координат по требованию. U(x)=−α/ρ·Σ_{y≺x} g(y)·ΛJ₁(Λτ̂)/τ̂, Λ=lamg·ρ^¼. O(N·N_ядра), память O(N).
        §765: numba-проход _count_sweep (таблица ядра по τ², тот же паттерн, что _sweep) — вместо питоновского цикла."""
        nuc = np.nonzero(self.r < r_n)[0].astype(np.int64)
        return self._count_field_at(g, nuc, lamg)
    def _count_field_at(self, g, nuc, lamg):
        """Счётное поле от ПРОИЗВОЛЬНОЙ трубки источника nuc (§808 H₂: второе ядро на разносе Rsep).
        Тот же _count_sweep, что _count_field_mf, но центр задаётся маской nuc (не обязательно r=0)."""
        from scipy.special import j1
        t = self.t; rho = self.rho; al = self.al
        nuc = np.ascontiguousarray(nuc, np.int64); lam = lamg * rho**0.25
        gn = np.ascontiguousarray(g[nuc])
        umax = (t.max() - t.min()) ** 2 + 1; du = umax / 200000
        ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        kg = np.ascontiguousarray(lam * j1(lam * tau) / tau)
        return _count_sweep(np.ascontiguousarray(self.X), nuc, gn, kg, du, al, rho)
    def _single_mf(self, m, coupled, ref=None, U=None, raw=False, pauli=0.0):
        """Matrix-free марш одной частицы (§733): phi[x]=Σ_{y≺x} −m·j1(mτ̂)/(4πτ̂)·src[y] + c·Σ_{y⋖x} src[y]; src[x]+=B[x]·phi[x].
        Пропагатор применяется к вектору по требованию с координат + связей, N²-матриц нет. Память O(N). Сверено с плотным single (B_μ diff 1e-4).
        pauli≠0 → спинорный марш _single_spin (член Паули σ·∇U, канон World/atom31f §36, §735)."""
        if pauli: return self._single_spin(m, coupled, ref, self.UL if U is None else U, raw, pauli)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        V = self.UL if U is None else U
        src = np.where(t < 0.45, np.exp(-al * m * r), 0).astype(complex); phi = np.zeros(n, complex)
        for x in range(n):
            dt = t[x] - t[:x]; dx2 = ((X[x, 1:] - X[:x, 1:])**2).sum(1); u = dt * dt - dx2
            ok = (dt > 0) & (u > 1e-12); tau = np.sqrt(u[ok])
            w = -m * j1(m * tau) / (4 * np.pi * np.maximum(tau, 1e-12))
            lk_x = lk[ptr[x]:ptr[x + 1]]
            if coupled:
                # ФАЗОВЫЙ механизм (канон run_phase §711, векторная связь, Уорд≈1): поле = фаза e^{−iŪΔT} на шагах,
                # НЕ скалярная вставка B=−2mV/ρ (та даёт Уорд≈0.7, §680). Ū=(V_x+V_y)/2, ΔT=t_x−t_y.
                a = (w * np.exp(-0.5j * (V[x] + V[:x][ok]) * dt[ok]) * src[:x][ok]).sum()
                a += c * (np.exp(-0.5j * (V[x] + V[lk_x]) * (t[x] - t[lk_x])) * src[lk_x]).sum()
            else:
                a = (w * src[:x][ok]).sum() + c * src[lk_x].sum()
            phi[x] = a
        if raw: return phi
        Y, dtb = self.chan(phi, r, t); return self.read(Y, dtb, ref or m, 'одна μ=%.3f%s' % (m, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))
    def _single_spin(self, m, coupled, ref, V, raw, pauli):
        """СПИН НА ДВИЖКЕ (§735): существующий канонический член Паули σ·∇U (World/atom31f §36, НЕ новый пропагатор Дирака).
        2-компонентный спинор: B[x]=−2mV/ρ·eye + pauli·i·U'(r)·(σ·r̂); пропагатор скалярный×eye в спинор-пространстве.
        Спин-орбита сдвигает уровень (atom31f.measure spin>0, §34 сходимость 99.5% при ρ→∞). matrix-free O(N)."""
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        rh = X[:, 1:] / np.maximum(r, 1e-9)[:, None]
        sr = rh[:, 0, None, None] * Af.SX + rh[:, 1, None, None] * Af.SY + rh[:, 2, None, None] * Af.SZ   # σ·r̂
        nb = 30; rb = np.linspace(0, r.max(), nb + 1); ib = np.clip(np.digitize(r, rb) - 1, 0, nb - 1)   # U'(r): гладкий радиальный профиль поля
        rc = 0.5 * (rb[:-1] + rb[1:])
        Vb = np.array([V[ib == k].mean() if (ib == k).any() else np.nan for k in range(nb)])
        gok = ~np.isnan(Vb); Vb = np.interp(rc, rc[gok], Vb[gok])   # пустые бины интерполируем (не 0 — иначе артефакт градиента)
        dUdr = np.interp(r, rc, np.gradient(Vb, rc))
        Bm = pauli * 1j * dUdr[:, None, None] * sr   # только Паули-вставка; поле — в фазе (векторная связь, §737)
        kick = np.where(t < 0.45, np.exp(-al * m * r), 0)
        src = np.zeros((n, 2), complex); src[t < 0.45, 0] = kick[t < 0.45]   # спинор вверх
        phi = np.zeros((n, 2), complex)
        for x in range(n):
            dt = t[x] - t[:x]; dx2 = ((X[x, 1:] - X[:x, 1:]) ** 2).sum(1); u = dt * dt - dx2
            ok = (dt > 0) & (u > 1e-12); tau = np.sqrt(u[ok])
            w = -m * j1(m * tau) / (4 * np.pi * np.maximum(tau, 1e-12))
            lk_x = lk[ptr[x]:ptr[x + 1]]
            if coupled:
                ph = np.exp(-0.5j * (V[x] + V[:x][ok]) * dt[ok])
                a = (w[:, None] * ph[:, None] * src[:x][ok]).sum(0)
                a += c * (np.exp(-0.5j * (V[x] + V[lk_x]) * (t[x] - t[lk_x]))[:, None] * src[lk_x]).sum(0)
            else:
                a = (w[:, None] * src[:x][ok]).sum(0) + c * src[lk_x].sum(0)
            phi[x] = a
            src[x] += Bm[x] @ phi[x]
        if raw: return phi
        Y, dtb = self.chan(phi[:, 0], r, t); return self.read(Y, dtb, ref or m, 'одна μ=%.3f спин' % m, *((0.6, 0.999) if ref else (0.7, 2.0)))
    def run(self, m, b, f=None):
        """КАНОН-МАРШ СО ВСТАВКОЙ (порт World.run на единый движок, G14): numba _sweep O(N·deg),
        Bm=b/ρ·eye (вставка при энергии, вершина из счёта), источник f — по умолчанию гладкий пинок
        exp(−al·m·r) при t<0.45 (как Af.Atom.src). Возвращает сырой отклик phi на событиях (для прибора).
        Тот же механизм, что level, но без неподвижной точки/чтения — gauge31 читает сигнал у ядра сам."""
        from scipy.special import j1
        n = self.n; t = self.t; r = self.r; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        umax = (t.max() - t.min()) ** 2 + 1; du = umax / 200000; ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        wg = -m * j1(m * tau) / (4 * np.pi * tau)
        lw = np.full(ptr[-1], c)
        if f is None:
            f = np.zeros((n, 2), complex); f[t < 0.45, 0] = np.exp(-self.al * m * r[t < 0.45])
        f = np.ascontiguousarray(f, dtype=np.complex128)
        Bm = np.ascontiguousarray(b[:, None, None] * np.eye(2)[None] / rho, dtype=np.complex128)
        return _sweep(self.X, ptr, lk, lw, ug, wg, du, f, Bm)[:, 0]
    def level(self, m, pauli=0.0, U=None, E0=None, nsh=6, R=None, H=None):
        """КАНОН атома из порядка (§33–39, порт atomorder31/World.level_order на единый движок, §738):
        самосогласованная вставка при энергии E: b=−(2EU−U²)/ρ (векторная связь), неподвижная точка ω(E)=E (_fixed_point).
        Источник — минимальные события (diff(ptr)==0); прибор — шаровые слои shell_channels + гармоническая инверсия level_hinv.
        pauli≠0 → спин σ·∇U (2-компонентный спинор). Поле V=self.UL (каноническое счётное) или внешнее U."""
        from goldlab.instruments import hinv as Hv
        from goldlab.instruments.atom31f import _fixed_point
        n = self.n; t = self.t; r = self.r; X = self.X; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        V = self.UL if U is None else U
        # matrix-free O(N): таблица Бесселя wg(τ²) (как World._acc), propagator по требованию — без N²-матрицы G (большой мир атома)
        umax = t.max()**2 + 1; du = umax / 200000; ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        wg = -m * j1(m * tau) / (4 * np.pi * tau)
        Rmax = r.max() if R is None else R; Hh = t.max() if H is None else H   # прибор как shell_channels: R/H цилиндра (не r.max/t.max)
        shells = np.linspace(0, Rmax, nsh + 1); sh = np.digitize(r, shells) - 1
        ed = np.arange(1.5, Hh - 0.3 + 1e-9, 0.5); kb = np.digitize(t, ed) - 1
        sv = (4 / 3 * np.pi * (shells[1:]**3 - shells[:-1]**3))
        def read(phi):
            Y = []
            for cc in range(nsh):
                ok = (sh == cc) & (kb >= 0) & (kb < len(ed) - 1); cnt = np.bincount(kb[ok], minlength=len(ed) - 1)
                v = (np.bincount(kb[ok], phi[ok].real, minlength=len(ed) - 1) + 1j * np.bincount(kb[ok], phi[ok].imag, minlength=len(ed) - 1)) / np.maximum(cnt, 1)
                Y.append(v * sv[cc])
            return Hv.level(np.array(Y), 0.5, 0.05, m)[0]
        # numba-марш _sweep (таблица Бесселя + связи + вставка, 2-компонентный) — как World._sweep, O(N·deg) быстро (§739)
        lw = np.full(ptr[-1], c)   # вес связей (однородная плотность ρ)
        f2 = np.zeros((n, 2), complex); f2[np.diff(ptr) == 0, 0] = 1.0   # минимальные события, спинор вверх
        eye2 = np.eye(2)
        if pauli:
            rh = X[:, 1:] / np.maximum(r, 1e-9)[:, None]
            sr = rh[:, 0, None, None] * Af.SX + rh[:, 1, None, None] * Af.SY + rh[:, 2, None, None] * Af.SZ
            nb = 30; rb = np.linspace(0, r.max(), nb + 1); ib = np.clip(np.digitize(r, rb) - 1, 0, nb - 1); rc = 0.5 * (rb[:-1] + rb[1:])
            Vb = np.array([V[ib == k].mean() if (ib == k).any() else np.nan for k in range(nb)]); gok = ~np.isnan(Vb); Vb = np.interp(rc, rc[gok], Vb[gok])
            dUdr = np.interp(r, rc, np.gradient(Vb, rc))
            def omega(E):
                b = -(2 * E * V - V * V) / rho
                Bm = np.ascontiguousarray(b[:, None, None] * eye2[None] + pauli * 1j * dUdr[:, None, None] * sr)
                return read(_sweep(X, ptr, lk, lw, ug, wg, du, f2, Bm)[:, 0])
        else:
            def omega(E):
                b = -(2 * E * V - V * V) / rho
                Bm = np.ascontiguousarray(b[:, None, None] * eye2[None])
                return read(_sweep(X, ptr, lk, lw, ug, wg, du, f2, Bm)[:, 0])
        return _fixed_point(omega, E0 or 0.85 * m, tol=3e-4, it=6)
    def chan(self, vals, dist, tim, nsh=5, Rmax=5.0, dtb=0.5):
        from goldlab.instruments import hinv as Hv
        return Hv.bin_shells(vals, dist, tim, nsh, Rmax, dtb)   # ЕДИНЫЙ бинning читателя (§728)
    def read(self, Y, dtb, target, tag, lo=0.7, hi=2.0, verbose=True):
        from goldlab.instruments import hinv as Hv
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Y[:, k0:-1], dtb, 10); ok = (np.abs(om) > lo * target) & (np.abs(om) < hi * target) & (np.abs(ga) < 0.3)
        if verbose: print('      %s моды: ' % tag + ' '.join('%+.3f/%+.2f/%.2g' % (o, g, a_) for o, g, a_ in zip(om, ga, w)), flush=True)
        return abs(om[np.nonzero(ok)[0][0]]) if ok.any() else np.nan
    def single(self, m, coupled, ref=None, U=None, raw=False, pauli=0.0):
        """1 частица массы m в поле V (self.UL ядра или внешнее U). B=−2mV/ρ — фаза на шагах (механизм G1).
        raw=True → амплитуда phi на событиях (для плотности |phi|², самосогласованность F §729). U override — для unified F.
        pauli≠0 → спин-орбита σ·∇U (канон Паули §36, §735), 2-компонентный спинор.
        Плоский координатный мир → matrix-free O(N)-марш _single_mf (пропагатор по требованию, §733/734); изогнутый path-order / счётный TAU → временная G."""
        if not self._path_order and not self.TAU_COUNT: return self._single_mf(m, coupled, ref, U, raw, pauli)
        if pauli: raise NotImplementedError('спин на изогнутом/счётном порядке — далее (§735); пока плоский координатный')
        n = self.n; t = self.t; r = self.r; al = self.al; rho = self.rho
        G = self.Gm(m); V = self.UL if U is None else U; B = -2 * m * V / rho if coupled else np.zeros(n)
        src_t = np.abs(t - t.max() / 2) < 0.45 if self._path_order else t < 0.45   # изогнутый diamond: источник в центре (t≈h), не в нижнем tip (§731)
        src = np.where(src_t, np.exp(-al * m * r), 0).astype(complex); phi = np.zeros(n, complex)
        for x in range(n): phi[x] = G[x, :x] @ src[:x]; src[x] += B[x] * phi[x]
        if raw: return phi
        Y, dtb = self.chan(phi, r, t); return self.read(Y, dtb, ref or m, 'одна μ=%.3f%s' % (m, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))
    def single_by_sort(self, sort, m=None, coupled=None, ref=None, raw=False):
        """СПИН/ЦВЕТ ИЗ СОРТА (§761): опыт кладёт сорт (начальные данные), движок САМ применяет нужную физику —
        фермион → спин (Паули), кварк → цвет (single_color), бозон/свет → скаляр. Не ручка pauli и не выбор метода опытом.
        Масса m — с кристалла (particle.crystal_mass), если не задана. coupled — по галочке поля (self.field)."""
        from goldlab.world import particle
        if m is None: m = particle.crystal_mass(sort)
        if coupled is None: coupled = self.field
        if has_color(sort):
            return self.single_color(m, raw=raw)
        return self.single(m, coupled, ref=ref, raw=raw, pauli=spin_of(sort))
    def ym_field(self, beta=None, nsweep=80, seed=7, sea=False, m=0.1, nup=400):
        """ДИНАМИЧЕСКОЕ YM-поле на связях кристалла из САМОДЕЙСТВИЯ (§753, physics/ymcrystal): тепловая баня по причинным ромбам,
        β из геометрии (§746) если не задан. Поле живёт по своим уравнениям (действие Вильсона), не фиксированный фон — для марша.
        sea=True (§787, C3→G4): ансамбль весится фермионным det M[U] (море, det-Metropolis ymcrystal.sea_metropolis) —
        полная КХД = самодействие + динамические кварки; diag (плакет квенч/динам/сдвиг/принятие) в self._sea_diag."""
        from goldlab.physics import ymcrystal as YC
        g = YC.crystal_graph(self.X, self.rho)
        if beta is None: beta, _, _ = YC.beta_from_geometry()
        if sea:
            Uu, self._sea_diag = YC.sea_metropolis(g, beta, m, nup=nup, seed=seed, nsweep=nsweep)
        else:
            Uu = YC.heatbath(g, beta, nsweep, seed); self._sea_diag = None
        return Uu, g, beta
    def static_potential(self, beta=0.2, nsweep=10, nconf=3, nhit=0, seed0=7):
        """СТАТИЧЕСКИЙ ПОТЕНЦИАЛ V(R) / СТРУНА на кристалле (§790–795, C3) — метод движка: заселённые цветовые источники
        + времениподобные линии Вильсона (причинные цепи вверх), коррелятор ⟨TrL1·TrL2*⟩/9 по разносу R → V(R), Корнелл A+σR−e/R.
        Build-then-read (§778): nconf конфигураций ym_field (стоимость) → усреднение чтения V(R), jackknife-ошибка σ.
        Конфайнящий режим β≈0.2 (⟨P⟩≈0.67); β=0.5 — слабая связь, струна мала (§793). Мир-цилиндр (постоянное сечение) для источников.
        numba-scatter баня (§795). Возвращает dict(R, V, Verr, N, sigma, sigma_err, e, rise, nsrc, plaquette)."""
        from goldlab.physics import ymcrystal as YC
        Vs = []; Ns = []; Rmid = None; nsrc = 0; P = 0.0
        for c in range(nconf):
            Uu, g, b = self.ym_field(beta=beta, nsweep=nsweep, seed=seed0 + c)
            P += float(YC.plaquette(Uu, g['D']).mean())
            Uu_mh = YC.multihit_links(g, Uu, b, nhit=nhit) if nhit > 0 else Uu
            Rm, Vc, Nc, nsrc = YC.static_potential(g, Uu_mh, self.X, seed=2 + c)
            if Rmid is None: Rmid = Rm
            Vs.append(Vc); Ns.append(Nc)
        V = np.mean(Vs, axis=0); N = np.sum(Ns, axis=0); P /= nconf
        Verr = np.std(Vs, axis=0) / np.sqrt(nconf) if nconf > 1 else np.zeros_like(V)
        sig = float('nan'); elus = float('nan'); sig_err = float('nan')
        if len(Rmid) >= 3:
            Amat = np.stack([np.ones_like(Rmid), Rmid, -1.0 / Rmid], 1)
            w = 1.0 / np.maximum(Verr, 1e-4) if nconf > 1 else np.ones_like(V)
            cc = np.linalg.lstsq(Amat * w[:, None], V * w, rcond=None)[0]; sig = float(cc[1]); elus = float(cc[2])
            if nconf > 1:
                sj = [float(np.linalg.lstsq(Amat * w[:, None], np.mean([Vs[k] for k in range(nconf) if k != i], axis=0) * w, rcond=None)[0][1]) for i in range(nconf)]
                sig_err = float(np.sqrt((nconf - 1) * np.var(sj)))
        rise = float(V[-1] - V[0]) if len(V) >= 2 else float('nan')
        return dict(R=Rmid, V=V, Verr=Verr, N=N, sigma=sig, sigma_err=sig_err, e=elus, rise=rise, nsrc=nsrc, plaquette=P)
    def single_color(self, m, h6=None, kc=0.05, raw=False, Ulink=None, eidx=None):
        """ЦВЕТНОЙ МАРШ (§752, G4/C3) — механизм color31.build_W на движке: цветная фаза на связях = неабелев обобщение
        ЭМ-фазы e^{−iŪΔT}. Поле из закрутки нормалей кристалла (nonab, 6 тонких → so(6)≅su(4), цветной блок 4):
        A4=B†spin_rep(A6)B, перенос по связи U4=expm(−Σ Ā4·ΔX) (Ā4=(A4[I]+A4[J])/2 — как ЭМ Ū), Phi=c·U4 на связях,
        вставка Bz=−(m²−F4)/ρ, одетый propagator K=(I−Phi·Bz)⁻¹·Phi, частица = положительная часть iΔ.
        Ulink (E×3×3 SU(3)) + eidx — ДИНАМИЧЕСКОЕ YM-поле из самодействия (§753, ym_field): перенос по связям берётся из него
        (SU(3) цветной блок SU(4), лептон расцеплен), поле живёт по своим уравнениям, не фиксированный фон.
        Наблюдаемое — заряд Вонга q(t)=Im⟨ψ,F̂ψ⟩/|ψ|² (цвет прецессирует относительно поля). Не новый марш — перенос color31 в движок."""
        from goldlab.physics import nonab as NB
        from goldlab.instruments.so10 import gammas, spin_rep, chiral_P
        from scipy.linalg import expm
        n = self.n; X = self.X; t = self.t; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        Gm, _ = gammas(6); Pp, Pm = chiral_P(Gm)
        e0 = np.zeros(8, complex); e0[0] = 1
        B = Pm if np.linalg.norm(Pm.conj().T @ e0) > 0.99 else Pp
        fock = [int(np.argmax(np.abs(B[:, j]))) for j in range(4)]; lep = fock.index(0)
        B = B[:, [j for j in range(4) if j != lep] + [lep]]; Nc = 4
        h6 = NB.make_h6(k=kc, l=kc * 0.8, a=1.5) if h6 is None else h6
        A4 = np.zeros((n, 4, Nc, Nc), complex); F4 = np.zeros((n, Nc, Nc), complex)
        for z in range(n):
            A6 = NB.conn_n(h6, X[z], 6)
            for mu in range(4): A4[z, mu] = B.conj().T @ spin_rep(A6[mu], Gm) @ B
            F4[z] = B.conj().T @ spin_rep(NB.curv_n(h6, X[z], 6, 0, 1), Gm) @ B
        Phi = np.zeros((Nc * n, Nc * n), complex)
        for x in range(n):
            for e in range(ptr[x], ptr[x + 1]):
                y = lk[e]
                if Ulink is not None:
                    U4 = np.eye(Nc, dtype=complex); U4[:3, :3] = Ulink[eidx[(int(y), int(x))]]   # динамическое YM-поле (SU(3) цветной блок)
                else:
                    dX = X[x] - X[y]; Abar = 0.5 * (A4[x] + A4[y])
                    U4 = expm(-sum(Abar[mu] * dX[mu] for mu in range(4)))
                Phi[Nc * x:Nc * x + Nc, Nc * y:Nc * y + Nc] = c * U4.T
        Bz = np.zeros((Nc * n, Nc * n), complex)
        for z in range(n): Bz[Nc * z:Nc * z + Nc, Nc * z:Nc * z + Nc] = (-(m * m * np.eye(Nc) - F4[z]) / rho).T
        K = np.linalg.solve((np.eye(Nc * n) - Phi @ Bz).T, Phi.T).T
        iD = 1j * (K - K.conj().T); lam, V = np.linalg.eigh(iD); pos = lam > 0
        W = (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
        if raw: return W, F4
        t0 = t.min() + 1.0; x0 = 0.0; col = np.array([1, 1j, 0, 0]) / np.sqrt(2)
        A0 = A4[np.argmin(np.abs(t - t0))]
        f = np.zeros(Nc * n, complex)
        for z in np.nonzero(np.abs(t - t0) < 0.45)[0]:
            f[Nc * z:Nc * z + Nc] = math.exp(-self.al * m * self.r[z]) * (expm(-sum(A0[mu] * (X[z, mu] - (t0 if mu == 0 else 0)) for mu in range(4))) @ col)
        psi = (W.T @ f).reshape(n, Nc); out = []
        for s in (1.5, 3.0, 4.5):
            S = np.nonzero(np.abs(t - (t0 + s)) < 0.5)[0]
            if not len(S): out.append((np.nan, np.nan)); continue
            P = (np.abs(psi[S]) ** 2).sum(1); Fn = F4[S] / np.maximum(np.abs(F4[S]).max(axis=(1, 2)), 1e-12)[:, None, None]
            q = np.einsum('za,zab,zb->z', psi[S].conj(), Fn, psi[S]).imag
            out.append(((P * X[S, 1]).sum() / P.sum(), q.sum() / P.sum()))
        return np.array(out)
    def pair(self, m1, m2, coupled, kap=1j, blk=256, ref=None, vtx=None, raw=False):
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        Cb, L, TAU = self._dense_order(); G1 = self._Gm_from(m1, Cb, L, TAU); G2T = self._Gm_from(m2, Cb, L, TAU).T.copy(); del Cb, TAU   # временные G/L для BLAS-марша (§734)
        Vm = np.zeros((n, n), complex); vals = []; dists = []; tims = []
        for b0 in range(0, n, blk):
            b1 = min(n, b0 + blk); Pblk = G1[b0:b1, :b0] @ Vm[:b0, :] if b0 > 0 else np.zeros((b1 - b0, n), complex)
            for x1 in range(b0, b1):
                psi = Pblk[x1 - b0] + (G1[x1, b0:x1] @ Vm[b0:x1, :] if x1 > b0 else 0)
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), complex)
                if t[x1] < 0.45: S += np.exp(-al * m1 * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * m2 * r[band]), 0)
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]; Vm[x1, :] = S @ G2T[band, :]
                if coupled: Vm[x1, :] += (LS * 16 * np.pi * vtx * al * 0.5 * c / rho**2 * psi[lk_]) @ G2T[lk_, :]
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        Y, dtb = self.chan(np.concatenate(vals), np.concatenate(dists), np.concatenate(tims))
        if raw: return Y, dtb
        return self.read(Y, dtb, ref or (m1 + m2), 'пара %.3f+%.3f%s' % (m1, m2, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))
    def pair_mf(self, m1, m2, coupled, ref=None, vtx=None, raw=False):
        """MATRIX-FREE пара (§766): пропагаторы G1/G2 НЕ хранятся — функция интервала, по таблице на лету
        (_grow_row строка G1 O(N) × Vm через BLAS; _prop_apply применение G2 к источнику по носителю). Память: Vm N²
        + соседи/таблицы O(N), без G1/G2/Cb/TAU (~5 N² → ~1 N²) — больший мир не OOM. Время N³ — кубическая природа
        обмена (BLAS); для малого N плотный pair быстрее, pair_mf — ради памяти/большего мира. Сверка с pair (rel 8e-8)."""
        from scipy.special import j1
        n = self.n; t = self.t; r = self.r; X = np.ascontiguousarray(self.X); al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        umax = (t.max() - t.min()) ** 2 + 1; du = umax / 200000
        ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        wg1 = np.ascontiguousarray(-m1 * j1(m1 * tau) / (4 * np.pi * tau)); wg2 = np.ascontiguousarray(-m2 * j1(m2 * tau) / (4 * np.pi * tau))
        lw = np.full(len(self.lk), c)
        nbr = [[] for _ in range(n)]                       # соседи по связям (обе стороны), разреженно O(N)
        for x in range(n):
            for e in range(self.ptr[x], self.ptr[x + 1]):
                y = self.lk[e]; nbr[x].append(y); nbr[y].append(x)
        nbr = [np.array(sorted(set(v)), dtype=np.int64) for v in nbr]
        Vm = np.zeros((n, n), complex); vals = []; dists = []; tims = []
        coeff = LS * 16 * np.pi * vtx * al * 0.5 * c / rho**2
        for x1 in range(n):
            psi = _grow_row(X, x1, wg1, du, self.ptr, self.lk, lw) @ Vm   # строка G1 на лету O(N) × Vm через BLAS
            band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
            r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), complex)
            if t[x1] < 0.45: S += np.exp(-al * m1 * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * m2 * r[band]), 0)
            source = np.zeros(n, complex); source[band] = S
            if coupled:
                lk_ = nbr[x1]; source[lk_] += coeff * psi[lk_]
                sup = np.union1d(band, lk_).astype(np.int64)
            else:
                sup = band.astype(np.int64)
            Vm[x1, :] = _prop_apply(X, sup, source, wg2, du, self.ptr, self.lk, lw)
            vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        Y, dtb = self.chan(np.concatenate(vals), np.concatenate(dists), np.concatenate(tims))
        if raw: return Y, dtb
        return self.read(Y, dtb, ref or (m1 + m2), 'пара mf %.3f+%.3f%s' % (m1, m2, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))
    def pair_color(self, mq, alpha_s=0.4, CF=4.0 / 3, raw=False, ref=None):
        """ЦВЕТНОЙ ПАРНЫЙ МАРШ (§797, G4/C3) — кварконий q-q̄: глюонный обмен = цветной Кулон −C_F·α_s/r.
        Обобщение pair_mf (§766): та же P×P-лестница обмена на связях, вершина ЦВЕТНАЯ (C_F·α_s вместо EM α),
        цветной синглет q-q̄. Связь цветного Кулона B=(C_F·α_s)²·μ/2, μ=mq/2; струна (конфайнмент) — статический
        потенциал static_potential (§790–795) отдельно. НЕ новый марш — цветная вершина на каноническом pair_mf
        (vtx·al = C_F·α_s·mq² заменяет EM me·mp·α). Прежний кварконий на СРЕЗЕ — mol31s (§6, K⁻²+K⁻⁴); здесь МАРШ."""
        vtx = gluon_vtx(mq, alpha_s, CF) / self.al                   # ЕДИНАЯ глюонная вершина (§802): vtx·al = C_F·α_s·mq²
        wp0 = self.pair_mf(mq, mq, False)                            # свободная пара: ref=None → широкое окно (порог/разрез, не полюс §718)
        wp1 = self.pair_mf(mq, mq, True, ref=wp0, vtx=vtx)           # связана цветным обменом, окно от свободного порога
        return wp0, wp1                                              # B = wp0 − wp1 (как two_body_wc §45)
    def pair_by_sort(self, sort1, sort2, m1=None, m2=None, alpha_s=0.4, ref=None):
        """ПАРА ПО СОРТУ (§802, единый цвет): опыт кладёт сорта, движок САМ применяет цвет — оба кварка → глюонный
        обмен (единая вершина gluon_vtx), иначе EM-пара. Единый механизм цвета по сорту (паттерн single_by_sort §761),
        не отдельные _color методы. Возвращает (wp0, wp1), B=wp0−wp1."""
        from goldlab.world import particle
        if m1 is None: m1 = particle.crystal_mass(sort1)
        if m2 is None: m2 = particle.crystal_mass(sort2)
        if has_color(sort1) and has_color(sort2):
            return self.pair_color(m1, alpha_s=alpha_s, ref=ref)     # цветной обмен (единая вершина)
        wp0 = self.pair_mf(m1, m2, False)
        wp1 = self.pair_mf(m1, m2, True, ref=wp0)
        return wp0, wp1
    def helium(self, me, Z=2.0, ee=True, blk=256, ref=None, htime=False, vtx_ee=None, U=None):
        """2 электрона + ядро Z: e–N фаза из счёта (одетый пропагатор GN=(I−G·diag(BN))⁻¹·G), e–e обмен на связях (−).
        Основная мода = наименьшая |ω| ниже порога 2me (§724). ee=False → 2 независимых H-подобных.
        vtx_ee — переопределение вершины обмена (цвет §801: helium_color задаёт глюонную +C_F·α_s); None → EM (−me²·al).
        U — переопределение поля ядра (H₂ §808: 2-центровое поле); None → self.UL (одно ядро)."""
        import scipy.linalg as sl
        import time
        from goldlab.instruments import hinv as Hv
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU   # временные G/L для BLAS (§734)
        BN = -2 * me * Z * (self.UL if U is None else U) / rho
        _ts = time.time(); GN = sl.solve_triangular(np.eye(n) - G * BN[None, :], G, lower=True); _tsolve = time.time() - _ts
        G1 = GN; G2T = GN.T.copy(); Vm = np.zeros((n, n), complex); vals = []; dists = []; tims = []
        coeff_ee = vtx_ee if vtx_ee is not None else -LS * 16 * np.pi * me * me * al * 0.5 * c / rho**2; _tm = time.time()
        for b0 in range(0, n, blk):
            b1 = min(n, b0 + blk); Pblk = G1[b0:b1, :b0] @ Vm[:b0, :] if b0 > 0 else np.zeros((b1 - b0, n), complex)
            for x1 in range(b0, b1):
                psi = Pblk[x1 - b0] + (G1[x1, b0:x1] @ Vm[b0:x1, :] if x1 > b0 else 0)
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), complex)
                if t[x1] < 0.45: S += np.exp(-al * me * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0)
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]; Vm[x1, :] = S @ G2T[band, :]
                if ee: Vm[x1, :] += (coeff_ee * psi[lk_]) @ G2T[lk_, :]
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг] solve e–N=%.2f с, марш P×P=%.2f с (N=%d)' % (_tsolve, _tmarch, n), flush=True)
        Y, dtb = self.chan(np.concatenate(vals), np.concatenate(dists), np.concatenate(tims))
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Y[:, k0:-1], dtb, 10); target = 2 * me
        ok = (np.abs(om) > 0.5 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'гелий 2e+ядро%s' % (' +e–e' if ee else ' без e–e')
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan
    def helium_color(self, mq, alpha_s=0.4, Zc=2.0, CF=4.0 / 3, blk=256, htime=False):
        """ЦВЕТНОЙ ГЕЛИЙ (§801, G4/C3) — многокварковый: 2 кварка + цветной источник Zc, глюонный обмен (цветной
        синглет, притяжение +C_F·α_s). Обобщение helium (§724): та же фаза из счёта (одетый GN) + обмен на связях,
        вершина ЦВЕТНАЯ (vtx_ee=+LS·16π·C_F·α_s·mq²·0.5·c/rho² вместо EM −me²·al). НЕ новый марш — цветная вершина
        на helium. Основная мода ниже порога 2mq. Кварконий (2 тела) — pair_color §797; здесь 3 тела (2q+источник)."""
        vtx_ee = self.LS * 16 * np.pi * gluon_vtx(mq, alpha_s, CF) * 0.5 * self.c / self.rho**2   # ЕДИНАЯ вершина (§802)
        return self.helium(mq, Z=Zc, ee=True, blk=blk, htime=htime, vtx_ee=vtx_ee)
    def helium_by_sort(self, sort, me=None, alpha_s=0.4, Zc=2.0, blk=256, htime=False):
        """ГЕЛИЙ ПО СОРТУ (§802, единый цвет): опыт кладёт сорт, движок САМ применяет цвет — кварк → глюонный обмен
        (helium_color, единая вершина gluon_vtx), иначе EM-гелий. Единый механизм цвета по сорту (single_by_sort §761)."""
        from goldlab.world import particle
        if me is None: me = particle.crystal_mass(sort)
        if has_color(sort):
            return self.helium_color(me, alpha_s=alpha_s, Zc=Zc, blk=blk, htime=htime)
        return self.helium(me, Z=Zc, ee=True, blk=blk, htime=htime)
    def h2(self, me, Rsep, ee=True, blk=256, htime=False, r_n=1.0):
        """МОЛЕКУЛА H₂ — 2 ядра + 2 электрона, марш P×P (§808, G25). Второе ядро — трубка |x−x2|<r_n,
        x2=(Rsep,0,0) на разносе Rsep; поле 2 центров UL_h2=UL+UL2 (count_field из порядка, каждый заряд единица,
        та же трубковая сумма §724). Марш helium с 2-центровым полем (Z=1 на ядро, e–e обмен −). Основная мода
        ниже порога 2me; энергия диссоциации E(H₂)−2E(H) — против одиночного H тем же маршем. Кристалл-нативно."""
        from goldlab.instruments.field import nucleus
        x2 = np.array([Rsep, 0.0, 0.0])
        nuc2 = np.nonzero(np.linalg.norm(self.X[:, 1:] - x2, axis=1) < r_n)[0]
        T = np.ptp(self.X[:, 0]); rho_bar = self.n / (np.pi * 4 / 3 * (self.r.max() ** 3) * T)
        g2 = np.zeros(self.n); g2[nuc2] = rho_bar * T / max(len(nuc2), 1)   # единица заряда/время, как nucleus
        UL2 = self._count_field_at(g2, nuc2, self.LAMG)
        return self.helium(me, Z=1.0, ee=ee, blk=blk, htime=htime, U=self.UL + UL2)
    def lithium(self, me, Z=3.0, ee=True, htime=False, vtx_ee=None):
        """ЛИТИЙ 4 тела (§732): 3 электрона + ядро Z, e–N фаза из счёта (одетый GN), e–e обмен попарно (−).
        Марш P³ (амплитуда psi[x1,x2,x3], O(n⁴)) — малый мир; оптимальная иерархия/полоса — далее (§726).
        ee=False → 3 независимых H-подобных. Основная мода ниже порога 3me.
        vtx_ee — переопределение вершины обмена (цвет §803: lithium_color задаёт глюонную +C_F·α_s); None → EM (−me²·al)."""
        import scipy.linalg as sl
        import time
        from goldlab.instruments import hinv as Hv
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU   # временные G/L для BLAS (§734)
        BN = -2 * me * Z * self.UL / rho
        GN = sl.solve_triangular(np.eye(n) - G * BN[None, :], G, lower=True)
        G1 = GN; G2 = GN; G3 = GN
        Vm = np.zeros((n, n, n), complex); coeff_ee = vtx_ee if vtx_ee is not None else -LS * 16 * np.pi * me * me * al * 0.5 * c / rho**2
        nsh = 5; Rmax = 5.0; dtb = 0.5; nb = int(t.max() / dtb) + 1; sh = np.linspace(0, Rmax, nsh + 1)
        Y = np.zeros((nsh, nb), complex); Cnt = np.zeros((nsh, nb)); _tm = time.time()
        for x1 in range(n):
            psi = (G1[x1, :] @ Vm.reshape(n, n * n)).reshape(n, n)               # электрон 1 распространяет Vm[:,x2,x3]
            band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
            w2 = np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0) if t[x1] < 0.45 else np.zeros(len(band))
            S = np.exp(-al * me * r[x1]) * np.outer(w2, w2) if t[x1] < 0.45 else np.zeros((len(band), len(band)))
            Vm[x1, :, :] = G2[:, band] @ S @ G3[:, band].T                       # электроны 2,3 распространяют источник
            if ee:
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                if len(lk_):                                                     # e–e обмен 1–2 и 1–3 (§803, G2): структура КАК helium ee — пропагатор ОТ соседа y1 (G[:,lk_]@psi[lk_,:]), зритель — 3-й электрон; прежняя (sb,wu)-аппроксимация (пропагатор от band) давала неверный знак (EM притягивал). Векторизован, без gate t<0.45 (иначе расцеплен с модой)
                    Vm[x1, :, :] += coeff_ee * (G2[:, lk_] @ psi[lk_, :] + psi[:, lk_] @ G3[:, lk_].T)
            bb = psi[np.ix_(band, band)]; rm = (r[x1] + r[band][:, None] + r[band][None, :]) / 3   # 2D каналы: средний радиус × время центра
            tc = (t[x1] + t[band][:, None] + t[band][None, :]) / 3
            bsh = np.digitize(rm, sh) - 1; kb = np.minimum((tc / dtb).astype(int), nb - 1); ok = (bsh >= 0) & (bsh < nsh)
            np.add.at(Y, (bsh[ok], kb[ok]), bb[ok]); np.add.at(Cnt, (bsh[ok], kb[ok]), 1)
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг] литий марш P³=%.2f с (N=%d)' % (_tmarch, n), flush=True)
        Yv = Y / np.maximum(Cnt, 1) * (4 / 3 * np.pi * (sh[1:]**3 - sh[:-1]**3))[:, None]
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Yv[:, k0:-1], dtb, 10); target = 3 * me
        print('      литий все моды: %s' % ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga)), flush=True)
        ok = (np.abs(om) > 0.2 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'литий 3e+ядро%s' % (' +e–e' if ee else ' без e–e')
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan
    def lithium_color(self, mq, alpha_s=0.4, Zc=3.0, CF=4.0 / 3, htime=False):
        """ЦВЕТНОЙ ЛИТИЙ (§803, G4/C3) — многокварковый: 3 кварка + цветной источник Zc, глюонный обмен (цветной
        синглет, притяжение +C_F·α_s). Обобщение lithium (§732): та же фаза из счёта (одетый GN) + попарный обмен
        на связях, вершина ЦВЕТНАЯ (vtx_ee=+LS·16π·C_F·α_s·mq²·0.5·c/rho² вместо EM −me²·al). НЕ новый марш — цветная
        вершина на lithium. Основная мода ниже порога 3mq. Кварконий (2 тела) — pair_color §797; цветной гелий
        (2q+источник) — helium_color §801; здесь 4 тела (3q+источник). Марш P³ O(n⁴) — малый мир (H=8 R=2.5)."""
        vtx_ee = self.LS * 16 * np.pi * gluon_vtx(mq, alpha_s, CF) * 0.5 * self.c / self.rho**2   # ЕДИНАЯ вершина (§802)
        return self.lithium(mq, Z=Zc, ee=True, htime=htime, vtx_ee=vtx_ee)
    def lithium_by_sort(self, sort, me=None, alpha_s=0.4, Zc=3.0, htime=False):
        """ЛИТИЙ ПО СОРТУ (§803, единый цвет): опыт кладёт сорт, движок САМ применяет цвет — кварк → глюонный обмен
        (lithium_color, единая вершина gluon_vtx), иначе EM-литий. Единый механизм цвета по сорту (single_by_sort §761)."""
        from goldlab.world import particle
        if me is None: me = particle.crystal_mass(sort)
        if has_color(sort):
            return self.lithium_color(me, alpha_s=alpha_s, Zc=Zc, htime=htime)
        return self.lithium(me, Z=Zc, ee=True, htime=htime)
