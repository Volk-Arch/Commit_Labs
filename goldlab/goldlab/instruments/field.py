"""ПОЛЕ ИЗ ПОРЯДКА — счёт событий источника в прошлом. 1+1: потенциал U(t, x) = −g·½·N(t, x)/(λ·2a), N — события трубки заряда в прошлом конусе
(order_field11, облако — order_cloud11). 3+1: связи y ⋖ x (пустой интервал) и поле U(x) = −α·4πc/ρ·Σ_{y ⋖ x} g(y) — тот же шаг, что у света (field_links).
Координаты нужны только для ускорения поиска связей."""
import math
import numpy as np
from goldlab.world.order import causal, numba      # шим numba — единый, в order.py (§668); без numba тот же счёт обычным циклом

class GridField:
    """поле на равномерной сетке (t, x) с билинейной интерполяцией (быстро, векторно)."""
    def __init__(self, tg, xg, V):
        self.t0, self.dt, self.x0, self.dx, self.V = tg[0], tg[1] - tg[0], xg[0], xg[1] - xg[0], V
    def __call__(self, t, x):
        a = np.clip((t - self.t0) / self.dt, 0, self.V.shape[0] - 1.000001); b = np.clip((x - self.x0) / self.dx, 0, self.V.shape[1] - 1.000001)
        i = a.astype(int); j = b.astype(int); fa = a - i; fb = b - j; V = self.V
        return (V[i, j] * (1 - fa) * (1 - fb) + V[i + 1, j] * fa * (1 - fb) + V[i, j + 1] * (1 - fa) * fb + V[i + 1, j + 1] * fa * fb)

def order_field11(w, a=1.0, g=0.8, fit_t=(None, None), fit_x=10.0, step=0.05):
    """Потенциальная энергия частицы U(t, x) = −g·½·N(t, x)/(λ·2a), N — число событий трубки |x| < a в прошлом конусе точки
    (запаздывающий Лоренц: A₀ = G_ret·j, G_ret = ½). Однородная по x часть α·t + β вычитается — калибровка (функция одного t),
    точка отсчёта энергии. Возвращает (U(t, x) на сетке, U′ в событиях, U в событиях, (α, β, F — наклон по |x|))."""
    t, x, X = w.t, w.x, w.X; L = max(np.abs(t).max(), np.abs(x).max()); tube = np.nonzero(np.abs(x) < a)[0]; te, xe = t[tube], x[tube]
    lam = len(tube) / (2 * L - 2 * a) / (2 * a); c = -g * 0.5 / (lam * 2 * a)
    tg = np.arange(-L - 0.5, L + 0.51, step); xg = np.arange(-L - 0.5, L + 0.51, step); T, Xg = np.meshgrid(tg, xg, indexing='ij'); V = np.zeros(T.shape)
    for r in range(0, len(tg), 40):
        tt, xx = T[r:r + 40], Xg[r:r + 40]; acc = np.zeros(tt.shape)
        for s in range(0, len(te), 64): acc += ((tt[..., None] - te[s:s + 64]) > np.abs(xx[..., None] - xe[s:s + 64])).sum(-1)
        V[r:r + 40] = c * acc
    Uev = c * causal(X)[tube].sum(0); t0 = -np.inf if fit_t[0] is None else fit_t[0]; t1 = np.inf if fit_t[1] is None else fit_t[1]
    S = (t > t0) & (t < t1) & (np.abs(x) > a + 0.3) & (np.abs(x) < fit_x)
    (al, be, F), *_ = np.linalg.lstsq(np.c_[t[S], np.ones(S.sum()), np.abs(x[S])], Uev[S], rcond=None)
    V = V - al * T - be; Uf = GridField(tg, xg, V); dUev = GridField(tg, xg, np.gradient(V, xg, axis=1))(t, x)
    return Uf, dUev, Uev - al * t - be, (float(al), float(be), float(F))

def order_cloud11(w, rho_fun, g, tmin, step=0.1, xmax=10.0, fit_x=10.0):
    """Поле размазанного заряда (облако электрона с плотностью ρ(x), ∫ρ = 1) из порядка: U = g·½·Σ_{z ≺ точка} ρ(x_z)/ρ_соб
    (ρ_соб — плотность событий). Ожидание: однородная часть α·t + β плюс c·M(x), M(x) = −∫ρ(x′)|x − x′|dx′, c = g/2.
    Вычитается только α·t + β (калибровка). Возвращает (U на сетке, U′ в событиях, c, α)."""
    t, x = w.t, w.x; L = max(np.abs(t).max(), np.abs(x).max()); dens = w.n / (2 * L * L)
    sel = np.abs(x) < xmax; tz, xz = t[sel], x[sel]; wz = rho_fun(xz) / dens
    tg = np.arange(tmin - 1.0, L + 0.51, step); xg = np.arange(-L - 0.5, L + 0.51, step); T, Xg = np.meshgrid(tg, xg, indexing='ij')
    tf, xf = T.ravel(), Xg.ravel(); V = np.empty(tf.shape)
    for s in range(0, len(tf), 4000):
        V[s:s + 4000] = ((tf[s:s + 4000, None] - tz[None]) > np.abs(xf[s:s + 4000, None] - xz[None])) @ wz
    V = 0.5 * g * V.reshape(T.shape)
    xs = np.linspace(-xmax, xmax, 801); rs = rho_fun(xs); rs = rs / np.trapezoid(rs, xs); M = lambda xx: -np.trapezoid(rs[None] * np.abs(np.asarray(xx)[:, None] - xs[None]), xs, axis=1)
    Uf0 = GridField(tg, xg, V); S = (t > tmin + 1) & (t < L - 4) & (np.abs(x) < fit_x); Uev = Uf0(t[S], x[S])
    (al, be, c), *_ = np.linalg.lstsq(np.c_[t[S], np.ones(S.sum()), M(x[S])], Uev, rcond=None)
    V = V - al * T - be; Uf = GridField(tg, xg, V); dUev = GridField(tg, xg, np.gradient(V, xg, axis=1))(t, x)
    return Uf, dUev, float(c), float(al)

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

def nucleus(X, r_n=1.0):
    """Ф1: ядро — события в трубке r < r_n; заряд — их число: g = ρ̄·T/N на каждом событии ядра (Σg за единицу времени = ρ̄ — единица заряда)."""
    r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; nuc = r < r_n; T = np.ptp(t)
    g = np.where(nuc, 1.0, 0.0); g *= (len(X) / (np.pi * 4 / 3 * (r.max() ** 3) * T)) * T / max(nuc.sum(), 1)   # ρ̄ — средняя плотность мира (счёт)
    return g, nuc

def field_links(X, rho, g, alpha, links_csr=None):
    """◐ КОСТЫЛЬ (§689, ∝1/√ρ — не ковариантно), оставлен для совместимости прежних опытов; канон — count_field.
    поле заряда счётом по связям: U(x) = −α·4πc/ρ·Σ_{y ⋖ x} g(y), c = √ρ/(2π√6); X отсортирован по времени. Возвращает U на событиях."""
    ptr, lk = links(X, rho) if links_csr is None else links_csr; c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6)); s = np.zeros(len(X))
    for x in range(len(X)): s[x] = g[lk[ptr[x]:ptr[x + 1]]].sum()
    return -alpha * 4 * math.pi * c / rho * s

def count_field(X, Cb, TAU, rho, alpha, lamg=0.75, r_n=1.0):
    """ЕДИНОЕ чистое счётное поле из порядка (§724/§728, ρ-КОВАРИАНТНО ✓: U·r −0.713 ρ=1 / −0.711 ρ=2).
    Сумма пропагаторного хвоста по трубке источника r<r_n с зарядом g(y) (nucleus, единица заряда/время), интервал τ̂ ИЗ СЧЁТА (TAU):
        U(x) = −α/ρ·Σ_{y≺x} g(y)·ΛJ₁(Λτ̂)/τ̂,  Λ = lamg·ρ^{1/4}.
    Каноническое электрическое поле (замена field_links ∝1/√ρ §689). Трубковая сумма ковариантна (число событий трубки растёт с ρ
    и компенсирует вес); цепная версия (longest_chain) НЕ ковариантна в цилиндре — слои не уплотняются (§724). Нормировка −α/ρ
    (4π сокращается с пропагатором). TAU — счётный интервал (TAU_COUNT). Используется rules31.ExchangeWorld (FIELD=count)."""
    from scipy.special import j1
    g, _ = nucleus(X, r_n); r = np.linalg.norm(X[:, 1:], axis=1); nuc = np.nonzero(r < r_n)[0]; lam = lamg * rho**0.25
    tail = np.where(Cb, lam * j1(lam * TAU) / np.maximum(TAU, 1e-12), 0.0)
    return -alpha * (tail[:, nuc] * g[nuc][None, :]).sum(1) / rho
