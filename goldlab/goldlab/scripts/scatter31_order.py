"""§492: столкновение в 3+1 — одна частица рассеивается на тяжёлой неподвижной мишени; поле мишени — счёт связей её событий в прошлом конусе (закон 1/r из порядка, `coulomb31`).
Движок: оператор порядка на решётке счёта (три цепочки ядра, замкнутые в кольца; места — тройки точек осей; у всех нитей оси общий счёт — как для движения в 3+1, §365, §385):
  H = Σ_a Γ_a·(−i∂ по счёту) + β·m + U,  шаг времени: ½U · свободный шаг точно (в импульсах счёта закон E² = m² + k² у производной по счёту точный) · ½U.
Частица — пакет выше щели (проекция на положительные энергии) с импульсом p₀ вдоль x и прицельным параметром b; мишень в центре. Поле в единицах оператора:
  U(место) = ±α·ā/√(r² + a²), r — мировое расстояние места до мишени, ā — средний шаг цепочки, a — радиус трубки мишени; обрезано гладко на R_c (кольца замкнуты).
Что мерим: угол поворота среднего импульса после пролёта, θ(b), для притяжения и отталкивания.
Сверка (готовая физика, только для сравнения): (1) классическая релятивистская частица в ТОМ ЖЕ поле (то же обрезание, тот же путь), усреднённая по пакету —
по местам и импульсам с теми же ширинами; (2) формула Резерфорда для бесконечного пути: tg(θ/2) = α/(b·p·v).
Поле из счёта проверяется отдельно (FIELD=1): число связей точки с трубкой мишени на настоящем кристалле 3+1, r·n(r) против формулы (4/3)πa³·√(6ρ)/2.
Запуск: python scatter31_order.py [NX NT]   (QUICK=1 — малая решётка; FIELD=1 — только проверка поля; PAIR=1 [n] — пара целиком на решётке n³; CHECK=1 — оценка ошибок при b = 12; IDEAL=1 — места мишени и поля ровно через ā; BS=8,20 — свои b; ALPHA; NOGPU=1 — без видеокарты)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import core
from goldlab.world.threads import gammas
try:
    if os.environ.get('NOGPU'): raise ImportError
    import cupy as xp; GPU = True
except Exception:
    xp = np; GPU = False
asnp = (lambda a: xp.asnumpy(a)) if GPU else (lambda a: a)

def ring(n, r):
    x, s = core.numbers(0.0, n / (2 * r / 5 ** .5) + 4, -r, r); o = np.argsort(x); return x[o][:n]

def switch(r, Rc, w=6.0):
    """гладкое обрезание поля: 1 при r < Rc − w, 0 при r > Rc"""
    return np.where(r < Rc - w, 1.0, np.where(r > Rc, 0.0, np.cos(np.pi / 2 * (r - Rc + w) / w) ** 2))

class Lattice:
    def __init__(self, nx, ny, nz, m, rho=1.0):
        self.shape = (nx, ny, nz); self.m = m; r = core.r_for_density(rho, 4); self.xw = [ring(n, r) for n in self.shape]; self.abar = float(np.mean([(x[-1] - x[0]) / (len(x) - 1) for x in self.xw]))
        self.k = [xp.asarray(2 * np.pi * np.fft.fftfreq(n)) for n in self.shape]; kx, ky, kz = self.k[0][:, None, None], self.k[1][None, :, None], self.k[2][None, None, :]
        self.eps = xp.sqrt(kx * kx + ky * ky + kz * kz + m * m)[..., None]; self.kk = (kx[..., None], ky[..., None], kz[..., None]); self.gm = []
        for g in gammas(4): p = np.argmax(np.abs(g), 1); self.gm.append((xp.asarray(p), xp.asarray(g[np.arange(4), p])[None, None, None, :]))
        self.c = tuple(n // 2 for n in self.shape)
    def G(self, a, v): p, c = self.gm[a]; return v[..., p] * c
    def Hk(self, f): return self.G(0, f) * self.kk[0] + self.G(1, f) * self.kk[1] + self.G(2, f) * self.kk[2] + self.m * self.G(3, f)
    def free(self, psi, dt):
        f = xp.fft.fftn(psi, axes=(0, 1, 2)); f = xp.cos(self.eps * dt) * f - 1j * xp.sin(self.eps * dt) / self.eps * self.Hk(f); return xp.fft.ifftn(f, axes=(0, 1, 2))
    def packet(self, x0, b, p0, sigma, spin=0):
        """пакет выше щели: центр (x0, b, 0) от мишени в шагах счёта, импульс p0 вдоль x, |ψ|² шириной σ по каждой оси; spin = 0 — спин вверх по z, 2 — вниз (Σ_z = ½σ_z⊗1)"""
        d = [xp.asarray((np.arange(n) - c + n // 2) % n - n // 2, dtype=float) for n, c in zip(self.shape, self.c)]
        g = xp.exp(-((d[0][:, None, None] - x0) ** 2 + (d[1][None, :, None] - b) ** 2 + d[2][None, None, :] ** 2) / (4 * sigma ** 2) + 1j * p0 * d[0][:, None, None])
        psi = xp.zeros(self.shape + (4,), complex); psi[..., spin] = g; f = xp.fft.fftn(psi, axes=(0, 1, 2)); f = 0.5 * (f + self.Hk(f) / self.eps); psi = xp.fft.ifftn(f, axes=(0, 1, 2)); return psi / xp.linalg.norm(psi)
    def potential(self, alpha, a=1.0, Rc=None, ideal=False):
        """U = α·ā/√(r² + a²) по мировым местам (знак задаётся снаружи), обрезано на R_c шагов счёта; ideal — места ровно через ā (для проверки: сколько вносит неровность цепочки)"""
        X = [(np.arange(len(x)) - c) * self.abar if ideal else x - x[c] for x, c in zip(self.xw, self.c)]; r = np.sqrt(X[0][:, None, None] ** 2 + X[1][None, :, None] ** 2 + X[2][None, None, :] ** 2); Rc = (min(self.shape) // 2 - 2) if Rc is None else Rc
        return xp.asarray(alpha * self.abar / np.sqrt(r * r + a * a) * switch(r / self.abar, Rc))[..., None], Rc
    def moments(self, psi):
        """(средний импульс (3), доля отрицательных энергий, средние места (3) от мишени в шагах счёта)"""
        f = xp.fft.fftn(psi, axes=(0, 1, 2)); w = (xp.abs(f) ** 2).sum(-1); W = float(w.sum()); p = [float((w * k[..., 0]).sum()) / W for k in self.kk]
        neg = float((xp.abs(0.5 * (f - self.Hk(f) / self.eps)) ** 2).sum()) / W; rho = (xp.abs(psi) ** 2).sum(-1); R = float(rho.sum()); pos = []
        for ax, (n, c) in enumerate(zip(self.shape, self.c)):
            d = xp.asarray((np.arange(n) - c + n // 2) % n - n // 2, dtype=float); pos.append(float((rho.sum(tuple(i for i in range(3) if i != ax)) * d).sum()) / R)
        return p, neg, pos

def fly(L, U, sign, b, p0, sigma, x0, x1, dt=0.25, spin=0):
    """пролёт: пакет стартует в x0, летит, пока свободный центр не дойдёт до x1; возвращает угол поворота импульса в плоскости (x, y) и служебное"""
    v = p0 / math.sqrt(p0 * p0 + L.m * L.m); T = (x1 - x0) / v; n = int(round(T / dt)); psi = L.packet(x0, b, p0, sigma, spin); y0 = L.moments(psi)[2][1]; h = xp.exp(-0.5j * sign * U * dt)
    for _ in range(n): psi = h * L.free(h * psi, dt)
    p, neg, pos = L.moments(psi); return math.atan2(p[1], p[0]), p, neg, pos, y0

# ---------- сверка: классическая релятивистская частица в том же поле, усреднение по пакету ----------
def classical(sign, alpha, m, b, p0, sigma, x0, x1, a_c, Rc, n=20000, seed=1, dt=0.1, spread=True):
    """ансамбль: места и импульсы с ширинами пакета (σ и 1/(2σ)); поле U = sign·α/√(r² + a_c²)·S(r) в шагах счёта; возвращает угол поворота среднего импульса"""
    rng = np.random.default_rng(seed); X = np.zeros((n, 3)); P = np.zeros((n, 3)); X[:, 0] = x0; X[:, 1] = b; P[:, 0] = p0
    if spread: X += rng.normal(size=(n, 3)) * sigma; P += rng.normal(size=(n, 3)) / (2 * sigma)
    v0 = p0 / math.sqrt(p0 * p0 + m * m); T = (x1 - x0) / v0; P0 = P.copy()
    def F(X):
        r = np.linalg.norm(X, axis=1); e = 1e-4; V = lambda q: sign * alpha / np.sqrt(q * q + a_c * a_c) * switch(q, Rc); dV = (V(r + e) - V(r - e)) / (2 * e); return -dV[:, None] * X / np.maximum(r, 1e-9)[:, None]
    def rhs(X, P): return P / np.sqrt((P ** 2).sum(1) + m * m)[:, None], F(X)
    for _ in range(int(round(T / dt))):
        k1 = rhs(X, P); k2 = rhs(X + 0.5 * dt * k1[0], P + 0.5 * dt * k1[1]); k3 = rhs(X + 0.5 * dt * k2[0], P + 0.5 * dt * k2[1]); k4 = rhs(X + dt * k3[0], P + dt * k3[1])
        X = X + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); P = P + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    pm = (P - P0).mean(0) + np.array([p0, 0.0, 0.0]); return math.atan2(pm[1], pm[0])        # прирост импульса: разброс начальных импульсов выборки в ответ не входит

def rutherford(alpha, b, p0, m, X=None):
    """Резерфорд: tg(θ/2) = α/(b·p·v); при конечном пути от −X до X (первый порядок) — множитель X/√(X² + b²)"""
    v = p0 / math.sqrt(p0 * p0 + m * m); return 2 * math.atan(alpha / (b * p0 * v)) * (1.0 if X is None else X / math.sqrt(X * X + b * b))

# ---------- поле из счёта: связи точки с трубкой мишени на настоящем кристалле 3+1 ----------
def field_check(RS=(3.0, 4.5, 6.0, 8.0, 10.0, 12.0), a=1.2, rho=1.5, nf=30, log=print):
    S = max(RS) + 3.0; TL = -(max(RS) + 5.0); G = core.crystal([(TL, 0.6), (-S, S), (-S, S), (-S, S)], core.r_for_density(rho, 4)); dens = len(G) / np.prod(G.max(0) - G.min(0))
    rr = np.linalg.norm(G[:, 1:], axis=1); tube = G[rr < a]; rng = np.random.default_rng(1); formula = 4 / 3 * math.pi * a ** 3 * math.sqrt(6 * dens) / 2; out = []
    for R in RS:
        idx = np.nonzero((np.abs(G[:, 0]) < 0.3) & (np.abs(rr - R) < 0.25))[0]; Fp = G[rng.choice(idx, min(nf, len(idx)), replace=False)]; cnt = []
        for xx in Fp:
            d = xx - G; Px = G[d[:, 0] > np.linalg.norm(d[:, 1:], axis=1) + 1e-12]; dy = xx - tube; cand = tube[dy[:, 0] > np.linalg.norm(dy[:, 1:], axis=1) + 1e-12]; nl = 0
            for y in cand: e = Px - y; nl += not (e[:, 0] > np.linalg.norm(e[:, 1:], axis=1) + 1e-12).any()
            cnt.append(nl)
        rm = np.linalg.norm(Fp[:, 1:], axis=1).mean(); out.append((rm, np.mean(cnt), np.std(cnt) / math.sqrt(len(cnt)), rm * np.mean(cnt) / formula))
        log('   r = %.2f: связей с трубкой %.2f ± %.2f; r·n / формула = %.3f ± %.3f' % (rm, out[-1][1], out[-1][2], out[-1][3], rm * out[-1][2] / formula))
    return len(G), out

# ---------- пара целиком на малой решётке счёта: одна амплитуда на парах мест, обе частицы движутся (качественная картина) ----------
def pair_small(n=14, m=0.4, p0=1.2, sigma=1.6, d=4.0, b=3.0, alpha=0.8, sign=+1.0, T=8.0, dt=0.25, a=1.0, log=print):
    """две различимые частицы одной массы летят навстречу (центры (∓d, ±b/2, 0), импульсы ±p0 вдоль x); поле между ними U = sign·α·ā/√(r² + a²) по их разности мест (обрезано на n/2 − 1).
    ψ[x₁, y₁, z₁, s₁, x₂, y₂, z₂, s₂] — (4n³)² чисел. Возвращает углы поворота импульсов обеих частиц, сумму импульсов и наименьшее среднее расстояние."""
    L = Lattice(n, n, n, m); c64 = xp.complex64; f1 = L.packet(-d, +b / 2, +p0, sigma).astype(c64); f2 = L.packet(+d, -b / 2, -p0, sigma).astype(c64); psi = f1[..., None, None, None, None] * f2[None, None, None, None, ...]
    D = [np.minimum(np.arange(n), n - np.arange(n)) * L.abar for _ in range(3)]; r = np.sqrt(D[0][:, None, None] ** 2 + D[1][None, :, None] ** 2 + D[2][None, None, :] ** 2)
    V3 = sign * alpha * L.abar / np.sqrt(r * r + a * a) * switch(r / L.abar, n / 2 - 1, w=2.0); ix = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    U = xp.asarray(V3[ix[:, None, None, :, None, None], ix[None, :, None, None, :, None], ix[None, None, :, None, None, :]].astype(np.float32))[:, :, :, None, :, :, :, None]; h = xp.exp(-0.5j * U * dt).astype(c64)
    R6 = xp.asarray(r[ix[:, None, None, :, None, None], ix[None, :, None, None, :, None], ix[None, None, :, None, None, :]].astype(np.float32) / L.abar)[:, :, :, None, :, :, :, None]
    eps = L.eps[..., 0]; co, si = xp.cos(eps * dt).astype(xp.float32), (xp.sin(eps * dt) / eps).astype(xp.float32); kk = [k[..., 0].astype(xp.float32) for k in L.kk]; gp = [[int(np.argmax(np.abs(g[c]))) for c in range(4)] for g in gammas(4)]; gc = [[complex(g[c, gp[q][c]]) for c in range(4)] for q, g in enumerate(gammas(4))]
    def half(f, first):
        """свободный шаг одной из частиц в импульсах: cos(ε dt) − i·sin(ε dt)/ε·H(k)"""
        sl = (lambda c: (slice(None),) * 3 + (c,)) if first else (lambda c: (slice(None),) * 7 + (c,)); ex = (lambda q: q[:, :, :, None, None, None]) if first else (lambda q: q)
        out = xp.empty_like(f)
        for c in range(4):
            Hf = sum((gc[q][c] * ex(kk[q])) * f[sl(gp[q][c])] for q in range(3)) + (gc[3][c] * m) * f[sl(gp[3][c])]; out[sl(c)] = ex(co) * f[sl(c)] - 1j * ex(si) * Hf
        return out
    def free(psi): f = xp.fft.fftn(psi, axes=(0, 1, 2, 4, 5, 6)); f = half(f, True); f = half(f, False); return xp.fft.ifftn(f, axes=(0, 1, 2, 4, 5, 6))
    def mom(psi):
        w = (xp.abs(xp.fft.fftn(psi, axes=(0, 1, 2, 4, 5, 6))) ** 2).sum((3, 7)); W = float(w.sum()); k1 = [float((w * kk[q][:, :, :, None, None, None]).sum()) / W for q in range(3)]; k2 = [float((w * kk[q]).sum()) / W for q in range(3)]; return k1, k2
    dist = lambda psi: float(((xp.abs(psi) ** 2) * R6).sum()); k1, k2 = mom(psi); rmin = dist(psi)
    for _ in range(int(round(T / dt))): psi = h * free(h * psi); rmin = min(rmin, dist(psi))
    q1, q2 = mom(psi); return math.atan2(q1[1], q1[0]), math.atan2(-q2[1], -q2[0]), (q1[0] + q2[0], q1[1] + q2[1]), rmin, (k1[0], k2[0]), float(xp.linalg.norm(psi))

if __name__ == '__main__':
    log = lambda s: print(s, flush=True); T0 = time.time()
    if os.environ.get('FIELD') == '1':
        log('поле мишени из счёта связей (кристалл 3+1, ρ = 1.5, трубка радиуса 1.2):'); n, _ = field_check(nf=int(os.environ.get('NF', 30)), log=log); log('событий в куске %d   %.0f с' % (n, time.time() - T0)); sys.exit()
    if os.environ.get('PAIR') == '1':
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 14; log('пара целиком: решётка счёта %d³, амплитуда на парах мест — %.0f млн чисел; две частицы навстречу, прицельный параметр 3, α = 0.8' % (n, (4 * n ** 3) ** 2 / 1e6))
        for nm, sg in (('без поля', 0.0), ('одноимённые (отталкивание)', +1.0), ('разноимённые (притяжение)', -1.0)):
            t1, t2, ps, rmin, k0, nrm = pair_small(n=n, sign=sg); log('   %-28s угол поворота частицы 1: %+.4f, частицы 2: %+.4f; сумма импульсов (%+.4f, %+.4f); наименьшее среднее расстояние %.2f шага; импульсы в начале %+.3f, %+.3f; норма %.6f' % (nm + ':', t1, t2, ps[0], ps[1], rmin, k0[0], k0[1], nrm))
        log('пара: готово   %.0f с' % (time.time() - T0)); sys.exit()
    Q = os.environ.get('QUICK') == '1'; nx = int(sys.argv[1]) if len(sys.argv) > 1 else (96 if Q else 192); nt = int(sys.argv[2]) if len(sys.argv) > 2 else (64 if Q else 128)
    m, p0, alpha, sigma, a = 0.4, 0.8, float(os.environ.get('ALPHA', 0.6)), (4.0 if Q else 5.0), 1.0; L = Lattice(nx, nt, nt, m); U, Rc = L.potential(alpha, a, ideal=os.environ.get('IDEAL') == '1'); v = p0 / math.sqrt(p0 * p0 + m * m)
    fx = 0.2 if Q else 0.24; x0, x1 = (-fx * nx, fx * nx); BS = [int(v) for v in os.environ['BS'].split(',')] if 'BS' in os.environ else ([5, 7, 9] if Q else [8, 12, 16, 20, 24, 28])      # путь целиком внутри области чистого 1/r (обрезание начинается на R_c − 6)
    log('решётка счёта %d × %d × %d = %.2f млн мест, шаг цепочки ā = %.3f; частица: m = %.2f, p₀ = %.2f (v = %.3f), пакет σ = %.1f; мишень: α = %.2f, поле обрезано на %d шагах; путь от %.0f до %.0f; видеокарта %s'
        % (nx, nt, nt, nx * nt * nt / 1e6, L.abar, m, p0, v, sigma, alpha, Rc, x0, x1, GPU))
    if os.environ.get('CHECK') == '1':                                      # оценка ошибок на одном прицельном параметре: шаг времени, длина пути, выборка классики
        b = 12; mean2 = lambda sg, dt=0.25: 0.5 * (fly(L, U, sg, b, p0, sigma, x0, x1, dt=dt, spin=0)[0] + fly(L, U, sg, b, p0, sigma, x0, x1, dt=dt, spin=2)[0])
        for sg, nm in ((-1.0, 'притяжение'), (+1.0, 'отталкивание')):
            a1 = mean2(sg); a2 = mean2(sg, dt=0.125); xs = 0.2 * nx; a3 = 0.5 * (fly(L, U, sg, b, p0, sigma, -xs, xs, spin=0)[0] + fly(L, U, sg, b, p0, sigma, -xs, xs, spin=2)[0])
            cs = [classical(sg, alpha, m, b, p0, sigma, x0, x1, a / L.abar, Rc, seed=sd) for sd in (1, 2, 3)]; c3 = classical(sg, alpha, m, b, p0, sigma, -xs, xs, a / L.abar, Rc)
            log('   проверка, b = %d, %s: угол при шаге времени 0.25 и 0.125: %+.5f, %+.5f; классика при трёх выборках: %+.5f %+.5f %+.5f; путь ±%.0f вместо ±%.0f: угол %+.5f, классика %+.5f (отношение %.3f против %.3f)'
                % (b, nm, a1, a2, cs[0], cs[1], cs[2], xs, x1, a3, c3, a3 / c3, a1 / cs[0]))
        log('проверка: готово   %.0f с' % (time.time() - T0)); sys.exit()
    th0, p, neg, pos, y0 = fly(L, U, 0.0, BS[0], p0, sigma, x0, x1); log('без поля (b = %d, спин вверх): угол %.5f, импульс %.4f (задан %.2f), конец пути x = %.2f (ждём %.2f за вычетом разброса скоростей); центр заряда пакета y = %.2f в начале и %.2f в конце (сдвиг от спина); отрицательных энергий %.1e'
        % (BS[0], th0, p[0], p0, pos[0], x1, y0, pos[1], neg))
    log('   b | притяжение: спин ↑, спин ↓, среднее | классика по пакету | отношение || отталкивание: ↑, ↓, среднее | классика | отношение || Резерфорд для этого пути (одна траектория: притяж., отталк.) | |притяж.|/|отталк.|: счёт, классика | разность спинов')
    for b in BS:
        tt = time.time(); row = []
        for sign in (-1.0, +1.0):
            tu = fly(L, U, sign, b, p0, sigma, x0, x1, spin=0)[0]; td = fly(L, U, sign, b, p0, sigma, x0, x1, spin=2)[0]
            cl = classical(sign, alpha, m, b, p0, sigma, x0, x1, a / L.abar, Rc); c0 = classical(sign, alpha, m, b, p0, sigma, x0, x1, a / L.abar, Rc, n=1, spread=False); row.append((tu, td, 0.5 * (tu + td), cl, c0))
        (au, ad, am, ac, a0), (ru, rd, rm, rc, r0) = row; Rf = rutherford(alpha, b, p0, m, x1)
        log('   %2d | %+.4f %+.4f %+.4f | %+.4f | %.3f || %+.4f %+.4f %+.4f | %+.4f | %.3f || ±%.4f (%+.4f, %+.4f) | %.3f, %.3f | %+.4f   %.0f с'
            % (b, au, ad, am, ac, am / ac, ru, rd, rm, rc, rm / rc, Rf, a0, r0, abs(am / rm), abs(ac / rc), 0.5 * (au - ad), time.time() - tt))
    log('рассеяние: готово   %.0f с' % (time.time() - T0))
