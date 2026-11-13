"""§491 (было §462, §469): рождение пар из моря в 3+1 на операторе порядка — почему на срезе «нить = равные прочие координаты» закон Швингера не выходит ни при каком размере
и что выходит, когда счёт у нитей общий (решётка счёта, как для движения в 3+1, §365, §385).
Оператор — H = Σ_a Γ_a ⊗ iD_a + β·m (world.threads): D_a — производная по счёту вдоль нити. Вакуум — море. Поле вдоль x.

ЧАСТЬ 1, «срез»: события t = 0 мира 3+1 (тень в шаре, world.core.crystal), нити — точки с равными прочими координатами (world.threads.order_op как есть).
  Счёт у каждой нити свой, поэтому производные по разным осям не переставляются: ‖D_xD_y − D_yD_x‖/‖D_xD_y‖ ≈ 1.7. Из-за этого у щели в 4–12 раз больше состояний,
  чем у свободной частицы, и это число на событие не зависит от размера среза — свойство среза, а не края. Размер 3·10⁴ событий — разреженно, окна по энергии рядом Чебышёва.
ЧАСТЬ 2, «решётка»: решётка счёта — три цепочки ядра (тень каждой оси в окне), места — тройки точек осей, у всех нитей одной оси счёт общий; нити замкнуты в кольца,
  поле — поток через кольца оси x (перепада потенциала нет, §469). Мера без перескока через край зоны — как в 1+1 (§490): у моря нет «дна» (заняты энергии в (−ε_дна, 0),
  ε_дна = π − ΔK − запас), пары — заселённость окна (0, ε_окна) по энергии в базисе конечного потока, после плавного выключения поля (в 3+1 поляризация моря на плато
  не постоянна — её не считаем); скорость — разность счётов двух импульсов с разным плато на разность длин плато. Счёт — следом по случайным векторам (ранг мал, шум мал).
  Сверка — Швингер 3+1: пар на место и единицу времени E²/(4π³)·e^{−πm²/E} (счётные единицы: шаг счёта = 1, скорость света = 1).
Запуск: python pairs31_schw.py срез [полуребро …]  |  python pairs31_schw.py срез-пары  |  python pairs31_schw.py решётка NX NT МАССА E1,E2,…   (NR — число случайных векторов; DEEP=1 GAP=щель — масса только на глубоких местах; NOGPU=1 — без видеокарты)."""
import os, sys, math, time, numpy as np
from scipy.special import jv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import core
from goldlab.world.threads import gammas, order_op
try:
    if os.environ.get('NOGPU'): raise ImportError
    import cupy as xp; GPU = True
except Exception:
    xp = np; GPU = False
DT, MARG = 0.25, 0.25

# ---------- ряд Чебышёва: e^{−iHt}·v и окно по энергии; mul(v) — умножение на H, R — оценка наибольшего |E| ----------
def cheb(mul, R, c, v):
    t0 = v; t1 = mul(v) / R; out = c[0] * t0 + c[1] * t1
    for n in range(2, len(c)): t0, t1 = t1, 2 * mul(t1) / R - t0; out = out + c[n] * t1
    return out
def c_exp(R, t, tol=1e-11):
    z = R * t; n = max(8, int(abs(z) + 12 + 6 * abs(z) ** (1 / 3))); c = np.array([(2 - (k == 0)) * (-1j) ** k * jv(k, z) for k in range(n)]); return c[:max(2, np.nonzero(np.abs(c) > tol)[0].max() + 1)]
def c_win(R, a, b, deg):
    """индикатор a < E < b со сглаживанием Джексона (без колебаний Гиббса); ширина края ≈ πR/deg"""
    ta, tb = math.acos(max(-1, min(1, b / R))), math.acos(max(-1, min(1, a / R))); n = np.arange(1, deg + 1); c = np.concatenate([[(tb - ta) / math.pi], 2 * (np.sin(n * tb) - np.sin(n * ta)) / (n * math.pi)])
    N = deg + 1; k = np.arange(N); return c * ((N - k + 1) * np.cos(math.pi * k / (N + 1)) + np.sin(math.pi * k / (N + 1)) / math.tan(math.pi / (N + 1))) / (N + 1)

# ---------- часть 1: срез с нитями «равные прочие координаты» ----------
def literal(C, m=0.3, nr=6, deg=2400, log=print):
    r = core.r_for_density(1.0, 4); X = core.crystal([(-1e-9, 1e-9)] + [(-C, C)] * 3, r)[:, 1:]; N = len(X); H = order_op(X, [0, 1, 2], np.full(N, m)).astype(np.complex128)
    if GPU: import cupyx.scipy.sparse as csp; H = csp.csr_matrix(H)
    mul = lambda v: H @ v; rng = np.random.default_rng(3); v = xp.asarray(rng.normal(size=4 * N) + 0j)
    for _ in range(300): v = mul(mul(v)); v /= xp.linalg.norm(v)
    R = 1.04 * float(xp.linalg.norm(mul(v))); xi = xp.asarray(np.exp(2j * np.pi * rng.random((4 * N, nr)))); inner = xp.asarray(np.repeat((np.abs(X) < C - 3.0).all(1), 4).astype(float))[:, None]; rows = []
    for lo, hi in ((0.31, 0.5), (0.5, 0.75), (0.75, 1.0)):
        p = xp.abs(cheb(mul, R, c_win(R, lo, hi, deg), xi)) ** 2; free = 2 * (4 * math.pi / 3) * ((hi * hi - m * m) ** 1.5 - (lo * lo - m * m) ** 1.5) / (2 * math.pi) ** 3
        rows.append((float(p.sum()) / nr / N, float((p * inner).sum()) / nr / max(1.0, float(inner.sum()) / 4), free))
    Dx = order_op(X, [0], None); Dy = order_op(X, [1], None); u = rng.normal(size=Dx.shape[0]) + 0j; a = Dx @ (Dy @ u); b = Dy @ (Dx @ u); com = float(np.linalg.norm(a + b) / np.linalg.norm(a))   # Γ_xΓ_y = −Γ_yΓ_x ⇒ сумма = Γ_xΓ_y⊗[D_x, D_y]
    log('срез ±%.1f: событий %d, наибольшее |E| %.2f (у переставляющихся производных π√3 = 5.44); состояний на событие в полосах энергии (0.31–0.5 | 0.5–0.75 | 0.75–1): весь срез %s; вдали от края %s; свободная частица %s; ‖[D_x, D_y]‖/‖D_xD_y‖ = %.2f'
        % (C, N, R / 1.04, ' '.join('%.4f' % x[0] for x in rows), ' '.join('%.4f' % x[1] for x in rows), ' '.join('%.4f' % x[2] for x in rows), com))
    return N, rows, com

def literal_pairs(Cx, Cp, m, fields, nr=8, DK=1.0, deg=300, log=print):
    """пары на срезе с нитями «равные прочие координаты»: потенциал E·x (мировая координата), море без дна, заселённость окна (0, 1.8) в базисе текущего поля на плато;
    скорость на событие — по всему срезу и в середине (|x| < Cx/3, |y|, |z| < Cp/2)."""
    r = core.r_for_density(1.0, 4); X = core.crystal([(-1e-9, 1e-9), (-Cx, Cx), (-Cp, Cp), (-Cp, Cp)], r)[:, 1:]; N = len(X); H = order_op(X, [0, 1, 2], np.full(N, m)).astype(np.complex128)
    if GPU: import cupyx.scipy.sparse as csp; H = csp.csr_matrix(H)
    mul = lambda v: H @ v; rng = np.random.default_rng(5); v = xp.asarray(rng.normal(size=4 * N) + 0j)
    for _ in range(300): v = mul(mul(v)); v /= xp.linalg.norm(v)
    R = 1.04 * float(xp.linalg.norm(mul(v))); xw = xp.asarray(np.repeat(X[:, 0], 4)); mid = (np.abs(X[:, 0]) < Cx / 3) & (np.abs(X[:, 1]) < Cp / 2) & (np.abs(X[:, 2]) < Cp / 2)
    midm = xp.asarray(np.repeat(mid, 4).astype(float))[:, None]; sea = cheb(mul, R, c_win(R, -1.7, 0.0, deg), xp.asarray(np.exp(2j * np.pi * rng.random((4 * N, nr))))); ce = c_exp(R, DT); cw = c_win(R, 0.0, 1.8, deg); out = []
    for Ef in fields:
        Rr = int(round(0.5 * DK / Ef / DT)); T = int(round(DK / Ef / DT)); Et = np.concatenate([np.sin(np.pi / 2 * (np.arange(Rr) + 0.5) / Rr) ** 2, np.ones(T)]) * Ef; chi = sea; tab = []
        for i, E_ in enumerate(Et):
            k = xp.exp(-0.5j * E_ * DT * xw)[:, None]; chi = k * cheb(mul, R, ce, k * chi)
            if i >= Rr - 1 and (i - Rr + 1) % max(1, T // 6) == 0: p = xp.abs(cheb(mul, R, cw, chi)) ** 2; tab.append(((i + 1 - Rr) * DT, float(p.sum()) / nr, float((p * midm).sum()) / nr))
        tab = np.array(tab); h = len(tab) // 2; ga = np.polyfit(tab[h:, 0], tab[h:, 1], 1)[0] / N; gm = np.polyfit(tab[h:, 0], tab[h:, 2], 1)[0] / mid.sum(); out.append((Ef, ga, gm))
        log('срез |x| ≤ %.0f, |y|, |z| ≤ %.0f (%d событий, в середине %d), m = %.2f, E = %.2f: пар в начале и конце плато %.1f → %.1f (в середине %.2f → %.2f); скорость на событие: весь срез %.2e, середина %.2e; Швингер на событие %.2e'
            % (Cx, Cp, N, mid.sum(), m, Ef, tab[0, 1], tab[-1, 1], tab[0, 2], tab[-1, 2], ga, gm, schwinger(Ef, m) * 8 * Cx * Cp * Cp / N))
    return out

# ---------- часть 2: решётка счёта ----------
def ring(n, r):
    x, s = core.numbers(0.0, n / (2 * r / 5 ** .5) + 4, -r, r); o = np.argsort(x); return x[o][:n], s[o][:n]
class Lattice:
    """кольца nx × ny × nz событий; H(Φ) = Σ Γ_a·k_a + β·m, k_x сдвинут потоком Φ (производная по счёту на замкнутой нити)"""
    def __init__(self, nx, ny, nz, mass, kind='все', rho=1.0):
        self.shape = (nx, ny, nz); self.N = nx * ny * nz; r = core.r_for_density(rho, 4); ax = [ring(n, r) for n in (nx, ny, nz)]
        s2 = ax[0][1][:, None, None] ** 2 + ax[1][1][None, :, None] ** 2 + ax[2][1][None, None, :] ** 2; self.deep = s2 <= (r / core.TAU) ** 2
        m = np.full(self.shape, float(mass)) if kind == 'все' else np.where(self.deep, float(mass), 0.0); self.mmax = float(np.abs(m).max())
        self.k = [xp.asarray(2 * np.pi * np.fft.fftfreq(n)) for n in (nx, ny, nz)]; self.R = math.pi * math.sqrt(3) + self.mmax + 1e-6; self.m3 = xp.asarray(m)[..., None]
        G = gammas(4); self.gp = [[int(np.argmax(np.abs(g[c]))) for c in range(4)] for g in G]; self.gc = [[complex(g[c, self.gp[a][c]]) for c in range(4)] for a, g in enumerate(G)]   # Γ — по одному числу в строке
    def mul(self, v, phi=0.0):
        """H(Φ)·v; v — массив (nx, ny, nz, 4, векторы)"""
        f = xp.fft.fftn(v, axes=(0, 1, 2)); kx = ((self.k[0] + phi / self.shape[0] + np.pi) % (2 * np.pi) - np.pi)[:, None, None, None]; ky = self.k[1][None, :, None, None]; kz = self.k[2][None, None, :, None]; g = xp.empty_like(f)
        for c in range(4): g[:, :, :, c, :] = (self.gc[0][c] * kx) * f[:, :, :, self.gp[0][c], :] + (self.gc[1][c] * ky) * f[:, :, :, self.gp[1][c], :] + (self.gc[2][c] * kz) * f[:, :, :, self.gp[2][c], :]
        out = xp.fft.ifftn(g, axes=(0, 1, 2))
        for c in range(4): out[:, :, :, c, :] += (self.gc[3][c] * self.m3) * v[:, :, :, self.gp[3][c], :]
        return out
    def step(self, v, phi): return cheb(lambda u: self.mul(u, phi), self.R, c_exp(self.R, DT), v)
    def window(self, v, a, b, phi=0.0, deg=600): return cheb(lambda u: self.mul(u, phi), self.R, c_win(self.R, a, b, deg), v)

def pulse_pairs(L, Ef, sea, gap, dkr=0.3, p1=0.2, p2=0.6):
    """два импульса (включение, плато p1 или p2 в единицах сдвига импульса, выключение); пары после выключения в окне (0, ε_окна); возвращает (n1, n2, скорость на место)"""
    DK = 2 * dkr + p2; ew = gap + DK + MARG; nx = L.shape[0]; R = max(4, int(round(2 * dkr / Ef / DT))); up = np.sin(np.pi / 2 * (np.arange(R) + 0.5) / R) ** 2 * Ef
    T1, T2 = int(round(p1 / Ef / DT)), int(round(p2 / Ef / DT)); chi = sea; Phi = 0.0; res = []; nr = sea.shape[-1]
    for E_ in up: chi = L.step(chi, Phi + E_ * DT * nx / 2); Phi += E_ * DT * nx
    for i in range(T2 + 1):
        if i in (T1, T2):
            q, ph = chi, Phi
            for E_ in up[::-1]: q = L.step(q, ph + E_ * DT * nx / 2); ph += E_ * DT * nx
            res.append(float((xp.abs(L.window(q, 0.0, ew, ph)) ** 2).sum()) / nr)
        if i < T2: chi = L.step(chi, Phi + Ef * DT * nx / 2); Phi += Ef * DT * nx
    return res[0], res[1], (res[1] - res[0]) / ((T2 - T1) * DT * L.N)

def schwinger(E, m): return E * E / (4 * math.pi ** 3) * math.exp(-math.pi * m * m / E)
def grid_factor(nt, E):
    """во сколько раз сумма по поперечным импульсам сетки nt × nt больше интеграла (при грубой сетке работает одна мода k⊥ = 0)"""
    k = 2 * np.pi * np.fft.fftfreq(nt); return 4 * math.pi ** 2 / (nt * nt * E) * float(np.exp(-math.pi * (k[:, None] ** 2 + k[None, :] ** 2) / E).sum())

def lattice_run(nx, nt, m, fields, nr=8, kind='все', gap=None, seed=5, log=print, **kw):
    L = Lattice(nx, nt, nt, m, kind); gap = m if gap is None else gap; DK = 2 * kw.get('dkr', 0.3) + kw.get('p2', 0.6); rng = np.random.default_rng(seed)
    sea = L.window(xp.asarray(np.exp(2j * np.pi * rng.random(L.shape + (4, nr)))), -(math.pi - DK - MARG), 0.0); rows = []
    log('решётка счёта %d × %d × %d = %d мест, масса %.2f (%s), щель %.3f; случайных векторов %d; в море без дна %.0f состояний из %d' % (nx, nt, nt, L.N, m, kind, gap, nr, float((xp.abs(sea) ** 2).sum()) / nr, 2 * L.N))
    for Ef in fields:
        T0 = time.time(); n1, n2, g = pulse_pairs(L, Ef, sea, gap, **kw); rows.append((Ef, n1, n2, g, g / schwinger(Ef, gap)))
        log('   E = %.4f: пар после короткого и длинного импульса %.3f, %.3f; скорость на место %.3e, Швингер E²/(4π³)·e^{−πm²/E} = %.3e, отношение %.3f (сумма по сетке вместо интеграла: ×%.3f)   %.0f с' % (Ef, n1, n2, g, schwinger(Ef, gap), rows[-1][4], grid_factor(nt, Ef), time.time() - T0))
    ok = [r_ for r_ in rows if r_[3] > 0]; sl = np.polyfit([1 / r_[0] for r_ in ok], np.log([r_[3] / r_[0] ** 2 for r_ in ok]), 1)[0] if len(ok) > 1 else float('nan')
    log('   наклон ln(Γ/E²) по 1/E: %.4f; −π·щель² = %.4f; отношение %.3f' % (sl, -math.pi * gap * gap, sl / (-math.pi * gap * gap))); return rows, sl / (-math.pi * gap * gap)

if __name__ == '__main__':
    log = lambda s: print(s, flush=True); mode = sys.argv[1] if len(sys.argv) > 1 else 'решётка'
    if mode == 'срез':
        for C in [float(v) for v in sys.argv[2:]] or [4.5, 7.0, 10.0, 14.0]: literal(C, log=log)
    elif mode == 'срез-пары':
        for Cx, Cp in ((14, 9), (20, 12)): literal_pairs(Cx, Cp, 0.3, [0.03, 0.1, 0.2], log=log)
    else:
        nx = int(sys.argv[2]) if len(sys.argv) > 2 else 64; nt = int(sys.argv[3]) if len(sys.argv) > 3 else 48; m = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
        fields = [float(v) for v in sys.argv[5].split(',')] if len(sys.argv) > 5 else [math.pi * m * m / a for a in (5.0, 4.0, 3.0, 2.2, 1.5)]
        kind = 'глубокие' if os.environ.get('DEEP') == '1' else 'все'; gap = float(os.environ['GAP']) if 'GAP' in os.environ else None      # DEEP=1 — масса только на глубоких местах (щель задать GAP)
        if len(sys.argv) <= 5 and gap is not None: fields = [math.pi * gap * gap / a for a in (5.0, 4.0, 3.0, 2.2, 1.5)]
        lattice_run(nx, nt, m, fields, nr=int(os.environ.get('NR', 8)), kind=kind, gap=gap, log=log)
