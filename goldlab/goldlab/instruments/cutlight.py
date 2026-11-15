"""ПУТЬ В КОНУСЕ ПО ЛЮБОМУ СРЕЗУ (журнал track31-doc §531): время света между местами — по световой геодезической самого среза, без разложения на время и пространство.
Срез задаётся гладко (метрика g(x) — функция места; у вложения — g = D·η·Dᵀ из касательных), символы Кристоффеля — разностями метрики, геодезическая — DOP853,
задача двух точек — по направлению вылета и параметру (3 неизвестных, 3 уравнения: место прихода = место j). i ≺ j ⟺ t_j − t_i > время прихода.
Сверка: у неподвижного среза совпадает с точным Optic (world.bent) до 10⁻⁸; при ε = 0 у меняющегося среза — тоже. Пара — секунды: годится как прибор для выбранных пар
(меняющийся срез), а не для постройки целого мира (там — Optic у неподвижного, правило ядра у конформно плоского)."""
import math, numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

class SmoothStatic:
    """неподвижный срез винтом, гладко: A(r), B(r) — сплайны таблицы среза, f = 1 − ω²A², h = 1 + A′² + B′² — из тех же сплайнов (согласованы со вложением)."""
    def __init__(s, tab, omega): r = np.asarray(tab['r']); s.w = omega; s.A = CubicSpline(r, tab['A']); s.B = CubicSpline(r, tab['B'])
    def fh(s, r): A = s.A(r); return 1 - s.w ** 2 * A * A, 1 + s.A(r, 1) ** 2 + s.B(r, 1) ** 2
    def metric(s, x):
        X = x[1:]; r = max(np.linalg.norm(X), 1e-9); n = X / r; f, h = s.fh(r); g = np.zeros((4, 4)); g[0, 0] = f; g[1:, 1:] = -(np.eye(3) + (h - 1) * np.outer(n, n)); return g

class GrowingMass:
    """меняющийся срез: внешность массы M(t) = M₀(1 + εt), вложенная тем же винтом x′ + iy′ = A(r, t)e^{iωt}, z′ = B(r, t) (A = √(2M/r)/ω, B′ — из h = 1/(1 − 2M/r)).
    Индуцированная метрика недиагональна: g_tt = 1 − A_t² − ω²A² − B_t², g_ti = −(A_tA_r + B_tB_r)n_i, g_ij = −δ_ij − (A_r² + B_r²)n_in_j. Срез — условие (не решение Эйнштейна)."""
    def __init__(s, M0, eps, omega, rin=2.5): s.M0, s.eps, s.w, s.rin = M0, eps, omega, rin; s.xs, s.ws = np.polynomial.legendre.leggauss(80)
    def M(s, t): return s.M0 * (1 + s.eps * t)
    def _Br(s, rr, MM): AA = np.sqrt(2 * MM / rr) / s.w; return np.sqrt(np.maximum(2 * MM / (rr - 2 * MM) - (AA / (2 * rr)) ** 2, 0))
    def metric(s, x):
        t = x[0]; X = x[1:]; r = np.linalg.norm(X); n = X / r; M = s.M(t); A = math.sqrt(2 * M / r) / s.w; Ar = -A / (2 * r); At = A / (2 * M) * s.M0 * s.eps
        xq = 0.5 * (r - s.rin) * s.xs + 0.5 * (r + s.rin); dM = 1e-6; Bt = 0.5 * (r - s.rin) * (s.ws * (s._Br(xq, M + dM) - s._Br(xq, M - dM)) / (2 * dM)).sum() * s.M0 * s.eps
        Br = float(s._Br(np.array([r]), M)[0]); g = np.zeros((4, 4))
        g[0, 0] = 1 - (At * At + A * A * s.w * s.w) - Bt * Bt; g[0, 1:] = g[1:, 0] = -(At * Ar + Bt * Br) * n; g[1:, 1:] = -(np.eye(3) + (Ar * Ar + Br * Br) * np.outer(n, n)); return g

class GW:
    """слабая гравитационная волна «+» вдоль z (вакуум Эйнштейна в первом порядке): ds² = dt² − (1 + h cos ω(t − z))dx² − (1 − h cos ω(t − z))dy² − dz². Метрикой, а не вложением:
    сверка решателя на меняющемся срезе с известным ответом — время по плечу x: L + (h/2ω)[sin ω(t₀ + L) − sin ωt₀] + O(h²)."""
    def __init__(s, h, w): s.h, s.w = h, w
    def metric(s, x): c = s.h * math.cos(s.w * (x[0] - x[3])); return np.diag([1.0, -(1 + c), -(1 - c), -1.0])

class GeoLight:
    def __init__(s, cut, e=1e-5): s.c = cut; s.e = e
    def gamma(s, x):
        e = s.e; gi = np.linalg.inv(s.c.metric(x)); dg = np.zeros((4, 4, 4))
        for c in range(4):
            dx = np.zeros(4); dx[c] = e; dg[c] = (s.c.metric(x + dx) - s.c.metric(x - dx)) / (2 * e)
        return 0.5 * (np.einsum('ad,bdc->abc', gi, dg) + np.einsum('ad,cdb->abc', gi, dg) - np.einsum('ad,dbc->abc', gi, dg))
    def rhs(s, l, y): G = s.gamma(y[:4]); u = y[4:]; return np.r_[u, -np.einsum('abc,b,c->a', G, u, u)]
    def ndir(s, x, n3):
        g = s.c.metric(x); a = g[0, 0]; b = 2 * g[0, 1:] @ n3; c = n3 @ g[1:, 1:] @ n3; disc = b * b - 4 * a * c; return np.r_[1.0, max((-b + sg * math.sqrt(disc)) / (2 * c) for sg in (1, -1)) * n3]
    def shoot(s, xi, z):
        th, ph, lam = z; n3 = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
        return solve_ivp(s.rhs, (0, lam), np.r_[xi, s.ndir(xi, n3)], method='DOP853', rtol=1e-10, atol=1e-11).y[:4, -1]
    def time(s, xi, xj3):
        """время света от места-события xi = (t, x, y, z) до места xj3 по срезу; (время, промах по месту)."""
        xi, xj3 = np.asarray(xi, float), np.asarray(xj3, float); d = xj3 - xi[1:]; L = np.linalg.norm(d); z0 = np.array([math.acos(d[2] / L), math.atan2(d[1], d[0]), L])
        r = least_squares(lambda z: s.shoot(xi, z)[1:] - xj3, z0, xtol=1e-13, ftol=1e-13, gtol=1e-13, diff_step=1e-7); return s.shoot(xi, r.x)[0] - xi[0], float(np.abs(r.fun).max())
