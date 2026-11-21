"""ЭТАЛОНЫ — непрерывные формулы известной физики, только для сверки (в счёт опыта не входят)."""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.linalg import eigh

def kg_levels_linear(F, m=1.0, parity='odd', Emax=2.6, n=1500):
    """Уровни КГ для U = F|x| (spectro1d.py). Линейный векторный потенциал не запирает навсегда (парадокс Клейна):
    уровни — квазисвязанные, стрельба до середины «щели Клейна» между точками поворота (E − m)/F и (E + m)/F."""
    def tail(E):
        x1, x2 = (E - m) / F, (E + m) / F; xm = min(0.5 * (x1 + x2), x1 + 7)
        y0 = [0.0, 1.0] if parity == 'odd' else [1.0, 0.0]
        sol = solve_ivp(lambda s, y: [y[1], (m * m - (E - F * s) ** 2) * y[0]], (0, xm), y0, rtol=1e-10, atol=1e-12)
        return sol.y[0, -1]
    Es = np.linspace(m + 1e-4, Emax, n); v = [tail(e) for e in Es]
    return [float(brentq(tail, Es[i], Es[i + 1])) for i in range(len(Es) - 1) if np.sign(v[i]) != np.sign(v[i + 1])]

def pair_on_string(g, m, n=6, N=2048, box=400.0, m2=None):
    """две частицы масс m и m2 (по умолчанию равных) на нити σ|r| в непрерывном пространстве, H = √(p² + m²) + √(p² + m2²) + σ|r|, σ = g/2.
    Уровни по очереди: чётный, нечётный, … (начальное состояние без сдвига будит только чётные)."""
    r = (np.arange(N) - N // 2) * box / N; k = 2 * np.pi * np.fft.fftfreq(N, box / N); F = np.fft.fft(np.eye(N), axis=0)
    m2 = m if m2 is None else m2
    H = np.fft.ifft((np.sqrt(k ** 2 + m * m) + np.sqrt(k ** 2 + m2 * m2))[:, None] * F, axis=0).real + np.diag(0.5 * g * np.abs(r)); return np.linalg.eigvalsh((H + H.T) / 2)[:n]

def one_on_string(g, m, n=3, N=2048, box=400.0):
    """одна частица массы m у неподвижного заряда на нити σ|x|, H = √(p² + m²) + σ|x|, σ = g/2 (непрерывно, только сверка)."""
    r = (np.arange(N) - N // 2) * box / N; k = 2 * np.pi * np.fft.fftfreq(N, box / N); F = np.fft.fft(np.eye(N), axis=0)
    H = np.fft.ifft(np.sqrt(k ** 2 + m * m)[:, None] * F, axis=0).real + np.diag(0.5 * g * np.abs(r)); return np.linalg.eigvalsh((H + H.T) / 2)[:n]

from goldlab.physics.sm_running import lg, T, err, Y, Yx, vMZ, mMZ   # опытная таблица юкав — в physics/sm_running (одно место)


# ---------- эталоны на 3D-сетке Фурье (бывшие функции сценария slice3; ими пользуются slice4, count3d, spin31) ----------
def salpeter_s(m, alpha, lam, L=80.0, N=4096, k=3):
    """эталон: √(p² + m²) − α(1 − e^{−Λr})/r, s-волны = нечётные решения на прямой (мост 3D s ↔ 1D)."""
    x = (np.arange(N) - N // 2 + 0.5) * (L / N); p = 2 * np.pi * np.fft.fftfreq(N, L / N); E = np.sqrt(p * p + m * m)
    T = np.fft.ifft(E[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0).real; r = np.abs(x)
    U = -alpha * (1 - np.exp(-lam * r)) / r if lam < 1e8 else -alpha / r
    H = 0.5 * (T + T.T) + np.diag(U); P = np.eye(N)[::-1]; Ho = 0.5 * (H - H @ P)      # нечётная часть: (1 − отражение)/2
    e, V = np.linalg.eigh(H); odd = [i for i in range(N) if np.dot(V[:, i], V[::-1, i]) < -0.5]
    return e[odd][:k]

def salpeter_3d(m, alpha, lam, Rw, wall, Lb=26.0, Ng=64, k=8):
    """эталон в 3D: √(p² + m²) − α(1 − e^{−Λr})/r + та же стенка при r > Rw (решётка Фурье, Ланцош): 1s, 2s, 2p сразу."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    x = (np.arange(Ng) - Ng / 2) * (Lb / Ng); Xg = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1); r = np.linalg.norm(Xg, axis=-1)
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng); P2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; Ek = np.sqrt(P2 + m * m)
    U = -alpha * (1 - np.exp(-lam * r)) / np.maximum(r, 1e-9); U[r < 1e-9] = -alpha * lam; U = U + np.where(r > Rw, wall, 0.0)
    mv = lambda v: (np.fft.ifftn(Ek * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + U * v.reshape(Ng, Ng, Ng)).ravel()
    e, V = eigsh(LinearOperator((Ng ** 3, Ng ** 3), matvec=mv, dtype=float), k=k, which='SA'); o = np.argsort(e); return e[o], V[:, o], r.ravel()

def grid_levels(Ekin, U, Lb=26.0, Ng=64, k=8):
    """общий эталон на 3D-сетке: кинетика Ekin(p²) (функция), потенциал U (массив Ng³)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng); P2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; Ek = Ekin(P2)
    mv = lambda v: (np.fft.ifftn(Ek * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + U * v.reshape(Ng, Ng, Ng)).ravel()
    e, V = eigsh(LinearOperator((Ng ** 3, Ng ** 3), matvec=mv, dtype=float), k=k, which='SA'); o = np.argsort(e); return e[o], V[:, o]

def grid_xyz(Lb=26.0, Ng=64):
    x = (np.arange(Ng) - Ng / 2) * (Lb / Ng); return np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)

def eri_grid(Vo, alpha, lam, Lb=26.0, Ng=64):
    """(ij|kl) для орбиталей на сетке (столбцы Vo, Σv² = 1) с ядром α(1 − e^{−Λr})/r — свёртка на удвоенной сетке (без периодических зеркал)."""
    nb = Vo.shape[1]; dx = Lb / Ng; dV = dx ** 3; M = 2 * Ng
    q = (np.arange(M) - M // 2) * dx; q = np.fft.ifftshift(q); Rr = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None, :] ** 2)
    K = np.where(Rr > 0, alpha * (1 - np.exp(-lam * Rr)) / np.maximum(Rr, 1e-12), alpha * lam); Kf = np.fft.rfftn(K)
    pairs = [(i, j) for i in range(nb) for j in range(i, nb)]; rho = {}; phi = {}
    for i, j in pairs:
        r_ = (Vo[:, i] * Vo[:, j]).reshape(Ng, Ng, Ng); rho[(i, j)] = r_
        pad = np.zeros((M, M, M)); pad[:Ng, :Ng, :Ng] = r_; phi[(i, j)] = np.fft.irfftn(np.fft.rfftn(pad) * Kf, s=(M, M, M), axes=(0, 1, 2))[:Ng, :Ng, :Ng]
    eri = np.zeros((nb, nb, nb, nb))
    for a in pairs:
        for b in pairs:
            v = np.sum(rho[a] * phi[b])
            for (i, j) in {a, a[::-1]}:
                for (k, l) in {b, b[::-1]}: eri[i, j, k, l] = v
    return eri

def eri_band(Vo, alpha, Kres, Lb=26.0, Ng=64):
    """(ij|kl) с кулоновским ядром в ПОЛОСЕ |p|≤Kres (2/π·Si(Kres·r)/r) — согласовано с резольвентой K⁻² среза (шар Неймана).
    Единый e–e эталон для атома/молекул на срезе (§662–663, тот же что slice4); свёртка на удвоенной сетке (без периодических зеркал)."""
    from scipy.special import sici
    nb = Vo.shape[1]; dx = Lb / Ng; M = 2 * Ng
    q = np.fft.ifftshift((np.arange(M) - M // 2) * dx); Rr = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None, :] ** 2)
    K = np.where(Rr > 0, alpha * 2 / math.pi * sici(Kres * np.maximum(Rr, 1e-12))[0] / np.maximum(Rr, 1e-12), alpha * 2 * Kres / math.pi); Kf = np.fft.rfftn(K)
    pairs = [(i, j) for i in range(nb) for j in range(i, nb)]; rho = {}; phi = {}
    for i, j in pairs:
        r_ = (Vo[:, i] * Vo[:, j]).reshape(Ng, Ng, Ng); rho[(i, j)] = r_
        pad = np.zeros((M, M, M)); pad[:Ng, :Ng, :Ng] = r_; phi[(i, j)] = np.fft.irfftn(np.fft.rfftn(pad) * Kf, s=(M, M, M), axes=(0, 1, 2))[:Ng, :Ng, :Ng]
    eri = np.zeros((nb, nb, nb, nb))
    for a in pairs:
        for b in pairs:
            v = np.sum(rho[a] * phi[b])
            for (i, j) in {a, a[::-1]}:
                for (k, l) in {b, b[::-1]}: eri[i, j, k, l] = v
    return eri

# ---------- эталоны 1+1: пара без пар (Солпитер), Швингер на световом фронте, мезоны т’Хоофта (бывшие salpeter_ref, schwinger_lf, thooft_ref) ----------
def salpeter_levels(F, ms, N=2048, Lb=120.0, k=3):
    """две (или одна) частицы √(p² + m²) с мгновенным линейным потенциалом F|x| — уровни."""
    x = (np.arange(N) - N // 2) * (Lb / N); p = 2 * np.pi * np.fft.fftfreq(N, Lb / N)
    T = sum(np.sqrt(p * p + m * m) for m in ms); Tm = np.fft.ifft(T[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0).real
    return np.linalg.eigvalsh(0.5 * (Tm + Tm.T) + np.diag(F * np.abs(x)))[:k]
def schwinger_beta(m):
    if m == 0: return 0.0
    f = lambda b: np.pi * b / np.tan(np.pi * b) - (1 - m * m)
    return brentq(f, 1e-9, 0.999999)
def schwinger_lf(m, nb=14, nq=400, annihilation=True):
    b = schwinger_beta(m); th = (np.arange(nq) + 0.5) * np.pi / (2 * nq); xq = np.sin(th) ** 2; wq = np.sin(2 * th) * np.pi / (2 * nq)   # x = sin²θ — сгущение у концов
    P = np.array([np.polynomial.legendre.Legendre.basis(k)(2 * xq - 1) for k in range(nb)]) * (xq * (1 - xq)) ** b      # nb × nq
    S = (P * wq) @ P.T; W = 1 / xq + 1 / (1 - xq)
    H = m * m * (P * wq * W) @ P.T
    X, Y = np.meshgrid(xq, xq, indexing='ij'); D = X - Y; np.fill_diagonal(D, 1.0)
    for k in range(nb):
        dk = (P[k][:, None] - P[k][None, :]) / D
        for n_ in range(k, nb):
            dn = (P[n_][:, None] - P[n_][None, :]) / D
            val = 0.5 * np.einsum('i,ij,j->', wq, dk * dn * (1 - np.eye(nq)), wq); H[k, n_] += val
            if n_ != k: H[n_, k] += val
    if annihilation:
        a = P @ wq; H += np.outer(a, a)
    return eigh(H, S, eigvals_only=True)[:3], b
def thooft(m, k=3, nb=16, nq=500):
    """M_n (в единицах g) для равных масс; решатель возвращает три низших μ², чётные и нечётные по x ↔ 1 − x вместе."""
    mu2, _ = schwinger_lf(m, nb, nq, annihilation=False); return np.sqrt(np.maximum(mu2[:k], 0))

def dirac_orbitals(Vfun, c, m=1.0, nlev=3, N=512, Lg=64.0, locmax=40.0):
    """[эталон] непрерывный Дирак H = −i c σ_z ∂x + m σ_x + V (спектральная производная): уровни частицы и формы (u + v)."""
    xg = (np.arange(N) - N / 2) * (Lg / N); h = Lg / N; kf = 2 * np.pi * np.fft.fftfreq(N, d=h)
    D = np.real_if_close(np.fft.ifft(1j * kf[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0)); V = np.diag(Vfun(xg))
    ev, vec = np.linalg.eigh(np.block([[-1j * c * D + V, m * np.eye(N)], [m * np.eye(N), 1j * c * D + V]]))
    loc = lambda i: (np.abs(vec[:N, i]) ** 2 + np.abs(vec[N:, i]) ** 2) @ xg ** 2
    idx = [i for i in np.argsort(ev) if ev[i] > 0 and loc(i) < locmax][:nlev]; shapes, dens = [], []
    for i in idx:
        f = vec[:N, i] + vec[N:, i]; f = np.real(f * np.exp(-1j * np.angle(f[np.argmax(np.abs(f))]))); shapes.append(f / np.abs(f).max())
        dens.append((np.abs(vec[:N, i]) ** 2 + np.abs(vec[N:, i]) ** 2) / h)
    return xg, ev[idx], shapes, dens, vec[:, idx]


def einstein_ball(M, Rs, r):
    """ЭТАЛОН (не в мире): внутренний и внешний Шварцшильд — решение уравнения Эйнштейна для шара постоянной плотности, G = 1. (f, h) на r; для сверки с law.slice_shape."""
    rr = np.maximum(r, 1e-12); m = np.where(r < Rs, M * r ** 3 / Rs ** 3, M); h = 1 / (1 - 2 * m / rr)
    sf = np.where(r < Rs, 1.5 * np.sqrt(1 - 2 * M / Rs) - 0.5 * np.sqrt(np.clip(1 - 2 * M * r ** 2 / Rs ** 3, 0, None)), np.sqrt(np.maximum(1 - 2 * M / rr, 0)))
    return sf ** 2, h

