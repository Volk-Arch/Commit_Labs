"""СРЕЗ 1+1 ОДНИМ ФАЙЛОМ — сборка из ядра, своих правил здесь нет (журнал track31-doc §463, поправка §466).
  события — world.core (правило окна, точное τ): x = a + bτ, тень x′ = a + bτ′ в окне;
  глубина — world.iterate (сколько шагов ×τ тень переживает в окне);
  оператор и море — world.threads (синк-производная по счёту вдоль нити; вакуум — все состояния с E < 0 заняты);
  поле — счёт событий источника в прошлом конусе; его установившаяся часть в 1+1 — ½·g·|x − x₀| (у поля 1+1 нет своих волн);
  две частицы — одна амплитуда ψ на парах мест: каждая живёт по тому же оператору, поле между ними — тот же счёт (не среднее поле).
Условия опыта, не правила: масса β·θ на событиях глубины ≥ k (поворот цепочки), заряд g.
Кольцо с потоком (Ring, chain_ring) — та же цепочка, замкнутая в кольцо: производная по счёту на замкнутой нити (k = 2πn/N), поле — поток Φ через кольцо, k → k + Φ/N (§490).
Ряд Чебышёва (cheb, c_exp, c_win) — e^{−iHt}·v и окно по энергии для больших операторов (1+1 и 3+1, world/mir31.py)."""
import math
import numpy as np
from scipy.special import jv
from goldlab.world import core, iterate
from goldlab.world.threads import order_op

def chain(L=200.0, rho=1.0):
    """события слоя на отрезке [0, L): (x, тень x′, r); при ρ = 1 — одно событие на единицу длины (r = √5/2)."""
    r = rho * 5 ** 0.5 / 2; x, s = core.numbers(0.0, L - 1e-9, -r, r); o = np.argsort(x); return x[o], s[o], r

def depth(s, r, kmax=12):
    return iterate.depth(np.zeros((len(s), 1)), s[:, None], r, kmax)[0]

def operator(x, mass):
    """H = Γ·iD (вдоль цепочки) + β·mass — эрмитова матрица на (событие ⊗ спинор 2)."""
    return order_op(x[:, None], [0], mass).toarray()

def bands(H):
    e, W = np.linalg.eigh(H); return e, W

def evolve(psi, e, W, t):
    """одна частица: ψ(t) = e^{−iHt} ψ."""
    return W @ (np.exp(-1j * e * t) * (W.conj().T @ psi))

def pair_step(psi, e, W, V, dt=1.0, e2=None, W2=None):
    """две частицы, шаг dt: ½ поля, каждая по своему оператору (у второй свой, если сорт другой), ½ поля. ψ — матрица [место⊗спин частицы 1, место⊗спин частицы 2]."""
    e2, W2 = (e, W) if e2 is None else (e2, W2)
    h = np.exp(-0.5j * V * dt); psi = h * psi; a = W.conj().T @ psi @ W2.conj(); a *= np.exp(-1j * (e[:, None] + e2[None, :]) * dt)
    return h * (W @ a @ W2.T)

def coulomb(x, q1, q2, g):
    """энергия пары зарядов в 1+1 по счёту: −½·g·q₁q₂·|x₁ − x₂| (одноимённые расталкиваются, разноимённые стянуты нитью); на (место⊗спин)²."""
    return np.kron(-0.5 * g * q1 * q2 * np.abs(x[:, None] - x[None, :]), np.ones((2, 2)))

# ---------- кольцо с потоком (§490) ----------
class Ring:
    """кольцо из N событий цепочки ядра; H(Φ) = σ_x·k(Φ) + σ_z·масса, k — производная по счёту на замкнутой нити"""
    def __init__(self, N, mass):
        self.N = N; self.mass = np.asarray(mass, float); self.n = np.fft.fftfreq(N) * N; self.R = math.pi + float(np.abs(self.mass).max()) + 1e-9
    def k(self, phi): return (2 * np.pi * self.n / self.N + phi / self.N + np.pi) % (2 * np.pi) - np.pi
    def mul(self, v, phi):
        """H(Φ)·v; v — массив (N, 2, …)"""
        d = np.fft.ifft(self.k(phi).reshape((-1,) + (1,) * (v.ndim - 1)) * np.fft.fft(v, axis=0), axis=0); m = self.mass.reshape((-1,) + (1,) * (v.ndim - 2))
        return np.stack([d[:, 1] + m * v[:, 0], d[:, 0] - m * v[:, 1]], 1)
    def dense(self, phi):
        F = np.exp(2j * np.pi * np.outer(np.arange(self.N), self.n) / self.N) / math.sqrt(self.N); D = (F * self.k(phi)) @ F.conj().T     # тот же знак, что в mul (обратное БПФ)
        return np.kron(D, [[0, 1], [1, 0]]) + np.kron(np.diag(self.mass), [[1, 0], [0, -1]])
    def step(self, v, phi, dt=0.25):
        """e^{−iH(Φ)dt}·v рядом Чебышёва (коэффициенты Бесселя) — точно до 10⁻¹²"""
        z = self.R * dt; c = [(2 - (j == 0)) * (-1j) ** j * jv(j, z) for j in range(40)]; t0 = v; t1 = self.mul(v, phi) / self.R; out = c[0] * t0 + c[1] * t1
        for j in range(2, 40):
            if abs(c[j]) < 1e-13: break
            t0, t1 = t1, 2 * self.mul(t1, phi) / self.R - t0; out = out + c[j] * t1
        return out

def chain_ring(N, theta, kind='глубокие'):
    """кольцо из N событий цепочки ядра; масса θ на глубоких событиях или на всех; (кольцо, маска глубоких)."""
    x, s, r = chain(N + 0.5); s = s[:N]; deep = depth(s, r) >= 1; return Ring(N, np.where(deep, theta, 0.0) if kind == 'глубокие' else np.full(N, theta)), deep

# ---------- ряд Чебышёва ----------
def cheb(mul, R, c, v):
    """Σ c_n T_n(H/R)·v; mul(v) — умножение на H, R — оценка наибольшего |E|."""
    t0 = v; t1 = mul(v) / R; out = c[0] * t0 + c[1] * t1
    for n in range(2, len(c)): t0, t1 = t1, 2 * mul(t1) / R - t0; out = out + c[n] * t1
    return out
def c_exp(R, t, tol=1e-11):
    """коэффициенты e^{−iHt} (Бессель)."""
    z = R * t; n = max(8, int(abs(z) + 12 + 6 * abs(z) ** (1 / 3))); c = np.array([(2 - (k == 0)) * (-1j) ** k * jv(k, z) for k in range(n)]); return c[:max(2, np.nonzero(np.abs(c) > tol)[0].max() + 1)]
def c_win(R, a, b, deg):
    """индикатор a < E < b со сглаживанием Джексона (без колебаний Гиббса); ширина края ≈ πR/deg."""
    ta, tb = math.acos(max(-1, min(1, b / R))), math.acos(max(-1, min(1, a / R))); n = np.arange(1, deg + 1); c = np.concatenate([[(tb - ta) / math.pi], 2 * (np.sin(n * tb) - np.sin(n * ta)) / (n * math.pi)])
    N = deg + 1; k = np.arange(N); return c * ((N - k + 1) * np.cos(math.pi * k / (N + 1)) + np.sin(math.pi * k / (N + 1)) / math.tan(math.pi / (N + 1))) / (N + 1)
