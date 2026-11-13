"""СРЕЗ 1+1 ОДНИМ ФАЙЛОМ — сборка из ядра, своих правил здесь нет (журнал track31-doc §463, поправка §466).
  события — world.core (правило окна, точное τ): x = a + bτ, тень x′ = a + bτ′ в окне;
  глубина — world.iterate (сколько шагов ×τ тень переживает в окне);
  оператор и море — world.threads (синк-производная по счёту вдоль нити; вакуум — все состояния с E < 0 заняты);
  поле — счёт событий источника в прошлом конусе; его установившаяся часть в 1+1 — ½·g·|x − x₀| (у поля 1+1 нет своих волн);
  две частицы — одна амплитуда ψ на парах мест: каждая живёт по тому же оператору, поле между ними — тот же счёт (не среднее поле).
Условия опыта, не правила: масса β·θ на событиях глубины ≥ k (поворот цепочки), заряд g."""
import numpy as np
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
