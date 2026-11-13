"""ПРОГУЛКА УГОЛКАМИ — частица как цепочка по свету, поворачивающая монетой [[cos θ, −i sin θ], [−i sin θ, cos θ]] на «глубоких» местах. Это физика, вставленная руками
(§466: честный движок лаборатории — оператор порядка world/mir.py); модуль держит её одним местом для сценариев qwalk_31, collide_31, bound11_31, pairspec_31, pairs11_31 (1+1)
и walk3_31, pair2_31 (3+1).
  1+1: состояние [R_0…R_{L−1}, L_0…L_{L−1}] на кольце L мест; шаг — монета на месте, затем R → j+1, L → j−1 (поле — фаза A на сдвигах). Глубокие места — {jτ} < p (окно тени, гипероднородно).
  Однородно: cos E = cos θ·cos k ⇒ масса θ при малых k."""
import math
import numpy as np, scipy.sparse as sp
TAU = (1 + 5 ** .5) / 2

def deep(L, p):
    """глубокие места кольца: {jτ} < p."""
    return ((np.arange(L) * TAU) % 1.0) < p
def walk_op(theta, A=0.0):
    """оператор шага на кольце: монета с углом theta[j] на месте j, затем сдвиги с фазой поля e^{±iA}."""
    L = len(theta); c, s = np.cos(theta), np.sin(theta); j = np.arange(L); jp = (j + 1) % L; jm = (j - 1) % L; eR = np.exp(1j * A); eL = np.exp(-1j * A)
    rows = np.concatenate([jp, jp, L + jm, L + jm]); cols = np.concatenate([j, L + j, j, L + j]); vals = np.concatenate([eR * c, eR * (-1j * s), eL * (-1j * s), eL * c])
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * L, 2 * L))
def bands(theta, A=0.0):
    """квазиэнергии E = −arg(λ) и собственные векторы шага (плотно)."""
    w, V = np.linalg.eig(walk_op(theta, A).toarray()); return -np.angle(w), V
def gap(theta):
    """наименьшая |E| у нуля — масса (ветвь у E = π — удвоитель прогулки, далеко от нуля)."""
    return float(np.abs(np.angle(np.linalg.eigvals(walk_op(theta).toarray()))).min())
def coin_k(k, m):
    """шаг однородной прогулки 2×2 при импульсе k и повороте m."""
    c, s = np.cos(m), np.sin(m); return np.diag([np.exp(-1j * k), np.exp(1j * k)]) @ np.array([[c, -1j * s], [-1j * s, c]])
def packet(L, x0, k0, m_eff, sig):
    """пакет положительной энергии: гауссова огибающая × плоская волна × спинор однородной прогулки с θ = m_eff при импульсе k₀."""
    x = np.arange(L); c = np.cos(m_eff); w, v = np.linalg.eig(coin_k(k0, m_eff)); E = -np.angle(w)
    spin = v[:, np.argmin(np.abs(E - np.arccos(np.clip(c * np.cos(k0), -1, 1))))]
    env = np.exp(-(x - x0) ** 2 / (2 * sig ** 2)) * np.exp(1j * k0 * x); psi = np.concatenate([env * spin[0], env * spin[1]]); return psi / np.linalg.norm(psi)
def rest_packet(L, x0, sig):
    """покоящийся пакет: спинор (1, 1)/√2."""
    j = np.arange(L); env = np.exp(-(j - x0) ** 2 / (2 * sig ** 2)); psi = np.concatenate([env, env]) / np.sqrt(2); return psi / np.linalg.norm(psi)
def vgroup(theta, k0, m_eff, sig=60.0, T=None):
    """групповая скорость: наклон ⟨x⟩(t) пакета положительной энергии."""
    L = len(theta); x = np.arange(L); x0 = L // 4; T = T or L // 3; psi = packet(L, x0, k0, m_eff, sig); U = walk_op(theta); xs = []
    for t in range(T):
        psi = U @ psi
        if t % 10 == 0: pr = np.abs(psi[:L]) ** 2 + np.abs(psi[L:]) ** 2; xs.append((t, (pr * x).sum()))
    t_, xm = np.array(xs).T; return np.polyfit(t_[len(t_) // 3:], xm[len(t_) // 3:], 1)[0]
def kdist(psi2, L):
    """распределение пары по импульсам P(k_A, k_B)."""
    a = psi2.reshape(2, L, 2, L); f = np.fft.fft(np.fft.fft(a, axis=1), axis=3); return (np.abs(f) ** 2).sum(axis=(0, 2))

# ---------- 3+1: однородная прогулка, два шага с чередованием порядка осей ----------
S1, S2, S3 = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex); Z2 = np.zeros((2, 2))
def Uhom(k, m):
    """точный оператор 4×4 двух шагов однородной прогулки 3+1 при импульсе k (три числа, в единицах счёта) и повороте m."""
    Cn = np.block([[math.cos(m) * np.eye(2), -1j * math.sin(m) * np.eye(2)], [-1j * math.sin(m) * np.eye(2), math.cos(m) * np.eye(2)]])
    S = [np.block([[e, Z2], [Z2, e.conj().T]]) for e in (math.cos(ka) * np.eye(2) - 1j * math.sin(ka) * sg for ka, sg in zip(k, (S1, S2, S3)))]
    return (S[0] @ S[1] @ S[2] @ Cn) @ (S[2] @ S[1] @ S[0] @ Cn)
