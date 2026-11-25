#!/usr/bin/env python3
"""СИЛА МЕЖДУ ЗАРЯДАМИ НА ЗОЛОТОМ КРИСТАЛЛЕ 1+1.
Источник: заряд Q — неподвижная полоса событий |x − Xc| < w; его поле собирается по кристаллу пропагатором Джонстона
(m = 0): A⁰_j = ½ Σ_{i ≺ j, i в полосе} Q/(ρ·2w) — то же правило, что дало Кулона в 3+1 (`coulomb4.py`).
Пробный квант: массивный (m), заряд q. Каждый шаг пути i → j получает фазу U = exp(+i q Ā⁰ (t_j − t_i)) (минимальная связь;
Ā⁰ — среднее по концам). Знак выбран так, чтобы ЗАРЯД ОПРЕДЕЛЯЛСЯ ПО ЭНЕРГИИ: положительная часть iΔ у нас вращается как
e^{+iEt}, и с этим знаком в однородном потенциале V её частота E = m + qV (проверка 0). С обратным знаком та же частица
имеет E = m − qV, то есть заряд −q — первый прогон так и вышел («одноимённые притягиваются» при перепутанной метке). Пропагатор K = Φ(I − bΦ)⁻¹, Φ = ½C∘U, b = −m²/ρ; частица — положительная
часть iΔ = i(K − K†) (вакуум SJ); пакет ψ = Wᵀf из покоящейся гауссовой полосы. Меряем центр |ψ|² на поздних срезах.
Ожидание (Максвелл): одноимённые (qQ > 0) расходятся, разноимённые сходятся; Δx ≈ ±(qQ/2)/(2m)·t² (нерелятивистски)."""
import sys, os, math, numpy as np
from scipy.linalg import eigh
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
sys.argv = _a
rho, Lw, m = 4.0, float(os.environ.get('LW', 16)), 1.0
X = CH.sym_world(rho, Lw).X; n = len(X); t, x = X[:, 0], X[:, 1]
d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(float)    # C[i,j] = 1, если i ≺ j
w = 0.6
def field(Xc, Q):
    tube = np.abs(x - Xc) < w
    return 0.5 * (C[tube].sum(0)) * Q / (rho * 2 * w), tube
def packet(A0, q, x0, t0, sig=1.2):
    U = np.exp(+1j * q * 0.5 * (A0[:, None] + A0[None, :]) * (t[None, :] - t[:, None]))
    Phi = 0.5 * C * U; b = -m * m / rho
    K = np.linalg.solve((np.eye(n) - b * Phi).T, Phi.T).T                                  # K = Φ(I − bΦ)⁻¹
    lam, V = eigh(1j * (K - K.conj().T)); pos = lam > 0
    W = (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
    band = np.abs(t - t0) < 0.45; f = np.where(band, np.exp(-(x - x0) ** 2 / (2 * sig ** 2)), 0).astype(complex)
    return W.T @ f
def centers(psi, t0, steps):
    out = []
    for s in steps:
        S = np.abs(t - (t0 + s)) < 0.5; p = np.abs(psi[S]) ** 2
        out.append((p * x[S]).sum() / p.sum())
    return np.array(out)
if __name__ == '__main__':
    print(f'золотой мир 1+1: ρ = {rho}, ромб {Lw}: событий {n}; m = {m}')
    # 0) проверка знака энергии: однородный потенциал V ⇒ частота ψ сдвигается на +qV
    t0 = -6.0; steps = np.array([2.0, 4.0, 6.0, 8.0])
    cen = lambda psi: np.nonzero((np.abs(x) < 0.8) & (t > t0 + 1) & (t < t0 + 9))[0]
    for V in (0.0, 0.3):
        psi = packet(np.full(n, V), 1.0, 0.0, t0); c = cen(psi)
        ph = np.unwrap(np.angle(psi[c][np.argsort(t[c])])); slope = np.polyfit(np.sort(t[c]), ph, 1)[0]
        print(f'  q = +1, однородный V = {V}: фаза ψ в центре вращается со скоростью {slope:+.3f}  (E = {slope:.3f}; ожидание m + qV = {m + V:.3f})')
    # 1) сила от заряда
    for Xc, x0 in ((-3.0, 1.0), (3.0, -1.0)):
        A0, tube = field(Xc, 1.0)
        base = centers(packet(A0, 0.0, x0, t0), t0, steps)
        print(f'заряд Q = +1 в x = {Xc:+.0f} (поле по кристаллу: E справа {-np.polyfit(x[(np.abs(t - 2) < 0.5) & (x > Xc + 1) & (x < Xc + 6)], A0[(np.abs(t - 2) < 0.5) & (x > Xc + 1) & (x < Xc + 6)], 1)[0]:+.3f}, ожид. +0.5); пакет в x₀ = {x0:+.0f}; q = 0: центр {" ".join(f"{v:+.3f}" for v in base)} при t − t₀ = {" ".join(f"{s:.0f}" for s in steps)}')
        for q in (0.1, -0.1, 0.2, -0.2):
            c = centers(packet(A0, q, x0, t0), t0, steps); dx = c - base
            away = np.sign(x0 - Xc)
            print(f'   q = {q:+.1f} (qQ {"> 0, одноимённые" if q > 0 else "< 0, разноимённые"}): сдвиг центра {" ".join(f"{v:+.3f}" for v in dx)}  → '
                  f'{"ОТ заряда" if dx[-1] * away > 0 else "К заряду"}; НР-оценка {" ".join(f"{away * q * 0.5 / (2 * m) * s * s:+.3f}" for s in steps)}')
            sys.stdout.flush()
