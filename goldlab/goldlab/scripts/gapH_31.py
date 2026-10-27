"""Хиггс из взаимодействия? Машина среза 1+1 → 3+1 (`gap31`, журнал `track31-doc` §10; dirac-doc §64–68) для семейства на толстом 3D-срезе (журнал §215): кинетика — Дирак α·p с точным
импульсом решётки счёта (синк, без двойников, m = 0 — κ = 0, как §68); море — Π = sign(h); h = h₀ + Σ, Σ(p) = (C/2)∫Ṽ(p − q)Π(q). Взаимодействие — обмен полями поворотов тени
в канале бидублета: мгновенный Кулон Ṽ = 4πα/q² (неконфайнящий — у обрезки связь слабая, α⁻¹ ≈ 45, §205), групповой множитель канала C = 15/8 (SU(4): 4 × 4̄ → 1; SU(2) в канал (2, 2) не дают, §88).
Вопрос: при какой λ = α·C море само ломает киральность (конденсат ⟨ψ̄ψ⟩ ≠ 0, масса M(p → 0) ≠ 0) — и где наша λ = 0.042. Контроль — конфайнмент (−Δ)⁻² (gap31): ломает при любой σ.
Вариант KER=contact — контактное притяжение Ṽ = g (точечное, как НЙЛ) — где его порог."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import alph, beta, sign_h
T0 = time.time(); KER = os.environ.get('KER', 'coul')
def setup(Ng, lam):
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); P = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)
    h0 = sum(P[..., i, None, None] * alph[i] for i in range(3)); q2 = (P ** 2).sum(-1)
    if KER == 'coul':  Vq = np.where(q2 > 0, 4 * math.pi * lam / np.maximum(q2, 1e-30), 0.0)       # λ = α·C уже внутри: Σ = ½∫Ṽ Π
    elif KER == 'conf': Vq = np.where(q2 > 0, 8 * math.pi * lam / np.maximum(q2, 1e-30) ** 2, 0.0)  # σ·C (контроль gap31)
    else: Vq = np.full(q2.shape, lam)                                                               # контакт g·C
    return P, h0, np.fft.ifftn(Vq).real
def solve(Ng, lam, it=600, mix=0.5, tol=1e-9, seed=0.5):
    P, h0, Vx = setup(Ng, lam); Pi = sign_h(h0 + seed * beta)
    for k in range(it):
        Pix = np.fft.ifftn(Pi, axes=(0, 1, 2)); S = 0.5 * np.fft.fftn(Vx[..., None, None] * Pix, axes=(0, 1, 2))
        Pn = sign_h(h0 + S); d = np.abs(Pn - Pi).max(); Pi = mix * Pn + (1 - mix) * Pi
        if d < tol: break
    Pix = np.fft.ifftn(Pi, axes=(0, 1, 2)); S = 0.5 * np.fft.fftn(Vx[..., None, None] * Pix, axes=(0, 1, 2)); h = h0 + S
    cond = -0.5 * np.real(np.einsum('ij,...ji->...', beta, Pi)).mean()
    M0 = 0.5 * np.real(np.einsum('ij,...ji->...', beta, S))[0, 0, 0] / 2                            # β-часть Σ при p = 0 — динамическая масса
    e = np.linalg.eigvalsh(h); gap_ = np.abs(e).min()
    return cond, M0, gap_, k + 1, d
LAMS = [float(x) for x in os.environ.get('LAMS', '0.042,0.1,0.2,0.3,0.5,0.7,1.0,1.5').split(',')]
for Ng in [int(x) for x in os.environ.get('NGS', '12,16').split(',')]:
    for lam in LAMS:
        cond, M0, g_, it, d = solve(Ng, lam)
        print('%s, решётка %d³: λ = %-6g конденсат %+.5f, масса M(0) %+.4f, щель спектра %.4f (итераций %d, невязка %.0e)   %.0f с'
              % (KER, Ng, lam, cond, M0, g_, it, d, time.time() - T0), flush=True)
print('Хиггс из взаимодействия: готово   %.0f с' % (time.time() - T0))
