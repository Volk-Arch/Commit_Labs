"""Фаза Аоки с двумя сортами (u, d): синглет ⟨ψ̄iγ₅ψ⟩ (настоящее нарушение P) или триплет ⟨ψ̄iγ₅τ₃ψ⟩ (P × обмен сортов цела — наблюдаемого нарушения P нет) — журнал `track31-doc` §48.
Машина щели (струна, C_F, кинетика Вильсона), Π — 8×8 (сорт ⊗ Дирак). Обмен (фок) не различает сорта → синглет и триплет вырождены. Различает их канал аннигиляции
(аномалия, U(1)_A): в 1+1 на кристалле он утяжеляет синглет (масса Швингера, `dirac-doc` §69). Модель канала — контакт g_A в синглетном псевдоскаляре (g_A > 0 — знак 1+1)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
os.environ['KIN'] = 'wilson'
from goldlab.instruments31 import gap_setup, sigma_of, beta, g5
ps4 = 1j * beta @ g5
def sign8(h):
    w, U = np.linalg.eigh(h); return (U * np.sign(w)[..., None, :]) @ np.conj(np.swapaxes(U, -1, -2))
def run(asq, m0, signs, gA, Ng=12, it=1500):
    P_, h04, Vx = gap_setup(Ng, asq ** 2, m0); Z = np.zeros_like(h04)
    h0 = np.block([[h04, Z], [Z, h04]]); PSs = np.kron(np.eye(2), ps4)
    seed = np.block([[0.3 * beta + signs[0] * 0.6 * ps4, np.zeros((4, 4))], [np.zeros((4, 4)), 0.3 * beta + signs[1] * 0.6 * ps4]])
    Pi = sign8(h0 + seed)
    def Sig(Pi):
        S = np.zeros_like(Pi)
        for f in range(2):
            for g in range(2): S[..., 4 * f:4 * f + 4, 4 * g:4 * g + 4] = sigma_of(Pi[..., 4 * f:4 * f + 4, 4 * g:4 * g + 4], Vx)      # обмен — по блокам сортов
        Psing = -0.5 * np.real(np.einsum('ij,...ji->...', PSs, Pi)).mean()                                                  # синглетный ⟨ψ̄iγ₅ψ⟩ (сумма по сортам)
        return S + gA * Psing * PSs, Psing
    for k in range(it):
        S, _ = Sig(Pi); Pn = sign8(h0 + S); d = np.abs(Pn - Pi).max(); Pi = 0.5 * Pn + 0.5 * Pi
        if d < 1e-10: break
    S, Ps = Sig(sign8(h0 + Sig(Pi)[0])); Pi = sign8(h0 + S); rho = 0.5 * (np.eye(8) - Pi); S, Ps = Sig(Pi)
    Sx = S - gA * Ps * PSs
    E = np.real(np.einsum('...ij,...ji->...', h0, rho)).mean() + 0.5 * np.real(np.einsum('...ij,...ji->...', Sx, rho)).mean() + 0.5 * gA * Ps ** 2 / 1.0
    pu = -0.5 * np.real(np.einsum('ij,...ji->...', ps4, Pi[..., :4, :4])).mean(); pd = -0.5 * np.real(np.einsum('ij,...ji->...', ps4, Pi[..., 4:, 4:])).mean()
    return E, pu, pd, d
if __name__ == '__main__':
    asq, m0 = float(os.environ.get('ASQ', '2.0')), float(os.environ.get('M0', '-2.8'))
    for gA in [float(x) for x in os.environ.get('GA', '0,0.5,2.0').split(',')]:
        r1 = run(asq, m0, (1, 1), gA); r2 = run(asq, m0, (1, -1), gA); r0 = run(asq, m0, (0, 0), gA)
        print('a√σ = %.1f, m₀ = %+.2f, канал аннигиляции g_A = %.1f: синглет (u+, d+): E = %.6f, P_u = %+.3f, P_d = %+.3f | триплет (u+, d−): E = %.6f, P_u = %+.3f, P_d = %+.3f | без P: E = %.6f → ниже: %s'
              % (asq, m0, gA, r1[0], r1[1], r1[2], r2[0], r2[1], r2[2], r0[0], min((r1[0], 'синглет — нарушение P'), (r2[0], 'триплет — P × обмен сортов цела'), (r0[0], 'без P'))[1]), flush=True)
