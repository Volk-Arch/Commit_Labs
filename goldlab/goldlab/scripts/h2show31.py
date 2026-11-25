"""Трек 3+1, показ: молекула H₂ на решётке счёта — плотность двух электронов, плотность связи и корреляция (журнал `track31-doc` §26; машина `twoe31`).
ψ(r1, r2) — точное нижнее состояние на 6D узлах (синглет), ядра — события на узлах (R = k·ā), поле и отталкивание — (−Δ)⁻¹ решётки счёта.
Показ: ρ(r) = 2Σ_{r2}|ψ|² (два электрона); плотность связи ρ_H₂ − ρ_H(A) − ρ_H(B) (атомы H на той же решётке — тем же прибором);
корреляция: ρ(r2 | r1 = у ядра A) — где второй электрон, если первый у ядра A. Числа: E(H₂), D_e = 2E(H) − E(H₂) на той же решётке (точные — `twoe31`, §13)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.lattice_qm import one_electron, two_electron
from goldlab.instruments.lattice import h2_nuc_rep, kgrid
from scipy.sparse.linalg import LinearOperator, eigsh

def h_density(Ng, m, nuc):
    """плотность атома H на той же решётке: нижнее состояние одного электрона."""
    e1, V = one_electron(Ng, m, nuc); P = kgrid(Ng); T = (P ** 2).sum(-1) / (2 * m); sh = (Ng,) * 3
    mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(sh))).real + V * v.reshape(sh)).ravel()
    w, U = eigsh(LinearOperator((Ng ** 3,) * 2, matvec=mv, dtype=float), k=1, which='SA', tol=1e-10); u = U[:, 0].reshape(sh); return e1, u ** 2 / (u ** 2).sum()

if __name__ == '__main__':
    T0 = time.time(); A = float(os.environ.get('H2A', '1.4286')); Ng = int(os.environ.get('H2N', '16')); k = int(os.environ.get('H2K', '2')); m = 1 / A
    nuc = [((0, 0, 0), 1), ((k, 0, 0), 1)]
    e2, e1, psi = two_electron(Ng, m, nuc, vec=True); rep = h2_nuc_rep(Ng, k); E = (e2 + rep) / m
    eH, rhoA = h_density(Ng, m, [((0, 0, 0), 1)]); rhoB = np.roll(rhoA, k, axis=0)
    p2 = np.abs(psi.astype(np.float64)) ** 2; p2 /= p2.sum(); rho = 2 * p2.sum((3, 4, 5)); cond = p2[0, 0, 0] / p2[0, 0, 0].sum()
    bond = rho - rhoA - rhoB; mid = (k // 2, 0, 0)
    print('H₂ на решётке счёта: окно %d³ (%.1f a₀), a₀/ā = %.3f, R = %d ā = %.3f a₀: E(H₂) = %.5f, атом H %.5f, D_e = %.5f (точное при R = 1.4: 0.1745; тот же шаг — §13)   %.0f с'
          % (Ng, Ng / A, A, k, k / A, E, eH / m, 2 * eH / m - E, time.time() - T0), flush=True)
    print('   плотность связи между ядрами (середина): %+.4f от ρ(ядро); заряд, перенесённый в связь: %.4f e; корреляция: ρ(r2 у ядра B | r1 у A) / ρ(r2 у A | r1 у A) = %.3f'
          % (bond[mid] / rho[0, 0, 0], bond[bond > 0].sum(), cond[k, 0, 0] / cond[0, 0, 0]), flush=True)
    if os.environ.get('VOLSAVE'):
        sh = lambda f: np.roll(np.fft.fftshift(f), -(k // 2), axis=0).astype(np.float32)                         # середина связи — в центр
        np.savez_compressed(os.environ['VOLSAVE'], rho=sh(rho), bondp=sh(np.maximum(bond, 0)), bondm=sh(np.maximum(-bond, 0)), cond=sh(cond), E=E, De=2 * eH / m - E, k=k, Ng=Ng, A=A)
