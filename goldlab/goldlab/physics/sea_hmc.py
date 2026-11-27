"""ПОЛНАЯ ДИНАМИКА МОРЯ — фермионный детерминант в YM-ансамбле (§755, HMC с псевдофермионами).
Море = динамические кварки: ансамбль глюонных полей весится фермионным детерминантом det M[U] (M — staggered-Дирак).
HMC: псевдофермион φ, S_pf = φ†(M†M)⁻¹φ (M†M = m²−D², D антиэрмитов → положительно определено, 2 вкуса);
молекулярная динамика (leapfrog) U+φ с глюонной и фермионной силой, Metropolis. Решётка счёта L⁴ — укрупнение кристалла
(счётная координата из порядка), β из геометрии (§746), масса из киральной щели (§751). Наблюдаемое: конденсат ⟨ψ̄ψ⟩=tr M⁻¹/V
(порядок кирального нарушения, море) и плакет (отличие динамического ансамбля от квенченного). Знак-проблемы при μ=0 нет
(det M = Π(m²+λ²) > 0 у staggered). Запуск ядра: python -m goldlab.physics.sea_hmc."""
import numpy as np
from scipy.sparse.linalg import cg, LinearOperator
from goldlab.physics.ym import _dag, ym_reunit


def A_op(U, eta, L, m):
    n = L ** 4 * 3
    return LinearOperator((n, n), matvec=lambda v: apply_A(v.reshape((L,) * 4 + (3,)), U, eta, L, m).ravel(), dtype=complex)


def staggered_eta(L):
    x = np.indices((L,) * 4).sum(0)  # не используется напрямую; фазы ниже
    eta = np.ones((4, L, L, L, L))
    for mu in range(4):
        par = np.zeros((L, L, L, L), int)
        for nu in range(mu):
            par += np.indices((L,) * 4)[nu]
        eta[mu] = (-1.0) ** par
    return eta


def apply_D(psi, U, eta, L):
    """(D psi)[x,c] = ½ Σ_μ η_μ(x)[U_μ(x) psi[x+μ] − U_μ†(x−μ) psi[x−μ]], D антиэрмитов."""
    out = np.zeros_like(psi)
    for mu in range(4):
        fwd = np.roll(psi, -1, axis=mu)                       # psi[x+μ]
        bwd = np.roll(psi, 1, axis=mu)                        # psi[x−μ]
        Um = U[mu]                                            # U_μ(x)
        Ub = _dag(np.roll(U[mu], 1, axis=mu))                 # U_μ†(x−μ)
        out += 0.5 * eta[mu][..., None] * (np.einsum('...ij,...j->...i', Um, fwd) - np.einsum('...ij,...j->...i', Ub, bwd))
    return out


def apply_A(chi, U, eta, L, m):
    """A = M†M = m² − D² (положительно определено)."""
    return m * m * chi - apply_D(apply_D(chi, U, eta, L), U, eta, L)


def fermion_force(U, eta, L, m, phi):
    """фермионная сила F_μ(x) = dS_pf/dU (антиэрмитова бесследовая часть), S_pf=φ†A⁻¹φ, χ=A⁻¹φ, ψ=Dχ.
    δS = χ†δDψ − ψ†δDχ; коэффициент δU_μ(x): ½η_μ(x)[χ†[x]⊗ψ[x+μ] − ψ†[x]⊗χ[x+μ]] (+ сопряжённый δU† член)."""
    chi, info = cg(A_op(U, eta, L, m), phi.ravel(), rtol=1e-11, maxiter=5000)
    chi = chi.reshape(phi.shape)
    psi = apply_D(chi, U, eta, L)
    F = np.zeros_like(U)
    for mu in range(4):
        psi_fwd = np.roll(psi, -1, axis=mu); chi_fwd = np.roll(chi, -1, axis=mu)
        # C_U = ½η (ψ_fwd⊗χ† − χ_fwd⊗ψ†); сила = антиэрмитова бесследовая часть U·C_U (сверено конечной разностью)
        coef = 0.5 * eta[mu][..., None, None] * (
            psi_fwd[..., :, None] * chi.conj()[..., None, :] - chi_fwd[..., :, None] * psi.conj()[..., None, :])
        W = U[mu] @ coef
        Fa = -0.5 * (W - _dag(W))                                 # F = −ah(U·C_U): компонента вдоль iTa = dS/dε_a
        Fa -= (np.trace(Fa, axis1=-2, axis2=-1)[..., None, None] / 3) * np.eye(3)   # след × I: вычитается только диагональ; скалярный trace/3 на все 9 элементов даёт спурный член ∝ J (ненулевой на real-генераторах λ1/λ4/λ6)
        F[mu] = Fa
    return F, chi


def gauge_force(U, beta, L):
    """глюонная сила (скобки Вильсона): F_μ = +(β/6)·антиэрмитова бесследовая часть (U_μ·staple) — градиент экстенсивного S_g=βΣ(1−⅓ReTrP). Сверено конечной разностью."""
    F = np.zeros_like(U)
    for mu in range(4):
        A = np.zeros_like(U[0])
        for nu in range(4):
            if nu == mu: continue
            A += np.roll(U[nu], -1, axis=mu) @ _dag(np.roll(U[mu], -1, axis=nu)) @ _dag(U[nu])
            A += _dag(np.roll(np.roll(U[nu], -1, axis=mu), 1, axis=nu)) @ _dag(np.roll(U[mu], 1, axis=nu)) @ np.roll(U[nu], 1, axis=nu)
        W = U[mu] @ A
        Fa = 0.5 * (W - _dag(W)); Fa -= (np.trace(Fa, axis1=-2, axis2=-1)[..., None, None] / 3) * np.eye(3)
        F[mu] = (beta / 6) * Fa
    return F


def action(U, eta, L, m, phi, beta):
    Sg = 0.0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P = U[mu] @ np.roll(U[nu], -1, axis=mu) @ _dag(np.roll(U[mu], -1, axis=nu)) @ _dag(U[nu])
            Sg += beta * (1 - np.trace(P, axis1=-2, axis2=-1).real / 3).sum()   # экстенсивно (S=βΣ, конвенция ym.py); .mean() давал интенсивный S_g и рассогласование с силой
    chi, _ = cg(A_op(U, eta, L, m), phi.ravel(), rtol=1e-8, maxiter=2000)
    Spf = float(np.vdot(phi.ravel(), chi).real)
    return Sg + Spf, Sg, Spf


def hmc_trajectory(U, eta, L, m, beta, nstep=10, dt=0.02, seed=0):
    """HMC: H=S+½ΣP², leapfrog dU/dt=P, dP/dt=−dS/dU, Metropolis exp(−ΔH)."""
    rng = np.random.default_rng(seed)
    phi = rng.normal(size=(L, L, L, L, 3)) + 1j * rng.normal(size=(L, L, L, L, 3))
    S0, _, _ = action(U, eta, L, m, phi, beta)
    Uu = U.copy()
    P = rng.normal(size=U.shape) + 1j * rng.normal(size=U.shape)
    P = 0.5 * (P - _dag(P)); P -= (np.trace(P, axis1=-2, axis2=-1)[..., None, None] / 3) * np.eye(3)   # su(3): след × I, иначе P не бесследовый и exp(dt·P) уводит U из SU(3)
    K0 = 0.5 * float(np.sum(np.abs(P) ** 2))
    def force(Ux):
        Fg = gauge_force(Ux, beta, L); Ff, _ = fermion_force(Ux, eta, L, m, phi)
        return 2 * (Fg + Ff)                            # Ṗ=−2F: метрика su(3) δS=2ReTr(F†·δU·U†) при K=½Σ|P|²; F=Σ(dS/dε_a)iT_a (сверено: dH~dt²)
    F = force(Uu)
    for s in range(nstep):
        P -= 0.5 * dt * F                                 # dP/dt = −dS/dU
        Uu = _exp_update(Uu, P, dt)
        F = force(Uu)
        P -= 0.5 * dt * F
    S1, _, _ = action(Uu, eta, L, m, phi, beta)
    K1 = 0.5 * float(np.sum(np.abs(P) ** 2))
    dH = (S1 + K1) - (S0 + K0)
    acc = rng.random() < np.exp(-min(max(dH, -50), 50))
    return (Uu if acc else U), acc, dH


def check_force(U, eta, L, m, beta, phi, mu=0, site=(0, 0, 0, 0), eps=1e-5):
    """проверка фермионной силы конечной разностью: num[a]=dS/dε_a против −2·Im Tr[Ta·Fa]."""
    Ff, _ = fermion_force(U, eta, L, m, phi)
    from goldlab.physics.gauge11 import gens
    Ta = gens(3); Fa = Ff[mu][site]
    ana = np.array([2 * np.trace(Fa @ Ta[a]).imag for a in range(8)])
    num = np.zeros(8)
    for a in range(8):
        Up = U.copy(); Um = U.copy()
        Up[mu][site] = _expm_small(eps * 1j * Ta[a]) @ U[mu][site]
        Um[mu][site] = _expm_small(-eps * 1j * Ta[a]) @ U[mu][site]
        Sp, _, Spf_p = action(Up, eta, L, m, phi, beta); Sm, _, Spf_m = action(Um, eta, L, m, phi, beta)
        num[a] = (Spf_p - Spf_m) / (2 * eps)
    return float(np.abs(num - ana).max()), float(np.abs(num).max())


def _expm_small(X):
    from scipy.linalg import expm
    return expm(X)


def _exp_update(U, P, dt):
    """U → exp(dt·P)·U, P антиэрмитов (матричная экспонента по последним осям)."""
    from scipy.linalg import expm
    out = np.empty_like(U)
    sh = U.shape[:-2]
    for idx in np.ndindex(sh):
        out[idx] = expm(dt * P[idx]) @ U[idx]
    return out


def dense_M(U, eta, L, m):
    """плотная staggered-матрица M=m+D (V·3 × V·3) для det/обратной (малые L)."""
    V = L ** 4; dim = V * 3
    M = np.zeros((dim, dim), complex)
    idx = np.arange(V).reshape((L,) * 4)
    for mu in range(4):
        shift = np.roll(idx, -1, axis=mu)                    # y = x+μ
        for x in np.ndindex((L,) * 4):
            xs = idx[x]; ys = shift[x]
            blk = 0.5 * eta[mu][x] * U[mu][x]                # U_μ(x)
            M[3 * xs:3 * xs + 3, 3 * ys:3 * ys + 3] += blk
            M[3 * ys:3 * ys + 3, 3 * xs:3 * xs + 3] -= _dag(blk)
    M[np.arange(dim), np.arange(dim)] += m
    return M


def condensate(U, eta, L, m, nnoise=8, seed=1):
    """⟨ψ̄ψ⟩ = tr M⁻¹ / V (стохастическая оценка, M=m+D)."""
    rng = np.random.default_rng(seed); V = L ** 4
    est = 0.0
    for _ in range(nnoise):
        eta_n = rng.choice([-1.0, 1.0], size=(V, 3)) + 1j * rng.choice([-1.0, 1.0], size=(V, 3))
        # M = m+D не эрмитов; решаем (M†M) x = M† eta → x = M⁻¹ eta
        rhs = (m * eta_n - apply_D(eta_n.reshape((L,) * 4 + (3,)), U, eta, L).ravel().reshape(eta_n.shape)).ravel()
        sol, _ = cg(A_op(U, eta, L, m), rhs, rtol=1e-8, maxiter=2000)
        est += float(np.vdot(eta_n.ravel(), sol).real) / V
    return est / nnoise
