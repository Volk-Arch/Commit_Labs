"""РЕШЁТКА СЧЁТА — операторы ровной решётки, на которую переложен срез (названное приближение, проверено latcheck31): функция Грина, импульс, кулоновская сетка."""
import os, sys, math, numpy as np
import scipy.fft as sf
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh, minres, cg
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn, spherical_yn, eval_legendre, gamma
from numpy.polynomial.legendre import leggauss


W = int(os.environ.get('WORKERS', '2')); CF = 4 / 3

I_C = 2.4427       # [решётка] (1/2π²)∫_зона d³q/q²: (−Δ)⁻¹ решётки в нуле, G(0) = I/ā

def W_per(Lp, Ng, kind):
    """[решётка] (−Δ)⁻² (kind 's', знак −8π/q⁴) или (−Δ)⁻¹ ('c', −4π/q²) периодической решётки Lp, отсчёт от нуля, в окне Ng (минимальные образы)."""
    p = 2 * np.pi * np.fft.fftfreq(Lp); P2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; P2s = np.maximum(P2, 1e-30)
    Vq = np.where(P2 > 0, -8 * math.pi / P2s ** 2 if kind == 's' else -4 * math.pi / P2s, 0.0); V = np.fft.ifftn(Vq).real; W = V - V[0, 0, 0]
    i = np.fft.fftfreq(Ng, 1.0 / Ng).astype(int) % Lp; return W[np.ix_(i, i, i)]

def coulomb(Ng, Lp=256):
    """[решётка] G(r) решётки счёта (бесконечной) в окне Ng: Ричардсон по периоду; G(0) = I."""
    return I_C - (8 * W_per(Lp, Ng, 'c') - W_per(Lp // 2, Ng, 'c')) / 7            # W_C = V_C − V_C(0) при κ = 1 (V_C = −G) ⇒ G = I − W_C; поправка периода ∝ r²/L³

def kgrid(Ng):
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); return np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)

def h2_nuc_rep(Ng, k):
    return coulomb(max(Ng, 2 * k + 2))[k, 0, 0]

def moving_charge(Ng, v, x0, t, sw=1.5, q=1.0):
    """[решётка + решатель] поле между срезами: φ̈ = Δφ + 4πρ, Ä = ΔA + 4πJ точно по модам (ω = |k|). Заряд-гаусс ширины sw покоился в x0 и в t = 0 тронулся со скоростью v
    вдоль x (Б); плюс установившееся поле равномерного движения с зарядом, сферическим в своей системе (А), и статическое поле тем же прибором."""
    p = 2 * np.pi * np.fft.fftfreq(Ng); KX, KY, KZ = np.meshgrid(p, p, p, indexing='ij'); k2 = KX ** 2 + KY ** 2 + KZ ** 2; k = np.sqrt(k2); k2s = np.where(k2 > 0, k2, 1.0); ks = np.where(k > 0, k, 1.0)
    rho0 = q * np.exp(-1j * KX * x0 - 0.5 * k2 * sw * sw); rho0[0, 0, 0] = 0
    D = np.where(k2 > 0, k2 - (KX * v) ** 2, 1.0); ph = np.exp(-1j * KX * v * t)
    phi = 4 * math.pi * rho0 * (ph / D + (1 / k2s - 1 / D) * np.cos(k * t) + 1j * KX * v / (ks * D) * np.sin(k * t))
    dphi = 4 * math.pi * rho0 * (-1j * KX * v * ph / D - (1 / k2s - 1 / D) * k * np.sin(k * t) + 1j * KX * v / D * np.cos(k * t))
    A = 4 * math.pi * v * rho0 * (ph / D - np.cos(k * t) / D + 1j * KX * v / (ks * D) * np.sin(k * t))
    dA = 4 * math.pi * v * rho0 * (-1j * KX * v * ph / D + k * np.sin(k * t) / D + 1j * KX * v / D * np.cos(k * t))
    for a in (phi, dphi, A, dA): a[0, 0, 0] = 0
    re = lambda f: sf.ifftn(f, workers=W).real; xq = x0 + v * t; gam = 1 / math.sqrt(1 - v * v)
    rc = q * np.exp(-1j * KX * xq - 0.5 * (KX ** 2 / gam ** 2 + KY ** 2 + KZ ** 2) * sw * sw); rc[0, 0, 0] = 0
    ph_u = 4 * math.pi * rc / D; ph_u[0, 0, 0] = 0; A_u = v * ph_u; dA_u = -1j * KX * v * A_u
    st = 4 * math.pi * q * np.exp(-1j * KX * xq - 0.5 * k2 * sw * sw) / k2s; st[0, 0, 0] = 0
    st0 = 4 * math.pi * rho0 / k2s; st0[0, 0, 0] = 0
    return dict(lorenz=np.abs(dphi + 1j * KX * A).max() / max(np.abs(dphi).max(), 1e-300), xq=xq,
                Ex=re(-1j * KX * phi - dA), Ey=re(-1j * KY * phi), By=re(1j * KZ * A), Bz=re(-1j * KY * A),
                Exu=re(-1j * KX * ph_u - dA_u), Eyu=re(-1j * KY * ph_u), Bzu=re(-1j * KY * A_u),
                Eys=re(-1j * KY * st), Exs=re(-1j * KX * st), Eys0=re(-1j * KY * st0))
