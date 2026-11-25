"""РЕШЁТКА СЧЁТА — операторы ровной решётки, на которую переложен срез (названное приближение): функция Грина, импульс, кулоновская сетка. Несущая для grow/engine31 (coulomb, kgrid)."""
import math, numpy as np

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
    """[решётка] отталкивание ядер H₂ на расстоянии k узлов: G решётки в этой точке (окно не меньше 2k+2)."""
    return coulomb(max(Ng, 2 * k + 2))[k, 0, 0]
