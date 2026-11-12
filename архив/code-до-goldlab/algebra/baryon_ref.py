"""Цвет-1+1, Г9: эталон бариона из трёх тяжёлых кварков (N = 3). Цвет антисимметричен (ε_abc) → у пары кварков в барионе T_i·T_j = −(N + 1)/2N = −2/3,
у кварка с антикварком в мезоне −C_F = −4/3: натяжение пары в барионе σ_qq = σ/2. Без пар (вакуум заполнен), мгновенный обмен:
  H = Σ √(p_i² + m²) + (σ/2)·Σ_{i<j} |x_i − x_j|.
Три частицы на сетке (x₁, x₂, x₃), трёхмерное БПФ; уровень — мнимым временем (полный импульс 0 сам выходит в основное). Для сравнения — мезон (σ|r|) тем же кодом.
Использование: python baryon_ref.py m g [N_сетки] [ящик]"""
import sys, math, numpy as np
m, g = float(sys.argv[1]), float(sys.argv[2]); NG = int(sys.argv[3]) if len(sys.argv) > 3 else 64; B = float(sys.argv[4]) if len(sys.argv) > 4 else 24.0
sig = math.pi / 2 * g * g; dx = B / NG; x = (np.arange(NG) - NG // 2) * dx; p = 2 * np.pi * np.fft.fftfreq(NG, dx); w = np.sqrt(p * p + m * m)
def ground(nb, Vfun, tau=0.05, steps=4000):
    grids = np.meshgrid(*([x] * nb), indexing='ij'); pg = np.meshgrid(*([w] * nb), indexing='ij'); T = sum(pg); V = Vfun(grids)
    psi = np.exp(-sum(gg * gg for gg in grids) / 8.0).astype(complex); eV = np.exp(-0.5 * tau * V); eT = np.exp(-tau * T); E = []
    for k in range(steps):
        psi = eV * np.fft.ifftn(eT * np.fft.fftn(eV * psi)); nrm = np.sqrt((np.abs(psi) ** 2).sum()); psi /= nrm
        if k % 200 == 199:
            Hpsi = np.fft.ifftn(T * np.fft.fftn(psi)) + V * psi; E.append((psi.conj() * Hpsi).sum().real)
            if len(E) > 2 and abs(E[-1] - E[-2]) < 1e-7: break
    return E[-1]
Em = ground(2, lambda G: sig * np.abs(G[0] - G[1]))
Eb = ground(3, lambda G: 0.5 * sig * (np.abs(G[0] - G[1]) + np.abs(G[1] - G[2]) + np.abs(G[0] - G[2])))
print('m = %g, g = %g (m/g = %.2f), σ = %.4f, сетка %d, ящик %g: мезон M − 2m = %+.4f; барион M − 3m = %+.4f (отношение %.3f)' % (m, g, m / g, sig, NG, B, Em - 2 * m, Eb - 3 * m, (Eb - 3 * m) / (Em - 2 * m)), flush=True)
