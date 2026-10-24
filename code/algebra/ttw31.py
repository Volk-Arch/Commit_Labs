"""Д2н: гравитационная волна во времени — наведённая скорость волн (журнал `track31-doc` §130).
Как `tt31`, но возмущение бегущее: h_xy = ε cos(qz − νt). Отклик вакуума скаляра (гамильтонова решётка): f(ν, q) = −(1/16)(1/N)Σ_k g²(ω + ω′)/(ωω′((ω + ω′)² − ν²)); при ν = 0 — энергия §129.
Эйнштейн — Гильберт для волны: действие ∝ (ν² − q²)/(64πG) ⇒ коэффициенты f при q² и при ν² равны по величине и противоположны по знаку; скорость² = β_q / (−β_ν).
Решётка дискретна в пространстве и непрерывна во времени — у неё нет лоренц-инвариантности на шаге, поэтому равенство — проверка, а не тождество (у кристалла его гарантирует Γ)."""
import os, math, time, numpy as np
if __name__ == '__main__':
    T0 = time.time(); N = int(os.environ.get('N', '64')); m = float(os.environ.get('MASS', '0.1'))
    k = 2 * np.pi * np.arange(N) / N; KX, KY, KZ = np.meshgrid(k, k, k, indexing='ij')
    w = lambda kx, ky, kz: np.sqrt(4 * np.sin(kx / 2) ** 2 + 4 * np.sin(ky / 2) ** 2 + 4 * np.sin(kz / 2) ** 2 + m * m)
    g2 = (2 * np.real((np.exp(1j * KX) - 1) * (np.exp(-1j * KY) - 1))) ** 2; W1 = w(KX, KY, KZ)
    def f(nu, q):
        W2 = w(-KX, -KY, q - KZ); S = W1 + W2; return -(1 / 16) * np.mean(g2 * S / (W1 * W2 * (S * S - nu * nu)))
    qs = 2 * np.pi * np.array([1, 2, 3, 4]) / N; nus = np.array([0.05, 0.1, 0.15, 0.2])
    A = []; y = []
    for q in qs:
        for nu in np.r_[0.0, nus]:
            A.append([1, q * q, nu * nu, q ** 4, nu ** 4, q * q * nu * nu]); y.append(f(nu, q))
    c = np.linalg.lstsq(np.array(A), np.array(y), rcond=None)[0]; bq, bn = c[1], c[2]
    print('Д2н. решётка %d³, m = %.2f: f ≈ α + β_q q² + β_ν ν² + …: β_q = %.6f, β_ν = %.6f ⇒ скорость волн² = β_q/(−β_ν) = %.4f (c² = 1); 1/G по q: %.4f, по ν: %.4f   %.0f с'
          % (N, m, bq, bn, bq / (-bn), 64 * math.pi * bq, -64 * math.pi * bn, time.time() - T0), flush=True)
