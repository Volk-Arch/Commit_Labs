"""Д2л: жёсткость для гравитационных волн — поперечно-бесследовая мода h_xy (журнал `track31-doc` §129).
Скаляр на кубической решётке (гамильтонова, как §92), метрика среза γ = δ + h, h_xy = h_yx = ε cos qz (объём не меняется: det γ = 1 − h²). Связь с полем: V = −ε Σ cos(qz)·D_xφ D_yφ
(вперёд-разности). Энергия вакуума во втором порядке: ΔE/N = −(ε²/16)·(1/N)Σ_k g(k)²/(ω_k ω_k′ (ω_k + ω_k′)), k′ = q − k, g = 2Re[(e^{ik_x} − 1)(e^{−ik_y} − 1)]; члены второго порядка
по h без q (космологический) от q не зависят. Эйнштейн — Гильберт для волновой моды: E = (1/64πG)∫(∂_z h_ij)² ⇒ ΔE/V = ε²q²/(64πG) ⇒ 1/G_TT = 64π·β (β — коэффициент при ε²q²).
Сравнение: запутанность на той же решётке 1/G = 4s = 0.0968; конус на полностью дискретной решётке 0.0528 (§127)."""
import os, math, time, numpy as np
if __name__ == '__main__':
    T0 = time.time(); N = int(os.environ.get('N', '64')); m = float(os.environ.get('MASS', '0.1'))
    k = 2 * np.pi * np.arange(N) / N; KX, KY, KZ = np.meshgrid(k, k, k, indexing='ij')
    w = lambda kx, ky, kz: np.sqrt(4 * np.sin(kx / 2) ** 2 + 4 * np.sin(ky / 2) ** 2 + 4 * np.sin(kz / 2) ** 2 + m * m)
    g = 2 * np.real((np.exp(1j * KX) - 1) * (np.exp(-1j * KY) - 1)); W1 = w(KX, KY, KZ); rows = []
    for n in (1, 2, 3, 4, 6, 8):
        q = 2 * np.pi * n / N; W2 = w(-KX, -KY, q - KZ)
        dE = -(1 / 16) * np.mean(g ** 2 / (W1 * W2 * (W1 + W2))); rows.append((q, dE))
    rows = np.array(rows); A = np.column_stack([np.ones(len(rows)), rows[:, 0] ** 2, rows[:, 0] ** 4]); c = np.linalg.lstsq(A, rows[:, 1], rcond=None)[0]
    Ginv = 64 * math.pi * c[1]
    print('Д2л. решётка %d³, m = %.2f: ΔE/(Nε²) по q: %s; α + βq² + γq⁴: β = %.6f ⇒ 1/G_TT = 64πβ = %.4f на скаляр (%s); запутанность 4s = 0.0968 ⇒ отношение %.2f; конус 4D (§127) 0.0528 ⇒ %.2f   %.0f с'
          % (N, m, ' '.join('%.3f:%.6f' % (a, b) for a, b in rows), c[1], Ginv, 'притяжение, волны устойчивы' if Ginv > 0 else 'ОТРИЦАТЕЛЬНАЯ жёсткость', Ginv / 0.0968, Ginv / 0.0528, time.time() - T0), flush=True)
