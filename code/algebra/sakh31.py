"""Д2д: Ньютон из вакуума вещества — наведённая жёсткость среза на решётке (Сахаров) против запутанности (журнал `track31-doc` §125).
Скаляр на кубической решётке (соседи — та же, на которой закон площади дал s = 0.0242, §92). Пространственная метрика среза γ_ij = (1 − 2Ψ)δ_ij, Ψ = ε cos qx; гамильтониан
H = ½Σ (1 − 2Ψ)^{−3/2} π² + ½Σ_связи (1 − 2Ψ)^{1/2}(Δφ)² + ½Σ (1 − 2Ψ)^{3/2} m²φ². Энергия вакуума E₀ = ½ Tr √(A^{1/2} B A^{1/2}) (разложение по поперечному импульсу).
Эйнштейн — Гильберт для такой метрики: E = −(1/8πG)∫(∇Ψ)² ⇒ ΔE/V = −ε²q²/(16πG) ⇒ 1/G_нав = −16π·β, β — коэффициент при ε²q². Если гравитация наведена согласованно (Якобсон),
1/(4G) = s ⇒ 1/G_нав = 4s = 0.097 на скаляр. Знак β < 0 — притяжение (Ньютон: ∇²Ψ = 4πGρ)."""
import os, math, time, numpy as np

def e0(N, Np, eps, n, m):
    x = np.arange(N); Psi = eps * np.cos(2 * np.pi * n * x / N); Ph = eps * np.cos(2 * np.pi * n * (x + 0.5) / N)
    a = (1 - 2 * Psi) ** -1.5; bs = (1 - 2 * Psi) ** 0.5; bl = (1 - 2 * Ph) ** 0.5; c = (1 - 2 * Psi) ** 1.5
    k = 2 * np.pi * np.arange(Np) / Np; kk = (4 * np.sin(k / 2) ** 2)[:, None] + (4 * np.sin(k / 2) ** 2)[None, :]
    Bx = np.diag(bl + np.roll(bl, 1)) - np.diag(bl[:-1], 1) - np.diag(bl[:-1], -1); Bx[0, -1] -= bl[-1]; Bx[-1, 0] -= bl[-1]
    sa = np.sqrt(a); tot = 0.0
    for kt in np.unique(np.round(kk.ravel(), 12), return_counts=False):
        mult = np.count_nonzero(np.abs(kk - kt) < 1e-9)
        Bm = Bx + np.diag(bs * kt + c * m * m); M = sa[:, None] * Bm * sa[None, :]
        tot += mult * 0.5 * np.sqrt(np.clip(np.linalg.eigvalsh(M), 0, None)).sum()
    return tot / (N * Np * Np)

if __name__ == '__main__':
    T0 = time.time(); N = int(os.environ.get('N', '64')); Np = int(os.environ.get('NP', '32')); m = float(os.environ.get('M', '0.05')); eps = float(os.environ.get('EPS', '0.02'))
    E00 = e0(N, Np, 0.0, 1, m); rows = []
    for n in (1, 2, 3, 4, 6):
        dE = 0.5 * (e0(N, Np, eps, n, m) + e0(N, Np, -eps, n, m)) - E00; q = 2 * np.pi * n / N; rows.append((q, dE / eps ** 2))
    rows = np.array(rows); Aq = np.column_stack([np.ones(len(rows)), rows[:, 0] ** 2, rows[:, 0] ** 4]); coef = np.linalg.lstsq(Aq, rows[:, 1], rcond=None)[0]
    beta = coef[1]; Ginv = -16 * np.pi * beta; s = 0.0242
    print('Д2д-1. решётка %d × %d², m = %.2f, ε = %.2f: ΔE/(V ε²) по q: %s; разложение α + βq² + γq⁴: α = %.5f (космологический член), β = %.6f, γ = %.6f   %.0f с'
          % (N, Np, m, eps, ' '.join('%.3f:%.6f' % (a, b) for a, b in rows), coef[0], beta, coef[2], time.time() - T0), flush=True)
    print('Д2д-итог. 1/G_нав = −16πβ = %.4f на скаляр (%s); из запутанности 1/G = 4s = %.4f ⇒ отношение %.2f' % (Ginv, 'притяжение' if beta < 0 else 'ОТТАЛКИВАНИЕ', 4 * s, Ginv / (4 * s)), flush=True)
