"""Г2/Г4: «золотой алфавит» и одно предсказание — sin²θ_W при M_Z (журнал `track31-doc` §104).
Окно тонких — самодуальный куб (§101), радиус — наименьший, при котором алфавит оси симметричен по Галуа и содержит τ и его пару: r ∈ [τ, 2) ⇒ алфавит {0, ±τ⁻¹, ±1, ±τ}
(три орбиты знак × Галуа: {0}, {±1}, {±τ, ±τ⁻¹}). Это задаёт плотность ρ ∈ [0.10, 0.84) — без подгонки; кристалл даёт отношение α_тонк/α_толст (`b3_31`).
Цепочка Ц2 (`b2_31`), три условия на шаге геометрической ломки: α_L = α_R (P), α₄/α_L = число кристалла, M_ломки = M_P/(2√α₄⁻¹) (Калуца — Клейн, §100);
неизвестных два (M_R, M_ломки) ⇒ одно предсказание: по α(M_Z) и α_s(M_Z) — sin²θ_W(M_Z) (опыт 0.23122)."""
import os, sys, math, numpy as np
from fractions import Fraction as Fr
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_31 as B
from b3_31 import numbers
TAU = (1 + 5 ** .5) / 2

def r_of_rho(rho): V = math.pi ** 5 / 120; return (rho * 5 ** 5 / V) ** 0.1
def rho_of_r(r): V = math.pi ** 5 / 120; return r ** 10 * V / 5 ** 5

def ratio_sd(rho, k=6):
    r = r_of_rho(rho); c, cp = numbers(-r, r, -r, r); m = len(c); I = np.indices((m,) * k).reshape(k, -1).T
    Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; R2 = r * r - Q[ok]; V = R2 ** 2; Z = V.sum()
    return np.sort(np.round(c, 4)), ((V * R2).sum() / 6 / Z) / ((V[:, None] * cp[I] ** 2).sum() / k / Z)

def predict_s2(target, brk='дублет', bid=Fr(1, 2)):
    """по ratio на шаге: найти sin²θ_W(M_Z), при котором Ц2 с тремя условиями сходится."""
    ainv, a3 = 127.951, 0.1180
    def resid(s2):
        B.A0 = np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3]); M = 8e17
        for it in range(40):
            r = B.chain_ps(math.log(M / B.MZ), brk, bid)
            if r is None: return float('nan'), None, None
            MR, x = r; Mn = B.MP / (2 * math.sqrt(x[0]))
            if abs(Mn / M - 1) < 1e-7: break
            M = Mn
        return x[1] / x[0] - target, MR, M
    s = np.linspace(0.15, 0.27, 49); v = [resid(q)[0] for q in s]
    for i in range(len(s) - 1):
        if np.isfinite(v[i]) and np.isfinite(v[i + 1]) and v[i] * v[i + 1] <= 0:
            s2 = brentq(lambda q: resid(q)[0], s[i], s[i + 1], xtol=1e-6); _, MR, M = resid(s2); B.A0 = np.array([0.6 * (1 - 0.23122) * ainv, 0.23122 * ainv, 1 / a3]); return s2, MR, M
    B.A0 = np.array([0.6 * (1 - 0.23122) * ainv, 0.23122 * ainv, 1 / a3]); return None

if __name__ == '__main__':
    lo, hi = rho_of_r(TAU), rho_of_r(2.0)
    print('Г2. золотой алфавит: r ∈ [τ, 2) ⇔ ρ ∈ [%.3f, %.3f)' % (lo, hi), flush=True)
    rs = []
    for rho in np.geomspace(lo * 1.001, hi * 0.999, 9):
        al, q = ratio_sd(rho); rs.append((rho, q)); print('   ρ = %.3f (r = %.3f): алфавит %s; α_тонк/α_толст = %.4f' % (rho, r_of_rho(rho), ' '.join('%+.3f' % a for a in al), q), flush=True)
    qs = [q for _, q in rs]
    print('Г2-итог. на золотом алфавите отношение связей на шаге = %.3f…%.3f (без выбора ρ — весь отрезок)' % (min(qs), max(qs)), flush=True)
    for brk in ('дублет', 'триплет'):
        out = []
        for q in (min(qs), float(np.median(qs)), max(qs)):
            p = predict_s2(q, brk)
            out.append('отношение %.3f ⇒ sin²θ_W(M_Z) = %s' % (q, ('%.4f (M_R = %.1e, M_ломки = %.1e ГэВ)' % p) if p else 'решения нет'))
        print('Г4. Ц2, поле ломки — %s: %s; опыт 0.23122' % (brk, '; '.join(out)), flush=True)
