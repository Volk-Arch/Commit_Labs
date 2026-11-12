"""Б3: жёсткость калибровочных полей вдоль толстых и тонких направлений 10-координатного кристалла (журнал `track31-doc` §97).
Прибор. Калибровочное поле поворотов тени — как у Калуцы — Клейна: смещение кадра тени при движении по миру; редукция Эйнштейна — Гильберта даёт (точно)
1/g_a² = ⟨|K_a|²⟩/(16πG), K_a — векторное поле поворота a (генератор нормирован следом ½ на своём фундаментальном). Для SU(2) ⊂ SO(4) (толстая тень) и SU(4) ⊂ SO(6) (тонкая)
⟨|K|²⟩ = средний квадрат одной координаты тени ⇒ (а) отношение связей α_тонк/α_толст = ⟨x′²⟩/⟨y′²⟩ — число кристалла; (б) абсолютная связь α⁻¹ = ⟨y′²⟩ā²/(4ℓ_P²) ⇒ шаг в планковских
длинах ā/ℓ_P = √(4α⁻¹/⟨y′²⟩) (⟨y′²⟩ в единицах ā² = ρ^{−1/5}). Окно — шар в R¹⁰; слой |y| ≤ w/2; тонкий алфавит растёт ступенями — меряем на ступенях 3, 5, 7.
Сравнение: мишень Б2 (α₃/α_L на шаге 0.91–0.95 при шаге ~ планковском; равенство — при шаге 10¹⁵–3·10¹⁶ ГэВ)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.core import numbers, ST, SI

def r_for(rho, d):
    V = math.pi ** (d / 2) / math.gamma(d / 2 + 1); return (rho * 5 ** (d / 2) / V) ** (1 / d)

def crystal_sh(box, r, maxrows=6_000_000):
    """события и их тени (время в тени × √|τ′|); окно — шар радиуса r в R^n."""
    (tl, th), *space = box
    c, cp = numbers(tl / ST, th / ST, -r / SI, r / SI); axes = [(c * ST, cp * SI)]
    for lo, hi in space: axes.append(numbers(lo, hi, -r, r))
    P = np.zeros((1, 0)); S = np.zeros((1, 0)); W = np.zeros(1)
    for c, cp in axes:
        n = len(P)
        if n * len(c) > maxrows: raise MemoryError('слишком много строк')
        P = np.repeat(P, len(c), 0); S = np.repeat(S, len(c), 0); W = np.repeat(W, len(c))
        P = np.column_stack([P, np.tile(c, n)]); S = np.column_stack([S, np.tile(cp, n)]); W = W + np.tile(cp ** 2, n)
        k = W <= r * r; P, S, W = P[k], S[k], W[k]
    return P, S

def alphabet(w, r):
    """значения тонкой координаты: y ∈ Z[τ], |y| ≤ w/2, |y′| ≤ r (y — мир, y′ — тень)."""
    c, cp = numbers(-w / 2, w / 2, -r, r); return c, cp

def exact(rho, w, d_thick=4, k=6):
    """точно (равнораспределение тени толстых координат по шару): метка y ∈ A^k весит объёмом 4-шара радиуса R_y = √(r² − |y′|²) (∝ R_y⁴);
    ⟨x′ᵢ²⟩ = Σ V(R_y) R_y²/(d+2) / Σ V(R_y);  ⟨y′ⱼ²⟩ = Σ V(R_y) y′ⱼ² / Σ V(R_y); плотность событий на 4-объём ρ₄ = Σ V₄(R_y)/25."""
    r = r_for(rho, 10); c, cp = alphabet(w, r); m = len(c)
    grids = np.meshgrid(*[np.arange(m)] * k, indexing='ij'); I = np.stack([g.ravel() for g in grids], 1)
    Y2s = (cp[I] ** 2).sum(1); ok = Y2s < r * r; I = I[ok]; R2 = r * r - Y2s[ok]
    V = (math.pi ** 2 / 2) * R2 ** 2; Z = V.sum()
    x2 = (V * R2).sum() / (d_thick + 2) / Z; y2 = (V[:, None] * cp[I] ** 2).sum() / k / Z; yw2 = (V[:, None] * c[I] ** 2).sum() / k / Z
    rho4 = Z / 25; return dict(r=r, alph=m, labels=len(I), x2=x2, y2=y2, yw2=yw2, ratio=x2 / y2, rho4=rho4, a4=rho4 ** -0.25, a10=rho ** -0.1)

if __name__ == '__main__':
    T0 = time.time(); rows = []
    print('Б3-0. (выборка в малом ящике мира смещена: тени толстых координат заполняют шар равномерно только на больших областях; ниже — точный счёт по меткам)', flush=True)
    for rho in (0.5, 1.0, 1.5, 2.5, 4.0, 8.0):
        for w in (1.4, 2.0, 3.4, 4.2):
            e = exact(rho, w); rows.append((rho, w, e))
            print('Б3-1. ρ = %g (r = %.3f), слой w = %g: алфавит %d, меток (шестёрок) %d, событий на 4-объём %.1f (шаг 4D ā₄ = %.3f); средний квадрат одной координаты тени: толстые %.3f, тонкие %.3f '
                  '(в мире %.3f) ⇒ α_тонк/α_толст = %.3f' % (rho, e['r'], w, e['alph'], e['labels'], e['rho4'], e['a4'], e['x2'], e['y2'], e['yw2'], e['ratio']), flush=True)
    sat = [e for _, _, e in rows if e['alph'] >= 5]
    rs = [e['ratio'] for e in sat]
    print('Б3-итог-а. отношение связей α_тонк/α_толст на ступенях алфавита ≥ 5: %.3f…%.3f (среднее %.3f); на ступени 3: %.2f…%.2f' % (min(rs), max(rs), np.mean(rs),
          min(e['ratio'] for _, _, e in rows if e['alph'] == 3), max(e['ratio'] for _, _, e in rows if e['alph'] == 3)), flush=True)
    for ainv in (46.0, 49.3):
        lo, hi = [], []
        for e in sat:
            for y2 in (e['y2'], e['yw2']): lp = math.sqrt(y2 / (4 * ainv)); lo.append(e['a4'] / lp); hi.append(e['a10'] / lp)
        print('Б3-итог-б. Калуца — Клейн, α⁻¹(шаг) = %.1f: ℓ_P² = ⟨y²⟩/(4α⁻¹) ⇒ шаг 4D ā₄/ℓ_P = %.1f…%.1f, шаг 10D ā₁₀/ℓ_P = %.0f…%.0f (ступени ≥ 5, по тени и по миру)'
              % (ainv, min(lo), max(lo), min(hi), max(hi)), flush=True)
