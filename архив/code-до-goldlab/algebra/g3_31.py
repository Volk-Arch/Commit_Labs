"""Г2б: плотность кристалла, измеренная по sin²θ_W (журнал `track31-doc` §105).
Окно тонких — самодуальный куб (§101); цепочка Ц2 (дублет, вещественный бидублет) с опытными α, sin²θ_W, α_s требует на шаге ломки отношение α₄/α_L = 0.8615 (§100).
Ищем ρ*, где кристалл его даёт, — это измерение последнего свободного числа кристалла. При ρ* всё остальное — без свободы: алфавит, число меток, шаги ā₄ (все события) и a (слой меток),
размер тонкого пространства и ℓ_P по Калуце — Клейну (в единицах мира) ⇒ шаг в планковских длинах; сравнение с приборами гравитации."""
import os, sys, math, numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3_31 import numbers
from g2_31 import r_of_rho, rho_of_r

def stats(rho, k=6):
    r = r_of_rho(rho); c, cp = numbers(-r, r, -r, r); m = len(c); I = np.indices((m,) * k).reshape(k, -1).T
    Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; R2 = r * r - Q[ok]; V = R2 ** 2; Z = V.sum()
    x2 = (V * R2).sum() / 6 / Z; y2 = (V[:, None] * cp[I] ** 2).sum() / k / Z
    rho4 = (math.pi ** 2 / 2) * Z / 25; rho_l = (math.pi ** 2 / 2) * r ** 4 / 25
    return dict(r=r, alph=np.sort(np.round(c, 3)), labels=len(I), ratio=x2 / y2, y2=y2, a4=rho4 ** -0.25, a=rho_l ** -0.25, Neff=rho4 / rho_l)

if __name__ == '__main__':
    target, ainv4 = 0.8615, 55.43
    # ступени алфавита самодуального куба: значения y с |y| ≤ r, |y′| ≤ r входят при r = max(|y|, |y′|)
    edges = sorted({round(max(abs(a + b * 1.6180339887), abs(a + b * -0.6180339887)), 6) for a in range(-6, 7) for b in range(-6, 7)})
    edges = [e for e in edges if 1.5 < e < 2.7]
    print('Г2б. ступени алфавита (радиус входа нового значения): %s' % ', '.join('%.3f' % e for e in edges), flush=True)
    sols = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        f = lambda rho: stats(rho)['ratio'] - target
        a, b = rho_of_r(lo) * 1.0005, rho_of_r(hi) * 0.9995
        if f(a) * f(b) <= 0: sols.append(brentq(f, a, b, xtol=1e-5))
    for rs in sols:
        e = stats(rs); lP = math.sqrt(e['y2'] / (4 * ainv4))
        print('Г2б. ρ* = %.3f (r = %.3f): алфавит {%s} (%d значений), меток %d; на 4D-ячейку слоя — %.0f событий; шаг всех событий ā₄ = %.3f, слоя a = %.3f; ⟨y′²⟩ = %.3f ⇒ ℓ_P = %.4f (единицы мира) ⇒ '
              'ā₄/ℓ_P = %.2f, a/ℓ_P = %.1f, R_тонк/ℓ_P = %.1f; приборы: молекулы 0.9 (ā₄), запутанность 4.9 (нулевые моды на шаге a) … 4.9·√N = %.0f (весь 10D на шаге a)'
              % (rs, e['r'], ', '.join('%+.3f' % x for x in e['alph']), len(e['alph']), e['labels'], e['Neff'], e['a4'], e['a'], e['y2'], lP, e['a4'] / lP, e['a'] / lP, math.sqrt(e['y2']) / lP, 4.9 * math.sqrt(e['Neff'])), flush=True)
    print('Г2б-итог. Если ρ измерено по sin²θ_W, кристалл задан полностью (окно — §101, ρ — здесь); шаг по Калуце — Клейну лежит внутри вилки приборов гравитации — '
          'выбор внутри вилки (нулевые моды или весь 10D) решает кинетика на 10D-графе (пункт 8)', flush=True)
