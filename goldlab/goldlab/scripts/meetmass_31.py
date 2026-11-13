"""§395: масса от встречи двух цепочек (Ц4) — счёт C(k) как встречи. Нить, идущая в плоскости P = (t, x₁), меняет тень только в P′; её тень в остальных осях
(тонкая метка y′ и поперечная плоскость q′ = (x₂′, x₃′)) постоянна вдоль всей цепочки. Значит, события цепочки — мир 1+1 с окном радиуса² A − |q′|², A = R² − |y′|².
Встреча: через событие e нашей цепочки проходит поперечная нить (идёт в Q); её постоянная тень в P — это p′(e). Правило «поворот — на встрече с поперечной нитью,
глубокой в нашей плоскости» = p′(e) в круге r_k. Доля поворотов у цепочки с тенью q′: f(q′) = min(1, r_k² / (A − |q′|²)).
Проверка: средняя по цепочкам доля (вес — число событий цепочки ∝ A − |q′|²) равна P₁ = 2u − u² из C(k) точно; сумма по меткам подмира — C(k).
Печатается и разброс f по цепочкам одной метки (у разных цепочек одной частицы частота поворотов разная)."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.thin_families import tau, R2, Nt, t2, rk
lt = np.log(tau); P1 = lambda a, r2: (lambda u: 2 * u - u * u)(np.clip(a / r2, 0, 1))
def chains(A, r2, m=20000):
    s = (np.arange(m) + 0.5) / m * A                         # |q′|² равномерно по площади круга Q (плотность событий по q′ ∝ площадь)
    w = A - s; f = np.minimum(1.0, r2 / np.maximum(w, 1e-300)); return (w * f).sum() / w.sum(), f, w
if __name__ == '__main__':
    print('R² = %.3f; метки подмиров %s' % (R2, [int(Nt[t2 < rk(k)].sum()) for k in range(3)]))
    for k in (1, 2):
        Cm = Cc = 0.0; worst = 0.0
        for nk, y2 in zip(Nt, t2):
            if y2 >= rk(k): continue
            A = R2 - y2; m, f, w = chains(A, rk(k)); Cm += nk * m; Cc += nk * P1(rk(k), A); worst = max(worst, abs(m - P1(rk(k), A)))
        _, f, w = chains(R2, rk(k)); ww = w / w.sum(); mu = (ww * f).sum(); sd = np.sqrt((ww * (f - mu) ** 2).sum())
        print('k = %d: C(k) встречами %.4f, формулой §338 %.4f (наибольшее расхождение по метке %.1e); метка y′ = 0: доля поворотов по цепочкам от %.3f до %.3f, среднее %.3f, разброс ±%.0f %%'
              % (k, Cm, Cc, worst, f.min(), f.max(), mu, 100 * sd / mu))
    print('встреча: готово')
