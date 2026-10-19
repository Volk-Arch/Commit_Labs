"""Цвет-1+1, эталон (трек Г8): мезоны т’Хоофта — КХД₂ при большом числе цветов N. Цветной синглет кварк + антикварк, линейный обмен, аннигиляции нет
(подавлена 1/N). Это наш решатель Бергкноффа без аннигиляционного члена (schwinger_lf.solve(..., annihilation=False)), единицы g² = g_s²N/π:
  μ²φ = (m² − g²)(1/x + 1/(1 − x))φ − g² P∫φ(y)/(x − y)² dy.
В координатах это потенциал синглета V = (πg²/2)|r| (кулон 1+1 с цветовым множителем C_F → N/2). Сверка с парой «без пар» (Солпитер 2√(p² + m²) + (π/2)g²|r|):
тяжёлые кварки должны совпасть по M − 2m, лёгкие — нет (у т’Хоофта при m → 0 пион безмассовый: это вакуум, конденсат, его «без пар» нет)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, numpy as np
sys.path.insert(0, _HERE)
from schwinger_lf import solve
from salpeter_ref import levels
def thooft(m, k=3, nb=16, nq=500):
    """M_n (в единицах g) для равных масс; решатель возвращает три низших μ², чётные и нечётные по x ↔ 1 − x вместе."""
    mu2, _ = solve(m, nb, nq, annihilation=False); return np.sqrt(np.maximum(mu2[:k], 0))
if __name__ == '__main__':
    print('m — масса кварка в единицах g (у т’Хоофта голая масса m₀² = m² + g²: член −g² — кулоновская «самоэнергия» кварка, у пары «без пар» её нет)')
    print('m/g | т’Хоофт M₀, M₁, M₂ | M₀ − 2m: т’Хоофт / «без пар» (Солпитер, V = (π/2)g²|r|) | расхождение')
    for m in (0.0, 0.5, 1.0, 2.0, 3.5, 5.0):
        M = thooft(math.sqrt(m * m + 1)); sal = levels(math.pi / 2, [m, m], N=1024, Lb=40.0)[0] - 2 * m if m > 0 else float('nan')
        print('%4.1f | %s | %+.4f / %+.4f | %+.1f %%' % (m, ' '.join('%.4f' % v for v in M), M[0] - 2 * m, sal, 100 * (sal - (M[0] - 2 * m)) / (M[0] - 2 * m) if m > 0 else float('nan')), flush=True)
    M = thooft(0.0); print('голая масса 0 (киральный предел): M₀ = %.4f — безмассовый «пион» (вакуум; у пары «без пар» его нет)' % M[0])
