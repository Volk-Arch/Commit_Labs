"""КХД 3+1 ОДНОЙ СБОРКОЙ (§751, physics/qcd31.py — как mir.py для 1+1): динамическая масса ИЗ УРАВНЕНИЯ ЩЕЛИ (gap11,
киральная динамика выведена §64/§68) → разрыв цветной струны морем (Корнелл σ из ym31/α из геометрии) + рождение пар Швингера.
Масса лёгкого кварка НЕ сканируется руками — берётся из щели. Запуск: python qcd31_31.py."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.physics import qcd31 as Q

T0 = time.time()
M, cond, res = Q.dynamical_mass()
print('qcd31_31 киральная щель (gap11, m=0): динамическая масса M=%.4f, конденсат %.4f (−1/√6=%.4f), невязка %.1e   %.0f с' % (
    M, cond, -1 / 6 ** 0.5, res, time.time() - T0), flush=True)
Ds, ep = Q.string_break(M)
print('qcd31_31 разрыв струны морем: E₁=%.4f (2E₁=%.4f), D*/a=%.2f (V(D*)=%.4f); σa²=%.4f α=%.4f (ym31/геометрия)   %.0f с' % (
    ep, 2 * ep, Ds, Q.cornell(Ds), Q.SIGMA_A2, Q.ALPHA, time.time() - T0), flush=True)
for Ef in (0.2, 0.4, 0.6):
    print('   Швингер gE=%.2f: w=%.4f (рождение пар 3+1, pairs31_order)' % (Ef, Q.schwinger_rate(Ef, M)), flush=True)
print('qcd31_31 итог: КХД 3+1 одной сборкой — масса из киральной щели (выведена), струна Корнелла (σ/α выведены) рвётся морем при D*/a=%.2f (~1 фм); рождение пар Швингера. Куски сведены в physics/qcd31.py для интеграции в движок; полная динамическая эволюция YM+фермионы — следующий шаг' % Ds, flush=True)
