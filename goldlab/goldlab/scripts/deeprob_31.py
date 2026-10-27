"""Устойчивость лестницы массы-дефекта (журнал `track31-doc` §214): нули семейства из оператора порядка (`ovd1c6_31`) при другом радиусе тонкого окна RTHIN; профиль нулей по меткам и лестница
m_k/m_0 = Σ P(r_k² − |y′|²)₊ / Σ P(r_0² − |y′|²)₊ (фермион, §211), r_k = RTHIN·τ^{−k}."""
import os, sys, math, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
src = open(os.path.join(_D, 'ovd1c6_31.py'), encoding='utf-8').read()
exec(compile(src, 'ovd1c6_31.py', 'exec'))
RB = float(os.environ.get('RTHIN', r)); yp2 = (cp[I] ** 2).sum(1); P = dens / dens.sum()
ref = None; out = []
for k in range(4):
    s1 = (P * np.clip((RB * TAU ** (-k)) ** 2 - yp2, 0, None)).sum(); ref = s1 if ref is None else ref; out.append(s1 / ref)
print('RTHIN = %.3f: меток %d, нулей %d; доля нулей в центре %.2e; лестница (фермион) %s' % (RB, n, tot0, P[yp2 < 1e-9].sum(), ' : '.join('%.3e' % x for x in out)), flush=True)
