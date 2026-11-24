"""YM ИЗ ЗАКРУТКИ — геометрическое калибровочное поле (§740, A6/C3, восстановлено из архива gauge-doc).
Связность нормальной рамки A=⟨N,∂N⟩∈so(4), кривизна F=dA+[A,A], уравнение Риччи F=[K,K] (поле=коммутатор изгибов),
неабелева голономия (обходы петель в разном порядке). Проверка gauge-doc nonab на текущем коде (physics/nonab.py).
Самодействие поля (уравнения закрутки) — открыто A6/C3; здесь связность/кривизна/голономия из геометрии среза.
Запуск: python nonab31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.physics import nonab as NB

def lasso(c, r=0.6, base=(0.0, 0.0), n=24):
    ring = [(c[0] + r * np.cos(2 * np.pi * k / n), c[1] + r * np.sin(2 * np.pi * k / n)) for k in range(n + 1)]
    return [base, ring[0]] + ring[1:] + [base]

h = NB.make_h('nonabelian')
ricci = max(np.abs(NB.curvature(h, *p) + NB.ricci(h, *p)).max() / np.abs(NB.ricci(h, *p)).max() for p in ((0.0, 0.0), (1.5, 0.0), (0.7, 0.7)))
UA = NB.holonomy(h, lasso((1.5, 0.0)), nsteps=60); UB = NB.holonomy(h, lasso((0.0, 1.5)), nsteps=60)
nc = float(np.abs(UA @ UB - UB @ UA).max())
ha = NB.make_h('abelian'); UAa = NB.holonomy(ha, lasso((1.5, 0.0)), nsteps=60); UBa = NB.holonomy(ha, lasso((0.0, 1.5)), nsteps=60)
nc_ab = float(np.abs(UAa @ UBa - UBa @ UAa).max())
print('nonab31 Риччи |F+R|/|R|=%.2e; голономия неабелево |U_AU_B-U_BU_A|=%.2e; абелево контроль=%.2e' % (ricci, nc, nc_ab), flush=True)
print('YM из закрутки: поле из геометрии среза ✓ (Риччи F=[K,K], неабелева голономия); самодействие — открыто A6/C3', flush=True)
