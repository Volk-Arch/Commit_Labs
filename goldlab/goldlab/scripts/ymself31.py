"""САМОДЕЙСТВИЕ YM — петля Вильсона в поле из закрутки (§741, A6/C3; physics/nonab.py).
W(R,T)=Tr U(петля R×T)/4, V(R)=−log|W|/T — потенциал между цветовыми зарядами. Поле из геометрии среза (закрутка нормалей).
V(R) растёт с R — конфайнящая тенденция поля из закрутки; полный area-закон (линейный V=σR, струна) требует динамики YM
(сильная связь, Монте-Карло по конфигурациям) — открыто A6/C3. Здесь статическая петля в геометрическом поле.
Запуск: python ymself31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.physics import nonab as NB

h = NB.make_h('nonabelian', k=0.15, l=0.12, a=1.5)
def rect_loop(R, T, base=(0.0, 0.0)):
    bT, bx = base
    return [(bT, bx), (bT, bx + R), (bT + T, bx + R), (bT + T, bx), (bT, bx)]
V = {}
for R in (0.5, 1.0, 1.5, 2.0):
    U = NB.holonomy(h, rect_loop(R, 3.5), nsteps=50); W = np.trace(U).real / 4
    V[R] = -np.log(max(abs(W), 1e-12)) / 3.5
growth = V[2.0] / V[0.5]
print('ymself31 V(R) при T=3.5: ' + ' '.join('R=%.1f:%.4f' % (R, V[R]) for R in (0.5, 1.0, 1.5, 2.0)), flush=True)
print('ymself31 рост V(2)/V(0.5)=%.2f (конфайнящая тенденция; полный area-закон V=σR — динамика YM, открыто A6/C3)' % growth, flush=True)
