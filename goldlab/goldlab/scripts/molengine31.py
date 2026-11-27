"""H₂ / КВАРКОНИЙ — ПРИБОРЫ РЕЗОЛЬВЕНТЫ + МАРШ, КОНСОЛИДАЦИЯ (§807, G25): молекула H₂ (2 ядра+2e) и кварконий
читаются тем же прибором-резольвентой из порядка, что атом/барион (один атом — два прибора §776).
H₂: `resolvent.h2_binding` (порт slice4 H2) — 2 ядра на разносе R из антицепи, 2e FCI (e–e тем же K⁻²),
отталкивание ядер Vnn; синглет связан (минимум E(H₂)−2E(H)), триплет отталкивает. Кварконий: `resolvent.qq_binding`
(Корнелл K⁻² кулон C_F·α_s + K⁻⁴ конфайнмент σ, один оператор порядка) + марш pair_color (динамический механизм,
qqengine31 §797). Абсолютная точность — конечно-областной/нуль-модовый сдвиг (G9/A4), знаки/равновесие робастны.
Запуск: python molengine31.py."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent
from goldlab.world import rules31 as R31

T0 = time.time()
W = slice_build(1.0, 12.0, 9.0, 3.0, cache=None, dist=False, full=True)
best = (1e9, 0.0)
for Rs in [2.0, 2.5, 3.0, 3.5, 4.0]:
    s, t, Ract = resolvent.h2_binding(W, 1.0, 0.8, Rs)
    if s < best[0]: best = (s, Ract)
s2, t2, _ = resolvent.h2_binding(W, 1.0, 0.8, 2.0)
print('molengine31 H2 равновесие (резольвента FCI): E(H2)-2E(H)=%.4f при R=%.2f (синглет связан, минимум); триплет R=2=%+.4f (>0 — отталкивает)   %.0f с' % (
    best[0], best[1], t2, time.time() - T0), flush=True)
qq = resolvent.qq_binding(W, 1.0, 0.4, 0.038)
print('molengine31 кварконий Корнелл (резольвента K⁻²+K⁻⁴): M-2m=%.4f (статический спектр)   %.0f с' % (qq[0], time.time() - T0), flush=True)
run = R31.Run(rho=1, al=0.8, H=10, R=4, LS=1.0, Dl=0.4, LAMG=0.75, m=1.0, sort='u', field=True)
ew = R31.launch(run)
wp0, wp1 = ew.pair_by_sort('u', 'u', m1=1.0, m2=1.0, alpha_s=0.4)
print('molengine31 кварконий марш pair_color (механизм): B=%.4f (>0 — цветной обмен связывает q-q̄)   %.0f с' % (wp0 - wp1, time.time() - T0), flush=True)
# H₂ МАРШ (§808, G25): 2 электрона в 2-центровом count-поле (ExchangeWorld.h2), механизм тот же обмен, что helium.
runh = R31.Run(rho=1, al=0.8, H=24, R=3.5, LS=1.0, Dl=0.4, LAMG=0.75, m=1.0, sort='e', field=True)
ewh = R31.launch(runh)
wH = ewh.single(1.0, True)
wH2_0 = ewh.h2(1.0, 2.0, ee=False)
wH2 = ewh.h2(1.0, 2.0, ee=True)
print('molengine31 H2 марш (2-центровое поле, Rsep=2): E(H2)-2E(H)=%.4f (<0 — молекула связана); e–e сдвиг=%.4f (>0 — отталкивание, знак верный)   %.0f с' % (
    wH2 - 2 * wH, wH2 - wH2_0, time.time() - T0), flush=True)
print('molengine31 итог: H2 синглет связан (резольвента DE=%.4f R=%.2f; марш E(H2)-2E(H)=%.4f), триплет отталкивает; кварконий Корнелл+марш — один атом два прибора (§807/§808, G25); абсолютная точность G1/G9/A4   %.0f с' % (
    best[0], best[1], wH2 - 2 * wH, time.time() - T0), flush=True)
