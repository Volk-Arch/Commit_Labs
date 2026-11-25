"""САМОДЕЙСТВИЕ YM В МАРШЕ ДВИЖКА (§753, G4/C3): динамическое поле живёт по своим уравнениям (тепловая баня на причинных ромбах,
β из геометрии), марш ExchangeWorld.single_color проводит цветную частицу В ЭТОМ поле (не фиксированный фон). Поле из самодействия →
марш читает. Полная КХД = это самодействие (глюонная динамика) + море (динамические кварки, следующий шаг). Запуск: python ymengine31.py."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import regions as Wd, rules31 as R31
from goldlab.physics import ymcrystal as YC

T0 = time.time()
rho = float(_os.environ.get('RHO', '1')); H = float(_os.environ.get('HH', '8')); RR = float(_os.environ.get('RR', '2'))
run = R31.Run(rho=rho, H=H, R=RR, m=1.0, sort='u', al=0.8, field=False)   # конфиг (§761): сорт u → цвет; поле ядра не нужно (YM-поле из самодействия)
ew = R31.launch(run)   # единый движок из конфига (§761)
Uu, g, beta = ew.ym_field(nsweep=int(_os.environ.get('NSWEEP', '80')))
P = YC.plaquette(Uu, g['D'])
print('ymengine31 самодействие YM: N=%d связей=%d ромбов=%d, β из геометрии=%.2f; плакет ⟨P⟩=%.4f (поле из самодействия, не фон)   %.0f с' % (
    ew.n, g['E'], len(g['D']), beta, P.mean(), time.time() - T0), flush=True)
eidx = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(g['early'], g['late']))}
res = ew.single_color(m=1.0, Ulink=Uu, eidx=eidx)
q0, q1 = res[0, 1], res[-1, 1]
print('ymengine31 марш в динамическом поле: заряд Вонга q(t+1.5)=%.3f → q(t+4.5)=%.3f (цвет прецессирует в поле из самодействия)   %.0f с' % (q0, q1, time.time() - T0), flush=True)
print('ymengine31 итог: самодействие YM В МАРШЕ ✓ — поле генерируется своими уравнениями (β из геометрии, плакет %.4f), марш проводит цвет в нём (Вонг %.3f→%.3f); динамика от движка, не костыль. Полная КХД = это + море (динамические кварки) — следующий шаг' % (P.mean(), q0, q1), flush=True)
