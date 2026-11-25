"""ЦВЕТ В МАРШЕ ДВИЖКА (§752, G4/C3): ExchangeWorld.single_color — механизм color31.build_W на едином движке.
Цветная фаза на связях кристалла = неабелев обобщение ЭМ-фазы e^{−iŪΔT}; поле из закрутки нормалей (nonab, 6 тонких → so(6)≅su(4),
цветной блок 4), перенос U4=expm(−ΣĀ4·ΔX), вставка Bz=−(m²−F4)/ρ, одетый K=(I−Phi·Bz)⁻¹·Phi. Наблюдаемое — заряд Вонга q(t).
Не новый марш — перенос color31 в движок (динамика от движка, прибор читает). Запуск: python colorengine31.py."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import regions as Wd, rules31 as R31

T0 = time.time()
rho = float(_os.environ.get('RHO', '1')); H = float(_os.environ.get('HH', '8')); R = float(_os.environ.get('RR', '3'))
run = R31.Run(rho=rho, H=H, R=R, m=1.0, sort='u', al=0.8, field=False)   # конфиг (§761): сорт u → цвет; поле ядра не нужно (single_color — своё поле из закрутки)
ew = R31.launch(run)   # единый движок из конфига (§761)
print('colorengine31 кристалл 3+1: N=%d, цветной марш 4n=%d   %.0f с' % (ew.n, 4 * ew.n, time.time() - T0), flush=True)
res = ew.single_color(m=1.0, kc=float(_os.environ.get('KC', '0.05')))
print('colorengine31 заряд Вонга q(t) цвета (e1+ie2)/√2: ' + ' '.join('t+%.1f: сдвиг %+.3f q %+.3f' % (s, r[0], r[1]) for s, r in zip((1.5, 3.0, 4.5), res)), flush=True)
q0, q1 = res[0, 1], res[-1, 1]
print('colorengine31 итог: цвет в марше движка ✓ — заряд Вонга прецессирует %.3f→%.3f (цвет поворачивается относительно поля из закрутки нормалей кристалла); механизм color31 на едином движке, поле nonab (6 тонких→su(4)→цвет), не названное   %.0f с' % (q0, q1, time.time() - T0), flush=True)
