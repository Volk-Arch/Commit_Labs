"""ЦВЕТНОЙ ГЕЛИЙ — МНОГОКВАРКОВЫЙ МАРШ НА ДВИЖКЕ (§801, G4/C3): 2 кварка + цветной источник Zc, глюонный обмен
(цветной синглет, притяжение +C_F·α_s). ExchangeWorld.helium_color — цветная вершина на каноническом helium (§724):
та же фаза из счёта (одетый GN) + обмен на связях, vtx_ee=+LS·16π·C_F·α_s·mq²·0.5·c/rho² вместо EM −me²·al. НЕ новый
марш. Основная мода ниже порога 2mq. Кварконий (2 тела) — pair_color §797; здесь 3 тела (2q+источник). Юзкейс (§761):
мир Run/launch, метод движка helium_color + helium (EM-сравнение). Запуск: python heengine31.py [MQ ALPHA_S HH RR]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import rules31 as R31

T0 = time.time()
mq = float(_os.environ.get('MQ', '1.0')); alpha_s = float(_os.environ.get('ALPHA_S', '0.4'))
H = float(_os.environ.get('HH', '12')); RR = float(_os.environ.get('RR', '5')); rho = float(_os.environ.get('RHO', '1'))
BACKEND = _os.environ.get('GOLDLAB_BACKEND') or _os.environ.get('BACKEND') or 'auto'; DTYPE = _os.environ.get('DTYPE', '')   # §848 единый переключатель (auto=GPU марш)
dtype = np.complex64 if DTYPE == '32' else (np.complex128 if DTYPE == '64' else None)
run = R31.Run(rho=rho, al=0.8, H=H, R=RR, LS=1.0, Dl=0.4, LAMG=0.75, m=mq, sort='u', field=True)
ew = R31.launch(run)
w0 = ew.helium(mq, Z=2.0, ee=False, backend=BACKEND, dtype=dtype)   # EM без e–e (2 независимых H-подобных)
w1 = ew.helium(mq, Z=2.0, ee=True, backend=BACKEND, dtype=dtype)    # EM с e–e (отталкивание)
wc = ew.helium_by_sort('u', me=mq, alpha_s=alpha_s, Zc=2.0, backend=BACKEND, dtype=dtype)   # единый цвет по сорту (§802): кварк → глюонный обмен
B0 = 2 * mq - w0; B1 = 2 * mq - w1; Bc = 2 * mq - wc
print('heengine31 цветной гелий: N=%d mq=%.2f α_s=%.2f; EM без e–e ω=%.4f B=%.4f; EM с e–e ω=%.4f B=%.4f (e–e сдвиг %.4f)   %.0f с' % (
    ew.n, mq, alpha_s, w0, B0, w1, B1, B0 - B1, time.time() - T0), flush=True)
print('heengine31 ЦВЕТНОЙ (2q+источник, глюонный обмен): ω=%.4f B=%.4f; цветной сдвиг против EM без e–e=%.4f   %.0f с' % (
    wc, Bc, Bc - B0, time.time() - T0), flush=True)
print('heengine31 итог: цветной гелий связывает 2q+источник (B=%.4f), глюонный обмен на каноническом helium (helium_color), не новый марш; многокварковый цветной марш (§801)   %.0f с' % (
    Bc, time.time() - T0), flush=True)
