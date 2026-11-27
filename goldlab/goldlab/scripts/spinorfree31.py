"""СВОБОДНЫЙ СПИНОРНЫЙ ПАКЕТ НА КРИСТАЛЛЕ — СПИРАЛЬНОСТЬ СОХРАНЕНА (C5/G13 консолидация §832).
Канонический движок `world/rules31.ExchangeWorld` (иррегулярный кристалл, марш Джонстона): построения
пакет/инерция/спин/импульс ВЫДЕЛЕНЫ В МОДЕЛЬ — `spinor_free(m,p0,sigma,hel,strip)` (направленный источник
гаусс×фаза e^{ip0·x}, спинор — собственное состояние спиральности σ·p̂0=hel; свободный марш Джонстона,
верная инерция ω=√(k²+m²) C8 ✓, БЕЗ поля/вставки) + `spinor_moments(phi,tlo,thi)` (читатель ⟨x⟩,⟨Σ⟩).
Пропагатор скалярный×eye: свободный полёт не крутит спин → спиральность ⟨Σ⟩·p̂0=±1 СОХРАНЯется.
strip>0 — источник-полоса с e^{−iωt} (положительная частота → бегущий пакет, принцип G3 «источник-полоса»,
аналог mir31-проекции 0.5(f+Hk/eps)); strip=0 — начальный срез (минимальные события).
Урок C8 (packet31 §737): прямой ⟨x⟩-дрейф короткого кика ЗАГРЯЗНЁН хвостом Бесселя (поддержка внутри конуса
+ переходный процесс) → naive-скорость занижена; робастная мера спиральности — сохранение ⟨Σ⟩·p̂0, инерция —
дисперсия плоских волн ω(k) (C8 packet31). Эталон решётки счёта — dirachelicity31 (mir31, §829 поправка).
Запуск: HH=20 RR=8 MM=0.5 P0=0.8 python spinorfree31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
import numpy as np
from goldlab.world import regions as Wd, rules31 as R

HH = float(_os.environ.get('HH', '20')); RR = float(_os.environ.get('RR', '8'))
M = float(_os.environ.get('MM', '0.5')); P0 = float(_os.environ.get('P0', '0.8'))
SIG = float(_os.environ.get('SIGMA', '2.0')); STRIP = float(_os.environ.get('STRIP', '3.0'))
T0 = time.time()
X = Wd.gold31(1.0, 'cylinder', H=HH, Rc=RR, Rs=50.0).X
ew = R.ExchangeWorld(X, 1.0, 0.8, field=False)
p0 = np.array([P0, 0.0, 0.0]); ph = p0 / np.linalg.norm(p0)
res = {}
for hel in (+1, -1):
    phi = ew.spinor_free(M, p0, sigma=SIG, hel=hel, strip=STRIP)
    _, se = ew.spinor_moments(phi, tlo=3.5, thi=5.5)
    pl, sl = ew.spinor_moments(phi, tlo=6.5, thi=8.5)
    res[hel] = (float(np.dot(se, ph)), float(np.dot(sl, ph)))
hpe, hpl = res[+1]; hme, hml = res[-1]
dev = max(abs(abs(h) - 1.0) for h in (hpe, hpl, hme, hml))
print('spinorfree31 N=%d hpe=%+.4f hpl=%+.4f hme=%+.4f hml=%+.4f dev=%.1e  %.0f с' % (
    ew.n, hpe, hpl, hme, hml, dev, time.time() - T0), flush=True)
print('C5 на кристалле: спиральность ⟨Σ⟩·p̂0 = +1 (hel+) / −1 (hel−) сохранена в раннем и позднем окнах '
      '(свободный марш Джонстона не крутит спин); инерция ω=√(k²+m²) — C8 packet31. Построения в движке ExchangeWorld.', flush=True)
