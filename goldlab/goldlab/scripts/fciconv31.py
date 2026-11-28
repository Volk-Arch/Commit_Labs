"""СХОДИМОСТЬ FCI-ПРИБОРА резольвенты (G7, §854): связь H/He по R (конечная область) и nb (базис орбиталей).
Один атом — два прибора (§776): марш = механизм/динамика (пакет), резольвента atom_fci = чистые стационарные
собственные состояния. Этот скрипт показывает, что прибор САМОСХОДИТСЯ: мир строим ОДИН раз на R
(dist=False, full=False — atom_fci нужны только моды полосы), на каждом мире связь H (Z=1,N=1) и He (Z=2,N=2).
Остаток по R (и сдвиг полосы Kres) — конечная область/полоса → G9/A4, НЕ ошибка прибора. R=16 не нужен
(стена nA~R^3: R=12 nA=9211 build ~115 с; связь стабилизируется к R=9-12). H₂ тем же FCI — §807 (molengine31).
Запуск: python fciconv31.py (NB=14 ALPHA=0.8 MM=1.0). Печатает B H/He на R=6/9/12 и остатки сходимости R9->R12."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent

al = float(_os.environ.get('ALPHA', '0.8')); m = float(_os.environ.get('MM', '1.0'))
nb = int(_os.environ.get('NB', '14'))
res = {}
for R in (6.0, 9.0, 12.0):
    t = time.time()
    W = slice_build(1.0, R + 3.0, R, 3.0, cache=None, dist=False, full=False)
    Bh, _ = resolvent.atom_fci(W, m, al, 1, 1, nb=nb)
    Bhe, _ = resolvent.atom_fci(W, m, al, 2, 2, nb=nb)
    res[R] = (Bh, Bhe)
    print('R=%.0f nA=%d Kres=%.2f build=%.1fs  H B=%.5f  He B=%.5f' % (R, W['nA'], W['Kres'], time.time() - t, Bh, Bhe), flush=True)
dH = abs(res[12.0][0] - res[9.0][0]); dHe = abs(res[12.0][1] - res[9.0][1])
print('FCIconv H R9=%.5f R12=%.5f dH=%.5f; He R9=%.5f R12=%.5f dHe=%.5f' % (res[9.0][0], res[12.0][0], dH, res[9.0][1], res[12.0][1], dHe), flush=True)