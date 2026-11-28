"""ТОЧНОСТЬ ГЕЛИЯ — РЫЧАГ ПОЛОСЫ Kres ЧЕРЕЗ ПЛОТНОСТЬ rho (G19, §857): НЕ сходится к непрерывному (негативный результат).
Связь FCI резольвенты He (Z=2 N=2 m=1 alpha=0.8 nb=14) при R=9, rho=1/1.5/2. Непрерывный ориентир — масштабированный
Hylleraas: кристалл-конвенция (Zα=1.6, e–e α=0.8, отношение 0.5 как He) = стандартный He ×α по длине → энергия ×α²;
B_cont = α²·2.903724 = 1.8584 (нерелятивистский Hylleraas HE_EXACT, §805 «He≈1.86»). ЗАМЕР: B немонотонна по rho
(1.156/1.328/1.191), Kres НАСЫЩАЕТСЯ ~1.9 (Вейль ломается к K=2, §7) — мельче rho НЕ поднимает полосу и НЕ сходится
к 1.86. Недобор связи (~1.16–1.33 vs 1.86) = потолок разрешения полосы Kres + конечная область → A4 (масштаб/зерно Λ),
не снимаемый rho/размером на этих масштабах. Самосходимость по R устойчива (fciconv31 §854 ~0.7%), абсолют к непрерывному
ограничен полосой. Больший мир МАРША (N³) улучшает экранированное чтение (G1), не несэкранированную калибровку (A4).
Запуск: python heconv31.py (ALPHA=0.8 NB=14)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent

al = float(_os.environ.get('ALPHA', '0.8')); nb = int(_os.environ.get('NB', '14'))
HE_EXACT = 2.903724   # нерелятивистский Hylleraas He (Z=2, α=1, m=1), магнитуда; ym.py HE_EXACT
Bcont = al * al * HE_EXACT   # масштабированный к кристалл-конвенции (энергия ×α²)
Bs = {}; Ks = {}
for rho in (1.0, 1.5, 2.0):
    t = time.time()
    W = slice_build(rho, 12.0, 9.0, 3.0, cache=None, dist=False, full=False)
    B, _ = resolvent.atom_fci(W, 1.0, al, 2, 2, nb=nb)
    Bs[rho] = B; Ks[rho] = float(W['Kres'])
    print('rho=%.1f nA=%d Kres=%.2f build=%.1fs  He B=%.5f' % (rho, W['nA'], W['Kres'], time.time() - t, B), flush=True)
spread = max(Bs.values()) - min(Bs.values())
print('HeConv B rho1=%.5f rho1.5=%.5f rho2=%.5f spread=%.5f; Kres_cap=%.2f; Bcont=%.5f' % (
    Bs[1.0], Bs[1.5], Bs[2.0], spread, max(Ks.values()), Bcont), flush=True)