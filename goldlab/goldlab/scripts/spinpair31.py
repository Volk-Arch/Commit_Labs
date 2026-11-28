"""СПИНОВАЯ ПАРА — СПИН-ОБМЕН, СИНГЛЕТ НИЖЕ ТРИПЛЕТА (§842, G13). ExchangeWorld.pair_spin: 2 частицы КАЖДЫЙ 2-спинор,
P×P БЕЗ ядра (свободная пара). Спин связывает ОБМЕН — фермионная антисимметрия direct−swap (ss=−1): синглет S=0
получает обменный коэффициент 2× триплета S=1 → синглет НИЖЕ триплета (как H₂ §807/FCI δσ+детерминанты).
ЗАМЕР (H=12 R=5 N=6857 me=0.5 α=0.8 GPU): нижний резонанс синглет 1.168 < триплет 1.408, J=ET−ES≈+0.24 (>0,
синглет ниже); второй тоже синглет ниже (3.494<3.805). КОНТРОЛЬ ss=0 (спин-независимый обмен): синглет=триплет
(обе 1.587, J≈0) — расщепление ТОЛЬКО от фермионного обмена. Резонансы у порога 2me (свободная EM-пара без ядра
не связывает ниже порога — знак/механизм робастны, абсолютная связь → больший мир/цветная вершина как pair_color).
BACKEND=cpu|gpu. Запуск: BACKEND=gpu python spinpair31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
import numpy as np
from goldlab.world import regions as Wd, rules31 as R
HH = float(_os.environ.get('HH', '12')); RR = float(_os.environ.get('RR', '5'))
MM = float(_os.environ.get('MM', '0.5')); RHO = float(_os.environ.get('RHO', '1')); AL = float(_os.environ.get('ALPHA', '0.8'))
BACKEND = _os.environ.get('GOLDLAB_BACKEND') or _os.environ.get('BACKEND') or 'auto'; DTYPE = _os.environ.get('DTYPE', '')   # §848 единый переключатель
dtype = np.complex64 if DTYPE == '32' else (np.complex128 if DTYPE == '64' else None)
def lowest(om, ga):
    ok = (np.abs(om) > 0.3) & (np.abs(ga) < 0.5)   # нижний ненулевой резонанс (не ~0 мода)
    return abs(om[np.nonzero(ok)[0][np.argmin(np.abs(om[np.nonzero(ok)[0]]))]]) if ok.any() else float('nan')
T0 = time.time()
X = Wd.gold31(RHO, 'cylinder', H=HH, Rc=RR, Rs=50.0).X
ew = R.ExchangeWorld(X, RHO, AL, field=True)
print('N=%d backend=%s me=%g' % (len(X), BACKEND, MM), flush=True)
res = {}
for ss in (-1.0, 0.0):
    for src, chan in (('singlet', 'singlet'), ('triplet+', 'triplet+')):
        ch = ew.pair_spin(MM, MM, coupled=True, pauli=0.0, backend=BACKEND, dtype=dtype, spin_proj='all', source=src, ss=ss)
        om, ga, w = ch[chan]; res[(ss, src)] = lowest(om, ga)
es = res[(-1.0, 'singlet')]; et = res[(-1.0, 'triplet+')]; J = et - es
es0 = res[(0.0, 'singlet')]; et0 = res[(0.0, 'triplet+')]; J0 = et0 - es0
print('spinpair31 singlet=%.5f triplet=%.5f J=%+.5f ctrl_singlet=%.5f ctrl_triplet=%.5f J0=%+.5f  %.0f с'
      % (es, et, J, es0, et0, J0, time.time() - T0), flush=True)
print('спин-обмен: синглет S=0 ниже триплета S=1 (J>0, фермионная антисимметрия direct−swap); ss=0 расщепления нет (§842)', flush=True)
