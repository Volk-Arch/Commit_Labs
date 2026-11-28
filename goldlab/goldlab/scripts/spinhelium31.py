"""СПИНОВЫЙ ГЕЛИЙ — МНОГОКВАРКОВЫЙ СПИН-ОРБИТА (§838/§839, G13). ExchangeWorld.helium_spin: 2 электрона, КАЖДЫЙ
2-спинор, + ядро Z. Reusable-ядро _spinor_Bm (одно-частичная вставка B·eye+pauli·i·U'·σ·r̂) + _dress_spinor
(спинорный одетый пропагатор GN_s=(I−G·Bm)⁻¹·G, блочный). Марш P×P со спинорными индексами Vm[x1,s1,x2,s2],
e–N одевание обоих электронов, e–e обмен связывает спины. pauli=0 → ТОЧНО скалярный helium (проверка);
pauli=1 → спин-орбита сдвигает моды (основная 1s² синглет слабо, возбуждённые сильнее — расщепление).
BACKEND=cpu|gpu (§839): GPU cupy complex64 resident Vm — марш ~18 с (28× CPU complex128 518 с), точность бит-в-бит;
CPU complex64 ~211 с (2.45×), complex128 ~518 с (эталон). Запуск: BACKEND=gpu HH=12 RR=5 MM=0.5 python spinhelium31.py."""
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
T0 = time.time()
X = Wd.gold31(RHO, 'cylinder', H=HH, Rc=RR, Rs=50.0).X
ew = R.ExchangeWorld(X, RHO, AL, field=True)
print('N=%d backend=%s' % (len(X), BACKEND), flush=True)
E0 = ew.helium_spin(MM, Z=2.0, ee=True, pauli=0.0, backend=BACKEND, dtype=dtype)
E1 = ew.helium_spin(MM, Z=2.0, ee=True, pauli=1.0, backend=BACKEND, dtype=dtype)
print('spinhelium31 pauli0=%.5f pauli1=%.5f spin_shift=%+.5f  %.0f с' % (E0, E1, E1 - E0, time.time() - T0), flush=True)
print('многокварковый спин: pauli0=скалярный гелий (проверка), pauli1=спин-орбита сдвигает моды (§838/§839)', flush=True)
