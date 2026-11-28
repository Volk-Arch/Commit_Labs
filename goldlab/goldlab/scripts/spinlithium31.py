"""СПИНОВЫЙ ЛИТИЙ — МНОГОКВАРКОВЫЙ СПИН P³ (§841, G13). ExchangeWorld.lithium_spin: 3 электрона, КАЖДЫЙ 2-спинор,
+ ядро Z=3. Reusable-ядро helium_spin (§838/§839): _spinor_Bm + _dress_spinor (GN_s=(I−G·Bm)⁻¹·G блочный),
e–N одевание всех трёх, e–e обмен 1–2/1–3 на связях со спинорными индексами Vm[x1,s1,x2,s2,x3,s3] (8n³).
pauli=0 → ТОЧНО скалярный lithium (проверка); pauli=1 → спин-орбита (основная s-состояния L=0 → сдвиг ≈0).
FP32 (§839): complex64 N=594 Vm ~13.4 ГБ ВЛЕЗАЕТ в GPU 16 ГБ (стена 27 ГБ complex128 снята), марш ~12 с (vs CPU 81 с).
BACKEND=cpu|gpu. Запуск: BACKEND=gpu MM=1 EE=1 python spinlithium31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
import numpy as np
from goldlab.world import regions as Wd, rules31 as R
HH = float(_os.environ.get('HH', '8')); RR = float(_os.environ.get('RR', '2.5'))
MM = float(_os.environ.get('MM', '1.0')); RHO = float(_os.environ.get('RHO', '1')); AL = float(_os.environ.get('ALPHA', '0.8'))
EE = _os.environ.get('EE', '1') == '1'
BACKEND = _os.environ.get('GOLDLAB_BACKEND') or _os.environ.get('BACKEND') or 'auto'; DTYPE = _os.environ.get('DTYPE', '')   # §848 единый переключатель
dtype = np.complex64 if DTYPE == '32' else (np.complex128 if DTYPE == '64' else None)
T0 = time.time()
X = Wd.gold31(RHO, 'cylinder', H=HH, Rc=RR, Rs=50.0).X
ew = R.ExchangeWorld(X, RHO, AL, field=True)
print('N=%d backend=%s me=%g ee=%s' % (len(X), BACKEND, MM, EE), flush=True)
E0 = ew.lithium_spin(MM, Z=3.0, ee=EE, pauli=0.0, backend=BACKEND, dtype=dtype)
E1 = ew.lithium_spin(MM, Z=3.0, ee=EE, pauli=1.0, backend=BACKEND, dtype=dtype)
print('spinlithium31 pauli0=%.5f pauli1=%.5f spin_shift=%+.5f  %.0f с' % (E0, E1, E1 - E0, time.time() - T0), flush=True)
print('многокварковый спин P³: pauli0=скалярный литий (проверка), pauli1 спин-орбита (основная L=0 → ≈0, §841)', flush=True)
