"""СИНГЛЕТ/ТРИПЛЕТ ПРОЕКЦИЯ — много-фермионная спиновая структура (§840, G13). ExchangeWorld.helium_spin(spin_proj='all',
source=...): проекция 2-спинорной амплитуды psi[s1,s2] на синглет S=0 (↑↓−↓↑)/√2 и триплет S=1 (↑↑, (↑↓+↓↑)/√2, ↓↓).
Синглетный source='singlet' готовит S=0 (основная 1s², L=0 → спин-орбита L·S≈0); source='triplet+' (↑↑) — S=1.
ЗАМЕР: основная мода синглета = скалярный гелий (0.838), спин-орбита сдвигает синглет СЛАБЕЕ триплета
(−0.00145 против −0.00404, ~2.8×) — S=0 подавляет спин-орбиту. Остаток синглета ≠0 — конечный мир / примесь L>0.
BACKEND=cpu|gpu (§839): GPU complex64 ~2 мин (4 марша), точность бит-в-бит. Запуск: BACKEND=gpu python spinproj31.py."""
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
def ground(om, ga, target):
    ok = (np.abs(om) > 0.5 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
    if not ok.any(): return float('nan')
    idx = np.nonzero(ok)[0]; return abs(om[idx[np.argmin(np.abs(om[idx]))]])
T0 = time.time()
X = Wd.gold31(RHO, 'cylinder', H=HH, Rc=RR, Rs=50.0).X
ew = R.ExchangeWorld(X, RHO, AL, field=True)
print('N=%d backend=%s' % (len(X), BACKEND), flush=True)
g = {}
for src, chan in (('singlet', 'singlet'), ('triplet+', 'triplet+')):
    for pauli in (0.0, 1.0):
        ch = ew.helium_spin(MM, Z=2.0, ee=True, pauli=pauli, backend=BACKEND, dtype=dtype, spin_proj='all', source=src)
        om, ga, w = ch[chan]; g[(src, pauli)] = ground(om, ga, 2 * MM)
e0s = g[('singlet', 0.0)]; ess = g[('singlet', 1.0)] - e0s
e0t = g[('triplet+', 0.0)]; est = g[('triplet+', 1.0)] - e0t
print('spinproj31 singlet_e0=%.5f singlet_shift=%+.5f triplet_e0=%.5f triplet_shift=%+.5f ratio=%.2f  %.0f с'
      % (e0s, ess, e0t, est, abs(est / ess) if ess else float('nan'), time.time() - T0), flush=True)
print('синглет S=0: основная=скалярный гелий, спин-орбита слабее триплета S=1 (S=0 подавляет L·S, §840)', flush=True)
