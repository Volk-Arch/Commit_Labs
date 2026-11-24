"""MATRIX-FREE одна частица (§733, вопрос пользователя «нужны ли амплитуды или достаточно порядка»).
Пропагатор G_m[x,y]=−m·j1(mτ̂)/(4πτ̂) — функция интервала, применяется к вектору по требованию с координат + разреженных связей.
N²-матрицы Cb/TAU/L/G НЕ хранятся → память O(N) вместо O(N²). Сверка с плотным каноном ExchangeWorld.single (оба поля: count/links).
Запуск: RR=5 HH=12 MM=0.5 FIELD=count python mf_single31.py. Печатает B_μ matrix-free против плотного + память."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import math, time, tracemalloc, numpy as np
from goldlab.world import regions as Wd
from goldlab.world import rules31 as R31

rho = float(_os.environ.get('RHO', '1.0')); al = float(_os.environ.get('ALPHA', '0.8'))
H = float(_os.environ.get('HH', '12.0')); R = float(_os.environ.get('RR', '5.0'))
m = float(_os.environ.get('MM', '0.5')); FIELD = _os.environ.get('FIELD', 'count')
X = Wd.gold31(rho, 'cylinder', H=H, Rc=R, Rs=50.0).X
n0 = len(X)

def run(mf):
    tracemalloc.start(); t0 = time.time()
    EW = R31.ExchangeWorld(X, rho, al, LS=1.0, Dl=0.4, TAU_COUNT=False, FIELD=FIELD, matrix_free=mf)
    w0 = EW.single(m, False)                 # свободная мода -> реф
    w1 = EW.single(m, True, ref=w0)          # связь в поле ядра
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return w0, w1, peak, time.time() - t0, EW

w0d, w1d, pd, td, EWd = run(False)
w0m, w1m, pm, tm, EWm = run(True)
Bd = w0d - w1d; Bm = w0m - w1m
dU = float(np.max(np.abs(EWm.UL - EWd.UL)))
print('N=%d R=%.1f H=%.1f m=%.3f поле=%s' % (n0, R, H, m, FIELD), flush=True)
print('  поле U: max|MF−dense|=%.2e' % dU, flush=True)
print('dense  своб=%.4f связь=%.4f B=%.4f  память=%.1f MB  %.1f с' % (w0d, w1d, Bd, pd / 1e6, td), flush=True)
print('MF     своб=%.4f связь=%.4f B=%.4f  память=%.1f MB  %.1f с' % (w0m, w1m, Bm, pm / 1e6, tm), flush=True)
print('MF B=%.4f (ω=%.4f); dense B=%.4f; diff=%.2e; память dense/mf=%.0f×' % (Bm, w1m, Bd, abs(Bm - Bd), pd / max(pm, 1)), flush=True)
