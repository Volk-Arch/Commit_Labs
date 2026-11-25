"""MATRIX-FREE одна частица (§733/734, вопрос «нужны ли амплитуды или достаточно порядка»).
Единый движок ExchangeWorld: постоянное хранилище — порядок O(N) (координаты+связи), single — matrix-free марш
(пропагатор по требованию, N²-матриц нет). Сверка с плотным эталоном (временная G через Gm, BLAS-марш G[x,:x]@src).
Запуск: RR=5 HH=12 MM=0.5 FIELD=count python mf_single31.py. Печатает B_μ matrix-free против плотного эталона."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import math, time, tracemalloc, numpy as np
from goldlab.world import regions as Wd
from goldlab.world import rules31 as R31

rho = float(_os.environ.get('RHO', '1.0')); al = float(_os.environ.get('ALPHA', '0.8'))
H = float(_os.environ.get('HH', '12.0')); R = float(_os.environ.get('RR', '5.0'))
m = float(_os.environ.get('MM', '0.5'))
X = Wd.gold31(rho, 'cylinder', H=H, Rc=R, Rs=50.0).X
n0 = len(X)

tracemalloc.start()
EW = R31.ExchangeWorld(X, rho, al, LS=1.0, Dl=0.4, TAU_COUNT=False, field=True)   # ЕДИНЫЙ движок, порядок O(N); поле-галочка включена, count-модуль (§761)
_, peak_eng = tracemalloc.get_traced_memory(); tracemalloc.stop()

def dense_single(mm, coupled, ref=None):
    """плотный эталон: временная G (Gm) × фаза e^{−iŪΔT} (векторная связь §737), марш G[x,:x]@src — как фазовый single."""
    G = EW.Gm(mm); V = EW.UL; t = EW.t
    if coupled: G = G * np.exp(-0.5j * (V[:, None] + V[None, :]) * (t[:, None] - t[None, :]))
    src = np.where(t < 0.45, np.exp(-al * mm * EW.r), 0).astype(complex); phi = np.zeros(EW.n, complex)
    for x in range(EW.n): phi[x] = G[x, :x] @ src[:x]
    Y, dtb = EW.chan(phi, EW.r, t); return EW.read(Y, dtb, ref or mm, 'плотный эталон', *((0.6, 0.999) if ref else (0.7, 2.0)))

t0 = time.time(); w0m = EW.single(m, False); w1m = EW.single(m, True, ref=w0m); tm = time.time() - t0   # matrix-free O(N)
t0 = time.time(); w0d = dense_single(m, False); w1d = dense_single(m, True, w0d); td = time.time() - t0   # плотный эталон
Bd = w0d - w1d; Bm = w0m - w1m
print('N=%d R=%.1f H=%.1f m=%.3f поле=счётное (канон, модуль)' % (n0, R, H, m), flush=True)
print('движок порядок O(N): память=%.1f MB' % (peak_eng / 1e6), flush=True)
print('dense  своб=%.4f связь=%.4f B=%.4f  %.1f с' % (w0d, w1d, Bd, td), flush=True)
print('MF     своб=%.4f связь=%.4f B=%.4f  %.1f с' % (w0m, w1m, Bm, tm), flush=True)
print('MF B=%.4f (ω=%.4f); dense B=%.4f; diff=%.2e' % (Bm, w1m, Bd, abs(Bm - Bd)), flush=True)
