"""ЭВОЛЮЦИЯ НА МОДАХ РЕЗОЛЬВЕНТЫ — кристалл-нативная динамика БЕЗ N³ и БЕЗ среза-динамики (перенос механизма mir.evolve).
Водород: суперпозиция 1s+2p, облако колеблется ⟨x⟩(t) на зазоре энергий, норма точна. Окно-антицепь читается ОДИН раз
и ФИКСИРОВАНО (законное окно чтения §773); эволюционируются nlev коэффициентов мод, не N³-буфер. Срез НЕ перестраивается
из вещества — срез-как-динамика (§723/§770) остаётся отвергнутым, перенесено только чтение+эволюция на прочитанных модах.
Запуск: python modeevolve31.py [RR]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent

T0 = time.time()
R = float(_os.environ.get('RR', '9.0')); m = 1.0; al = 0.8
W = slice_build(1.0, R + 3.0, R, 3.0, cache=None, dist=False, full=True)
U = resolvent.field(W, al)
ev, rmean, EV = resolvent.levels(W, m, U, nlev=8)
xA = W['XA'][:, 1:] - W['xc'][1:]; x = xA[:, 0]
dip = [abs(np.vdot(EV[:, 0], x * EV[:, j])) for j in range(1, 6)]
j = 1 + int(np.argmax(dip)); gap = ev[j] - ev[0]
psi0 = (EV[:, 0] + EV[:, j]) / np.sqrt(2)
ts = np.linspace(0, 2 * (2 * np.pi / gap), 241)
psit = resolvent.evolve(W, m, psi0, ts, U, nlev=8)
norm = (np.abs(psit) ** 2).sum(1)
xt = (np.abs(psit) ** 2) @ x
dt = ts[1] - ts[0]; sp = np.abs(np.fft.rfft(xt - xt.mean())); fr = np.fft.rfftfreq(len(ts), dt)
wpeak = 2 * np.pi * fr[1:][np.argmax(sp[1:])]
print('modeevolve31 эволюция на модах резольвенты (водород 1s+2p, R=%.0f nA=%d, зазор E=%.4f):' % (R, W['nA'], gap), flush=True)
print('  частота/зазор=%.4f норма-откл=%.2e амплитуда-x=%.4f   %.0f с' % (
    wpeak / gap, float(np.abs(norm - 1).max()), 0.5 * (xt.max() - xt.min()), time.time() - T0), flush=True)
print('  окно-антицепь фиксировано (чтение §773), эволюция коэффициентов мод не N³; срез-динамика не перенесена   %.0f с' % (time.time() - T0), flush=True)
