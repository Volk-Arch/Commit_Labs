"""G1 калибровочный тест БЕЗ СРЕЗОВ (§704): частота связанного состояния — из ВРЕМЕННОГО СИГНАЛА отклика пропагатора у ядра
(мировая линия, не пространственный срез), гармоническая инверсия. Канон (вершина из счёта), вставка при E, неподвижная точка ω(E)=E.
Критерий без подгонок (§48, тождество Уорда): постоянный сдвиг δU обязан сдвинуть уровень РОВНО на δU (dE/dδU=1).
Статус OPEN (§48/§49): замер цилиндр R=11 H=20 m=1/τ² даёт dE/dδU≈0.6–0.7 (<1) во всех конфигурациях (срезы/без, a=0.5/1) —
дело в приборе/окне чтения (§49: отклик 0.96→0.54–0.71 при H=20→36), не в срезах и не в силе поля. Ромб с сильным полем расходится
(m²<0 у ядра, §48). Остаток: причинно-выпуклый мир (лифт ℤ⁸, свёртка FFT) + прибор → dE/dδU=1. Срезы НЕ нужны (§704)."""
import os as _os, sys as _sys, time, math
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import rules31 as R
from goldlab.instruments import atom31f as Af
from goldlab.instruments import hinv as Hv
T0 = time.time()
rho = float(_os.environ.get('RHO', '1')); M = 1.0 / ((1 + 5 ** 0.5) / 2) ** 2
al = float(_os.environ.get('AL', '0.6')); a = float(_os.environ.get('AA', '0.5'))
Hc = float(_os.environ.get('HC', '20')); RR = float(_os.environ.get('RR', '11'))
Af.AL = al
X = Af.make_world(rho, Hc, RR); r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; n = len(X)
W = R.World(X, rho, M, Hc, RR)
U0 = -al / np.sqrt(r * r + a * a)
core = r < 1.0; dtb = 0.5; ed = np.arange(1.0, Hc - 1.0, dtb); kb = np.digitize(t, ed) - 1
def omega(E, U):
    phi = W.run(-(2 * E * U - U * U))                  # канон-марш, вершина из счёта; источник at.src()
    ok = core & (kb >= 0) & (kb < len(ed) - 1)
    Y = np.bincount(kb[ok], phi[ok].real, minlength=len(ed) - 1) + 1j * np.bincount(kb[ok], phi[ok].imag, minlength=len(ed) - 1)
    cnt = np.bincount(kb[ok], minlength=len(ed) - 1); Y = Y / np.maximum(cnt, 1)
    om, ga, w = Hv.pencil(Y[None, :], dtb, 10)
    okm = (np.abs(om) > 0.3 * M) & (np.abs(om) < 1.15 * M) & (np.abs(ga) < 0.3)
    if not okm.any(): return np.nan
    return abs(om[np.nonzero(okm)[0][np.argmin(np.abs(ga[okm]))]])
def level(U):
    return Af._fixed_point(lambda E: omega(E, U), 0.85 * M, tol=3e-4, it=6)
E0 = level(U0)
print('ρ=%g N=%d m=1/τ²=%.4f a=%g БЕЗ СРЕЗОВ (сигнал у ядра): E0=%.5f (эталон 0.30792)   %.0f с' % (rho, n, M, a, E0, time.time() - T0), flush=True)
for dU in (0.05, -0.05):
    E1 = level(U0 + dU)
    print('  δU=%+.2f: E=%.5f  сдвиг=%.5f  dE/dδU=%.3f (цель 1)   %.0f с' % (dU, E1, E1 - E0, (E1 - E0) / dU, time.time() - T0), flush=True)
print('калибровочный тест без срезов (§704, OPEN §48/§49): готово', flush=True)