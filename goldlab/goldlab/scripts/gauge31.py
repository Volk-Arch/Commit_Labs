"""G1 калибровочный тест БЕЗ СРЕЗОВ (§704): частота связанного состояния — из ВРЕМЕННОГО СИГНАЛА отклика пропагатора у ядра
(мировая линия, не пространственный срез), гармоническая инверсия. Канон (вершина из счёта), вставка при E, неподвижная точка ω(E)=E.
G14: марш на едином движке ExchangeWorld.run (порт World.run, numba _sweep O(N·deg), бит-в-бит phi diff=0); источник гладкий exp(−al·M·r).
Критерий без подгонок (§48, тождество Уорда): постоянный сдвиг δU обязан сдвинуть уровень РОВНО на δU (dE/dδU=1).
Рабочая конфигурация §49/§705/§706 — БЕЗ тахионной сердцевины (m²_eff(0)=m²+2EU−U²>0): m=0.618, α=0.3, a=1.2, R=11 H=60.
Замер (§706, H=60, N≈335 тыс.): E0=0.60560 (НИЖЕ M=0.618 — связанное состояние читается верно), dE/dδU=0.985(+0.05)/1.047(−0.05) ≈ 1
(разброс ~3%, ≈1/H: больше периодов → разрешение). На H=36 было 0.885/1.053 (~8%), E0=0.62293 смещён вверх коротким окном.
Диагноз §49 подтверждён: при тахионной сердцевине (m=1/τ², α=0.6, a=0.5 → m²_eff(0)=−2.2) вставка даёт ложные растущие моды,
тест ломался (dE/dδU≈0.6–0.7). Без тахиона тест ~1. Срезы НЕ нужны (§704): сигнал у ядра по временным отсчётам. Связанная мода
изолирована (ампл 0.508, γ=0.0076; паразиты 3.2/5.2/6.1), выбор min|γ|/макс-амплитуды совпадают (§706). Предел 1% — НЕ прибор:
σ_E≈0.001 (0.17%), разброс dE/dδU=σ_E√2/δU усилен 1/δU=20×; слабая связь 0.0124 (гребёнок+тахион) вынуждает δU=±0.05.
Остаток до 1%: резонансный прибор (§1274, нечувствителен к паразитам) или ещё больший H (§706)."""
import os as _os, sys as _sys, time, math
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import rules31 as R
from goldlab.instruments import atom31f as Af
from goldlab.instruments import hinv as Hv
T0 = time.time()
rho = float(_os.environ.get('RHO', '1')); M = float(_os.environ.get('MM', '0.618'))
al = float(_os.environ.get('AL', '0.3')); a = float(_os.environ.get('AA', '1.2'))
Hc = float(_os.environ.get('HC', '60')); RR = float(_os.environ.get('RR', '11'))
Af.AL = al
X = Af.make_world(rho, Hc, RR); r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; n = len(X)
ew = R.ExchangeWorld(X, rho, al, field=False)   # G14: единый движок (порт World.run → ExchangeWorld.run, канон вставки numba _sweep)
U0 = -al / np.sqrt(r * r + a * a)
core = r < 1.0; dtb = 0.5; ed = np.arange(1.0, Hc - 1.0, dtb); kb = np.digitize(t, ed) - 1
def omega(E, U):
    phi = ew.run(M, -(2 * E * U - U * U))              # канон-марш на движке, вершина из счёта; гладкий источник exp(−al·M·r)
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
print('ρ=%g N=%d m=%.4f α=%.2f a=%g R=%g H=%g БЕЗ СРЕЗОВ (сигнал у ядра): E0=%.5f   %.0f с' % (rho, n, M, al, a, RR, Hc, E0, time.time() - T0), flush=True)
for dU in (0.05, -0.05):
    E1 = level(U0 + dU)
    print('  δU=%+.2f: E=%.5f  сдвиг=%.5f  dE/dδU=%.3f (цель 1)   %.0f с' % (dU, E1, E1 - E0, (E1 - E0) / dU, time.time() - T0), flush=True)
print('калибровочный тест без срезов (§704/§705, конфигурация §49 без тахиона): готово', flush=True)