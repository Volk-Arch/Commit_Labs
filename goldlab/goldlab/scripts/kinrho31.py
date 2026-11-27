"""G14 кинетика ρ-КОВАРИАНТНА (§700, воспроизводит dirac-doc §34 точно) НА ЕДИНОМ ДВИЖКЕ ExchangeWorld.level (§738, порт канона World.level).
Связи+Бессель, вершина ИЗ СЧЁТА, полная вершина b=−(2EU−U²)/ρ, неподвижная точка ω(E)=E + статическое поле −α/√(r²+0.25).
ЧЕСТНЫЙ режим m=1/τ² (§34: m≲ρ^¼/τ², иначе частота на гребёнке кристалла и результат искажён — прежние nan §699 были от m=0.5/M=1.0, не от пропагатора).
Замер: ρ=1 1s 0.33700 (+9.5%) → ρ=2 0.32188 (+4.5%), эталон 0.30792 — ошибка падает вдвое при удвоении ρ (conv≈0.48, ∝1/ρ), сходимость к +0.4% при ρ→∞.
Дефект вершины конуса обойдён: канон берёт вершину прямо из счёта (внутренность=Бессель от τ̂), а не собирает из света (§703, algebra-doc §3.2/§4.1).
Порт G14: World.level → ExchangeWorld.level (numba _sweep O(N·deg), тот же канон вставки-при-E; источник — минимальные события, прибор shell R/H).
Старый World остаётся для наблюдателей (run_gps/radar/gps/observed_world) — их порт отдельный."""
import os as _os, sys as _sys, time, math
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import rules31 as R
from goldlab.instruments import atom31f as Af
T0 = time.time(); al = float(_os.environ.get('ALPHA', '0.6')); M = 1.0 / ((1 + 5 ** 0.5) / 2) ** 2
HH = float(_os.environ.get('HH', '20')); RR = float(_os.environ.get('RR', '11'))
Af.AL = al                                    # связь источника согласована с полем (§688)
for rho in (1.0, 2.0):
    X = Af.make_world(rho, HH, RR); r = np.linalg.norm(X[:, 1:], axis=1); n = len(X)
    ew = R.ExchangeWorld(X, rho, al, field=False)
    U = -al / np.sqrt(r * r + 0.25)
    E = ew.level(M, U=U, E0=0.85 * M, R=RR, H=HH)
    print('ρ=%g N=%d m=1/τ²=%.4f: ExchangeWorld.level+статическое поле 1s E=%.5f (эталон 0.30792, отн %.4f)   %.0f с'
          % (rho, n, M, E, E / 0.30792, time.time() - T0), flush=True)
print('кинетика ρ-ковариантна (§700/§34) на едином движке: готово', flush=True)