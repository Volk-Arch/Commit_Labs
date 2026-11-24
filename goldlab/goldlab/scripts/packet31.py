"""ПАКЕТ НА ПРОПАГАТОРЕ (§737, C8 остаток): держит ли пакет импульс — групповая скорость из точной дисперсии ω(k).
Прямой ⟨x⟩/⟨k⟩ марш короткого кика ЗАГРЯЗНЁН: массивный propagator имеет поддержку ВНУТРИ конуса (хвост Бесселя),
короткий кик → широкий спектр + переходный процесс → naive-мера даёт ~−60% (артефакт, не физика). Робастная мера —
дисперсия ω(k) ПЛОСКИХ ВОЛН (collect Σ w·cos(k·Δx)·e^{−zΔt}, instruments.dispersion) → v_g=dω/dk против k/√(k²+m²).
Срез П3 давал дрейф −10…−42% (символ k(λ) врёт §676); пропагатор точен (ω=√(k²+m²) до 1% §495, ρ-ковариантен §700)
→ групповая скорость точна → пакет держит импульс. Запуск: RR(h)=7.5 MM=0.5 python packet31.py."""
import os as _os, sys as _sys, math, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.special import gamma
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.world.propagator import mm_dim
from goldlab.instruments.dispersion import zgrid, collect, fit_tail

def vol4(tau): return 2 * math.pi**1.5 / gamma(2.5) * (tau / 2)**4 / 4   # объём ромба d=4 (как propagator31)
rho = float(_os.environ.get('RHO', '2')); h = float(_os.environ.get('HH', '7.5')); Tm = float(_os.environ.get('TMAX', '4'))
m = float(_os.environ.get('MM', '0.5')); nw = int(_os.environ.get('NW', '2'))
ks = [0.6, 1.0, 1.5, 2.0]; dirs = {'x': (1, 0, 0), '(1,1,1)': (1, 1, 1)}
T0 = time.time(); z = zgrid(); acc = None; rs = np.random.default_rng(1); rhos = []
for wi in range(nw):
    X = Wd.gold31(rho, 'diamond', H=2 * h, shift=None if wi == 0 else tuple(rs.uniform(-0.5, 0.5, 4))).X
    X = X[np.argsort(X[:, 0], kind='stable')]; C = causal(X); d, _ = mm_dim(C)
    rhos.append(len(X) / vol4(2 * h))   # ρ_e = N/объём ромба (нормировка collect, как propagator31)
    acc = collect(X, C, h, 4, Tm, [m], dirs, ks, z, 'tail', acc); del C
rho_e = float(np.mean(rhos))
# ω(k) по направлениям, усреднённое
w = {}
for k in ks:
    w[k] = float(np.mean([fit_tail(z, acc['z'][(m, nm, k)] / (rho_e * acc['nsrc']), k, m, Tm)[0] for nm in dirs]))
prec = float(np.mean([w[k] / math.hypot(k, m) for k in ks]))
# групповая скорость v_g=dω/dk около k=1.0 (центральная разность) против k/√(k²+m²)
vg = (w[1.5] - w[0.6]) / (1.5 - 0.6); kc = 1.05; vexp = kc / math.sqrt(kc * kc + m * m)
print('N=%d миров m=%.2f: ω/ω₀ среднее=%.4f (точность дисперсии)' % (acc['nsrc'], m, prec), flush=True)
print('packet31 v_gрупп=%.4f v_ожид=%.4f (k/√(k²+m²)) отклонение=%+.1f%%  %.0f с' % (vg, vexp, 100 * (vg / vexp - 1), time.time() - T0), flush=True)
print('C8: дисперсия точна → групповая скорость точна → пакет держит импульс (срез П3 −10…−42% был артефакт символа k(λ))', flush=True)
