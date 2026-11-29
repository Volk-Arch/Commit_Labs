"""Сверка поля из порядка = точное поле шара Неймана (poisson31, §7/§660–662) — НА ДВИЖКОВОЙ РЕЗОЛЬВЕНТЕ.
Перенос со slice4.py (§868, G20): прибор instruments/resolvent (field/levels) + эталон Неймана gC_ref + сетка grid_levels.
Резольвента K⁻²=(V/k²)Vᵀ — Green конечного окна (шар Неймана), БЕЗ расстояния; поле=точное (1s/точное≈1).
Недобор 1s к сетке — разрешение кинетики полосы K≤Kres, не поле. Запуск: python poisson31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import math, time, numpy as np
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent
from goldlab.instruments.slice import gC_ref
from goldlab.physics.reference import grid_levels, grid_xyz

rho = float(_os.environ.get('RHO', '1')); h = float(_os.environ.get('HH', '12')); R = float(_os.environ.get('RR', '9')); T = float(_os.environ.get('TS', '3'))
T0 = time.time()
W = slice_build(rho, h, R, T, cache=None, dist=False, full=False)
Kres = float(W['Kres']); rho_s = float(W['rho_s'])
rA = np.linalg.norm(W['XA'][:, 1:] - W['xc'][1:], axis=1)
print('мир ρ=%g h=%g R=%g: срез %d событий, полоса K≤%.2f   %.0f с' % (rho, h, R, int(W['nA']), Kres, time.time() - T0), flush=True)
gC = gC_ref(Kres, R)
# профиль поля (α=1): резольвента K⁻² против эталона шара Неймана
Uc = resolvent.field(W, 1.0); Uc_ref = -4 * math.pi * gC(rA)
bins = [(3, 4.5), (4.5, 6), (6, 8)]
pr = ' '.join('r∈[%g,%g): %+.3f/%+.3f' % (lo, hi, np.median(Uc[(rA >= lo) & (rA < hi)]), np.median(Uc_ref[(rA >= lo) & (rA < hi)])) for lo, hi in bins)
print('поле Пуассона на срезе (α = 1): срез/эталон по r: %s' % pr, flush=True)
# уровни водорода m=1 α=0.8: срез (резольвента-поле) / эталон-сетка в той же полосе / контроль точное-поле на кинетике среза
m_ = 1.0; a_ = 0.8
ev_slice, _, _ = resolvent.levels(W, m_, U=resolvent.field(W, a_), nlev=5)
Uq = a_ * (-4 * math.pi * gC(rA))
evq, _, _ = resolvent.levels(W, m_, U=Uq, nlev=5)
print('   контроль: кинетика среза + поле эталона на настоящем r: E − m = %s' % ' '.join('%.4f' % v for v in evq[:5]), flush=True)
Gx = grid_xyz(); rg = np.linalg.norm(Gx, axis=-1); wg = np.where(rg > R - 1.0, 5.0, 0.0)
EK = lambda P2: np.where(P2 <= Kres ** 2, np.sqrt(P2 + m_ * m_), 50.0)
eg, Vg = grid_levels(EK, a_ * (-4 * math.pi * gC(rg)) + wg, k=6)
print('водород m = %g, α = %g (поле Пуассона на срезе): срез E − m = %s; эталон в той же полосе %s   %.0f с'
      % (m_, a_, ' '.join('%.4f' % v for v in ev_slice[:5]), ' '.join('%.4f' % (v - m_) for v in eg[:5]), time.time() - T0), flush=True)