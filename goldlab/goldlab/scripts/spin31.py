"""Трек 3+1, блок 4: спин — Дирак на узлах счёта (журнал `track31-doc` §9). Как кварки 1+1: импульс по оси — синк-производная (SLAC) на ровной цепочке узлов,
H = α·p + βm + U; море Дирака = знак спектра (без пар: положительные частоты свободного H). Оси узлов — своя кубическая симметрия кристалла (24 поворота куба,
`канон/04`), спин — её подъём в SU(2). Поле — Пуассон на тех же узлах (−Δ)⁻¹ (граница Дирихле). Эталон — тот же «без пар» Дирак на 3D-сетке (2-спинор
положительной частоты, Фурье), то же поле (полоса Кулона − 1/R), та же полоса |p| ≤ π/ā и стенка. Проверка — тонкая структура: 2p½ (2) против 2p3/2 (4)."""
import os as _os, sys as _sys
__import__('sys').path.insert(0, __import__('os').path.abspath(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import *
from goldlab.instruments.lattice import *
from goldlab.physics.lattice_qm import * # приборы: см. goldlab/instruments31.py

_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import sici
from goldlab.physics.reference import grid_levels, grid_xyz
from goldlab.instruments.slice import slice_build

SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)


if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '7')); T = float(os.environ.get('TS', '3')); T0 = time.time()
    B = slice_build(rho, h, R, T, os.environ.get('CACHE', '')); site, a = count_sites(B); n = len(site); ic = int(B['ic']); rho_s = float(B['rho_s'])
    L, P = lattice_ops(site, a); k2, V = np.linalg.eigh(L); G = (V / np.maximum(k2, 1e-9)) @ V.T; Kb = math.pi / a; R_D = a * (3 * n / (4 * math.pi)) ** (1 / 3)
    # полная кубическая решётка, содержащая узлы счёта: импульсы — Фурье (коммутируют точно); вне шара событий — стенка
    M = int(np.abs(site).max()) + 2; Ng = 2 * M + 1; Lb = Ng * a; idx = site + M
    print('узлы счёта: %d узлов, ā = %.3f, полоса π/ā = %.2f, радиус %.2f; полная решётка %d³ (импульсы — Фурье, коммутируют точно); обрезанные синк-импульсы не коммутировали: %.1e   %.0f с'
          % (n, a, Kb, R_D, Ng, np.linalg.norm(P[0] @ P[1] - P[1] @ P[0]) / np.linalg.norm(P[0] @ P[1]), time.time() - T0), flush=True)
    Gx = grid_xyz(); rg = np.linalg.norm(Gx, axis=-1); bandK = lambda r_: 2 / math.pi * sici(Kb * np.maximum(r_, 1e-9))[0] / np.maximum(r_, 1e-9)
    for st in os.environ.get('ATOMS', '1.0,0.8;1.0,0.5').split(';'):
        m, al = map(float, st.split(','))
        U = -4 * math.pi * al * rho_s * G[:, ic]
        Ub = np.full((Ng, Ng, Ng), 50.0); Ub[idx[:, 0], idx[:, 1], idx[:, 2]] = U; Ub = np.fft.ifftshift(Ub)            # центр — узел ядра
        ev = dirac_np_grid(m, Ub, Kb, Lb=Lb, Ng=Ng, k=16); es = dirac_np_grid(m, Ub, Kb, Lb=Lb, Ng=Ng, k=12, scalar=True)
        Ug = -al * (bandK(rg) - 1 / R_D) + np.where(rg > R_D, 50.0, 0.0); er = dirac_np_grid(m, Ug, Kb, k=16); ers = dirac_np_grid(m, Ug, Kb, k=12, scalar=True)
        gs = levels_groups(ev - m); gr_ = levels_groups(er - m)
        print('Дирак на узлах счёта, m = %g, α = %g: E − m (кратность): %s' % (m, al, '  '.join('%.4f(%d)' % q for q in gs[:5])), flush=True)
        print('   эталон «без пар» Дирак на сетке:  %s' % '  '.join('%.4f(%d)' % q for q in gr_[:5]), flush=True)
        print('   скаляр (тот же прибор): узлы %s; сетка %s   %.0f с' % (' '.join('%.4f' % (v - m) for v in es[:5]), ' '.join('%.4f' % (v - m) for v in ers[:5]), time.time() - T0), flush=True)
