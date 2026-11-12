"""Трек 3+1, блок 5: два электрона на бесконечной решётке счёта — гелий и H₂ без орбиталей и без КВ (журнал `track31-doc` §13).
Волновая функция ψ(r1, r2) целиком — 6D на узлах (как барион, `baryon31`): ядра неподвижны (события на узлах), поле и отталкивание — (−Δ)⁻¹ той же решётки
(G(0) = 2.4427, вдали 1/r; `levels31.coulomb`); кинетика — точный импульс решётки (Фурье). Нижнее состояние 6D симметрично по r1 ↔ r2 — синглет.
Единицы: ā = 1, κ = 1, m = ā/a₀ ⇒ энергия в хартри = E/m. Окно — периодическое, минимальные образы (L ≫ атома).
Эталоны: He −2.903724 (He⁺ −2, отрыв 0.903724); H₂ (Колос — Вольневич) E(1.4) = −1.174475, D_e = 0.174475; атом H −0.5.
Сравнение «тем же прибором»: отрыв He = E(He⁺) − E(He) и D_e = 2E(H) − E(H₂) — на той же решётке."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import *
from goldlab.instruments.lattice import *
from goldlab.physics.lattice_qm import * # приборы: ядро не трогают, подгонки нет (см. goldlab/instruments31.py)
from goldlab.physics.lattice_qm import one_electron as one, two_electron as two
import scipy.fft as sf
from scipy.sparse.linalg import LinearOperator, eigsh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

W = int(os.environ.get('WORKERS', '2'))


if __name__ == '__main__':
    T0 = time.time()
    if os.environ.get('HE', '1') == '1':
        print('== гелий (ядро Z = 2 — событие на узле; ψ(r1, r2) на 6D узлах) ==', flush=True)
        for A, Ng in [tuple(map(float, s.split(':'))) for s in os.environ.get('HERUNS', '1.25:11,1.5:13,1.8:16').split(',')]:
            Ng = int(Ng); m = 1 / A; e2, _ = two(Ng, m, [((0, 0, 0), 2)]); e1 = one(Ng, m, [((0, 0, 0), 2)])[0]
            print('a₀/ā = %.2f (h = %.3f a₀, окно %d = %.1f a₀): He %.5f (−2.90372: %+.2f %%); He⁺ %.5f (−2: %+.2f %%); отрыв %.5f (0.90372: %+.2f %%)   %.0f с'
                  % (A, 1 / A, Ng, Ng / A, e2 / m, 100 * (e2 / m / -2.903724 - 1), e1 / m, 100 * (e1 / m / -2 - 1), (e1 - e2) / m, 100 * ((e1 - e2) / m / 0.903724 - 1), time.time() - T0), flush=True)
    if os.environ.get('H2', '1') == '1':
        A = float(os.environ.get('H2A', '1.4286')); Ng = int(os.environ.get('H2N', '14')); m = 1 / A
        eH = one(Ng, m, [((0, 0, 0), 1)])[0]
        print('== H₂ (ядра — события на узлах, R = k·ā; a₀/ā = %.3f, окно %d = %.1f a₀); атом H на той же решётке %.5f (−0.5: %+.2f %%) ==' % (A, Ng, Ng / A, eH / m, 100 * (eH / m / -0.5 - 1)), flush=True)
        for k in [int(v) for v in os.environ.get('H2K', '1,2,3,4').split(',')]:
            e2, _ = two(Ng, m, [((0, 0, 0), 1), ((k, 0, 0), 1)]); rep = h2_nuc_rep(Ng, k); Et = (e2 + rep) / m
            print('R = %d ā = %.3f a₀: E(H₂) %.5f (отталкивание ядер — та же решётка: %.4f, 1/R = %.4f); D = 2E(H) − E(H₂) = %.5f; электронная часть E_эл %.5f   %.0f с'
                  % (k, k / A, Et, rep / m, A / k, 2 * eH / m - Et, e2 / m, time.time() - T0), flush=True)
