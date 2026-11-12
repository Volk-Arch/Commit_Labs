"""Трек 3+1, блоки 3–4: водород и Дирак на бесконечной решётке счёта — сходимость по плотности (журнал `track31-doc` §12).
После координаты счёта (§8) срез — ровная кубическая решётка шага ā = ρ_s^{−1/3}; «сходимость по ρ» = непрерывный предел: шаг мелок против атома (a₀/ā → ∞).
Поле ядра — (−Δ)⁻¹ той же решётки (бесконечной; ядро — событие на узле): V(r) = −κ·G(r), G(0) = I = 2.4427 (конечно), вдали 1/r (как в `baryon31`).
Кинетика — точный импульс решётки (Фурье): Шрёдингер p²/2m и полный Дирак α·p + βm (малая компонента исключена точно, энергия — самосогласованно).
Эталоны: Ридберг −mκ²/2n²; Дирак E_nj = m[1 + (κ/(n − δ_j))²]^{−1/2}, δ_j = j + ½ − √((j + ½)² − κ²)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import *
from goldlab.instruments.lattice import *
from goldlab.physics.lattice_qm import * # приборы: ядро не трогают, подгонки нет (см. goldlab/instruments31.py)
from goldlab.physics.lattice_qm import hydrogen as schrod, dirac_pauli as dirac
from scipy.sparse.linalg import LinearOperator, eigsh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex); Z2 = np.zeros((2, 2))
ALPH = [np.block([[Z2, s], [s, Z2]]) for s in (SX, SY, SZ)]; BETA = np.diag([1, 1, -1, -1]).astype(complex)


if __name__ == '__main__':
    T0 = time.time(); kap = float(os.environ.get('KAP', '0.5'))
    if os.environ.get('SCH', '1') == '1':
        print('== Шрёдингер на решётке счёта, κ = %g (единицы: ā = 1; a₀ = 1/(mκ)) ==' % kap, flush=True)
        for a0, Ng in [tuple(map(float, s.split(':'))) for s in os.environ.get('SRUNS', '1.25:72,2:96,3:144').split(',')]:
            m = 1 / (kap * a0); Ng = int(Ng); Ry = m * kap * kap / 2; e = schrod(Ng, m, kap, k=6) / Ry
            n2 = e[1:5]; d = [np.sum(np.abs(n2 - v) < 1e-5) for v in n2]; p2 = float(np.mean(n2[np.array(d) == 3])); s2 = float(n2[np.array(d) == 1][0]); s3 = e[5]
            print('a₀/ā = %4.2f (окно %d, L/a₀ = %.0f): E/Ry: 1s %.5f (%+.2f %%), 2s %.5f (%+.2f %%), 2p ×3 %.5f (%+.2f %%), 3s %.5f (%+.2f %%); 2s − 2p (у Ридберга 0) %+.5f   %.0f с'
                  % (a0, Ng, Ng / a0, e[0], 100 * (-e[0] - 1), s2, 100 * (-4 * s2 - 1), p2, 100 * (-4 * p2 - 1), s3, 100 * (-9 * s3 - 1), s2 - p2, time.time() - T0), flush=True)
    if os.environ.get('DIR', '1') == '1':
        print('== Дирак на решётке счёта, κ = %g: E − m в единицах mκ² (эталон — формула Дирака) ==' % kap, flush=True)
        for a0, Ng in [tuple(map(float, s.split(':'))) for s in os.environ.get('DRUNS', '1.25:56,2:90').split(',')]:
            m = 1 / (kap * a0); Ng = int(Ng); u = m * kap * kap
            r1 = dirac_ref(1, 0.5, m, kap); r2s = dirac_ref(2, 0.5, m, kap); r2p3 = dirac_ref(2, 1.5, m, kap)
            r2p = dirac_ref(2, 0.5, m, kap)
            e1, e2p, e2s, e2p3 = dirac(Ng, m, kap, [r1, 0.5 * (r1 + r2p), r2p3], [0, 2, 4, 6], k=10)   # пары j = ½ при n = 2: s-уровень решётка поднимает (контакт у ядра, как у Шрёдингера) ⇒ нижняя — 2p½
            print('a₀/ā = %4.2f (окно %d): 1s½ %.5f, 2s½ %.5f, 2p½ %.5f, 2p3/2 %.5f (E − m в mκ²)' % (a0, Ng, (e1 - m) / u, (e2s - m) / u, (e2p - m) / u, (e2p3 - m) / u), flush=True)
            g = [((e1 - m) / u, 2), ((e2s - m) / u, 2), ((e2p - m) / u, 2), ((e2p3 - m) / u, 4)]; tw = [g[1], g[2]]
            fs = [x for x in g if x[1] == 4]; tw = [x for x in g[1:] if x[1] == 2]
            fsl = g[3][0] - g[2][0]   # 2p3/2 − 2p½
            print('   эталон Дирака: 1s½ %.5f, 2s½ = 2p½ %.5f, 2p3/2 %.5f; тонкое 2p3/2 − 2p½: решётка %.6f, Дирак %.6f (%+.1f %%); 2s½ − 2p½ (на решётке; у Дирака 0): %+.6f   %.0f с'
                  % ((r1 - m) / u, (r2s - m) / u, (r2p3 - m) / u, fsl, (r2p3 - r2s) / u, 100 * (fsl / ((r2p3 - r2s) / u) - 1),
                     g[1][0] - g[2][0], time.time() - T0), flush=True)
