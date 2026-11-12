"""Трек 3+1, блок 9: магнитный момент электрона из Дирака на решётке счёта — g-фактор связанного 1s (Брейт) и множители Ланде 2p (журнал `track31-doc` §22).
Дирак полный (малая компонента исключена точно, `instruments31.dirac_pauli_B`), однородное поле B: π = p − qA, A = (B/2)(−y, x, 0); ядро — узел 0, поле −κG.
Спин в Дираке не задан отдельно — магнитный момент g = 2 и его релятивистская поправка у связанного электрона выходят сами.
Эталоны: 1s½ — g = (2/3)(1 + 2√(1 − κ²)) (Брейт, 1928); 2p½ / 2p3/2 — g_J = 2/3 / 4/3 (Ланде, без поправок порядка κ²)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.lattice_qm import dirac_pauli_B, dirac_ref, g_breit, g_dirac
if __name__ == '__main__':
    T0 = time.time(); kap = float(os.environ.get('KAP', '0.5'))
    print('== g-фактор 1s½ на решётке счёта, κ = %g (Брейт %.4f; нерелятивистски 2) ==' % (kap, g_breit(kap)), flush=True)
    for st in os.environ.get('S1', '1.25:28:2e-3,1.25:28:1e-3,2:40:1e-3').split(','):
        a0, Ng, b = st.split(':'); a0 = float(a0); Ng = int(Ng); b = float(b); m = 1 / (kap * a0); u = m * kap * kap; r1 = dirac_ref(1, 0.5, m, kap); qB = b * m * m
        e = dirac_pauli_B(Ng, m, kap, qB, [r1 - 0.02 * u, r1, r1 + 0.02 * u], [0, 1], k=4)
        print('a₀/ā = %.2f (окно %d), qB = %.0e m²: расщепление / (qB/2m) = g = %.4f (Брейт %.4f, %+.2f %%)   %.0f с' % (a0, Ng, b, (e[1] - e[0]) / (qB / (2 * m)), g_breit(kap), 100 * ((e[1] - e[0]) / (qB / (2 * m)) / g_breit(kap) - 1), time.time() - T0), flush=True)
    if os.environ.get('P2', '1') == '1':
        a0 = float(os.environ.get('A2', '1.25')); Ng = int(os.environ.get('N2', '40')); b = float(os.environ.get('B2', '4e-4')); m = 1 / (kap * a0); u = m * kap * kap; qB = b * m * m
        r2 = dirac_ref(2, 0.5, m, kap); r3 = dirac_ref(2, 1.5, m, kap)
        e = np.array(dirac_pauli_B(Ng, m, kap, qB, [r2 - 0.01 * u, 0.5 * (r2 + r3), r3 + 0.01 * u], list(range(2, 10)), k=12)); z = qB / (2 * m)
        print('n = 2, a₀/ā = %.2f (окно %d), qB = %.0e m²: уровни (E − m)/mκ² = %s' % (a0, Ng, b, ' '.join('%.5f' % ((v - m) / u) for v in e)), flush=True)
        lo, hi = e[:4], e[4:]                                                                                    # решётка: 2p½ ниже 2s½ (контакт); 2p3/2 выше
        p12 = np.sort(lo)[:2]; p32 = np.sort(hi)
        print('   2p½: расщепление / (qB/2m) = %.4f (Дирак %.4f; Ланде 2/3); 2p3/2: соседние m_J через %.3f %.3f %.3f, среднее %.4f (Дирак %.4f; Ланде 4/3)   %.0f с'
              % ((p12[1] - p12[0]) / z, g_dirac(2, 1, kap), *(np.diff(p32) / z), np.mean(np.diff(p32) / z), g_dirac(2, -2, kap), time.time() - T0), flush=True)
