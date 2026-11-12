"""Трек 3+1, блок 7 (первый шаг — время без конуса): рассеяние пакета на решётке счёта (журнал `track31-doc` §14).
Срез — решётка счёта (ā = 1), кинетика — точный импульс решётки, поле — мгновенное (Пуассон на срезе) того же оператора с массой: Юкава (−Δ + μ²)⁻¹,
V = g·4π/(q² + μ²) (обмен массивным бозоном, как в 1+1). Пакет — гаусс с импульсом k₀ вдоль z; шаг по времени — расщепление (точно для кинетики).
Чтение: рассеянная часть ψ_s = ψ(t) − ψ_своб(t) после пролёта; полное сечение σ = P_s·2πσ_⊥² (поток широкого пакета), угловое — по направлениям импульса ψ_s.
Эталон — непрерывная: парциальные волны для V = g e^{−μr}/r (численно, фазы δ_l), усреднение |f|² по импульсам пакета вдоль пучка."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import *
from goldlab.instruments.lattice import *
from goldlab.physics.lattice_qm import * # приборы: ядро не трогают, подгонки нет (см. goldlab/instruments31.py)
from goldlab.physics.lattice_qm import partial_waves as partial
import scipy.fft as sf
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn, spherical_yn, eval_legendre

W = int(os.environ.get('WORKERS', '2'))


if __name__ == '__main__':
    T0 = time.time(); Ng = int(os.environ.get('NG', '160')); m = float(os.environ.get('M', '1')); g = float(os.environ.get('G', '0.4')); mu = float(os.environ.get('MU', '0.5'))
    k0 = float(os.environ.get('K0', '1.0')); s_par = float(os.environ.get('SPAR', '8')); s_perp = float(os.environ.get('SPERP', '10')); z0 = -float(os.environ.get('Z0', '34'))
    r = scatter_packet(Ng, m, g, mu, k0, s_par, s_perp, z0, float(os.environ.get('DT', '0.1')))
    print('решётка счёта %d³, m = %g, Юкава g = %g, μ = %g; пакет k₀ = %g, σ_∥ = %g, σ_⊥ = %g; время %.0f (%d шагов); норма %.8f   %.0f с'
          % (Ng, m, g, mu, k0, s_par, s_perp, r['time'], r['steps'], r['norm'], time.time() - T0), flush=True)
    stot, dref = scatter_ref(m, g, mu, k0, s_par, r['edges'], r['dOm']); edges = r['edges']
    print('полное сечение: решётка счёта (время) %.4f; парциальные волны (непрерывная) %.4f; отношение %.3f' % (r['sigma'], stot, r['sigma'] / stot), flush=True)
    print('dσ/dΩ по углам (центры, °): %s' % ' '.join('%.0f' % (math.degrees(0.5 * (edges[i] + edges[i + 1]))) for i in range(len(edges) - 1)), flush=True)
    print('   решётка: %s' % ' '.join('%.3f' % v for v in r['dsig']), flush=True)
    print('   эталон:  %s   %.0f с' % (' '.join('%.3f' % v for v in dref), time.time() - T0), flush=True)
