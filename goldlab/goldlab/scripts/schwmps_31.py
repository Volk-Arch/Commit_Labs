"""§364, часть 2: та же модель Швингера на кристалле (`schwed_31`), но тензорными цепочками (DMRG, библиотека TeNPy) — длинные срезы, где точная диагонализация не влезает.
Гамильтониан тот же (g = 1): H = Σ w_n (φ†_n φ_{n+1} + h.c.) + m Σ (−1)ⁿ n_n + Σ J_n L_n², L_n = Σ_{k≤n} q_k; после Йордана — Вигнера: спины ½, сохраняется Sz (полный заряд 0).
Электрическая часть раскрыта точно: Σ_n J_n L_n² = Σ_{k,l} q_k q_l Σ_{n ≥ max(k,l)} J_n — все пары узлов (дальнодействие закона Гаусса). Сверка: на N = 16 энергии и щель — с точной диагонализацией.
Масса Швингера (m = 0): щель E₁ − E₀ — по N до 64, N → ∞, затем ā → 0; точно 1/√π = 0.5642.
Нужна библиотека TeNPy: pip install physics-tenpy."""
import os, sys, time, warnings, logging, numpy as np
warnings.filterwarnings('ignore'); logging.disable(logging.CRITICAL)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tenpy.networks.site import SpinHalfSite
from tenpy.models.lattice import Chain
from tenpy.models.model import CouplingMPOModel
from tenpy.networks.mps import MPS
from tenpy.algorithms import dmrg
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.physics.gauge11 import fib_lengths
T0 = time.time()
class Schwinger(CouplingMPOModel):
    def init_sites(self, p): return SpinHalfSite(conserve='Sz')
    def init_lattice(self, p): return Chain(p['N'], self.init_sites(p), bc='open', bc_MPS='finite')
    def init_terms(self, p):
        N, m, a = p['N'], p['m'], p['a']; w, J = 1 / (2 * a), a / 2; s = (-1.0) ** np.arange(N)
        C = np.array([J[n:N - 1].sum() for n in range(N)])                                # C(i) = Σ_{n ≥ i} J_n по звеньям n = 0…N−2; C(N−1) = 0
        for i in range(N - 1):
            self.add_coupling_term(w[i], i, i + 1, 'Sp', 'Sm'); self.add_coupling_term(w[i], i, i + 1, 'Sm', 'Sp')
        for k in range(N):                                                                  # q_k = Sz_k + s_k/2; Σ_{k,l} C(max)·q_k q_l раскрыто точно
            lin = m * s[k] + sum(C[max(k, l)] * s[l] for l in range(N))
            self.add_onsite_term(lin, k, 'Sz')
            for l in range(k + 1, N):
                if C[l]: self.add_coupling_term(2 * C[l], k, l, 'Sz', 'Sz')
        self.Ediag_const = sum(C[max(k, l)] * s[k] * s[l] / 4 for k in range(N) for l in range(N)) + C.sum() / 4
def run(N, abar, m, crystal, chi=120):
    a = fib_lengths(N - 1, abar) if crystal else np.full(N - 1, abar); M = Schwinger(dict(N=N, m=m, a=np.append(a, a[-1])))
    psi0 = MPS.from_product_state(M.lat.mps_sites(), ['down', 'up'] * (N // 2), bc='finite')       # вакуум сильной связи: чётные пусты, нечётные заняты
    pars = dict(mixer=True, max_E_err=1e-10, trunc_params=dict(chi_max=chi, svd_min=1e-10), max_sweeps=40, min_sweeps=4)
    E0 = dmrg.run(psi0, M, pars)['E']
    psi1 = MPS.from_product_state(M.lat.mps_sites(), ['up', 'down'] + ['down', 'up'] * (N // 2 - 1), bc='finite')
    E1 = dmrg.run(psi1, M, pars, orthogonal_to=[psi0])['E']
    return E0 + M.Ediag_const, E1 - E0
if __name__ == '__main__':
    if os.environ.get('CHECK', '1') == '1':
        from goldlab.physics.gauge11 import hamiltonian, low
        for cr in (False, True):
            H, _ = hamiltonian(14, 0.6, 0.0, cr); e, _ = low(H, 2); E0, g = run(14, 0.6, 0.0, cr)
            print('сверка N = 14, ā = 0.6, %s: E₀ точно %.6f / DMRG %.6f; щель %.6f / %.6f   %.0f с' % ('кристалл' if cr else 'однородно', e[0], E0, e[1] - e[0], g, time.time() - T0), flush=True)
    Ns = [int(x) for x in os.environ.get('NS', '32,48,64').split(',')]; ABS = [float(x) for x in os.environ.get('ABS', '1.0,0.7,0.5,0.35').split(',')]
    for cr in (False, True):
        lim = []
        for abar in ABS:
            gaps = [run(N, abar, 0.0, cr)[1] for N in Ns]; co = np.polyfit(1 / np.array(Ns, float) ** 2, gaps, 1); lim.append(co[-1])
            print('%-9s ā = %.2f (x = %.1f): щель по N = %s: %s ⇒ N → ∞: %.4f   %.0f с' % ('кристалл' if cr else 'однородно', abar, 1 / abar ** 2, ','.join(map(str, Ns)), ', '.join('%.4f' % x for x in gaps), co[-1], time.time() - T0), flush=True)
        c2 = np.polyfit(ABS, lim, 2); c1 = np.polyfit(ABS[-3:], lim[-3:], 1)
        print('%-9s ā → 0: μ/g = %.4f (квадратично по всем), %.4f (линейно по трём мелким); точно 0.5642' % ('кристалл' if cr else 'однородно', c2[-1], c1[-1]), flush=True)
    print('Швингер тензорными цепочками: готово')
