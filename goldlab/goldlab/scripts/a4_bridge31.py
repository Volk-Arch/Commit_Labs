"""A4: ЧЕСТНЫЙ АНАЛИЗ 3 ГРАНИЦ МАСШТАБА И РАЗРЕШЕНИЯ (§913):
1. Теорема Хербста и докритический гелий (закрытие «1.86 при α=0.8» §857): Zα_crit = 2/π = 0.6366.
   При α=0.8 гелий (Zα=1.60) сверхкритический и при T=2g (Kres 1.9→2.9) коллапсирует за 1.86;
   при докритическом α=0.30 (Zα=0.60<2/π) коллапса нет и T=2g приближает B_He к континууму.
2. PV-2 сжатие экрана поля (`ExchangeWorld.count_field_pv`): сжимает экран на r~1.2 вдвое (58%→79%), r~2.4 → 100.3%.
3. Физический N/Δ в МэВ из выведенного Λ_КХД=0.328 ГэВ без подгонок → M_Δ−M_N = 180 МэВ (0.61 от опыта 293)."""
import math, os as _os, sys as _sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]

from goldlab.world import regions
from goldlab.world.engine import ExchangeWorld
from goldlab.instruments import resolvent, unit as U, masses as Mm
from goldlab.physics import sm_running as SM


def _salpeter_he_ref(al, m=1.0):
    def _T1s(a):
        k = np.linspace(0.0, 200.0 * a, 80001)
        w = (32.0 / math.pi) * (a ** 5) * (k * k) / ((k * k + a * a) ** 4)
        return float(np.trapezoid(w * np.sqrt(k * k + m * m), k))
    E_hf = minimize_scalar(lambda a: 2 * (_T1s(a) - m) - (4.0 - 5.0 / 8.0) * al * a, bounds=(0.1 * al, 5.0 * al), method='bounded')
    return -float(E_hf.fun) + 0.0420 * m * al * al


def main():
    t0 = time.time()
    al_sub = 0.30; b_ref = _salpeter_he_ref(al_sub); R = 8.5
    W1, _ = resolvent.modes(1.0, R + 4.0, R, 3.0, dist=False)
    B_sub1, _ = resolvent.atom_fci(W1, 1.0, al_sub, Z=2, N=2, nb=14, nroots=1)
    B_sup1, _ = resolvent.atom_fci(W1, 1.0, 0.80, Z=2, N=2, nb=14, nroots=1)
    g2 = 2.0 ** -0.25
    W2, _ = resolvent.modes(2.0, R + 2.0 * g2 + 1.0, R, 2.0 * g2, dist=False)
    B_sub2, _ = resolvent.atom_fci(W2, 1.0, al_sub, Z=2, N=2, nb=14, nroots=1)
    B_sup2, _ = resolvent.atom_fci(W2, 1.0, 0.80, Z=2, N=2, nb=14, nroots=1)
    print(f'a4_bridge31 гелий докритический (α=0.30, Zα=0.60<2/π, ref={b_ref:.4f}): '
          f'T=3 (Kres={W1["Kres"]:.2f}) B={B_sub1:.4f} ({B_sub1/b_ref:.3f}) -> '
          f'T=2g (Kres={W2["Kres"]:.2f}) B={B_sub2:.4f} ({B_sub2/b_ref:.3f})  {time.time()-t0:.1f} с', flush=True)
    print(f'a4_bridge31 гелий сверхкритический (α=0.80, Zα=1.60>2/π): '
          f'Kres={W1["Kres"]:.2f} B={B_sup1:.4f} -> Kres={W2["Kres"]:.2f} B={B_sup2:.4f} (коллапс Хербста >1.86!)  {time.time()-t0:.1f} с', flush=True)

    X = regions.gold31(1.0, 'cylinder', H=14.0, Rc=4.5, Rs=50.0).X
    Ew = ExchangeWorld(X, 1.0, 0.8, field=True)
    U_old = Ew.UL; U_pv = Ew.count_field_pv((1.5, 2.5))
    late = (Ew.t > 7.7) & (Ew.t < 12.9)
    m_in = late & (Ew.r > 0.9) & (Ew.r < 1.6); m_mid = late & (Ew.r > 1.8) & (Ew.r < 3.0)
    in_old = float(np.mean(U_old[m_in] * Ew.r[m_in])) / (-0.8)
    in_pv = float(np.mean(U_pv[m_in] * Ew.r[m_in])) / (-0.8)
    mid_pv = float(np.mean(U_pv[m_mid] * Ew.r[m_mid])) / (-0.8)
    print(f'a4_bridge31 экран count_field (доля от чистого −α/r): '
          f'r~1.2 old={in_old:.3f} -> PV2={in_pv:.3f}; r~2.4 PV2={mid_pv:.3f}  {time.time()-t0:.1f} с', flush=True)

    s = U.stats(0.24); conv = (U.X_UNIT / s['a4']) ** 2
    ai4 = s['y2'] * conv / 4; aiL = s['x2'] * conv / 4
    MR, Mst, _ = SM.ps_chain(SM.PS_SETS['D'])
    bPS, BPS = SM.coeffs(SM.PS_GROUPS, SM.PS_FERMIONS, SM.ps_scalars(SM.PS_SETS['D']))
    xMR = SM.run(np.array([ai4, aiL, aiL]), math.log(Mst / SM.MZ), math.log(MR / SM.MZ), bPS, BPS)
    aMZ = SM.run(np.array([0.6 * xMR[2] + 0.4 * xMR[0], xMR[1], xMR[0]]), math.log(MR / SM.MZ), 0, SM.bSM, SM.BSM)
    def _qcd(mu0, mu1, ai0, nf):
        b0 = 11 - 2 * nf / 3.0; b1 = 102 - 38 * nf / 3.0
        f = lambda t, ai: -(np.array([-b0]) + np.array([[-b1]]) @ (1 / ai) / (4 * math.pi)) / (2 * math.pi)
        return solve_ivp(f, (math.log(mu0), math.log(mu1)), [ai0], rtol=1e-11, atol=1e-13, dense_output=True, max_step=0.05)
    ai = aMZ[2]; Lam = float('nan'); as1 = float('nan')
    for ma, mb, nf in [(SM.MZ, 4.18, 5), (4.18, 1.27, 4), (1.27, 0.03, 3)]:
        sol = _qcd(ma, mb, ai, nf)
        if ma >= 1.0 >= mb: as1 = 1.0 / float(sol.sol(math.log(1.0))[0])
        lo = float(sol.sol(math.log(mb))[0])
        if lo <= 0: Lam = brentq(lambda m: float(sol.sol(math.log(m))[0]), mb, ma, xtol=1e-6); break
        ai = lo
    sqrt_sig = 1.122 * Lam; sig = sqrt_sig ** 2
    Mm.use_in_world(); ms = Mm.spectrum()['masses']
    m_q = Lam + (2 * ms['u'] + ms['d']) / 3.0
    def _E3q(beta):
        p = np.linspace(0.0, 12.0 * beta, 25001)
        w = 4 * math.pi * (p ** 2) * ((3.0 / (2 * math.pi * beta * beta)) ** 1.5) * np.exp(-1.5 * (p / beta) ** 2)
        T3 = 3.0 * float(np.trapezoid(w * np.sqrt(p * p + m_q * m_q), p))
        return T3 + 1.5 * sig * (2.0 * math.sqrt(2.0 / math.pi) / beta) - 2.0 * as1 * (math.sqrt(2.0 / math.pi) * beta)
    beta_opt = float(minimize_scalar(_E3q, bounds=(0.15, 1.5), method='bounded').x)
    contact = (beta_opt * beta_opt / (2.0 * math.pi)) ** 1.5
    split_mev = (8.0 * math.pi / 3.0) * (as1 / (m_q * m_q)) * contact * 1000.0
    print(f'a4_bridge31 физический N/Δ из Λ_КХД={Lam:.3f} ГэВ (α_s(1ГэВ)={as1:.3f}, m_q={m_q:.3f}): '
          f'M_Δ−M_N={split_mev:.1f} МэВ (опыт 293 МэВ, отн {split_mev/293.0:.3f})  {time.time()-t0:.1f} с', flush=True)


if __name__ == '__main__':
    main()
