"""B1 · КОСМОЛОГИЯ, ТЁМНАЯ ЭНЕРГИЯ 3+1 И СТРУКТУРНАЯ ТЁМНАЯ МАТЕРИЯ (§914).
Четыре опоры B1 на чистом 3+1 кристалле:
  1. 4D-кошка Соркина в 3+1 (world.sign.signs4d): ν ≈ 1.0, α = 1/(4π²√ν) ≈ 0.0253, Λ·A_max.
  2. Структурная ТМ без костыля устойчивости: P_R = (−1)^{3(B−L)+2s} (точная симметрия SO(10)→PS-D→СМ),
     майорановский фермион 0-формы (1, s=½, P_R=−1, m_D=2·MG·τ⁻²⁰) vs скаляр (P_R=+1, τ~3e-26 с) vs WIMP 10/45 на беге PS-D.
  3. 6D тонкая чётность P_space (y→−y): нулевые моды СМ чётны (+1), <SM|φ_odd|SM>=0, но скалярные нечётные цветные (6 SO(6)).
  4. Диагноз остатка dustball/livefull31: вириальная обратная реакция Бюхерта (v_pec² ослабляет торможение на ~14%)."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from fractions import Fraction as Fr
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def test_sorkin_31():
    from goldlab.instruments.jitter import sign_jitter, alpha
    from goldlab.instruments.unit import X_UNIT
    r1 = sign_jitter(4.5, eta=0.8, rho=1.0, nworlds=30, nseed=40, seed=20261118, dim=4)
    r2 = sign_jitter(6.5, eta=0.8, rho=1.0, nworlds=30, nseed=40, seed=20261119, dim=4)
    nu = 0.5 * (r1['nu'] + r2['nu'])
    al = alpha(nu)
    LA = 4 * math.pi / (X_UNIT ** 2 * 0.1715 * math.sqrt(nu))
    return dict(N1=r1['N'], nu1=r1['nu'], N2=r2['N'], nu2=r2['nu'], nu=nu, alpha=al, LA=LA)


def test_dark_structure():
    from goldlab.world.particle import generation, Particle
    from goldlab.instruments import dark as Dm, masses as Mm
    from goldlab.physics import sm_running as SM

    Mm.use_in_world()
    sm_R = set()
    for g in generation():
        nc = sum(int(c) for c in g['bits'][:3])
        sm_R.add((-1) ** (round(3 * (1 - 2 * nc / 3)) + 1))
    d = Particle('D')
    tau_scalar = Dm.planck_scalar_lifetime()
    ai4_g, aiL_g = 45.12123, 35.80895

    def _run_ps(sm_extra, ps_extra, mw=1100.0):
        b_sm2, B_sm2 = SM.coeffs(SM.SM, SM.SMf + sm_extra, SM.SMs)
        b_ps, B_ps = SM.coeffs(SM.PS_GROUPS, SM.PS_FERMIONS + ps_extra, SM.ps_scalars(SM.PS_SETS['D']))
        tW = math.log(mw / SM.MZ)
        aW = SM.run(SM.A0, 0.0, tW, SM.bSM, SM.BSM)
        Mkk = 8e17
        for _ in range(40):
            tS = math.log(Mkk / SM.MZ)
            def at(tR):
                a = SM.run(aW, tW, tR, b_sm2, B_sm2)
                a4 = a[2]; aL = a[1]; aR = (a[0] - 0.4 * a4) / 0.6
                return SM.run(np.array([a4, aL, aR]), tR, tS, b_ps, B_ps)
            ts = np.linspace(tW + 1.0, tS - 0.5, 45)
            vals = [at(t)[1] - at(t)[2] for t in ts]
            tR = next(brentq(lambda t: at(t)[1] - at(t)[2], ts[i], ts[i + 1])
                      for i in range(len(ts) - 1) if vals[i] * vals[i + 1] <= 0)
            x = at(tR); Mn = SM.MP / (2 * math.sqrt(x[0]))
            if abs(Mn / Mkk - 1) < 1e-7: break
            Mkk = Mn
        return dict(ai4=float(x[0]), aiL=float(x[1]),
                    gap4=float((ai4_g - x[0]) / x[0] * 100),
                    gapL=float((aiL_g - x[1]) / x[1] * 100),
                    MR=float(SM.MZ * math.exp(tR)))

    ps_singlet = _run_ps([], [], 1000.0)
    ps_higgsino = _run_ps([(1, [Fr(1, 2), 'F', '1']), (1, [Fr(-1, 2), 'F', '1'])], [(1, ['1', 'F', 'F'])], 1100.0)
    ps_wino = _run_ps([(1, [Fr(0), 'A', '1'])], [(1, ['1', 'A', '1']), (1, ['1', '1', 'A'])], 2900.0)
    return dict(sm_R=sorted(sm_R), d_R=d.r_parity, d_spin=d.spin, d_mass=d.mass,
                tau_scalar=tau_scalar, ps_singlet=ps_singlet, ps_higgsino=ps_higgsino, ps_wino=ps_wino)


def test_thin_parity():
    from goldlab.instruments import thin_families as TF
    ls = np.where(TF.y2 < TF.rk(1))[0]
    m = len(ls); pos = {int(l): i for i, l in enumerate(ls)}
    keyY = {tuple(np.round(v, 6)): i for i, v in enumerate(TF.Yw)}
    perm = np.array([pos[keyY[tuple(np.round(-TF.Yw[int(l)], 6))]] for l in ls])
    P_sp = np.zeros((m, m)); P_sp[perm, np.arange(m)] = 1.0
    key = {tuple(TF.I[l]): int(l) for l in ls}
    L = np.zeros((m, m))
    for a in range(6):
        seen = set()
        for l in ls:
            l = int(l)
            if l in seen: continue
            v = TF.I[l]
            ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(TF.cw))) if t in key]
            ch = sorted(ch, key=lambda q: TF.cw[TF.I[q][a]]); seen.update(ch)
            nc = len(ch); D = np.zeros((nc, nc))
            for x in range(nc):
                for z in range(nc):
                    if x != z: D[x, z] = (-1.0) ** (x - z) / (x - z)
            idx = [pos[q] for q in ch]; L[np.ix_(idx, idx)] += -(D @ D)
    ev, U = np.linalg.eigh(L); pL = np.diag(U.T @ P_sp @ U)
    odd = np.where(pL < -0.5)[0]; phi_odd = U[:, odd[0]]
    max_ov = max(abs(float((TF.amp[g1, TF.lab[ls]] * TF.amp[g2, TF.lab[ls]] * phi_odd).sum()))
                 for g1 in range(3) for g2 in range(3))
    mult_odd = int((np.abs(ev[odd] - ev[odd[0]]) < 1e-4).sum())
    return dict(E_odd=math.sqrt(float(ev[odd[0]])), mult_odd=mult_odd, max_ov=max_ov)


def test_dustball_backreaction():
    from goldlab.lab import play as PL
    from goldlab.lab.live import simulate_slice
    k = 5e-7; m = PL.CAT['n']['mass']
    it = PL.dust(n=150, R=6.0, kappa=k, f=0.75, seed=2, sort='n')
    GM = k * 150 * m; H0 = 0.75 * math.sqrt(2 * GM / 6.0 ** 3)
    sol = solve_ivp(lambda t, y: [y[1], -GM / (6.0 ** 3 * y[0] ** 2)], [0, 150], [1, H0], t_eval=np.linspace(0, 150, 31), rtol=1e-9)
    r_sph = simulate_slice(it, T=150, frames=30, kappa=k, sub=32, mode='spherical')
    r_f3d = simulate_slice(it, T=150, frames=30, kappa=k, sub=32, mode='full3d', soft=0.1)
    fr_s = np.array(r_sph['frames'])[:, :, 1:]; fr_3 = np.array(r_f3d['frames'])[:, :, 1:]
    a_sph = np.sqrt((fr_s ** 2).sum(-1).mean(1)) / np.sqrt((fr_s[0] ** 2).sum(-1).mean())
    a_3d = np.sqrt((fr_3 ** 2).sum(-1).mean(1)) / np.sqrt((fr_3[0] ** 2).sum(-1).mean())

    ts = np.array(r_f3d['times']); R0 = math.sqrt(float((fr_3[0] ** 2).sum(1).mean()))
    vpec_arr, xa_arr = [], []
    for i in range(len(ts)):
        Xi = fr_3[i]; Vi = (fr_3[min(i + 1, 30)] - fr_3[max(i - 1, 0)]) / (ts[min(i + 1, 30)] - ts[max(i - 1, 0)])
        Hi = float((Xi * Vi).sum() / (Xi ** 2).sum()); vpi = Vi - Hi * Xi
        vpec_arr.append(float((vpi ** 2).sum(1).mean()))
        di = Xi[None, :, :] - Xi[:, None, :]; r3i = (np.sum(di ** 2, -1) + 0.1 ** 2) ** 1.5; np.fill_diagonal(r3i, np.inf)
        acci = k * m * (di / r3i[:, :, None]).sum(1)
        xa_arr.append(float((Xi * acci).sum(1).mean()))
    from scipy.interpolate import interp1d
    f_vp = interp1d(ts, vpec_arr, fill_value='extrapolate'); f_xa = interp1d(ts, xa_arr, fill_value='extrapolate')
    sol_lj = solve_ivp(lambda t, y: [y[1], (f_vp(t) + f_xa(t)) / (R0 * R0 * y[0])], [0, 150], [1.0, H0], t_eval=ts, rtol=1e-8)
    sol_novp = solve_ivp(lambda t, y: [y[1], f_xa(t) / (R0 * R0 * y[0])], [0, 150], [1.0, H0], t_eval=ts, rtol=1e-8)
    R_rms = math.sqrt(float((fr_3[29] ** 2).sum(1).mean())); a_now = R_rms / R0
    xa_hom = -GM / (6.0 ** 3 * a_now ** 3) * R_rms ** 2
    vir_ratio = (vpec_arr[29] + xa_arr[29]) / xa_hom
    return dict(a_sph_150=float(a_sph[-1] / sol.y[0][-1]), a_3d_150=float(a_3d[-1] / sol.y[0][-1]),
                lj_over_3d=float(sol_lj.y[0][-1] / a_3d[-1]), novp_over_frw=float(sol_novp.y[0][-1] / sol.y[0][-1]),
                vpec2=vpec_arr[29], xa=xa_arr[29], xa_hom=xa_hom, vir_ratio=float(vir_ratio))


def run_all():
    s = test_sorkin_31(); d = test_dark_structure(); tp = test_thin_parity(); db = test_dustball_backreaction()
    print(f"SORKIN31 nu1={s['nu1']:.4f} N1={s['N1']:.1f} nu2={s['nu2']:.4f} N2={s['N2']:.1f} nu={s['nu']:.4f} alpha={s['alpha']:.5f} LA={s['LA']:.3f}")
    print(f"DARK_R sm_R={d['sm_R']} d_R={d['d_R']} d_spin={d['d_spin']} m_D={d['d_mass']:.4e} tau_scalar={d['tau_scalar']:.2e}")
    print(f"PS_MATCH singlet={d['ps_singlet']['gapL']:+.2f}% higgsino={d['ps_higgsino']['gapL']:+.2f}% wino={d['ps_wino']['gapL']:+.2f}%")
    print(f"THIN_P6 E_odd={tp['E_odd']:.4f} mult={tp['mult_odd']} max_ov={tp['max_ov']:.2e}")
    print(f"DUSTBALL sph={db['a_sph_150']:.4f} f3d={db['a_3d_150']:.4f} lj/3d={db['lj_over_3d']:.4f} novp/frw={db['novp_over_frw']:.4f} vir={db['vir_ratio']:.4f}")
    return dict(sorkin=s, dark=d, thin=tp, dust=db)


if __name__ == '__main__':
    run_all()
