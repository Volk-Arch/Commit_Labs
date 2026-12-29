"""A4 · ЗОЛОТАЯ ПЛОТНОСТЬ ρ* = τ⁻³ И ПОЛНЫЙ RG-МОСТ ОТ ЗЕРНА ℓ_P ДО ФИЗИЧЕСКОГО АТОМА (10²⁴ ℓ_P, §916)."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from goldlab.world.core import TAU
from goldlab.instruments import unit as U, masses as M
from goldlab.physics import sm_running as SM


def exact_lambda_qcd(as_mz):
    def run_qcd(ai0, mu0, mu1, nf):
        b0 = 11.0 - 2.0 * nf / 3.0
        b1 = 102.0 - 38.0 * nf / 3.0
        def rhs(t, y):
            ai = float(y[0])
            return [0.0] if ai <= 0.05 else [b0 / (2 * math.pi) + b1 / (8 * math.pi ** 2 * ai)]
        def ev(t, y): return y[0] - 0.1
        ev.terminal = True
        sol = solve_ivp(rhs, [math.log(mu0), math.log(mu1)], [ai0], events=ev, rtol=1e-9, atol=1e-11)
        if len(sol.t_events[0]) > 0:
            return None, math.exp(float(sol.t_events[0][0]))
        return float(sol.y[0, -1]), None
    ai_b, L = run_qcd(1.0 / as_mz, SM.MZ, 4.18, 5)
    if L: return L
    ai_c, L = run_qcd(ai_b, 4.18, 1.27, 4)
    if L: return L
    _, L = run_qcd(ai_c, 1.27, 0.05, 3)
    return float(L)


def exact_neumann_1s(R_over_a0, N=1200):
    h = R_over_a0 / N
    r = (np.arange(1, N + 1) - 0.5) * h
    diag = np.full(N, 1.0 / (h * h)) - 1.0 / r
    diag[0] += 0.5 / (h * h)
    c_neu = (1.0 + h / (2.0 * R_over_a0)) / (1.0 - h / (2.0 * R_over_a0))
    diag[-1] = (2.0 - c_neu) / (2.0 * h * h) - 1.0 / r[-1]
    off = np.full(N - 1, -0.5 / (h * h))
    e = eigh_tridiagonal(diag, off, eigvals_only=True, select='i', select_range=(0, 1))
    return float(e[0])


def run_rg_chain(rho=TAU ** -3, dr_ms=True, k_delta=1.0):
    MR_ps, Mkk_ps, x_ps = SM.ps_chain(SM.PS_SETS['D'])
    st = U.stats(rho)
    sc = (U.X_UNIT / st['a4']) ** 2 / 4.0
    ai4_raw, aiL_raw = st['y2'] * sc, st['x2'] * sc
    ratio_geom = ai4_raw / aiL_raw
    ratio_ps = float(x_ps[0] / x_ps[1])
    ratio_ppm = (ratio_geom - ratio_ps) / ratio_ps * 1e6

    ai4 = ai4_raw + (4.0 / (12.0 * math.pi) if dr_ms else 0.0)
    aiL = aiL_raw + (2.0 / (12.0 * math.pi) if dr_ms else 0.0)
    Mkk_g = SM.MP / (2.0 * math.sqrt(ai4))
    gr = U.grain(rho)
    MR_pair = gr * (TAU ** -20)
    b_ps, B_ps = SM.coeffs(SM.PS_GROUPS, SM.PS_FERMIONS, SM.ps_scalars(SM.PS_SETS['D']))
    tS = math.log(Mkk_g / SM.MZ); tR = math.log(MR_pair / SM.MZ)
    aR = SM.run(np.array([ai4, aiL, aiL]), tS, tR, b_ps, B_ps)
    # 1-петлевой порог скаляров ломки Δ_L+Δ_R=(10,3,1)+(10,1,3) при M_Δ = k_delta · M_X (§917: Δb = (6, 20/3, 20/3)):
    if abs(k_delta - 1.0) > 1e-12:
        aR = aR - np.array([6.0, 20.0 / 3.0, 20.0 / 3.0]) / (2.0 * math.pi) * math.log(k_delta)
    aMZ = SM.run(np.array([0.6 * aR[2] + 0.4 * aR[0], aR[1], aR[0]]), tR, 0.0, SM.bSM, SM.BSM)
    as_mz = float(1.0 / aMZ[2])
    aem_mz_inv = float(aMZ[0] / 0.6 + aMZ[1])
    s2_mz = float(aMZ[1] / aem_mz_inv)
    d_lep = sum((1.0 / (3.0 * math.pi)) * (2.0 * math.log(SM.MZ / mf) - 5.0 / 3.0) for mf in (0.000511, 0.10566, 1.7769))
    aem_0_inv = aem_mz_inv + d_lep + 3.7904 + 0.9888
    alpha_0 = 1.0 / aem_0_inv

    C_rho = M.Cof(st['r'] ** 2)
    lread = math.log10(gr) - 20 * math.log10(TAU)
    d10 = (gr * TAU ** -M.N_FIRST) * C_rho / C_rho[2]
    e_lread = float((d10 * M.Fl * U.LAMBDA_L)[2])
    me_MZ = e_lread * float(SM.Yx(math.log10(SM.MZ))[6] / SM.Yx(lread)[6])
    me_pole = me_MZ * (0.00051099895 / SM.M_MZ['e'])
    E1s_analytic = -0.5 * (me_pole * 0.99945568 * 1e9) * (alpha_0 ** 2)
    a0_over_a4 = (SM.MP / (me_pole * alpha_0)) / U.X_UNIT
    n_tau_steps = math.log(a0_over_a4) / math.log(TAU)
    Lam_QCD = exact_lambda_qcd(as_mz)
    nd_mev = 179.7 * (Lam_QCD / 0.328)
    ai4_ps_th = float(x_ps[0] + (6.0 / (2.0 * math.pi)) * math.log(k_delta))
    aiL_ps_th = float(x_ps[1] + (20.0 / 3.0 / (2.0 * math.pi)) * math.log(k_delta))
    return dict(rho=rho, labels=int(st['labels']), ratio_geom=ratio_geom, ratio_ps=ratio_ps, ratio_ppm=ratio_ppm,
                ai4=ai4, aiL=aiL, ai4_err_pct=(ai4 - ai4_ps_th) / ai4_ps_th * 100,
                aiL_err_pct=(aiL - aiL_ps_th) / aiL_ps_th * 100,
                as_mz=as_mz, s2_mz=s2_mz, aem_0_inv=aem_0_inv, alpha_0=alpha_0,
                me_pole=me_pole, E1s_analytic=E1s_analytic, n_tau_steps=n_tau_steps, Lam_QCD=Lam_QCD, nd_mev=nd_mev)


def radiative_delta_mass(rho=TAU ** -3, dr_ms=True):
    """Радиационная генерация массы скаляра ломки Δ_R = (10,1,3) при плоском окне λ_Δ(M_UV) = 0 (§918–§919):
    СТРОГО 0 опытных констант связи на входе! Бег (g_4(μ), g_R(μ)) строится чисто сверху вниз от
    геометрических граничных условий кристалла (ai4_kk, aiL_kk) на M_KK из U.stats(ρ*) и теоретико-групповых
    коэффициентов PS-D (без SM.ps_runner / A0 при M_Z).
    При y_M(M_UV) = λ_L = 2/τ = 1.23607 и λ_Δ(M_UV) = 0 (c_y ∈ [4.0, 5.0], центр c_y = 4.5)
    бег вниз к M_pair даёт y_M(M_R) ≈ 1.126 и M_Δ / M_X ∈ [0.664, 0.908] (центр 0.788 ≈ τ/2 = 0.809)."""
    st = U.stats(rho)
    sc = (U.X_UNIT / st['a4']) ** 2 / 4.0
    ai4_kk = st['y2'] * sc + (4.0 / (12.0 * math.pi) if dr_ms else 0.0)
    aiL_kk = st['x2'] * sc + (2.0 / (12.0 * math.pi) if dr_ms else 0.0)
    Mkk_g = SM.MP / (2.0 * math.sqrt(ai4_kk))
    gr = U.grain(rho)
    M_UV = SM.MP / U.X_UNIT
    M_pair = gr * (TAU ** -20)
    M_N3 = 2.0 * gr * (TAU ** -20) * U.LAMBDA_L

    b_ps, B_ps = SM.coeffs(SM.PS_GROUPS, SM.PS_FERMIONS, SM.ps_scalars(SM.PS_SETS['D']))
    tKK, tUV, tR = math.log(Mkk_g / SM.MZ), math.log(M_UV / SM.MZ), math.log(M_pair / SM.MZ)
    a_UV = SM.run(np.array([ai4_kk, aiL_kk, aiL_kk]), tKK, tUV, b_ps, B_ps)

    def _f_gauge(t, ai):
        return -(b_ps + B_ps @ (1.0 / ai) / (4.0 * math.pi)) / (2.0 * math.pi)

    sol_g = solve_ivp(_f_gauge, (tUV, tR), a_UV, rtol=1e-10, atol=1e-12, dense_output=True)
    a_at_R = sol_g.y[:, -1]
    g4 = math.sqrt(4.0 * math.pi / float(a_at_R[0]))
    gR = math.sqrt(4.0 * math.pi / float(a_at_R[1]))
    r_X = math.sqrt(0.5) * g4; r_WR = gR; r_ZR = math.sqrt(gR ** 2 + 1.5 * g4 ** 2)
    B_g = (3.0 / (16.0 * math.pi ** 2)) * (6 * r_X ** 4 + 2 * r_WR ** 4 + r_ZR ** 4)
    y_crit = (B_g * 16.0 * math.pi ** 2 / 2.0) ** 0.25

    def _run_cy(cy):
        def rhs(t, y):
            ym, lam = y
            ai = sol_g.sol(t - math.log(SM.MZ))
            g4t2 = 4.0 * math.pi / float(ai[0]); gRt2 = 4.0 * math.pi / float(ai[1])
            rXt = math.sqrt(0.5 * g4t2); rWRt = math.sqrt(gRt2); rZRt = math.sqrt(gRt2 + 1.5 * g4t2)
            Bgt = (3.0 / (16.0 * math.pi ** 2)) * (6 * rXt ** 4 + 2 * rWRt ** 4 + rZRt ** 4)
            dym = (ym / (16.0 * math.pi ** 2)) * (cy * ym ** 2 - 11.25 * g4t2 - 4.50 * gRt2)
            dlam = Bgt - (2.0 / (16.0 * math.pi ** 2)) * (ym ** 4) + (12.0 * lam ** 2 + 4.0 * lam * ym ** 2) / (16.0 * math.pi ** 2)
            return [dym, dlam]
        sol = solve_ivp(rhs, [math.log(M_UV), math.log(M_pair)], [U.LAMBDA_L, 0.0], rtol=1e-9)
        ym_R, lam_R = float(sol.y[0, -1]), float(sol.y[1, -1])
        vR = math.sqrt(2.0) * M_N3 / ym_R; MX = r_X * vR
        return ym_R, lam_R, (math.sqrt(max(2.0 * lam_R, 0.0)) * vR / MX if lam_R > 0 else 0.0)

    ym4, lam4, md4 = _run_cy(4.0)
    ym45, lam45, md45 = _run_cy(4.5)
    ym5, lam5, md5 = _run_cy(5.0)
    return dict(y_crit=float(y_crit), y_uv=float(U.LAMBDA_L),
                ym_R=float(ym45), md_4=float(md4), md_45=float(md45), md_5=float(md5))


def run_crystal_hydrogen(rg):
    from goldlab.world import store
    from goldlab.instruments import resolvent as RS
    W = store.load('мир31')
    alpha_cr = rg['alpha_0']
    me_eV = rg['me_pole'] * 0.99945568 * 1e9
    U_coul = RS.field(W, alpha_cr)
    rA = np.linalg.norm(W['X'][W['A']][:, 1:], axis=1)
    u_edge = float(U_coul[rA > 7.8].mean())
    U_cal = U_coul - (u_edge + alpha_cr / float(rA[rA > 7.8].mean()))

    Ls = np.array([1.2, 1.5, 2.0, 2.5, 3.0, 3.5])
    rats = []
    for L_bohr in Ls:
        m_lat = 1.0 / (alpha_cr * L_bohr)
        E_lat, _, _ = RS.levels(W, m=m_lat, U=U_cal, wall=0.0, nlev=3)
        E1s_eV = float(E_lat[0]) * (me_eV / m_lat)
        E1s_neu = exact_neumann_1s(9.0 / L_bohr) * (me_eV * alpha_cr ** 2)
        rats.append(E1s_eV / E1s_neu)
    rats = np.array(rats)
    invL = 1.0 / Ls
    _, intercept1 = np.polyfit(invL[1:5], rats[1:5], 1)
    _, _, intercept2 = np.polyfit(invL, rats, 2)
    E1s_lin = float(intercept1 * rg['E1s_analytic'])
    E1s_quad = float(intercept2 * rg['E1s_analytic'])
    return dict(Ls=Ls.tolist(), ratios=rats.tolist(), monotonic=bool(np.all(np.diff(rats) > 0)),
                cont_ratio=float(intercept1), cont_ratio_q=float(intercept2),
                E1s_crystal=E1s_lin, E1s_crystal_q=E1s_quad)


def run_all():
    rg = run_rg_chain(TAU ** -3, dr_ms=True, k_delta=1.0)
    rd = radiative_delta_mass()
    rg_th = run_rg_chain(TAU ** -3, dr_ms=True, k_delta=rd['md_45'])  # 0 свободных параметров: M_Δ/M_X из y_M(M_UV)=λ_L (§919)!
    ch = run_crystal_hydrogen(rg_th)
    print(f"GOLDEN_RHO rho={rg['rho']:.8f} lbl={rg['labels']} ratio_geom={rg['ratio_geom']:.6f} ratio_ps={rg['ratio_ps']:.6f} ppm={rg['ratio_ppm']:+.1f}")
    print(f"RG_LOW aem0_inv={rg['aem_0_inv']:.2f} s2={rg['s2_mz']:.5f} as_mz={rg['as_mz']:.4f} Lam={rg['Lam_QCD']:.3f} nd_mev={rg['nd_mev']:.1f}")
    print(f"RG_TH ai4_err={rg_th['ai4_err_pct']:+.3f}% aiL_err={rg_th['aiL_err_pct']:+.3f}% aem0_inv={rg_th['aem_0_inv']:.2f} s2={rg_th['s2_mz']:.5f} as_mz={rg_th['as_mz']:.4f} Lam={rg_th['Lam_QCD']:.3f}")
    print(f"RAD_DELTA y_uv={rd['y_uv']:.4f} y_R={rd['ym_R']:.4f} md4={rd['md_4']:.3f} md45={rd['md_45']:.3f} md5={rd['md_5']:.3f}")
    print(f"HYDROGEN_BRIDGE tau_steps={rg_th['n_tau_steps']:.2f} mono={int(ch['monotonic'])} cont_r={ch['cont_ratio']:.4f} cont_q={ch['cont_ratio_q']:.4f} E1s_an={rg_th['E1s_analytic']:.3f} E1s_cr={ch['E1s_crystal']:.3f} E1s_q={ch['E1s_crystal_q']:.3f}")
    return dict(rg=rg, rg_th=rg_th, rd=rd, ch=ch)


if __name__ == '__main__':
    run_all()
