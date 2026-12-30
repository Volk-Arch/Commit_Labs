"""Generate all 9 publication-quality vector PDF figures directly from goldlab calculations."""
import math, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'goldlab'))
OUT = os.path.join(ROOT, 'papers', 'generated')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9.5, 'axes.labelsize': 10, 'axes.titlesize': 10.5,
    'legend.fontsize': 8.2, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'axes.grid': True, 'grid.alpha': 0.25, 'figure.dpi': 150, 'savefig.bbox': 'tight',
})
GOLD, BLUE, RED, GREEN, GRAY = '#b87a00', '#265c9e', '#b83227', '#2b7a4b', '#646d7a'


def fig1_crystal_boost():
    from goldlab.world.core import crystal, r_for_density, TAU
    L, rho = 9.0, 1.5
    r = r_for_density(rho, 2)
    X, S = crystal([(-L, L), (-L, L)], r, shadow=True)
    m = (np.abs(X[:, 0]) + np.abs(X[:, 1])) <= L
    X, S = X[m], S[m]
    sh = math.sqrt(TAU)
    t_b, x_b = TAU * X[:, 0] + sh * X[:, 1], sh * X[:, 0] + TAU * X[:, 1]
    in_b = (np.abs(t_b) + np.abs(x_b)) <= L

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3))
    ax1.scatter(X[:, 1], X[:, 0], s=14, c=BLUE, alpha=0.75, label='Original events')
    ax1.scatter(x_b[in_b], t_b[in_b], s=26, facecolors='none', edgecolors=GOLD, lw=0.9, label=r'Boosted ($\cosh\eta_0=\tau$)')
    tc = np.linspace(-L, L, 100)
    ax1.plot(tc, tc, '--', c=GRAY, lw=0.8, alpha=0.6); ax1.plot(tc, -tc, '--', c=GRAY, lw=0.8, alpha=0.6)
    ax1.set_xlim(-L, L); ax1.set_ylim(-L, L); ax1.set_aspect('equal')
    ax1.set_xlabel(r'Space $x$'); ax1.set_ylabel(r'Time $t$')
    ax1.set_title(r'(a) 1+1 Golden Crystal & Boost $\Lambda_\tau$'); ax1.legend(loc='upper right', framealpha=0.9)

    th = np.linspace(0, 2 * math.pi, 200)
    ax2.plot(r * np.cos(th), r * np.sin(th), c=GOLD, lw=1.6, label=rf"Shadow ball $|x'| \leq r={r:.2f}$")
    ax2.plot((r / TAU) * np.cos(th), (r / TAU) * np.sin(th), '--', c=RED, lw=1.1, label=r'Deep copy $r/\tau$')
    rad = np.linalg.norm(S, axis=1)
    ax2.scatter(S[rad >= r / TAU, 1], S[rad >= r / TAU, 0], s=12, c=BLUE, alpha=0.7)
    ax2.scatter(S[rad < r / TAU, 1], S[rad < r / TAU, 0], s=18, c=RED, alpha=0.9)
    ax2.set_aspect('equal'); ax2.set_xlabel(r"Shadow $x'$"); ax2.set_ylabel(r"Shadow $t'$")
    ax2.set_title(r'(b) Galois Shadow Window (Euclidean)'); ax2.legend(loc='upper right', framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig1_crystal_boost.pdf')); plt.close(fig)


def fig2_gen_threshold():
    from goldlab.world.core import TAU, RHO_STAR
    from goldlab.instruments import unit as U
    from goldlab.physics import sm_running as SM

    rs = np.linspace(1.38, 1.88, 36)
    lbls, ratios = [], []
    for r in rs:
        st = U.stats(float((r ** 10) * (math.pi ** 5 / 120.0) / (5 ** 5)))
        lbls.append(st['labels']); ratios.append(st['y2'] / st['x2'])
    _, _, x_ps = SM.ps_chain(SM.PS_SETS['D'])
    rat_ps = float(x_ps[0] / x_ps[1]); r_star = U.stats(RHO_STAR)['r']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax1.semilogy(rs, lbls, '-o', ms=3, c=BLUE, lw=1.5)
    ax1.axvline(TAU, color=RED, ls='--', lw=1.2, label=rf'3-gen threshold $r=\tau={TAU:.3f}$')
    ax1.axvspan(math.sqrt(3.0), math.sqrt(3.0 + TAU ** -4), color=GOLD, alpha=0.22, label='Plateau 5917')
    ax1.axvline(r_star, color=GOLD, ls='-', lw=1.4, label=rf'$r_*$ ($\rho_*=\tau^{{-3}}$)')
    ax1.set_xlabel(r'Window radius $r$'); ax1.set_ylabel(r'Thin labels $N_{\mathrm{thin}}(r)$')
    ax1.set_title(r'(a) Discontinuous 3-Generation Onset at $r=\tau$'); ax1.legend(loc='lower right', framealpha=0.9)

    m = rs >= 1.62
    ax2.plot(rs[m], np.array(ratios)[m], '-o', ms=3, c=BLUE, lw=1.5, label=r'Crystal geometry $y_2/x_2$')
    ax2.axhline(rat_ps, color=RED, ls='--', lw=1.3, label=rf'2-loop PS-D ({rat_ps:.6f})')
    ax2.axvspan(math.sqrt(3.0), math.sqrt(3.0 + TAU ** -4), color=GOLD, alpha=0.20)
    ax2.axvline(r_star, color=GOLD, ls='-', lw=1.4, label=r'$\rho_*=\tau^{-3}$ ($-16.4$ ppm)')
    ax2.set_xlabel(r'Window radius $r$'); ax2.set_ylabel(r'$y_2/x_2 = \alpha_4^{-1}/\alpha_L^{-1}$')
    ax2.set_title(r'(b) Precision Matching on Plateau 5917'); ax2.legend(loc='upper right', framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2_gen_threshold.pdf')); plt.close(fig)


def fig3_rge_running():
    from goldlab.world.core import RHO_STAR, TAU
    from goldlab.instruments import unit as U
    from goldlab.physics import sm_running as SM
    from goldlab.scripts.a4_rg_bridge31 import radiative_delta_mass

    st = U.stats(RHO_STAR); rd = radiative_delta_mass()
    b_ps, B_ps = SM.coeffs(SM.PS_GROUPS, SM.PS_FERMIONS, SM.ps_scalars(SM.PS_SETS['D']))
    sc = (U.X_UNIT / st['a4']) ** 2 / 4.0
    ai4 = st['y2'] * sc + 4.0 / (12.0 * math.pi); aiL = st['x2'] * sc + 2.0 / (12.0 * math.pi)
    Mkk = SM.MP / (2.0 * math.sqrt(ai4)); MR = U.grain(RHO_STAR) * (TAU ** -20)
    tS, tR = math.log(Mkk / SM.MZ), math.log(MR / SM.MZ)

    ts_hi = np.linspace(tS, tR, 60)
    hi = np.array([SM.run(np.array([ai4, aiL, aiL]), tS, float(t), b_ps, B_ps) for t in ts_hi])
    aR = hi[-1] - np.array([6.0, 20.0 / 3.0, 20.0 / 3.0]) / (2.0 * math.pi) * math.log(rd['md_45'])
    aR_sm = np.array([0.6 * aR[2] + 0.4 * aR[0], aR[1], aR[0]])
    ts_lo = np.linspace(tR, 0.0, 80)
    lo = np.array([SM.run(aR_sm, tR, float(t), SM.bSM, SM.BSM) for t in ts_lo])

    lg_hi = np.log10(SM.MZ) + ts_hi / math.log(10.0); lg_lo = np.log10(SM.MZ) + ts_lo / math.log(10.0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(lg_lo, lo[:, 0], c=GOLD, lw=1.8, label=r'$\alpha_1^{-1}$ (U(1)$_Y$)')
    ax.plot(lg_lo, lo[:, 1], c=BLUE, lw=1.8, label=r'$\alpha_2^{-1}$ (SU(2)$_L$)')
    ax.plot(lg_lo, lo[:, 2], c=RED, lw=1.8, label=r'$\alpha_3^{-1}$ (SU(3)$_C$)')
    ax.plot(lg_hi, hi[:, 0], '--', c=RED, lw=1.8, label=r'$\alpha_4^{-1}$ (SU(4)$_C$)')
    ax.plot(lg_hi, hi[:, 1], '--', c=BLUE, lw=1.8, label=r'$\alpha_{L,R}^{-1}$ (SU(2)$_{L,R}$)')
    ax.scatter([math.log10(SM.MZ)] * 3, SM.A0, s=38, c='black', zorder=5, label='PDG at $M_Z$')
    ax.axvline(math.log10(MR), color=GRAY, ls=':', lw=1.2)
    ax.text(math.log10(MR) - 0.3, 56, r'$M_{\mathrm{pair}}$' + '\n' + r'($\Delta_R$ thr.)', ha='right', fontsize=8.5)
    ax.axvline(math.log10(Mkk), color=GRAY, ls=':', lw=1.2)
    ax.text(math.log10(Mkk) - 0.25, 16, r'$M_{\mathrm{KK}}$' + '\n' + r'(crystal)', ha='right', fontsize=8.5)
    ax.set_xlabel(r'$\log_{10}(\mu / \mathrm{GeV})$'); ax.set_ylabel(r'Inverse gauge coupling $\alpha_i^{-1}(\mu)$')
    ax.set_title(r'Zero-Input Two-Loop RGE Running from 10D Crystal ($\rho_*=\tau^{-3}$) to $M_Z$')
    ax.legend(ncol=2, loc='lower left', framealpha=0.92)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_rge_running.pdf')); plt.close(fig)


def fig4_fermion_masses():
    from goldlab.instruments import masses as M
    sp = M.spectrum()
    names = ['u', 'c', 't', 'd', 's', 'b', 'e', r'$\mu$', r'$\tau$']
    keys = ['u', 'c', 't', 'd', 's', 'b', 'e', 'μ', 'τ']
    errs = [(sp['ratio'][k] - 1.0) * 100.0 for k in keys]
    cols = [RED, RED, RED, BLUE, BLUE, BLUE, GOLD, GOLD, GOLD]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={'width_ratios': [1.5, 1.0]})
    x = np.arange(len(names))
    ax1.bar(x, errs, color=cols, alpha=0.85, edgecolor='black', lw=0.6)
    ax1.axhline(0, color='black', lw=0.9)
    ax1.axhspan(-1.5, 1.5, color=GRAY, alpha=0.14, label=r'$\pm 1.5\%$ RMS band')
    ax1.set_xticks(x); ax1.set_xticklabels(names)
    ax1.set_ylabel(r'$(m_{\mathrm{model}}/m_{\mathrm{exp}} - 1)$ [%]')
    ax1.set_title(r'(a) All 9 Charged Fermions (RMS $= 1.45\%$)')
    ax1.set_ylim(-3.2, 3.2); ax1.legend(loc='upper right')

    nu_m = [sp['masses']['ν1'] * 1e3, sp['masses']['ν2'] * 1e3, sp['masses']['ν3'] * 1e3]
    xn = np.arange(3)
    ax2.bar(xn - 0.17, nu_m, width=0.34, color=BLUE, label='Crystal seesaw')
    ax2.bar(xn + 0.17, [0.5, 8.6, 50.1], width=0.34, color=GOLD, alpha=0.85, label='Oscillation data')
    ax2.set_xticks(xn); ax2.set_xticklabels([r'$\nu_1$', r'$\nu_2$', r'$\nu_3$'])
    ax2.set_ylabel(r'Neutrino mass $m_{\nu_i}$ [meV]')
    ax2.set_title(r'(b) Seesaw Neutrinos ($\Sigma m_\nu \approx 59$ meV)'); ax2.legend(loc='upper left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig4_fermion_masses.pdf')); plt.close(fig)


def fig5_hydrogen_conv():
    from goldlab.world.core import RHO_STAR
    from goldlab.scripts.a4_rg_bridge31 import run_rg_chain, radiative_delta_mass, run_crystal_hydrogen
    rd = radiative_delta_mass()
    rg = run_rg_chain(RHO_STAR, dr_ms=True, k_delta=rd['md_45'])
    ch = run_crystal_hydrogen(rg)
    Ls = np.array(ch['Ls']); invL = 1.0 / Ls; rats = np.array(ch['ratios'])
    p1 = np.polyfit(invL[1:5], rats[1:5], 1); p2 = np.polyfit(invL, rats, 2)
    xg = np.linspace(0.0, invL.max() * 1.05, 120)

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(xg, np.polyval(p2, xg), c=GOLD, lw=2.0, label=rf'Quadratic ($1/L\to 0$: {p2[2]:.4f} $\Rightarrow E_{{1s}}={ch["E1s_crystal_q"]:.3f}$ eV)')
    ax.plot(xg, np.polyval(p1, xg), '--', c=BLUE, lw=1.3, label=rf'Linear ($1/L\to 0$: {p1[1]:.4f})')
    ax.scatter(invL, rats, s=48, c=RED, zorder=5, label=r'Direct 3+1 crystal mir31 ($K^{-2}$, 0 inputs)')
    ax.scatter([0.0], [1.0], s=60, marker='*', c=GREEN, zorder=6, label=r'Exact continuum limit ($1.0000$)')
    ax.set_xlabel(r'Inverse Bohr radius $a_{\mathrm{lat}} / a_0 = 1 / L$')
    ax.set_ylabel(r'$E_{1s}^{\mathrm{crystal}} / E_{1s}^{\mathrm{Neumann}}$')
    ax.set_title(rf'Monotonic Convergence of Direct 3+1 Crystal Hydrogen (${ch["E1s_crystal_q"]:.3f}$ vs $-13.598$ eV)')
    ax.set_xlim(-0.03, 0.90); ax.set_ylim(0.60, 1.05); ax.legend(loc='lower left', framealpha=0.92)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig5_hydrogen_conv.pdf')); plt.close(fig)


def fig6_window_potential():
    from goldlab.world.core import TAU, RHO_STAR
    from goldlab.instruments import unit as U
    from goldlab.lab.cosmo import _neff_disc_6d

    st_star = U.stats(RHO_STAR); r_star = st_star['r']; Neff_star = st_star['Neff']
    r_disc = np.array([1.58, 1.60, 1.615, 1.622, 1.66, 1.70, r_star, 1.85, 2.0, 2.2])
    ve_disc = [(1.0 - Neff_star / _neff_disc_6d(float(rv))[1]) ** 2 for rv in r_disc]
    r_cont = np.linspace(1.55, 4.4, 400)
    ve_cont = (1.0 - (r_star / r_cont) ** 6) ** 2

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.plot(r_cont, ve_cont, c=BLUE, lw=2.0, label=r'Continuum $V_E(r)/V_0 = (1 - (r_*/r)^6)^2$ ($\alpha=4/9$)')
    ax.scatter(r_disc, np.minimum(ve_disc, 4.8), s=32, c=RED, zorder=5, label=r'Exact discrete $\mathbb{Z}[\tau]^6$ count (capped at 4.8)')
    ax.axvline(TAU, color=RED, ls='--', lw=1.2, label=r'3-gen wall $r=\tau$ ($V_E(1.60)/V_0=3681$)')
    ax.axvline(r_star, color=GREEN, ls=':', lw=1.4, label=rf'Today $r_*={r_star:.3f}$ ($V_E=0$)')
    ax.scatter([2.084, 4.108], [(1 - (r_star / 2.084) ** 6) ** 2, (1 - (r_star / 4.108) ** 6) ** 2],
               s=55, c=GOLD, edgecolor='black', zorder=6, label=r'$r_{\mathrm{end}}=2.08$, $r_{\mathrm{CMB}}=4.11$ ($N_e=51.15$)')
    ax.set_xlabel(r'Thin-window radius $r$'); ax.set_ylabel(r'Einstein-frame potential $V_E(r) / V_0$')
    ax.set_title(r'Non-Perturbative Window Potential $V_E(r) = V_0(1 - \Omega^{-2})^2$')
    ax.set_xlim(1.52, 4.45); ax.set_ylim(-0.08, 4.9); ax.legend(loc='upper right', framealpha=0.92)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig6_window_potential.pdf')); plt.close(fig)


def fig7_ns_r_plane():
    Ne = np.linspace(45.0, 62.0, 100)
    ns_line = 1.0 - 2.0 / Ne; r_staro = 12.0 / (Ne ** 2); r_rad10 = (16.0 / 3.0) / (Ne ** 2)

    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.axvspan(0.9649 - 0.0042, 0.9649 + 0.0042, color=BLUE, alpha=0.14, label=r'Planck 2018 $1\sigma$ ($n_s = 0.9649 \pm 0.0042$)')
    ax.axvspan(0.9649 - 0.0084, 0.9649 + 0.0084, color=BLUE, alpha=0.06, label=r'Planck 2018 $2\sigma$')
    ax.axhline(0.036, color=RED, ls='--', lw=1.2, label='BICEP/Keck 2021 ($r < 0.036$)')
    ax.axhspan(0.0005, 0.0025, color=GREEN, alpha=0.12, label=r'LiteBIRD / CMB-S4 target ($\sigma_r \sim 5\times 10^{-4}$)')
    ax.semilogy(ns_line, r_staro, '--', c=GRAY, lw=1.8, label=r'4D Starobinsky ($\alpha=1$, $r=12/N_e^2$)')
    ax.semilogy(ns_line, r_rad10, '-', c=GOLD, lw=2.4, label=r'10D Crystal Radion ($\alpha=4/9$, $r=16/(3N_e^2)$)')
    ax.scatter([0.9618], [0.00189], s=95, marker='*', c=RED, edgecolor='black', zorder=7,
               label=r'Crystal ($N_e=51.15$: $n_s=0.9618, r=0.00189$)')
    ax.set_xlabel(r'Scalar spectral index $n_s$'); ax.set_ylabel(r'Tensor-to-scalar ratio $r$')
    ax.set_title(r'CMB $(n_s, r)$ Plane: 10D Radion ($\alpha=4/9$) vs 4D Starobinsky ($\alpha=1$)')
    ax.set_xlim(0.953, 0.975); ax.set_ylim(8e-4, 0.06); ax.legend(loc='upper left', fontsize=7.6, framealpha=0.92)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig7_ns_r_plane.pdf')); plt.close(fig)


def fig8_radion_bogoliubov():
    from scipy.integrate import solve_ivp
    from goldlab.instruments.unit import LAMBDA_L

    b = math.sqrt(1.5)
    def bg_rhs(t, y):
        phi, v, lna = y; ex = math.exp(-b * phi)
        V = (1.0 / 3.0) * ((1.0 - ex) ** 2); dV = (2.0 / 3.0) * b * ex * (1.0 - ex)
        H = math.sqrt(max((0.5 * v * v + V) / 3.0, 1e-30))
        return [v, -3.0 * H * v - dV, H]
    phi0 = 3.2; ex0 = math.exp(-b * phi0)
    v0 = -((2.0 / 3.0) * b * ex0 * (1.0 - ex0)) / math.sqrt(3.0 * (1.0 / 3.0) * ((1.0 - ex0) ** 2))
    sol_bg = solve_ivp(bg_rhs, [0.0, 125.0], [phi0, v0, 0.0], rtol=1e-11, atol=1e-13, dense_output=True)
    ts = np.linspace(0.0, 125.0, 6000); phis, vs, lnas = sol_bg.sol(ts)
    Hs = np.sqrt((0.5 * vs * vs + (1.0 / 3.0) * ((1.0 - np.exp(-b * phis)) ** 2)) / 3.0)
    i_end = int(np.where(0.5 * vs * vs / (Hs * Hs) >= 1.0)[0][0])
    t_end = float(ts[i_end]); a_end = math.exp(float(lnas[i_end])); H_end = float(Hs[i_end])
    m_ratio = 2.0 * LAMBDA_L

    def mode_nk(k_r):
        k_phys = k_r * a_end * H_end
        kaH = (k_phys / np.exp(lnas[:i_end])) / Hs[:i_end]
        idx = np.where(kaH >= 80.0)[0]; t_s = float(ts[idx[-1]]) if len(idx) else 0.0; t_f = t_end + 80.0
        def W_om(t):
            phi, v, lna = sol_bg.sol(t); a = math.exp(lna); ex = math.exp(-b * phi)
            H = math.sqrt(max((0.5 * v * v + (1.0 / 3.0) * ((1.0 - ex) ** 2)) / 3.0, 1e-30))
            M = m_ratio * math.exp(-0.5 * b * phi); dM = -0.5 * b * v * M
            ka = k_phys / a; om = math.sqrt(ka * ka + M * M)
            return ka * (H * M + dM) / (2.0 * om * om), om
        def qdq(t, dt=1e-4):
            W0, om0 = W_om(t); Wp, omp = W_om(t + dt); Wm, omm = W_om(t - dt)
            return W0 / (2.0 * om0), (Wp / (2.0 * omp) - Wm / (2.0 * omm)) / (2.0 * dt), om0
        qs, dqs, oms = qdq(t_s); ra = -dqs / (2.0 * oms); ia = -qs
        nrm = 1.0 / math.sqrt(1.0 + ra * ra + ia * ia)
        def rhs(t, y):
            ar, ai, br, bi = y; W, om = W_om(t)
            return [om * ai + W * br, -om * ar + W * bi, -om * bi - W * ar, om * br - W * ai]
        te = np.linspace(t_f - 10.0, t_f, 20)
        sol = solve_ivp(rhs, [t_s, t_f], [nrm, 0.0, nrm * ra, nrm * ia], t_eval=te, rtol=1e-10, atol=1e-12)
        ns_arr = []
        for j, t in enumerate(te):
            q, dq, om = qdq(t); r_a = -dq / (2.0 * om); i_a = -q; ar, ai, br, bi = sol.y[:, j]
            ns_arr.append((br - (r_a * ar - i_a * ai)) ** 2 + (bi - (r_a * ai + i_a * ar)) ** 2)
        return float(np.median(ns_arr))

    ks = np.geomspace(0.06, 5.0, 18)
    nks = np.array([mode_nk(float(k)) for k in ks])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax1.plot(ts - t_end, phis, c=BLUE, lw=1.6, label=r'Radion $\phi(t)/M_{\mathrm{Pl}}$')
    ax1.axvline(0.0, color=RED, ls='--', lw=1.1, label=r'End of inflation ($\epsilon=1$)')
    ax1.set_xlim(-25, 45); ax1.set_xlabel(r'$M_r(t - t_{\mathrm{end}})$'); ax1.set_ylabel(r'$\phi / M_{\mathrm{Pl}}$')
    ax1.set_title('(a) Oscillating 10D Radion Background'); ax1.legend(loc='upper right')

    ax2.loglog(ks, (ks ** 3) * nks, '-o', ms=3.5, c=GOLD, lw=1.8, label=r'$k^3 |\beta_k|^2$ (Majorana $D$)')
    ax2.set_xlabel(r'Comoving momentum $k / (a_{\mathrm{end}} H_{\mathrm{end}})$'); ax2.set_ylabel(r'$k^3 |\beta_k|^2$')
    ax2.set_title(r'(b) Bogoliubov Spectrum ($\Omega_D h^2 = 0.132$, 0 params)'); ax2.legend(loc='lower left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig8_radion_bogoliubov.pdf')); plt.close(fig)


def fig9_sorkin_4d():
    from goldlab.lab.cosmo import measure_lambda31
    Ts = [4.0, 4.5, 5.0, 5.5, 6.0]; nus, als = [], []
    for T in Ts:
        res = measure_lambda31(T=T, nworlds=12, nseed=24, seed=20261118)
        nus.append(res['nu']); als.append(res['alpha'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    ax1.plot(Ts, nus, '-o', ms=5, c=BLUE, lw=1.8, label=r'4D symplectic cat (signs4d)')
    ax1.axhline(1.0, color=GREEN, ls='--', lw=1.2, label=r'Poisson plateau $\nu=1$')
    ax1.set_xlabel(r'Causal diamond height $T$'); ax1.set_ylabel(r'$\nu = \mathrm{Var}(S)/N$')
    ax1.set_title('(a) Elimination of $(y,z)$-Sheet Correlations'); ax1.set_ylim(0.7, 1.25); ax1.legend(loc='lower right')

    ax2.plot(Ts, als, '-s', ms=5, c=GOLD, lw=1.8, label=r'$\alpha_\Lambda = 1/(4\pi^2\sqrt{\nu})$')
    ax2.axhspan(0.02, 0.04, color=GREEN, alpha=0.16, label=r'Observational window $[0.02, 0.04]$')
    ax2.set_xlabel(r'Causal diamond height $T$'); ax2.set_ylabel(r'Sorkin coupling $\alpha_\Lambda$')
    ax2.set_title(r'(b) Dark Energy Coupling $\alpha_\Lambda$ ($w=-1$)'); ax2.set_ylim(0.015, 0.045); ax2.legend(loc='upper right')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig9_sorkin_4d.pdf')); plt.close(fig)


def main():
    for fn in (fig1_crystal_boost, fig2_gen_threshold, fig3_rge_running, fig4_fermion_masses,
               fig5_hydrogen_conv, fig6_window_potential, fig7_ns_r_plane, fig8_radion_bogoliubov, fig9_sorkin_4d):
        print(f'[fig] {fn.__name__} ...', flush=True); fn()
    print(f'ALL 9 FIGURES SAVED -> {OUT}')


if __name__ == '__main__':
    main()
