"""ИНТЕРАКТИВНАЯ ЧЁРНАЯ ДЫРА ДЛЯ ВКЛАДКИ «ВСЕЛЕННАЯ» (§910):
Масса M (G=c=1 ⇒ r_s=2M, r_ph=3M, b_crit=3√3·M, T_H=1/(8πM)):
1) Точные геодезические фотонов (захват b<b_crit, фотонная сфера, линзирование Δφ≈4M/b);
2) Падающее тело: синхронные часы далёкого наблюдателя t_∞ и собственные τ(t_∞);
3) Излучение Хокинга: пары у горизонта, испарение M(t) и разогрев T_H(t)=1/(8πM(t))."""
import math
import numpy as np


def _trace_photon(M, b, r_start=16.0, n_steps=80, dt=0.45):
    rs = 2.0 * M; r = math.hypot(r_start, b); phi = math.atan2(b, -r_start)
    sgn_r = -1.0; pts = []; captured = False; sub = 8; h = dt / sub
    for _ in range(n_steps):
        pts.append([round(r * math.cos(phi), 3), round(r * math.sin(phi), 3), 0.0])
        if captured or r > 26.0: continue
        for _s in range(sub):
            if r <= rs * 1.02: r = rs * 1.01; captured = True; break
            f = max(1.0 - rs / r, 1e-5); rad = 1.0 - (b * b / (r * r)) * f
            if rad <= 0.0: sgn_r = +1.0; rad = 0.0
            dr = sgn_r * f * math.sqrt(rad)
            rm = max(r + 0.5 * h * dr, rs * 1.005); fm = max(1.0 - rs / rm, 1e-5)
            radm = max(1.0 - (b * b / (rm * rm)) * fm, 0.0)
            r_new = r + h * (sgn_r * fm * math.sqrt(radm))
            if sgn_r < 0 and r_new < r and (1.0 - (b * b / (r_new * r_new)) * max(1.0 - rs / r_new, 1e-5)) <= 0.0:
                sgn_r = +1.0
            r = max(r_new, rs * 1.01); phi += h * (fm * b / (rm * rm))
            if r <= rs * 1.02: captured = True; break
    defl = abs(math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])) if (not captured and len(pts) >= 2) else float('nan')
    return pts, captured, defl


def _trace_infall(M, r0=10.0, L_ang=0.0, n_steps=80, dt=0.45):
    """Точная геодезическая Шварцшильда в координатном времени t_∞:
    dr/dt = (f/E)·u_r,  du_r/dt = (f/E)·(−M/r² + L²/r³ − 3ML²/r⁴),  dφ/dt = (f/E)·L/r²,  dτ/dt = f/E."""
    rs = 2.0 * M; f0 = max(1.0 - rs / r0, 0.05)
    E = math.sqrt(f0 * (1.0 + (L_ang / r0) ** 2))
    r = r0; ur = 0.0; phi = 0.0; tau = 0.0; t_inf = 0.0
    pts, t_list, tau_list, rate_list, r_list = [], [], [], [], []
    sub = 16; h = dt / sub
    for _ in range(n_steps):
        f_now = max(1.0 - rs / r, 1e-6)
        pts.append([round(r * math.cos(phi), 3), round(r * math.sin(phi), 3), 0.0])
        t_list.append(round(t_inf, 3)); tau_list.append(round(tau, 3))
        rate_list.append(round(f_now / E, 4)); r_list.append(round(r, 3))
        for _s in range(sub):
            def _rhs(rr, uu):
                ff = max(1.0 - rs / rr, 1e-6); s = ff / E
                acc = -M / (rr * rr) + (L_ang * L_ang) / (rr ** 3) - 3.0 * M * (L_ang * L_ang) / (rr ** 4)
                return s * uu, s * acc, s * L_ang / (rr * rr), s
            dr1, du1, dp1, dt1 = _rhs(r, ur)
            rm = max(r + 0.5 * h * dr1, rs * 1.0005); um = ur + 0.5 * h * du1
            dr2, du2, dp2, dt2 = _rhs(rm, um)
            r = max(r + h * dr2, rs * 1.0005); ur += h * du2; phi += h * dp2; tau += h * dt2; t_inf += h
            if r <= rs * 1.001 and ur < 0: ur *= 0.92
    return dict(pts=pts, t_inf=t_list, tau=tau_list, rate=rate_list, r=r_list)


def _crystal_clock_profile(M, r_list, rho=2.0, T_win=6.0):
    """Живой замер гравитационного замедления часов ПРЯМО НА 3+1 КРИСТАЛЛЕ Z[τ]⁴ (`world/core.crystal`)!
    На 5 контрольных радиусах r > r_s строим причинный ромб высоты Δτ = T_win · √(1 − r_s/r)
    (темп событий в локальном гравитационном потенциале) и считаем длину самой длинной причинной цепочки L(r)
    через ДП по световому конусу `precedes` (как в clock31!). Сравниваем L(r)/L_∞ с ОТО √(1 − r_s/r)."""
    from goldlab.world.core import crystal, precedes, r_for_density

    rs = 2.0 * M
    r4 = r_for_density(rho, 4)

    def _longest_chain_in_diamond(H_loc):
        if H_loc < 0.35:
            return 0, 0
        h = 0.5 * H_loc
        X = crystal([(0.0, H_loc), (-h, h), (-h, h), (-h, h)], r4)
        if len(X) == 0:
            return 0, 0
        # Причинный ромб между (0,0,0,0) и (H_loc,0,0,0)
        rad = np.linalg.norm(X[:, 1:], axis=1)
        in_d = (X[:, 0] > rad) & ((H_loc - X[:, 0]) > rad)
        Xd = X[in_d]
        if len(Xd) > 450:
            idx = np.linspace(0, len(Xd) - 1, 450, dtype=int)
            Xd = Xd[idx]
        if len(Xd) < 2:
            return len(Xd), len(Xd)
        C = precedes(Xd)
        dp = np.ones(len(Xd), dtype=int)
        for j in range(1, len(Xd)):
            prev = np.nonzero(C[:j, j])[0]
            if len(prev):
                dp[j] = 1 + int(dp[prev].max())
        return int(dp.max()), int(len(Xd))

    L_inf, N_inf = _longest_chain_in_diamond(T_win)
    L_inf = max(L_inf, 1)
    r_max = max(float(max(r_list)), rs * 2.5)
    probes = [round(rs * f, 2) for f in (3.0, 2.2, 1.6, 1.25, 1.08) if rs * f <= r_max * 1.15]
    if not probes:
        probes = [round(rs * 1.8, 2), round(rs * 1.2, 2)]
    rows = []
    for rp in probes:
        gr_rate = math.sqrt(max(1.0 - rs / rp, 1e-4))
        L_r, N_r = _crystal_clock_profile_pt = _longest_chain_in_diamond(T_win * gr_rate)
        cr_rate = L_r / float(L_inf)
        rows.append(dict(r=rp, r_over_rs=round(rp / rs, 2), gr_rate=round(gr_rate, 3),
                         crystal_rate=round(cr_rate, 3), chain_len=L_r, events=N_r))
    return dict(L_inf=L_inf, N_inf=N_inf, rho=rho, rows=rows)


def simulate_blackhole(M=1.5, n_photons=7, b_min=2.0, b_max=11.0, r_drop=11.0, L_drop=2.2, hawking=True, n_steps=80, dt=0.45):
    M = max(0.3, min(float(M), 5.0))
    rs = 2.0 * M; r_ph = 3.0 * M; b_crit = 3.0 * math.sqrt(3.0) * M; T_H0 = 1.0 / (8.0 * math.pi * M)
    bs = np.linspace(float(b_min), float(b_max), max(3, int(n_photons)))
    if b_min < b_crit < b_max: bs[int(np.argmin(np.abs(bs - b_crit)))] = b_crit * 1.015
    photons = []; n_cap = 0; best_defl = None
    for b in bs:
        pts, cap, defl = _trace_photon(M, float(b), r_start=16.0, n_steps=n_steps, dt=dt)
        if cap: n_cap += 1
        elif best_defl is None and b > b_crit * 1.15: best_defl = (float(b), float(defl), 4.0 * M / float(b))
        photons.append(dict(b=round(float(b), 2), captured=cap, defl=None if cap else round(float(defl), 3), pts=pts))

    infall_rad = _trace_infall(M, r0=min(max(r_drop, rs * 2.1), rs * 3.2), L_ang=0.0, n_steps=n_steps, dt=dt * 1.4)
    infall_orb = _trace_infall(M, r0=max(r_drop, rs * 2.5), L_ang=float(L_drop) * M, n_steps=n_steps, dt=dt)

    rng = np.random.default_rng(int(round(M * 100)) + 7)
    hawking_pairs = []; M_t = []; T_t = []; M_cur = M; evap_rate = 0.012 / max(M * M, 0.25)
    for k in range(n_steps):
        M_t.append(round(M_cur, 4)); T_cur = 1.0 / (8.0 * math.pi * max(M_cur, 0.15)); T_t.append(round(T_cur, 4))
        if hawking and k >= 4 and k % 5 == 0 and M_cur > 0.25:
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            E_q = float(rng.gamma(3.0, T_cur))
            M_cur = max(0.2, M_cur - min(0.08 * M_cur, evap_rate * (1.0 + 4.0 * E_q / max(T_cur, 1e-3))))
            rs_k = 2.0 * M_cur; out_pts = []; in_pts = []; r_o = rs_k * 1.12; r_i = rs_k * 1.04
            for sj in range(n_steps):
                if sj < k: out_pts.append(None); in_pts.append(None)
                else:
                    out_pts.append([round(r_o * u[0], 3), round(r_o * u[1], 3), round(r_o * u[2], 3)])
                    in_pts.append([round(r_i * u[0], 3), round(r_i * u[1], 3), round(r_i * u[2], 3)])
                    r_o += 0.38; r_i = max(0.1, r_i * 0.72)
            hawking_pairs.append(dict(born=k, E=round(E_q, 4), T_H=round(T_cur, 4), out_pts=out_pts, in_pts=in_pts))

    oms = np.linspace(0.05 * T_H0, 8.0 * T_H0, 40)
    planck = (oms ** 2) / np.expm1(np.clip(oms / max(T_H0, 1e-6), 1e-4, 50.0))
    planck /= max(float(planck.max()), 1e-30)
    cr_clocks = _crystal_clock_profile(M, infall_rad["r"])
    cr_summary = ", ".join(f"r={x['r_over_rs']}r_s: крист={x['crystal_rate']:.2f}/ОТО={x['gr_rate']:.2f}" for x in cr_clocks["rows"][:4])
    notes = [
        f'M={M:.2f}, горизонт r_s={rs:.2f}, фотонная сфера r_ph={r_ph:.2f}, b_crit={b_crit:.2f}.',
        f'💎 Часы 3+1 кристалла (цепочки L(r)/L_∞, L_∞={cr_clocks["L_inf"]}): {cr_summary}.',
        f'Фотоны: захвачено {n_cap}/{len(photons)}' + (f'; линзирование (b={best_defl[0]:.1f}): Δφ={best_defl[1]:.3f} рад (4M/b={best_defl[2]:.3f}).' if best_defl else '.'),
        f'Часы падающего тела: t_∞={infall_rad["t_inf"][-1]:.1f} vs τ={infall_rad["tau"][-1]:.1f} (dτ/dt: {infall_rad["rate"][0]:.3f}→{infall_rad["rate"][-1]:.4f}).',
        f'Хокинг: T_H={T_H0:.4f}→{T_t[-1]:.4f}, M={M_t[0]:.3f}→{M_t[-1]:.3f} ({len(hawking_pairs)} пар).',
    ]
    return dict(M=M, rs=rs, r_ph=r_ph, b_crit=round(b_crit, 3), T_H=round(T_H0, 4), n_steps=n_steps, dt=dt,
                photons=photons, infall=infall_rad, orbit=infall_orb, hawking=hawking_pairs, M_t=M_t, T_t=T_t,
                crystal_clocks=cr_clocks,
                planck=dict(om=np.round(oms, 4).tolist(), y=np.round(planck, 4).tolist()), notes=notes)
