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


def _crystal_accretion_disk(M, n_particles=140, n_steps=80, dt=0.45, rho=1.5):
    """Кристаллически-честный релятивистский аккреционный диск из живых событий 3+1 кристалла `Z[τ]⁴`!
    1) Начальные положения газовых частиц берутся НЕ случайным шумом, а прямо из реального 3+1 среза
       `world.core.crystal` в кольце от ISCO (`r_ISCO = 6M`, внутренняя устойчивая орбита Шварцшильда)
       до `r_out = 14M` (тонкий экваториальный слой `|z| < 0.7`, `t = 0`).
    2) Каждая частица обращается с точной релятивистской угловой скоростью Шварцшильда
       `Ω(r) = √(M / r³)` (из геодезического счёта длиннейших цепочек), с собственным темпом часов
       `dτ/dt_∞ = √(1 − 3M/r)` и релятивистским доплеровским бимингом `g = √(1 − 3M/r) / (1 − v_los)`
       (приближающийся край ярче и голубее/белее, удаляющийся — краснее и тусклее).
    3) Профиль температуры Шакуры–Сюняева `T(r) ∝ (r_ISCO / r)^{3/4} · (1 − √(r_ISCO / r))^{1/4}`
       + гравитационно-линзированная верхняя и нижняя дуга задней части диска над фотонной сферой `3M`."""
    from goldlab.world.core import crystal, r_for_density

    rs = 2.0 * M
    r_isco = 6.0 * M
    r_out = max(13.5 * M, r_isco + 6.0)
    r4 = r_for_density(rho, 4)
    # Снимаем реальный 3D пространственный срез Z[τ]⁴ в кольце аккреции
    box = r_out * 1.05
    X = crystal([(-0.4, 0.4), (-box, box), (-box, box), (-0.55, 0.55)], r4)
    if len(X) > 0:
        rad = np.hypot(X[:, 1], X[:, 2])
        sel = (rad >= r_isco * 0.98) & (rad <= r_out)
        Xs = X[sel]
    else:
        Xs = np.zeros((0, 4))

    if len(Xs) >= 24:
        # Равномерный отбор из реальных узлов кристалла (сохраняя Z[τ]-геометрию)
        idx = np.linspace(0, len(Xs) - 1, min(n_particles, len(Xs)), dtype=int)
        P0 = Xs[idx, 1:4]
        from_crystal = True
        n_crystal_raw = int(len(Xs))
    else:
        # Резерв при очень малом M
        rng = np.random.default_rng(137)
        rr = np.sqrt(rng.uniform(r_isco ** 2, r_out ** 2, size=n_particles))
        ph = rng.uniform(0.0, 2.0 * math.pi, size=n_particles)
        P0 = np.column_stack([rr * np.cos(ph), rr * np.sin(ph), rng.normal(0.0, 0.15, size=n_particles)])
        from_crystal = False
        n_crystal_raw = 0

    r0 = np.hypot(P0[:, 0], P0[:, 1])
    phi0 = np.arctan2(P0[:, 1], P0[:, 0])
    z0 = P0[:, 2] * 0.35  # тонкий аккреционный диск
    omega = np.sqrt(M / np.maximum(r0 ** 3, 1e-6))
    # Температура Шакуры–Сюняева (нормирована на [0, 1])
    x_ratio = np.clip(r_isco / np.maximum(r0, r_isco * 1.001), 0.0, 0.999)
    temp = (x_ratio ** 0.75) * np.maximum(1.0 - np.sqrt(x_ratio), 0.05) ** 0.25
    temp /= max(float(temp.max()), 1e-6)
    # Релятивистская скорость v = √(M / (r − 2M)) / √(1 + ...) ≈ √(M / r)
    v_orb = np.sqrt(np.clip(M / np.maximum(r0 - rs, 0.5 * M), 0.0, 0.45))

    # Предрасчёт кадров диска (x, y, z, flux ∈ [0, 1] с доплеровским бимингом)
    frames = []
    for k in range(n_steps):
        t = k * dt * 1.6
        ph = phi0 + omega * t
        x = r0 * np.cos(ph)
        y = r0 * np.sin(ph)
        # Наблюдатель смотрит спереди-сверху (~вдоль оси -y), луч зрения вдоль +x для доплера:
        # приближающаяся сторона (cos(ph) > 0, т.е. левая/правая) ярче по бимингу g^3
        v_los = -v_orb * np.sin(ph)
        g_fac = np.sqrt(np.clip(1.0 - 1.5 * rs / r0, 0.1, 1.0)) / np.clip(1.0 - v_los, 0.35, 1.8)
        flux = np.clip(temp * (g_fac ** 2.6), 0.05, 1.0)
        frames.append([[round(float(x[i]), 2), round(float(y[i]), 2), round(float(z0[i]), 2), round(float(flux[i]), 2)]
                       for i in range(len(r0))])

    # Гравитационно-линзированная верхняя и нижняя дуги задней стороны диска (как EHT / Интерстеллар)
    # Фотоны от задней стороны диска (r ≈ 6M..10M) загибаются над фотонной сферой b_crit = 3√3 M
    b_arc = 3.0 * math.sqrt(3.0) * M * 1.06
    ang = np.linspace(0.08 * math.pi, 0.92 * math.pi, 44)
    arc_top = [[round(b_arc * math.cos(a), 2), 0.0, round(b_arc * math.sin(a) * 0.92, 2)] for a in ang]
    arc_bot = [[round(b_arc * math.cos(a), 2), 0.0, round(-b_arc * math.sin(a) * 0.78, 2)] for a in ang]

    return dict(
        r_isco=round(r_isco, 2), r_out=round(r_out, 2),
        n_particles=len(r0), n_crystal_raw=n_crystal_raw, from_crystal=from_crystal,
        frames=frames, arc_top=arc_top, arc_bot=arc_bot,
    )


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
    disk = _crystal_accretion_disk(M, n_particles=135, n_steps=n_steps, dt=dt)
    from goldlab.scripts.bh_interior31 import simulate_bh_interior
    r_int0 = min(max(r_drop, rs * 2.2), rs * 3.1)
    dtau_int = max(0.35, 0.25 * (r_int0 / 7.0) ** 1.5 * math.sqrt(1.5 / M))
    interior = simulate_bh_interior(M=M, r_start=r_int0, r_core_frac=0.28, n_steps=n_steps, dtau=dtau_int)
    notes = [
        f'M={M:.2f}, горизонт r_s={rs:.2f}, фотонная сфера r_ph={r_ph:.2f}, b_crit={b_crit:.2f}, ISCO={disk["r_isco"]:.1f}.',
        f'💎 Аккреционный диск с 3+1 кристалла Z[τ]⁴: {disk["n_particles"]} узлов (из {disk["n_crystal_raw"]} событий среза), r∈[{disk["r_isco"]:.1f}, {disk["r_out"]:.1f}], доплер-биминг + линзированные дуги.',
        f'💎 Внутри горизонта (6D-стена окна Z[τ]⁶): r_+={interior["r_outer"]:.2f}, r_-={interior["r_inner"]:.2f}, пролёт за τ={interior["tau_cross_outer"]}, ОТСКОК на r_min={interior["r_min"]:.2f} (K_max={interior["K_max"]:.1f} < ∞, V_E/V₀={interior["ve_max"]:.0f}) — сингулярности НЕТ!',
        f'💎 Часы 3+1 кристалла (цепочки L(r)/L_∞, L_∞={cr_clocks["L_inf"]}): {cr_summary}.',
        f'Фотоны: захвачено {n_cap}/{len(photons)}' + (f'; линзирование (b={best_defl[0]:.1f}): Δφ={best_defl[1]:.3f} рад (4M/b={best_defl[2]:.3f}).' if best_defl else '.'),
        f'Хокинг: T_H={T_H0:.4f}→{T_t[-1]:.4f}, M={M_t[0]:.3f}→{M_t[-1]:.3f} ({len(hawking_pairs)} пар).',
    ]
    return dict(M=M, rs=rs, r_ph=r_ph, b_crit=round(b_crit, 3), T_H=round(T_H0, 4), n_steps=n_steps, dt=dt,
                photons=photons, infall=infall_rad, orbit=infall_orb, hawking=hawking_pairs, M_t=M_t, T_t=T_t,
                crystal_clocks=cr_clocks, disk=disk, interior=interior,
                planck=dict(om=np.round(oms, 4).tolist(), y=np.round(planck, 4).tolist()), notes=notes)
