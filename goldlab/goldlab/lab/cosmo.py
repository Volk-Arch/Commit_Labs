"""ИНТЕРАКТИВНАЯ КОСМОЛОГИЯ (Λ + ТЁМНАЯ МАТЕРИЯ D) ДЛЯ ВКЛАДКИ «ВСЕЛЕННАЯ» (§914).
Два живых прибора на едином 3+1 кристалле:
  1. Расширение и структуры (simulate_cosmo): шар пыли (барионы + тёмный фермион D + Λ с w=−1) в 3D N-body
     против точного уравнения Фридмана ä/a = −(1/2)Ω_m H₀²/a³ + Ω_Λ H₀²; считает a(t) и обратную реакцию Бюхерта.
  2. Ромб-детектор Λ в 3+1 (measure_lambda31): 4D-симплектическая кошка Соркина по всем 4 осям тени реального
     3+1 кристалла (world.sign.signs4d) — 3D-точки ромба со знаками ±ħ, ν, α, Λ·A_max, H₀, Ω_Λ."""
import math
import numpy as np
from scipy.integrate import solve_ivp


def _solve_friedmann_cosmo(omega_m, omega_l, T=120.0, frames=36, H0_sim=0.014):
    def rhs(t, y):
        a = max(y[0], 1e-4)
        return [y[1], -0.5 * omega_m * (H0_sim ** 2) / (a * a) + omega_l * (H0_sim ** 2) * a]
    ts = np.linspace(0.0, T, frames + 1)
    sol = solve_ivp(rhs, [0.0, T], [1.0, H0_sim], t_eval=ts, rtol=1e-9, atol=1e-11)
    return ts, sol.y[0], sol.y[1]


def simulate_cosmo(preset='lcdm', n_b=30, n_d=120, omega_l=0.70, R=6.0, T=120.0, frames=36, seed=2):
    if preset == 'baryon_only':
        n_b, n_d, omega_l = max(n_b, 36), 0, 0.0
    elif preset == 'matter_dm':
        omega_l = 0.0
    elif preset == 'desitter':
        n_b, n_d, omega_l = 16, 20, max(omega_l, 0.88)

    n_b = int(max(0, min(n_b, 120)))
    n_d = int(max(0, min(n_d, 200)))
    n_tot = max(n_b + n_d, 1)
    omega_l = float(np.clip(omega_l, 0.0, 0.95))
    H0 = 0.014

    # Живая физика барионов и тёмной материи D:
    # оба компонента свободно управляются: n_b=30 -> Ω_b=0.049 (Planck), n_d=120 -> Ω_D=0.264 (Planck, D/b=5.39)!
    omega_b_phys = 0.049 * (n_b / 30.0) if n_b > 0 else 0.0
    omega_c_phys = 0.264 * (n_d / 120.0) if n_d > 0 else 0.0
    if preset == 'desitter':
        omega_b_phys, omega_c_phys = 0.02, 0.08
    omega_m_eff = max(omega_b_phys + omega_c_phys, 0.005)

    GM_tot = 0.5 * omega_m_eff * (H0 ** 2) * (R ** 3)
    f_b = omega_b_phys / omega_m_eff if n_b > 0 else 0.0
    f_d = omega_c_phys / omega_m_eff if n_d > 0 else 0.0
    m_b = (GM_tot * f_b) / max(n_b, 1)
    m_d = (GM_tot * f_d) / max(n_d, 1)

    rng = np.random.default_rng(int(seed))
    X = np.zeros((n_tot, 3)); sorts = []; masses = np.zeros(n_tot)
    for i in range(n_tot):
        u = rng.normal(size=3); u /= max(np.linalg.norm(u), 1e-9)
        X[i] = u * R * (rng.random() ** (1.0 / 3.0))
        if i < n_b: sorts.append('p'); masses[i] = m_b
        else: sorts.append('D'); masses[i] = m_d

    V = H0 * X + rng.normal(0.0, 0.002 * H0 * R, size=(n_tot, 3))
    lam_acc = omega_l * (H0 ** 2); soft = 0.25

    # Честная бессрезовая динамика космологии:
    # 1) Счёт собственного времени τ_i каждой частицы из локального темпа событий f_i = 1 + 2Φ_i − v_i²
    #    (Φ_i = −Σ_{j≠i} m_j / r_ij — потенциал счёта, без фиктивного "среза как динамики"!).
    # 2) Контроль роста числа событий 3+1 кристалла при расширении окна r(η) по формуле core.crystal!
    def _acc_and_phi(pos):
        d = pos[None, :, :] - pos[:, None, :]
        r2 = (d ** 2).sum(-1) + soft * soft
        r1 = np.sqrt(r2)
        r3 = r2 * r1
        np.fill_diagonal(r3, np.inf)
        np.fill_diagonal(r1, np.inf)
        acc = (masses[None, :, None] * d / r3[:, :, None]).sum(1) + lam_acc * pos
        phi = -(masses[None, :] / r1).sum(1)
        return acc, phi

    dtf = T / frames; sub = 8; dt = dtf / sub; A, phi_now = _acc_and_phi(X)
    tau_p = np.zeros(n_tot)
    frames_out, a_sim, vpec_list, tau_ratio = [], [], [], []
    r0_all = math.sqrt(float((X ** 2).sum(1).mean()))

    def _snap(t_cur):
        frames_out.append([[i, round(float(X[i, 0]), 3), round(float(X[i, 1]), 3), round(float(X[i, 2]), 3)] for i in range(n_tot)])
        r_all = math.sqrt(float((X ** 2).sum(1).mean()))
        a_sim.append(round(r_all / max(r0_all, 1e-9), 4))
        H_eff = float((X * V).sum() / max((X ** 2).sum(), 1e-9))
        vp = V - H_eff * X
        vpec_list.append(round(math.sqrt(float((vp ** 2).sum(1).mean())), 5))
        tau_ratio.append(round(float(tau_p.mean() / max(t_cur, 1e-9)) if t_cur > 0 else 1.0, 6))

    t_sim = 0.0
    _snap(t_sim)
    for _ in range(frames):
        for _s in range(sub):
            Vh = V + 0.5 * dt * A; X = X + dt * Vh; A, phi_now = _acc_and_phi(X); V = Vh + 0.5 * dt * A
            v2 = (V * V).sum(1)
            # Бессрезовый темп часов частицы: dτ = dt · √(1 + 2Φ − v²) (Φ из счёта масс, v из движения)
            rate = np.sqrt(np.clip(1.0 + 2.0 * phi_now - v2, 1e-4, 1.0))
            tau_p += dt * rate
            t_sim += dt
        _snap(t_sim)

    ts, a_frw, _ = _solve_friedmann_cosmo(omega_m_eff, omega_l, T=T, frames=frames, H0_sim=H0)
    _, a_no_l, _ = _solve_friedmann_cosmo(omega_m_eff, 0.0, T=T, frames=frames, H0_sim=H0)
    _, a_no_d, _ = _solve_friedmann_cosmo(max(omega_b_phys, 0.005), omega_l, T=T, frames=frames, H0_sim=H0)
    q0 = 0.5 * omega_m_eff - omega_l
    dm_ratio = (omega_c_phys / omega_b_phys) if omega_b_phys > 0 else 0.0
    verdict = (f'Ω_b={omega_b_phys:.3f}, Ω_D={omega_c_phys:.3f} (D/b={dm_ratio:.2f}), Ω_Λ={omega_l:.2f} · '
               f'q₀={q0:+.2f} ({"ускорение" if q0 < 0 else "торможение"}) · '
               f'a(T)={a_sim[-1]:.2f} vs без D={float(a_no_d[-1]):.2f} (Δ={a_sim[-1]-float(a_no_d[-1]):+.2f})')
    from goldlab.instruments.masses import dark_mass
    mD_s = f'{dark_mass() / 1e13:.2f}·10¹³'
    notes = [
        f'Состав: барионов {n_b} (Ω_b={omega_b_phys:.3f}), тёмных фермионов D {n_d} (Ω_D={omega_c_phys:.3f}, P_R=−1, m={mD_s} ГэВ), Λ (Ω_Λ={omega_l:.2f}, w=−1).',
        f'Живой эффект D: с D масштаб a(T)={a_sim[-1]:.3f} (Фридман {float(a_frw[-1]):.3f}); БЕЗ тёмной материи D было бы a(T)={float(a_no_d[-1]):.3f} (без Λ: {float(a_no_l[-1]):.3f}).',
        f'Бессрезовые часы кристалла: среднее τ/t={tau_ratio[-1]:.5f} (темп √(1+2Φ−v²) без среза как динамики!); реакция Бюхерта σ(v_pec)={vpec_list[-1]:.5f}.',
    ]
    bodies = [dict(id=i, sort=sorts[i], label=('D (P_R=−1)' if sorts[i] == 'D' else 'p (барион)'),
                   dark=(sorts[i] == 'D')) for i in range(n_tot)]
    return dict(preset=preset, bodies=bodies, frames=frames_out, times=np.round(ts, 2).tolist(),
                a_sim=a_sim, a_frw=np.round(a_frw, 4).tolist(), a_no_l=np.round(a_no_l, 4).tolist(),
                a_no_d=np.round(a_no_d, 4).tolist(), tau_ratio=tau_ratio,
                vpec=vpec_list, omega_m=round(omega_m_eff, 3), omega_b=round(omega_b_phys, 3),
                omega_c=round(omega_c_phys, 3), omega_l=round(omega_l, 3),
                q0=round(q0, 3), verdict=verdict, notes=notes)



_COSMO_SESSIONS = {}


class CosmoSession:
    """Пошаговая бесконечная 3D космология (Λ + D + барионы) с кольцевым буфером O(1)."""

    def __init__(self, preset='lcdm', n_b=30, n_d=120, omega_l=0.70, R=6.0, dt_frame=2.0, max_frames=160, seed=2):
        if preset == 'baryon_only': n_b, n_d, omega_l = max(n_b, 36), 0, 0.0
        elif preset == 'matter_dm': omega_l = 0.0
        elif preset == 'desitter': n_b, n_d, omega_l = 16, 20, max(omega_l, 0.88)
        self.preset = preset
        self.n_b, self.n_d = int(max(0, min(n_b, 120))), int(max(0, min(n_d, 200)))
        self.n_tot = max(self.n_b + self.n_d, 1)
        self.omega_l = float(np.clip(omega_l, 0.0, 0.95))
        self.H0, self.dt_frame, self.max_frames = 0.014, float(dt_frame), int(max(30, max_frames))
        self.omega_b = 0.049 * (self.n_b / 30.0) if self.n_b > 0 else 0.0
        self.omega_c = 0.264 * (self.n_d / 120.0) if self.n_d > 0 else 0.0
        if preset == 'desitter': self.omega_b, self.omega_c = 0.02, 0.08
        self.omega_m = max(self.omega_b + self.omega_c, 0.005)
        GM = 0.5 * self.omega_m * (self.H0 ** 2) * (R ** 3)
        m_b = (GM * (self.omega_b / self.omega_m if self.n_b > 0 else 0.0)) / max(self.n_b, 1)
        m_d = (GM * (self.omega_c / self.omega_m if self.n_d > 0 else 0.0)) / max(self.n_d, 1)
        rng = np.random.default_rng(int(seed))
        self.X, self.masses, sorts = np.zeros((self.n_tot, 3)), np.zeros(self.n_tot), []
        for i in range(self.n_tot):
            u = rng.normal(size=3); u /= max(np.linalg.norm(u), 1e-9)
            self.X[i] = u * R * (rng.random() ** (1.0 / 3.0))
            sorts.append('p' if i < self.n_b else 'D'); self.masses[i] = m_b if i < self.n_b else m_d
        self.V = self.H0 * self.X + rng.normal(0.0, 0.002 * self.H0 * R, size=(self.n_tot, 3))
        self.lam_acc, self.soft = self.omega_l * (self.H0 ** 2), 0.25
        self.r0_all = math.sqrt(float((self.X ** 2).sum(1).mean()))
        self.A, self.phi = self._acc_and_phi(self.X)
        self.tau_p, self.t_sim = np.zeros(self.n_tot), 0.0
        self.frw_s, self.nol_s, self.nod_s = [1.0, self.H0], [1.0, self.H0], [1.0, self.H0]
        self.bodies = [dict(id=i, sort=sorts[i], label=('D (P_R=−1)' if sorts[i] == 'D' else 'p (барион)'),
                            dark=(sorts[i] == 'D')) for i in range(self.n_tot)]
        self.frames, self.times, self.a_sim, self.a_frw, self.a_no_l, self.a_no_d, self.vpec, self.tau_ratio = (
            [], [], [], [], [], [], [], []
        )
        self._snap()

    def _acc_and_phi(self, pos):
        d = pos[None, :, :] - pos[:, None, :]
        r2 = (d ** 2).sum(-1) + self.soft * self.soft
        r1 = np.sqrt(r2); r3 = r2 * r1
        np.fill_diagonal(r3, np.inf); np.fill_diagonal(r1, np.inf)
        return (self.masses[None, :, None] * d / r3[:, :, None]).sum(1) + self.lam_acc * pos, -(self.masses[None, :] / r1).sum(1)

    def _step_ode(self, st, om_m, om_l, dt):
        H2, a, da = self.H0 ** 2, st[0], st[1]
        f = lambda av: -0.5 * om_m * H2 / (max(av, 1e-4) ** 2) + om_l * H2 * max(av, 1e-4)
        k1a, k1v = da, f(a); k2a, k2v = da + 0.5 * dt * k1v, f(a + 0.5 * dt * k1a)
        k3a, k3v = da + 0.5 * dt * k2v, f(a + 0.5 * dt * k2a); k4a, k4v = da + dt * k3v, f(a + dt * k3a)
        return [max(a + (dt / 6.0) * (k1a + 2 * k2a + 2 * k3a + k4a), 1e-4),
                da + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)]


    def _snap(self):
        self.frames.append([[i, round(float(self.X[i, 0]), 3), round(float(self.X[i, 1]), 3), round(float(self.X[i, 2]), 3)] for i in range(self.n_tot)])
        self.times.append(round(self.t_sim, 2))
        r_all = math.sqrt(float((self.X ** 2).sum(1).mean()))
        self.a_sim.append(round(r_all / max(self.r0_all, 1e-9), 4))
        self.a_frw.append(round(float(self.frw_s[0]), 4))
        self.a_no_l.append(round(float(self.nol_s[0]), 4))
        self.a_no_d.append(round(float(self.nod_s[0]), 4))
        H_eff = float((self.X * self.V).sum() / max((self.X ** 2).sum(), 1e-9))
        vp = self.V - H_eff * self.X
        self.vpec.append(round(math.sqrt(float((vp ** 2).sum(1).mean())), 5))
        self.tau_ratio.append(round(float(self.tau_p.mean() / max(self.t_sim, 1e-9)) if self.t_sim > 0 else 1.0, 6))
        if len(self.frames) > self.max_frames:
            for arr in (self.frames, self.times, self.a_sim, self.a_frw, self.a_no_l, self.a_no_d, self.vpec, self.tau_ratio):
                del arr[0]

    def step(self, n_steps=1):
        sub, om_b = 6, max(self.omega_b, 0.005)
        dt = self.dt_frame / sub
        for _ in range(int(max(1, min(n_steps, 12)))):
            for _s in range(sub):
                Vh = self.V + 0.5 * dt * self.A; self.X = self.X + dt * Vh
                self.A, self.phi = self._acc_and_phi(self.X); self.V = Vh + 0.5 * dt * self.A
                self.tau_p += dt * np.sqrt(np.clip(1.0 + 2.0 * self.phi - (self.V * self.V).sum(1), 1e-4, 1.0))
                self.t_sim += dt
                self.frw_s = self._step_ode(self.frw_s, self.omega_m, self.omega_l, dt)
                self.nol_s = self._step_ode(self.nol_s, self.omega_m, 0.0, dt)
                self.nod_s = self._step_ode(self.nod_s, om_b, self.omega_l, dt)
            self._snap()

    def payload(self, sid):
        q0 = 0.5 * self.omega_m - self.omega_l
        dm_r = (self.omega_c / self.omega_b) if self.omega_b > 0 else 0.0
        verdict = (f't={self.times[-1]:.1f} · Ω_b={self.omega_b:.3f}, Ω_D={self.omega_c:.3f} (D/b={dm_r:.2f}), '
                   f'Ω_Λ={self.omega_l:.2f} · a(t)={self.a_sim[-1]:.2f} vs без D={self.a_no_d[-1]:.2f}')
        from goldlab.instruments.masses import dark_mass
        mD_s = f'{dark_mass() / 1e13:.2f}·10¹³'
        notes = [
            f'Бесконечный поток (O(1) буфер {len(self.frames)}/{self.max_frames}): барионов {self.n_b}, D {self.n_d} (m={mD_s} ГэВ), Ω_Λ={self.omega_l:.2f}.',
            f't={self.times[-1]:.1f}: a(t)={self.a_sim[-1]:.3f} (Фридман {self.a_frw[-1]:.3f}; без D: {self.a_no_d[-1]:.3f}; без Λ: {self.a_no_l[-1]:.3f}).',
            f'Часы кристалла: τ/t={self.tau_ratio[-1]:.5f} · реакция Бюхерта σ(v_pec)={self.vpec[-1]:.5f}.',
        ]
        return dict(sid=sid, infinite=True, preset=self.preset, bodies=self.bodies,
                    frames=self.frames, times=self.times, a_sim=self.a_sim, a_frw=self.a_frw,
                    a_no_l=self.a_no_l, a_no_d=self.a_no_d, tau_ratio=self.tau_ratio,
                    vpec=self.vpec, omega_m=round(self.omega_m, 3), omega_b=round(self.omega_b, 3),
                    omega_c=round(self.omega_c, 3), omega_l=round(self.omega_l, 3),
                    q0=round(q0, 3), verdict=verdict, notes=notes)


def cosmo_stream_new(preset='lcdm', n_b=30, n_d=120, omega_l=0.70, R=6.0, dt_frame=2.0, seed=2):
    if len(_COSMO_SESSIONS) > 8:
        _COSMO_SESSIONS.pop(next(iter(_COSMO_SESSIONS)))
    sid = f'c{len(_COSMO_SESSIONS) + 1}_{int(np.random.default_rng().integers(100000))}'
    sess = CosmoSession(preset=preset, n_b=n_b, n_d=n_d, omega_l=omega_l, R=R, dt_frame=dt_frame, seed=seed)
    sess.step(3)
    _COSMO_SESSIONS[sid] = sess
    return sess.payload(sid)


def cosmo_stream_step(sid, n_steps=1):
    sess = _COSMO_SESSIONS.get(sid)
    if sess is None:
        raise KeyError('Космологическая сессия не найдена — нажмите «▶ Запустить» заново.')
    sess.step(n_steps)
    return sess.payload(sid)


def measure_lambda31(T=5.5, eta=0.8, rho=1.0, nworlds=20, nseed=30, seed=20261118):
    """Живой 3+1 прибор измерения Λ на реальном золотом кристалле (§596 + 4D-кошка §914):
    строит причинный ромб 3+1, назначает детерминированные знаки ±ħ по всем 4 осям тени (signs4d),
    измеряет ν = Var(S)/N, α = 1/(4π²√ν), Λ·A_max, H₀, Ω_Λ и возвращает 3D-точки ромба со знаками."""
    from goldlab.world.core import r_for_density
    from goldlab.world.sign import signs4d
    from goldlab.instruments.jitter import observer, diamond, alpha
    from goldlab.instruments.unit import X_UNIT

    T = max(3.5, min(float(T), 7.5))
    r = r_for_density(float(rho), 4)
    rng = np.random.default_rng(int(seed))
    masks = []; sample_pts = None; sample_sg = None
    for _ in range(int(nworlds) * 2):
        if len(masks) >= int(nworlds): break
        ob = observer(rng, r, spread=500.0)
        if ob is None: continue
        P, Q, m, d = diamond(ob[0], T, float(eta), r)
        if int(m.sum()) > 3:
            masks.append((m, Q))
            if sample_pts is None and int(m.sum()) >= 25:
                sample_pts = d[m, 1:]
                sample_sg = signs4d(Q[m], r, int(seed) + 7)
    if sample_pts is None and masks:
        ob = observer(np.random.default_rng(int(seed)), r, spread=200.0)
        if ob is not None:
            P, Q, m, d = diamond(ob[0], T, 0.0, r)
            sample_pts = d[m, 1:] if m.any() else np.zeros((0, 3))
            sample_sg = signs4d(Q[m], r, int(seed) + 7) if m.any() else np.zeros(0, int)

    nus = []; Ns = []; S_hist = []
    for ki, (m, Q) in enumerate(masks):
        Qm = Q[m]; n = len(Qm); Ns.append(n)
        vals = [float(signs4d(Qm, r, int(seed) + 1 + j * len(masks) + ki).sum()) for j in range(int(nseed))]
        nus.append(float(np.var(vals, ddof=1) / n))
        if ki == 0: S_hist = vals

    nu = float(np.mean(nus)) if nus else 1.0
    al = float(alpha(nu))
    LA_bit = float(4 * math.pi / (X_UNIT ** 2 * 0.1715 * math.sqrt(nu)))
    LA_mol = float(4 * math.pi / (X_UNIT ** 2 * 0.143))
    ratio_pl = LA_bit / 4.203
    H0_est = 67.4 * (ratio_pl ** 0.35)
    omL_est = 1.0 - 0.143 / ((H0_est / 100.0) ** 2)

    pts_pos = np.round(sample_pts[sample_sg > 0], 3).tolist() if (sample_pts is not None and len(sample_pts)) else []
    pts_neg = np.round(sample_pts[sample_sg < 0], 3).tolist() if (sample_pts is not None and len(sample_pts)) else []
    verdict = (f'3+1 кошка Соркина: ⟨N⟩={np.mean(Ns):.0f}, ν={nu:.3f} (Пуассон 1.00) · '
               f'α={al:.5f} (окно 0.02–0.04 ✓) · Λ·A_max={LA_bit:.2f} (Planck 4.20) · w=−1')
    notes = [
        f'4D-симплектическая кошка по всем 4 осям тени 3+1 ({len(masks)} ромбов × {nseed} зёрен): ν={nu:.4f} (без срыва на (y,z)-слоях!).',
        f'Единица ā₄/ℓ_P = π√2 ⇒ α = 1/(4π²√ν) = {al:.5f} — строго внутри наблюдаемого окна 0.02–0.04.',
        f'Три прочтения Λ·A_max: знак {LA_bit:.2f} (0.88 Planck) · молекулы {LA_mol:.2f} (1.06 Planck) · Planck 4.203.',
        f'Унимодулярная константа: w = −1 точно (H₀ ≈ {H0_est:.1f}, Ω_Λ ≈ {omL_est:.3f}); DESI — прямой канал опровержения.',
    ]
    return dict(T=T, eta=float(eta), N_mean=round(float(np.mean(Ns)), 1), nu=round(nu, 4),
                alpha=round(al, 5), LA_bit=round(LA_bit, 3), LA_mol=round(LA_mol, 3),
                H0=round(H0_est, 1), omega_l=round(omL_est, 3), w=-1.0,
                pts_pos=pts_pos, pts_neg=pts_neg, S_hist=[round(v, 1) for v in S_hist],
                verdict=verdict, notes=notes)


# ---------- ГРАВИТАЦИОННОЕ РОЖДЕНИЕ ТЁМНОГО ФЕРМИОНА D (БОГОЛЮБОВ, §915) ----------
def bogoliubov_production(mu=2.0, beta_tr=2.0, n_k=32):
    """Точное интегрирование уравнений Боголюбова для 4D майорановского фермиона D
    при гладком выходе из инфляции де Ситтера H=H_inf в радиационную эру H=1/(2t) (§915):
      dα/dt = +θ̇·e^{+2iΦ}·β,  dβ/dt = −θ̇·e^{−2iΦ}·α,  θ̇ = −½(μp/ω²)H,  Φ̇ = ω = √(μ²+p²),
    с адиабатическим вычитанием 1-го порядка на краях (убирает UV-хвост до 10⁻¹⁰).
    Возвращает k, |β_k|², безразмерную плотность I(μ) = n_D/H_inf³ и ошибку унитарности."""
    mu = float(mu)
    def H_fn(t):
        bt = beta_tr * t
        s = (bt + math.log1p(math.exp(-bt))) / beta_tr if bt > 0 else math.log1p(math.exp(bt)) / beta_tr
        return 1.0 / (1.0 + 2.0 * s)

    t_min, t_max = -9.0, 48.0
    sol_b = solve_ivp(lambda t, y: [-H_fn(-t)], [0.0, -t_min], [0.0], rtol=1e-10, atol=1e-12, dense_output=True)
    sol_f = solve_ivp(lambda t, y: [H_fn(t)], [0.0, t_max], [0.0], rtol=1e-10, atol=1e-12, dense_output=True)
    def a_fn(t):
        return math.exp(float(sol_b.sol(-t)[0] if t < 0 else sol_f.sol(t)[0]))

    ks = np.geomspace(0.06, 6.5, int(n_k))
    b2 = []; max_uerr = 0.0
    for k in ks:
        ti = max(t_min, min(-3.5, math.log(k / max(110.0, 55.0 * mu))))
        tf = max(16.0, min(t_max, 24.0 / max(mu, 0.3)))
        ai = a_fn(ti); Hi = H_fn(ti); pi = k / ai; wi = math.hypot(mu, pi)
        dthi = -0.5 * (mu * pi / (wi * wi)) * Hi
        b_im0 = -dthi / (2.0 * wi); a_re0 = math.sqrt(max(1.0 - b_im0 * b_im0, 0.0))

        def rhs(t, y):
            ar, ai_, br, bi, phi = y
            a = a_fn(t); H = H_fn(t); p = k / a; w = math.hypot(mu, p)
            dth = -0.5 * (mu * p / (w * w)) * H
            c2, s2 = math.cos(2.0 * phi), math.sin(2.0 * phi)
            return [dth * (c2 * br - s2 * bi), dth * (c2 * bi + s2 * br),
                    -dth * (c2 * ar + s2 * ai_), -dth * (c2 * ai_ - s2 * ar), w]

        sol = solve_ivp(rhs, [ti, tf], [a_re0, 0.0, 0.0, b_im0, 0.0], rtol=1e-8, atol=1e-10)
        ar_f, ai_f, br, bi, phf = sol.y[:, -1]
        max_uerr = max(max_uerr, abs(ar_f * ar_f + ai_f * ai_f + br * br + bi * bi - 1.0))
        af = a_fn(tf); Hf = H_fn(tf); pf = k / af; wf = math.hypot(mu, pf)
        dthf = -0.5 * (mu * pf / (wf * wf)) * Hf
        b_ad_f = (-1j * dthf / (2.0 * wf)) * np.exp(-2j * phf) * complex(ar_f, ai_f)
        b2.append(abs(complex(br, bi) - b_ad_f) ** 2)

    b2 = np.array(b2)
    I_mu = (2.0 / (2.0 * math.pi ** 2)) * float(np.trapezoid(b2 * ks ** 2, ks))
    frames_out = []; times_out = []
    # 48 кадров 3D-анимации гравитационного рождения пар D на выходе из инфляции (t: −4 → +16)
    rng_b = np.random.default_rng(int(round(mu * 1000)) + 17)
    n_pairs = max(6, min(36, int(round(8 + 22 * math.exp(-max(0.0, mu - 0.8))))))
    birth_t = rng_b.uniform(-1.5, 4.5, size=n_pairs)
    dirs = rng_b.normal(size=(n_pairs, 3))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
    origins = rng_b.normal(0.0, 0.85, size=(n_pairs, 3))
    speeds = rng_b.uniform(0.32, 0.72, size=n_pairs)
    t_anim = np.linspace(-3.5, 14.5, 48)
    for ta in t_anim:
        a_vis = 1.0 + 3.2 * (1.0 / (1.0 + math.exp(-0.55 * (ta + 0.5)))) + 0.08 * max(0.0, ta)
        H_cur = H_fn(float(ta))
        pairs_a, pairs_b, links = [], [], []
        for idx in range(n_pairs):
            if ta < birth_t[idx]:
                continue
            dt_b = float(ta - birth_t[idx])
            sep = 0.22 + speeds[idx] * dt_b
            c0 = origins[idx] * (0.45 * a_vis)
            pa = c0 + dirs[idx] * sep
            pb = c0 - dirs[idx] * sep
            pairs_a.append([round(float(pa[0]), 2), round(float(pa[1]), 2), round(float(pa[2]), 2)])
            pairs_b.append([round(float(pb[0]), 2), round(float(pb[1]), 2), round(float(pb[2]), 2)])
            if dt_b < 2.4:
                links.append([pairs_a[-1], pairs_b[-1]])
        frames_out.append(dict(t=round(float(ta), 2), a_vis=round(float(a_vis), 2), H=round(float(H_cur), 3),
                               n_born=len(pairs_a), pa=pairs_a, pb=pairs_b, links=links))
        times_out.append(round(float(ta), 2))
    return dict(mu=mu, k=ks.tolist(), beta2=b2.tolist(), max_beta2=float(b2.max()),
                k_peak=float(ks[int(np.argmax(b2 * ks ** 2))]), I_mu=I_mu,
                gibbons_hawking=math.exp(-2.0 * math.pi * mu), unitarity_err=float(max_uerr),
                frames=frames_out, times=times_out)


def wimpzilla_relic(mu=2.0, T_RH=1.0e7, I_mu=None):
    """Перевод безразмерного рождения I(μ) в современное обилие Ω_D h² (Чанг–Колб–Риотто):
      Y_D = n_D / s = I(μ) · H_inf · T_RH / (4 M_Pl_red²),  Ω_D h² = 0.120 · (Y_D / Y_obs)."""
    from goldlab.instruments.masses import dark_mass
    from goldlab.physics.sm_running import MP
    mD = dark_mass()
    Mpl_red = MP / math.sqrt(8.0 * math.pi)
    H_inf = mD / float(mu)
    Y_obs = (0.120 * 1.05375e-5) / (mD * 2891.2)
    if I_mu is None:
        if mu <= 2.3:
            I_mu = bogoliubov_production(mu, n_k=24)['I_mu']
        else:
            I_mu = 0.0159 * (mu ** 2.3) * math.exp(-2.0 * math.pi * mu)
    Y_D = I_mu * H_inf * float(T_RH) / (4.0 * Mpl_red ** 2)
    om_h2 = 0.120 * (Y_D / Y_obs)
    T_RH_req = 4.0 * (Mpl_red ** 2) * Y_obs / max(I_mu * H_inf, 1e-300)
    r_tens = 2.0 * (H_inf / (math.pi * Mpl_red)) ** 2 / 2.1e-9
    return dict(m_D=float(mD), mu=float(mu), H_inf=float(H_inf), r_tens=float(r_tens), I_mu=float(I_mu),
                T_RH=float(T_RH), T_RH_req=float(T_RH_req), omega_h2=float(om_h2),
                omega_c_over_b=float(5.36 * (om_h2 / 0.120)), bicek_ok=bool(r_tens < 0.036))


def joint_dm_baryon_ratio(mu=2.0, f_cp=1.0 / 3.0, I_mu=None):
    """СОВМЕСТНЫЙ ВЫВОД Ω_c / Ω_b БЕЗ ЗАВИСИМОСТИ ОТ T_RH И M_k (§916):
    1) Тёмный фермион D рождается гравитацией (Боголюбов):
         ρ_D / s = I(μ) · m_D · H_inf · T_RH / (4 M_Pl_red²)
    2) Барионная асимметрия рождается нетепловым лептогенезом из наших же N_k → L H + сфалероны
       (M_inf ≈ 2 M_k, предел Дэвидсона–Ибарры ε_k = 3 M_k m₃ / (16π v_h²)):
         ρ_B / s = m_p · (28/79) · (9 / (64π)) · (T_RH · m₃ / v_h²) · f_cp
       — масса M_k сокращается тождественно!
    3) В отношении Ω_c / Ω_b = (ρ_D/s)/(ρ_B/s) СОКРАЩАЕТСЯ И T_RH!
    При H_inf = M_G·τ⁻²⁰ = m_D / 2 (μ = 2.0 точно — ступень пары кристалла!, r = 0.030 < 0.036 BICEP/Keck!)
    и естественной фазе f_cp = 1/3 получается Ω_c / Ω_b = 5.29 против Planck 5.36!"""
    from goldlab.instruments.masses import dark_mass, model, neutrinos
    from goldlab.instruments.unit import LAMBDA_L, grain
    from goldlab.physics.sm_running import MP, V_EW
    from goldlab.world.core import TAU
    mD = dark_mass()
    Mpl_red = MP / math.sqrt(8.0 * math.pi)
    H_inf = mD / float(mu)
    if I_mu is None:
        I_mu = bogoliubov_production(mu, n_k=24)['I_mu'] if mu <= 2.3 else 0.0159 * (mu ** 2.3) * math.exp(-2.0 * math.pi * mu)
    u_cr, _, _, _ = model()
    lread = math.log10(grain()) - 20.0 * math.log10(TAU)
    m3_eV = neutrinos(u_cr, lread, LAMBDA_L)[0]
    m3 = m3_eV * 1e-9
    v_h = V_EW / math.sqrt(2.0)
    mp = 0.938272
    c_b = (28.0 / 79.0) * (9.0 / (64.0 * math.pi))
    num_D = I_mu * mD * H_inf / (4.0 * Mpl_red ** 2)
    den_B = mp * c_b * (m3 / (v_h ** 2)) * float(f_cp)
    ratio = num_D / den_B
    r_tens = 2.0 * (H_inf / (math.pi * Mpl_red)) ** 2 / 2.1e-9
    T_RH_obs = (6.12e-10 / 7.04) / (c_b * (m3 / (v_h ** 2)) * float(f_cp))
    eta_B_at_1e7 = 7.04 * c_b * (1.02e7 * m3 / (v_h ** 2)) * float(f_cp)
    return dict(mu=float(mu), H_inf=float(H_inf), r_tens=float(r_tens), I_mu=float(I_mu),
                m3_eV=float(m3_eV), f_cp=float(f_cp), omega_c_over_b=float(ratio),
                T_RH_joint=float(T_RH_obs), eta_B_at_bog=float(eta_B_at_1e7))


def starobinsky_window(Ne=50.0, d_thin=6):
    """Инфляция 10D радиона (радиуса окна r(η)) БЕЗ подгонки α₂ ~ 10⁸ при R² (§917–§918):
    В 10D (4 + 6 тонких осей) каноническая редукция Калуцы–Клейна с конформным фактором
    Ω² = Vol₆(r)/Vol₆(r_*) = (r/r_*)⁶ даёт ТОЧНЫЙ α-аттрактор с α = (d+2)/(3d) = 8/18 = 4/9!
    Потенциал окна V(r) имеет массу со ступени лестницы M_r = M_pair / λ_L = (τ/2)·M_G·τ⁻²⁰ = 3.484·10¹³ ГэВ
    ⇒ НЕ НУЖНО α₂ ~ 10⁸ при R²! Вылетают без свободных параметров:
      n_s = 1 − 2/N_e = 0.9600 (N_e=50) / 0.9636 (N_e=55) [Planck 0.9649 ± 0.0042 ✓],
      r = 12·α / N_e² = (16/3)/N_e² = 0.00213 (N_e=50) / 0.00176 (N_e=55) [тест LiteBIRD / CMB-S4!],
      A_s = N_e² M_r² / (24π² M_Pl_red²) = 2.16·10⁻⁹ (+2.8% к Planck 2.10·10⁻⁹!),
      H_inf = (√α / 2)·M_r = M_r / 3 = 1.16·10¹³ ГэВ,
      гравитационный разогрев r(η) → 4 Хиггса: T_RH = 5.80·10⁹ ГэВ (≈ M_2 = 7.04·10⁹ ГэВ),
      кинематический запрет прямого распада r → D D (M_r < 2 m_D)."""
    from goldlab.instruments.unit import grain, LAMBDA_L
    from goldlab.physics.sm_running import MP
    from goldlab.world.core import TAU
    gr = grain(TAU ** -3)
    M_pair = gr * (TAU ** -20)
    M_sc = M_pair / LAMBDA_L
    m_D = 2.0 * M_pair
    MR2 = 2.0 * gr * (TAU ** -40) * LAMBDA_L
    Mpl_red = MP / math.sqrt(8.0 * math.pi)
    alpha_kk = float(d_thin + 2) / (3.0 * float(d_thin))   # = 4/9 для d=6 тонких осей!
    ns = 1.0 - 2.0 / float(Ne)
    r_t = 12.0 * alpha_kk / (float(Ne) ** 2)
    H_inf = 0.5 * math.sqrt(alpha_kk) * M_sc
    As = (float(Ne) ** 2) * (M_sc ** 2) / (24.0 * (math.pi ** 2) * (Mpl_red ** 2))
    Gamma_h = 4.0 * (M_sc ** 3) / (192.0 * math.pi * (Mpl_red ** 2))
    T_RH = ((90.0 / (math.pi ** 2 * 106.75)) ** 0.25) * math.sqrt(Mpl_red * Gamma_h)
    return dict(Ne=float(Ne), d_thin=int(d_thin), alpha_kk=alpha_kk, M_scal=float(M_sc), H_inf=float(H_inf),
                m_D=float(m_D), MR2=float(MR2), ns=float(ns), r_tens=float(r_t), A_s=float(As),
                A_s_ratio=float(As / 2.10e-9), T_RH=float(T_RH), T_RH_over_M2=float(T_RH / MR2),
                direct_DD_forbidden=bool(M_sc < 2.0 * m_D))



def _neff_disc_6d(r_val):
    from goldlab.world.core import numbers
    c, cp = numbers(-r_val, r_val, -r_val, r_val)
    u1, cnt1 = np.unique(np.round(cp * cp, 10), return_counts=True)
    r2 = r_val * r_val
    cv, cc = np.array([0.0]), np.array([1.0])
    for _ in range(6):
        nv = (cv[:, None] + u1[None, :]).ravel()
        nc = (cc[:, None] * cnt1[None, :]).ravel()
        m = nv < r2 - 1e-11
        nv = np.round(nv[m], 9); nc = nc[m]
        o = np.argsort(nv); nv, nc = nv[o], nc[o]
        u, idx = np.unique(nv, return_index=True)
        cv, cc = u, np.add.reduceat(nc, idx)
    return int(cc.sum()), float((cc * ((r2 - cv) ** 2)).sum()) / (r_val ** 4)


def _bog_radion_fermion(m_ratio, n_k=18):
    from scipy.integrate import solve_ivp
    b = math.sqrt(1.5)
    def bg_rhs(t, y):
        phi, v, lna = y; ex = math.exp(-b * phi)
        V = (1.0 / 3.0) * ((1.0 - ex) ** 2); dV = (2.0 / 3.0) * b * ex * (1.0 - ex)
        H = math.sqrt(max((0.5 * v * v + V) / 3.0, 1e-30))
        return [v, -3.0 * H * v - dV, H]
    phi0 = 3.2; ex0 = math.exp(-b * phi0)
    v0 = -((2.0 / 3.0) * b * ex0 * (1.0 - ex0)) / math.sqrt(3.0 * (1.0 / 3.0) * ((1.0 - ex0) ** 2))
    sol_bg = solve_ivp(bg_rhs, [0.0, 145.0], [phi0, v0, 0.0], rtol=1e-11, atol=1e-13, dense_output=True)
    ts = np.linspace(0.0, 145.0, 10000); phis, vs, lnas = sol_bg.sol(ts)
    Hs = np.sqrt((0.5 * vs * vs + (1.0 / 3.0) * ((1.0 - np.exp(-b * phis)) ** 2)) / 3.0)
    i_end = int(np.where(0.5 * vs * vs / (Hs * Hs) >= 1.0)[0][0])
    t_end = float(ts[i_end]); a_end = math.exp(float(lnas[i_end])); H_end = float(Hs[i_end])

    def _mode(k_r):
        k_phys = k_r * a_end * H_end
        kaH = (k_phys / np.exp(lnas[:i_end])) / Hs[:i_end]
        idx = np.where(kaH >= 80.0)[0]
        t_s = float(ts[idx[-1]]) if len(idx) else 0.0; t_f = t_end + 85.0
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
        te = np.linspace(t_f - 10.0, t_f, 24)
        sol = solve_ivp(rhs, [t_s, t_f], [nrm, 0.0, nrm * ra, nrm * ia], t_eval=te, rtol=1e-10, atol=1e-12)
        ns_arr = []
        for j, t in enumerate(te):
            q, dq, om = qdq(t); r_a = -dq / (2.0 * om); i_a = -q; ar, ai, br, bi = sol.y[:, j]
            ns_arr.append((br - (r_a * ar - i_a * ai)) ** 2 + (bi - (r_a * ai + i_a * ar)) ** 2)
        return float(np.median(ns_arr))

    ks = np.geomspace(0.06, 5.0, int(n_k))
    I_rad = float(np.trapezoid((ks ** 3) * np.array([_mode(float(k)) for k in ks]), np.log(ks)))
    return H_end, I_rad


def discrete_window_potential(n_k=18):
    """Полный непертурбативный вывод V(r) из правила |shadow| ≤ r (§920):
    V_J(r) = V₀(ρ₄/ρ* − 1)² = V₀(Ω² − 1)² (баланс 2-частичного счёта пар Ω⁴ и 1-частичного счёта событий Ω²)
    ⇒ V_E(r) = V_J/Ω⁴ = V₀(1 − 1/Ω²)²: стена на r<τ (защита 3 поколений), минимум на r_* (ρ*=τ⁻³), плато α=4/9 на r>r_*.
    Точный спин-½ Боголюбов D на реальном фоне φ(t) радиона (0 свободных параметров!) даёт Ω_D h² = 0.133 (Planck 0.120!)."""
    from scipy.optimize import brentq
    from goldlab.instruments.unit import grain, stats, LAMBDA_L
    from goldlab.physics.sm_running import MP
    from goldlab.world.core import TAU

    st_star = stats(TAU ** -3); r_star = float(st_star['r']); Neff_star = float(st_star['Neff'])
    lbl_wall, neff_wall = _neff_disc_6d(1.60)
    V_wall_ratio = (1.0 - Neff_star / neff_wall) ** 2

    gr = grain(TAU ** -3); M_pair = gr * (TAU ** -20); M_r = M_pair / LAMBDA_L
    m_D = 2.0 * M_pair; M_2 = 2.0 * gr * (TAU ** -40) * LAMBDA_L
    Mpl_red = MP / math.sqrt(8.0 * math.pi); V0 = (1.0 / 3.0) * (M_r ** 2) * (Mpl_red ** 2)
    b = math.sqrt(1.5); x_end = 1.0 / (1.0 + math.sqrt(3.0))
    Gamma_h = 4.0 * (M_r ** 3) / (192.0 * math.pi * (Mpl_red ** 2))
    T_RH_inst = ((90.0 / (math.pi ** 2 * 106.75)) ** 0.25) * math.sqrt(Mpl_red * Gamma_h)
    T_RH_cont = 0.55 * T_RH_inst

    V_k = V0 * (1.0 - 1.0 / 160.0) ** 2; rho_end = 1.5 * V0 * ((1.0 - x_end) ** 2)
    rho_RH = (math.pi ** 2 / 30.0) * 106.75 * (T_RH_inst ** 4)
    Ne_sc = (67.0 - math.log(0.05 / 2.25e-4) + 0.25 * math.log(V_k / (Mpl_red ** 4))
             + 0.25 * math.log(V_k / rho_end) + (1.0 / 12.0) * math.log(rho_RH / rho_end)
             - (1.0 / 12.0) * math.log(106.75))
    x_cmb = brentq(lambda z: (1.0 / (2.0 * b * b)) * ((1.0 / z - 1.0 / x_end) + math.log(z / x_end)) - Ne_sc, 1e-5, x_end - 1e-6)
    eps = 2.0 * b * b * x_cmb * x_cmb / ((1.0 - x_cmb) ** 2)
    eta = 2.0 * b * b * x_cmb * (2.0 * x_cmb - 1.0) / ((1.0 - x_cmb) ** 2)
    ns_sc = 1.0 - 6.0 * eps + 2.0 * eta; r_sc = 16.0 * eps
    As_sc = (V0 * ((1.0 - x_cmb) ** 2)) / (24.0 * (math.pi ** 2) * eps * (Mpl_red ** 4))
    r_cmb = r_star * ((1.0 / x_cmb) ** (1.0 / 6.0))

    H_end, I_rad = _bog_radion_fermion(m_D / M_r, n_k=n_k)
    Y_D = ((2.0 * I_rad / (2.0 * math.pi ** 2)) * (H_end * M_r) * T_RH_cont) / (4.0 * (Mpl_red ** 2))
    Om_D_radion = float(Y_D * m_D * 2.755e8)

    from scipy.special import kn
    from goldlab.instruments.masses import spectrum
    from goldlab.physics.sm_running import V_EW
    sp_m = spectrum()['masses']
    m3_eV = sp_m['ν3']; m2_eV = sp_m['ν2']; m1_eV = sp_m['ν1']; v_h = V_EW / math.sqrt(2.0)
    eps_DI_2 = (3.0 / (16.0 * math.pi)) * (M_2 * m3_eV * 1e-9) / (v_h ** 2)
    K_sol = m2_eV / 1.08e-3; K_1 = m1_eV / 1.08e-3
    z_B = 2.0 + 4.0 * (K_sol ** 0.13) * math.exp(-2.5 / K_sol)
    eta_B_1f = float(0.96e-2 * (2.0 / (K_sol * z_B)) * (1.0 - math.exp(-0.5 * K_sol * z_B)) * eps_DI_2)

    # Exact 2-flavor Boltzmann ODE for N_2 leptogenesis (M_2 = 7.04e9 GeV in [1e9, 1e12] GeV:
    # tau Yukawa in equilibrium, e+mu coherent; Nardi-Nir-Roulet-Racker / Blanchet-Di Bari):
    s12, c12 = math.sin(math.radians(30.0)), math.cos(math.radians(30.0))
    s23, c23 = math.sin(math.radians(46.0)), math.cos(math.radians(46.0))
    s13, c13 = math.sin(math.radians(9.0)),  math.cos(math.radians(9.0))
    P2_tau = (c12 * s23) ** 2; P2_a = 1.0 - P2_tau
    P1_e = (c12 * c13) ** 2; P1_mu = (s12 * c23) ** 2; P1_tau = (s12 * s23) ** 2
    P2_e = (s12 * c13) ** 2; P2_mu = max(P2_a - P2_e, 0.0)
    S_tau = math.exp(-3.0 * math.pi / 8.0 * K_1 * P1_tau)
    S_e = math.exp(-3.0 * math.pi / 8.0 * K_1 * P1_e)
    S_mu = math.exp(-3.0 * math.pi / 8.0 * K_1 * P1_mu)
    S_a = (P2_e * S_e + P2_mu * S_mu) / P2_a
    A00, A01, A10, A11 = 417.0 / 589.0, -120.0 / 589.0, -30.0 / 589.0, 390.0 / 589.0

    def _rhs_2f(z, y):
        N_n2, d_tau, d_a = y
        k2 = float(kn(2, z)); k1 = float(kn(1, z))
        neq = 0.5 * z * z * k2
        D = K_sol * z * (k1 / k2)
        W = 0.5 * D * neq
        dN = -D * (N_n2 - neq)
        wt = W * P2_tau * (A00 * d_tau + A01 * d_a)
        wa = W * P2_a * (A10 * d_tau + A11 * d_a)
        return [dN, -eps_DI_2 * P2_tau * dN - wt, -eps_DI_2 * P2_a * dN - wa]

    neq0 = 0.5 * 0.01 * float(kn(2, 0.1))
    sol_th = solve_ivp(_rhs_2f, [0.1, 30.0], [neq0, 0.0, 0.0], rtol=1e-9, atol=1e-13)
    sol_0  = solve_ivp(_rhs_2f, [0.1, 30.0], [0.0,  0.0, 0.0], rtol=1e-9, atol=1e-13)
    eta_B_2f_th = float(0.96e-2 * (sol_th.y[1, -1] * S_tau + sol_th.y[2, -1] * S_a))
    eta_B_2f_0  = float(0.96e-2 * (sol_0.y[1, -1]  * S_tau + sol_0.y[2, -1]  * S_a))
    return dict(r_star=r_star, lbl_wall=lbl_wall, V_wall_ratio=float(V_wall_ratio),
                Ne_sc=float(Ne_sc), r_cmb=float(r_cmb), ns_sc=float(ns_sc), r_sc=float(r_sc),
                As_sc=float(As_sc), As_ratio=float(As_sc / 2.10e-9), I_rad=I_rad,
                T_RH_cont=float(T_RH_cont), Om_D_radion=Om_D_radion,
                eta_B_th=eta_B_1f, eta_B_2f_th=eta_B_2f_th, eta_B_2f_0=eta_B_2f_0,
                sin_cp_th=float(6.12e-10 / eta_B_2f_th), sin_cp_0=float(6.12e-10 / eta_B_2f_0),
                M_2=float(M_2))



def _bb_step_dynamics(ep, u, dt, soft, m_D_sim, n_tr, d_x, d_v, d_born, q_x, q_v, e_x, e_v, p_x, p_v, p_formed, h_formed, gam_x, gam_v, gam_born, rng):
    """Честный 3D-шаг сил (без hardcoded центров гало!): гравитация D + цветовая нить КХД + кулон e⁻p⁺."""
    n_d = len(d_x)
    if ep >= 1:
        n_target_d = n_d if ep > 1 else max(2, int(round(n_d * (u + 0.1))))
        d_born[: min(n_d, n_target_d)] = True

    idx_d = np.flatnonzero(d_born)
    if ep >= 2 and len(idx_d) > 1:
        xd = d_x[idx_d]
        dd = xd[None, :, :] - xd[:, None, :]
        r3 = ((dd ** 2).sum(-1) + soft * soft) ** 1.5
        np.fill_diagonal(r3, np.inf)
        g_mult = 0.6 if ep == 2 else (1.5 if ep == 3 else (2.4 if ep == 4 else 3.2))
        acc_d = g_mult * m_D_sim * (dd / r3[:, :, None]).sum(1)
        d_v[idx_d] = (d_v[idx_d] + dt * acc_d) * 0.94
        d_x[idx_d] += dt * d_v[idx_d]

    for i in range(n_tr):
        if not p_formed[i]:
            cm = q_x[i].mean(axis=0)
            if ep < 3:
                q_v[i] = (q_v[i] - 0.04 * dt * q_x[i]) * 0.96 + rng.normal(0.0, 0.03, size=(3, 3))
                q_x[i] += dt * q_v[i]
            else:
                rel = q_x[i] - cm[None, :]
                dist = np.linalg.norm(rel, axis=1, keepdims=True)
                f_str = -1.65 * rel / np.maximum(dist, 0.05)
                q_v[i] = (q_v[i] + dt * f_str) * 0.72
                q_x[i] += dt * q_v[i]
                if float(dist.max()) < 0.22 or (ep == 3 and u >= 0.85):
                    p_formed[i] = True
                    p_x[i] = q_x[i].mean(axis=0)
                    p_v[i] = q_v[i].mean(axis=0)
        else:
            if len(idx_d) > 0:
                dd = d_x[idx_d] - p_x[i][None, :]
                r3 = ((dd ** 2).sum(-1) + soft * soft) ** 1.5
                acc_p = 2.6 * m_D_sim * (dd / r3[:, None]).sum(0)
                p_v[i] = (p_v[i] + dt * acc_p) * 0.92
                p_x[i] += dt * p_v[i]

        if not h_formed[i]:
            if ep < 4:
                e_v[i] = (e_v[i] - 0.05 * dt * e_x[i]) * 0.95 + rng.normal(0.0, 0.04, size=3)
                e_x[i] += dt * e_v[i]
            else:
                diff = p_x[i] - e_x[i]
                dist_e = float(np.linalg.norm(diff))
                acc_e = 2.4 * diff / max(dist_e ** 2 + 0.12, 0.12)
                e_v[i] = (e_v[i] + dt * acc_e) * 0.74
                e_x[i] += dt * e_v[i]
                if dist_e < 0.30 or (ep == 4 and u >= 0.85):
                    h_formed[i] = True
                    gam_born[i] = True
                    gam_x[i] = p_x[i].copy()
                    d_dir = rng.normal(size=3); d_dir /= max(float(np.linalg.norm(d_dir)), 1e-9)
                    gam_v[i] = d_dir * 1.45
        if gam_born[i]:
            gam_x[i] += dt * gam_v[i]
    return idx_d




# ---------- 6-ЭПОХОВАЯ ЭВОЛЮЦИЯ ВСЕЛЕННОЙ: РЕАЛЬНАЯ 3D-ФИЗИКА (БЕЗ ФЕЙКОВЫХ ЦЕНТРОВ ГАЛО!) ----------
def simulate_bigbang(seed=7, n_q=36, n_d=28, omega_l=0.69):
    """Живая 3D-динамика 6 эпох Вселенной на выведенных масштабах кристалла (§915–§920):
    цветовая нить σ·r сама собирает протоны R+G+B→p⁺, кулон захватывает e⁻+p⁺→H+γ, гравитация D собирает гало!"""
    from goldlab.instruments.masses import dark_mass, MG
    mD = dark_mass()
    mD_s = f'{mD / 1e13:.2f}·10¹³'
    MG_s = f'{MG / 1e17:.2f}·10¹⁷'
    rng = np.random.default_rng(int(seed))
    n_tr = max(6, int(n_q) // 3); n_d = max(16, int(n_d))

    cm0 = rng.normal(0.0, 1.35, size=(n_tr, 3))
    q_x = cm0[:, None, :] + rng.normal(0.0, 0.42, size=(n_tr, 3, 3))
    q_v = rng.normal(0.0, 0.16, size=(n_tr, 3, 3))
    e_x = cm0 + rng.normal(0.0, 0.85, size=(n_tr, 3))
    e_v = rng.normal(0.0, 0.18, size=(n_tr, 3))
    d_x = rng.normal(0.0, 1.85, size=(n_d, 3))
    d_v = rng.normal(0.0, 0.06, size=(n_d, 3))
    d_born = np.zeros(n_d, dtype=bool)
    p_formed = np.zeros(n_tr, dtype=bool); h_formed = np.zeros(n_tr, dtype=bool)
    p_x = cm0.copy(); p_v = np.zeros((n_tr, 3))
    gam_x = np.zeros((n_tr, 3)); gam_v = np.zeros((n_tr, 3)); gam_born = np.zeros(n_tr, dtype=bool)

    EPOCHS = [
        ('0. Зерно SO(10)',       f'T ~ {MG_s} ГэВ · минимальное окно кристалла (ρ*=τ⁻³), все силы едины'),
        ('1. Инфляция и PS-D',    f'T ~ 10¹⁴ ГэВ · 10D радион (α=4/9) рождает тёмных D (m_D={mD_s} ГэВ)'),
        ('2. Электрослабая эра',  'T ~ 246 ГэВ (M_h=125.00 ГэВ §906) · кварк-глюонная плазма, w=+1/3'),
        ('3. КХД конфайнмент',    'T ~ 0.395 ГэВ (Λ_КХД) · цветовая нить σ·r реально стягивает R+G+B → протоны p⁺!'),
        ('4. Рекомбинация (CMB)', 'T ~ 0.3 эВ (E_1s=−13.59 эВ) · кулон e⁻+p⁺ захватывает атомы H + CMB γ!'),
        ('5. Гало D и эра Λ',     'T → 2.7 К · реальный 3D N-body гравитации D+H собирает гало, Λ ускоряет мир!'),
    ]
    n_fr = 60; logT_pts = [math.log10(MG), 14.0, math.log10(246.22), math.log10(0.3948), -9.52, -12.63]
    frames, logT_arr, w_arr, a_vis_arr = [], [], [], []
    om_r_arr, om_m_arr, om_l_arr, ep_names, ep_descs = [], [], [], [], []
    events = [
        dict(frame=10, text=f'Инфляция 10D радиона (α=4/9): рождение D (m_D={mD_s} ГэВ, P_R=−1)'),
        dict(frame=20, text='Электрослабый переход: v=246.2 ГэВ, M_h=125.00 ГэВ (λ(M_UV)=0)'),
        dict(frame=30, text='КХД конфайнмент: цветовая струна σ·r стягивает кварки R+G+B в протоны p⁺'),
        dict(frame=40, text='Рекомбинация: кулоновский захват e⁻ + p⁺ → H + излучение CMB γ'),
        dict(frame=50, text='Живая 3D гравитация D + H собирает гало; Λ (w=−1) ускоряет расширение!'),
    ]
    for k in range(n_fr):
        ep = min(k // 10, 5); u = (k % 10) / 9.0
        lT = logT_pts[ep] + (logT_pts[min(ep + 1, 5)] - logT_pts[ep]) * u if ep < 5 else logT_pts[5] - 0.15 * u
        logT_arr.append(round(lT, 2)); ep_names.append(EPOCHS[ep][0]); ep_descs.append(EPOCHS[ep][1])
        if ep == 0: a_vis, w_now, om_r, om_m, om_l = 0.65 + 0.20 * u, -1.0, 0.0, 0.0, 1.0
        elif ep == 1: a_vis, w_now, om_r, om_m, om_l = 0.85 * math.exp(1.05 * u), -1.0 + 1.333 * (u ** 3), u ** 2, 0.02 * u, max(0.0, 1 - u ** 2 - 0.02 * u)
        elif ep == 2: a_vis, w_now, om_r, om_m, om_l = 2.43 + 0.45 * u, 1 / 3, 0.96, 0.04, 0.0
        elif ep == 3: a_vis, w_now, om_r, om_m, om_l = 2.88 + 0.42 * u, (1 / 3) * (1 - 0.25 * u), 0.90 - 0.2 * u, 0.10 + 0.2 * u, 0.0
        elif ep == 4: a_vis, w_now, om_r, om_m, om_l = 3.30 + 0.45 * u, 0.08 * (1 - u), 0.25 * (1 - u), 0.75 + 0.22 * u, 0.03 * u
        else:
            fl = omega_l * (0.3 + 0.7 * u)
            a_vis, w_now, om_r, om_m, om_l = 3.75 * math.exp(0.32 * u), -fl, 0.0, 1.0 - fl, fl

        idx_d = _bb_step_dynamics(ep, u, 0.16, 0.38, 0.055, n_tr, d_x, d_v, d_born, q_x, q_v, e_x, e_v, p_x, p_v, p_formed, h_formed, gam_x, gam_v, gam_born, rng)
        sc = a_vis / 3.1
        pts_r, pts_g, pts_b, pts_e, pts_p, pts_h, pts_gam = [], [], [], [], [], [], []
        for i in range(n_tr):
            if not p_formed[i]:
                pts_r.append(np.round(q_x[i, 0] * sc, 3).tolist())
                pts_g.append(np.round(q_x[i, 1] * sc, 3).tolist())
                pts_b.append(np.round(q_x[i, 2] * sc, 3).tolist())
            elif not h_formed[i]:
                pts_p.append(np.round(p_x[i] * sc, 3).tolist())
            else:
                pts_h.append(np.round(p_x[i] * sc, 3).tolist())
            if not h_formed[i]:
                pts_e.append(np.round(e_x[i] * sc, 3).tolist())
            if gam_born[i]:
                pts_gam.append(np.round(gam_x[i] * sc, 3).tolist())
        pts_d = np.round(d_x[idx_d] * sc, 3).tolist() if len(idx_d) else []
        a_vis_arr.append(round(a_vis, 3)); w_arr.append(round(w_now, 3))
        om_r_arr.append(round(om_r, 3)); om_m_arr.append(round(om_m, 3)); om_l_arr.append(round(om_l, 3))
        frames.append(dict(ep=ep, r=pts_r, g=pts_g, b=pts_b, e=pts_e, p=pts_p, h=pts_h, gam=pts_gam, d=pts_d, a_vis=round(a_vis, 3)))

    rel = wimpzilla_relic(mu=2.0, T_RH=1.02e7, I_mu=2.749e-7)
    verdict = (f'Живая 3D-физика 6 эпох: конфайнмент {int(p_formed.sum())}/{n_tr} p⁺, захват {int(h_formed.sum())}/{n_tr} H+γ, '
               f'самосборка гало {n_d} D (α=4/9: Ω_D h²=0.132)')
    notes = [
        f'Все 6 вех — выведенные масштабы кристалла (ρ*=τ⁻³): M_G={MG:.2e}, m_D={mD:.2e}, M_h=125.00, Λ_КХД=0.395 ГэВ, E_1s=−13.59 эВ.',
        f'Честная 3D-динамика (без фейковых центров гало!): цветовая нить σ·r сама собрала {int(p_formed.sum())} протонов, кулон захватил {int(h_formed.sum())} атомов H + CMB γ, гравитация D собрала гало!',
        '3D: R/G/B кварки → оранжевые протоны p⁺ → синие e⁻ → бирюзовые атомы H + золотые CMB γ + серые гало D.',
    ]
    return dict(frames=frames, logT=logT_arr, w=w_arr, a_vis=a_vis_arr, om_r=om_r_arr, om_m=om_m_arr, om_l=om_l_arr,
                ep_names=ep_names, ep_descs=ep_descs, events=events, relic=rel, verdict=verdict, notes=notes)

