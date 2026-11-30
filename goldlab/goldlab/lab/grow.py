"""Заселённый мир на кристалле (G21 §903): единый строитель без решёточного engine31/sandbox.
Атомы (H, He, Li) и молекулы H₂ выращиваются на антицепи порядка (`instruments/resolvent.py`: поле K⁻²,
унитарная эволюция мод `evolve`), барионы uud/udd — малая КВ с выведенными массами кварков,
кварки и цветные связи — поток `lab/play.py:Sim`. Все прежние объекты `grow31` и живой режим Вселенной сохранены."""
import os
import numpy as np


def _load_crystal_slice():
    from goldlab.world.slice import slice_build, slice_cache
    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')
    return slice_build(1.0, 12.0, 9.0, 3.0, cache=slice_cache(work, 1.0, 12.0, 9.0, 3.0), dist=False)


def _quarks():
    items = [
        dict(sort='u', x=[-17, -2, -8], v=[0.02, 0, 0], colour='r'),
        dict(sort='u', x=[-13, -2, -8], v=[-0.02, 0, 0], anti=True, colour='r'),
        dict(sort='u', x=[12, -3, -8], v=[0, 0.015, 0], colour='r'),
        dict(sort='u', x=[15, 0, -8], v=[-0.01, -0.01, 0], colour='g'),
        dict(sort='d', x=[13, 2, -8], v=[0.01, -0.005, 0], colour='b'),
        dict(sort='d', x=[-3, 15, 8], v=[0.015, 0, 0], colour='g'),
        dict(sort='d', x=[1, 15, 8], v=[-0.015, 0, 0], anti=True, colour='g'),
    ]
    return items, [(0, 1, 'мезон'), (2, 3, 'барион'), (2, 4, 'барион'), (3, 4, 'барион'), (5, 6, 'мезон')]


def grow_world(T=12.0, samples=100, frames=13):
    """Заселённый мир на кристалле (G21 §903, замена решёточного engine31/sandbox):
    H (1e), He (2e), Li (3e) и две молекулы H₂ (2e+2e, одна растянута) выращены и эволюционируют унитарно
    на антицепи порядка (`instruments/resolvent.py`, точное поле K⁻²), барионы uud/udd — малая КВ,
    кварки и цветные связи — `play.simulate`. Всего 7 составных объектов, 10 электронов, 7 ядер, 7 кварков."""
    from goldlab.instruments import resolvent
    from goldlab.lab import play as PL
    from goldlab.physics.baryons import proton, neutron

    W = _load_crystal_slice()
    xa = W['XA'][:, 1:] - W['xc'][1:]
    G1 = resolvent.green(W); rho_s = float(W['rho_s']); ic = int(W['ic'])
    ts = np.linspace(0.0, T, frames)
    rng = np.random.default_rng(1000)

    def _nuc_field(Rsep=0.0, Z=1.0, alpha=0.8):
        if Rsep <= 0.0:
            return resolvent.field(W, Z * alpha), [np.zeros(3)]
        d = np.linalg.norm(xa - xa[ic], axis=1)
        cand = np.nonzero((d > 0.5) & (W['rhA'] < float(W['R']) - 1.0))[0]
        b = int(cand[np.argmin(np.abs(d[cand] - Rsep))])
        U = -4 * np.pi * alpha * rho_s * (G1[:, ic] + G1[:, b])
        mid = 0.5 * (xa[ic] + xa[b])
        return U, [xa[ic] - mid, xa[b] - mid]

    specs = [
        dict(kind='молекула H₂', pos=np.array([-14., -10., 0.]), vel=np.array([0.010, 0., 0.]), Z=1.0, ne=2, Rsep=3.0, stretch=0.0, alpha=0.8),
        dict(kind='водород',     pos=np.array([  0., -10., 0.]), vel=np.array([0., -0.015, 0.]), Z=1.0, ne=1, Rsep=0.0, stretch=0.0, alpha=0.8),
        dict(kind='гелий',       pos=np.array([ 14., -10., 0.]), vel=np.array([0.010, 0.005, 0.]), Z=2.0, ne=2, Rsep=0.0, stretch=0.0, alpha=0.7),
        dict(kind='литий',       pos=np.array([-10.,  12., 0.]), vel=np.array([0., -0.010, 0.]), Z=3.0, ne=3, Rsep=0.0, stretch=0.0, alpha=0.5),
        dict(kind='молекула H₂', pos=np.array([ 12.,  12., 0.]), vel=np.array([-0.005, 0.010, 0.]), Z=1.0, ne=2, Rsep=4.0, stretch=1.0, alpha=0.8),
    ]

    group_data = []
    for sp in specs:
        U, nuc_offs = _nuc_field(sp['Rsep'], sp['Z'], sp['alpha'])
        ev, _, EV = resolvent.levels(W, 1.0, U, nlev=max(4, sp['ne'] + 1))
        psis0 = []
        for ei in range(sp['ne']):
            psi = (0.85 * EV[:, 1] + 0.5268 * EV[:, 2]) if (sp['kind'] == 'литий' and ei == 2) else (0.95 * EV[:, 0] + 0.3122 * EV[:, 1])
            psi = psi.astype(complex); psi /= np.linalg.norm(psi)
            psis0.append(psi)
        e_traj = [resolvent.evolve(W, 1.0, p0, ts, U=U, nlev=max(4, sp['ne'] + 1)) for p0 in psis0]
        d0 = sum(np.abs(p0) ** 2 for p0 in psis0); d0 /= d0.sum()
        take = rng.choice(len(xa), min(samples, len(xa)), replace=False, p=d0)
        group_data.append((sp, nuc_offs, e_traj, take))

    items, links = _quarks()
    sim = PL.simulate(items, T=T, frames=frames - 1, alpha=0.0, sigma=0.03, kappa=0.0,
                      on_crystal=False, decays=False, vertices=False, box=80.0)
    baryons = [('протон uud (КВ)', proton(K=5, cache=True), np.array([-22., 18., -12.])),
               ('нейтрон udd (КВ)', neutron(K=5, cache=True), np.array([22., 18., -12.]))]

    out_frames, stats = [], []
    rms0 = None
    for k in range(frames):
        tk = float(ts[k])
        clouds = []; nuclei = []; total_norm = 0.0
        for gi, (sp, nuc_offs, e_traj, take) in enumerate(group_data):
            center = sp['pos'] + sp['vel'] * tk
            dens = np.zeros(len(xa))
            for tr in e_traj:
                q = np.abs(tr[k]) ** 2; total_norm += float(q.sum()); dens += q
            d_sub = dens[take]; d_sub = d_sub / max(float(d_sub.max()), 1e-30)
            clouds.append(dict(kind=sp['kind'], pts=np.round(xa[take] + center, 3).tolist(), dens=np.round(d_sub, 4).tolist()))
            for off in nuc_offs:
                nuclei.append(dict(group=gi, Z=sp['Z'], p=np.round(center + off, 3).tolist()))
        extra = [dict(kind=label, pts=(np.asarray(b['cloud']['pts']) + c_).tolist(), dens=b['cloud']['dens']) for label, b, c_ in baryons]
        qpos = sim['frames'][k]
        nuc_xyz = np.array([n['p'] for n in nuclei], float)
        q_xyz = np.array([p[1:] for p in qpos], float)
        b_xyz = np.array([c_ for _, _, c_ in baryons], float)
        all_xyz = np.concatenate([nuc_xyz, q_xyz, b_xyz])
        rms = float(np.sqrt(np.mean(np.sum(all_xyz ** 2, axis=1)))); rms0 = rms if rms0 is None else rms0
        out_frames.append(dict(clouds=clouds + extra, nuclei=nuclei, particles=qpos, links=links))
        stats.append(dict(eta=tk, r=rms, a=rms / rms0, N=len(qpos) + len(nuclei) + len(baryons),
                          nuclei=len(nuclei), electrons=sum(sp['ne'] for sp in specs), quarks=len(qpos),
                          molecules=2, baryons=len(baryons), norm=total_norm))

    objects = [dict(kind=sp['kind'], electrons=sp['ne'], nuclei=len(no), stretch=sp['stretch']) for sp, no, _, _ in group_data]
    objects += [dict(kind=label, mass=b['mass'], rms_fm=b['rms_fm'], determinants=b['determinants'], cache=b['cache']) for label, b, _ in baryons]
    return dict(kind='matter', frames=out_frames, stats=stats, bodies=sim['bodies'], T=T, dt=T / max(frames - 1, 1), objects=objects,
                notes=['Кристалл (G21 §903, без решёточного engine31/sandbox): H, He, Li и две H₂ выращены на антицепи порядка (instruments.resolvent, поле K⁻²) с унитарной эволюцией.',
                       'uud и udd — малые КВ с вычисленными облаками; ещё два мезона и барион — кварки с цветными связями play.Sim.'])


def grow_world_crystal(T=70.0, samples=140, frames=36):
    """Заселённый мир на КРИСТАЛЛЕ (единый оператор F): ДИНАМИка + САМОСОГЛАСОВАННАЯ ГЕОМЕТРИЯ.
    Электроны эволюционируют ψ(t)=e^{−iHt}ψ₀ на модах среза мир31 (Чебышёв, как F-пробы §626/§628); темп событий
    N=1+Φ пересчитывается из ТЕКУЩЕЙ плотности вещества |ψ|² на событиях среза (Φ — счёт массы, law.static31),
    H=√N·H₀·√N+U (§467, операторно — не mean-field): вещество гнёт срез, срез ведёт вещество (петля F).
    Барионы — малая КВ с выведенными массами кварков. Не архивный engine31.
    Масштаб атомов — иллюстративная калибровка (атом помещается в срез R=9): электроны m=2 (водород) и m=1 (гелий⁺) — названный
    выбор для ВИДИМОГО движения облаков (2p связан, размах ⟨z⟩/rms 0.5–0.8); T=70 покрывает 2–4 периода дыхания суперпозиции
    1s+2p (периоды 18–36; прежде T=12 обрезал oscillation до ~0.4 периода — A2, §691). На этом масштабе темп видим (N<1);
    физический атом (выведенные m_e+α, гравитация ничтожна) — предсказание §633. Полная перестройка среза (bent.world_on_cut
    из плотности, unified.step) — offline-сектор F; здесь самосогласованный темп на событиях среза (операторный, дёшево)."""
    from goldlab.instruments import resolvent
    from goldlab.instruments.slice import gC_mean
    from goldlab.world.slice import slice_build, slice_cache
    from goldlab.world.mir import cheb, c_exp
    from goldlab.physics.baryons import proton, neutron
    import os
    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')
    W = slice_build(1.0, 12.0, 9.0, 3.0, cache=slice_cache(work, 1.0, 12.0, 9.0, 3.0), dist=False)
    xa = W['XA'][:, 1:] - W['xc'][1:]
    inb = W['kk'] <= float(W['Kres']); Vb = W['V'][:, inb]; kk = W['kk'][inb]
    wl = np.where(W['rhA'] > float(W['R']) - 1.0, 5.0, 0.0)
    G1 = resolvent.green(W); m0 = gC_mean(float(W['Kres']), float(W['R']))
    K = -4 * np.pi * (float(W['rho_s']) * G1 + m0)                   # ядро Φ гравитации: резольвента K⁻² без Dord (G28 §902)
    rng = np.random.default_rng(7)
    specs = [('водород', 1.0, 2.0, [-12.0, -6.0, 0.0]), ('гелий⁺', 1.6, 1.0, [12.0, -6.0, 0.0]), ('водород', 0.8, 2.0, [0.0, 10.0, 0.0])]
    ts = np.linspace(0.0, T, frames); dt = T / (frames - 1)
    atom_frames = []; nuclei0 = []; electrons = 0; Nrange = [1.0, 1.0]
    for kind, al, m, pos in specs:
        U = resolvent.field(W, al); E = np.sqrt(kk ** 2 + m * m); Uw = (U + wl)[:, None] * Vb
        H0 = Vb.T @ Uw + np.diag(E); e, EVb = np.linalg.eigh(H0)
        c = (EVb[:, 0] + EVb[:, 1]) / np.sqrt(2.0)                   # суперпозиция 1s+2p — нестационарна
        d0 = np.abs(Vb @ c) ** 2
        take = rng.choice(len(xa), min(samples, len(xa)), replace=False, p=d0 / d0.sum())
        pts = np.round(xa[take] + np.asarray(pos), 3).tolist(); cf = []
        for k in range(frames):
            dens = np.abs(Vb @ c) ** 2; dens = dens / dens.sum()
            Phi = m * (K @ dens)                                     # Φ из текущей плотности вещества (резольвента K⁻²)
            N = np.maximum(1.0 + Phi, 0.01); sN = np.sqrt(N)         # темп N=1+Φ, оператор H=√N·H₀·√N
            Nrange = [min(Nrange[0], float(N.min())), max(Nrange[1], float(N.max()))]
            S = Vb.T @ (sN[:, None] * Vb)
            Hb = S @ (E[:, None] * S) + Vb.T @ Uw                    # самосогласованный H на этом кадре
            R = 1.05 * float(np.abs(np.linalg.eigvalsh(Hb)).max())
            cf.append(dict(kind=kind, pts=pts, dens=np.round(dens[take] / dens[take].max(), 4).tolist()))
            if k < frames - 1: c = cheb(lambda v: Hb @ v, R, c_exp(R, dt), c)   # эволюция на самосогласованном H
        atom_frames.append(cf)
        nuclei0.append(dict(group=len(nuclei0), Z=1, p=np.round(np.asarray(pos), 3).tolist())); electrons += 1
    baryons = [('протон uud (КВ)', proton(K=5, cache=True), np.array([-20.0, 14.0, -8.0])),
               ('нейтрон udd (КВ)', neutron(K=5, cache=True), np.array([20.0, 14.0, -8.0]))]
    bclouds = [dict(kind=l, pts=(np.asarray(b['cloud']['pts']) + c).tolist(), dens=b['cloud']['dens']) for l, b, c in baryons]
    fr = [dict(clouds=[atom_frames[i][k] for i in range(len(specs))] + bclouds, nuclei=nuclei0, particles=[], links=[]) for k in range(frames)]
    stats = [dict(eta=float(ts[k]), r=1.0, a=1.0, N=len(nuclei0) + len(baryons), nuclei=len(nuclei0), electrons=electrons,
                  quarks=0, molecules=0, baryons=len(baryons), norm=1.0) for k in range(frames)]
    objects = [dict(kind=k, electrons=1, nuclei=1) for k, _, _, _ in specs]
    objects += [dict(kind=l, mass=b['mass'], rms_fm=b['rms_fm'], determinants=b['determinants']) for l, b, _ in baryons]
    return dict(kind='matter', frames=fr, stats=stats, bodies=[], T=T, dt=dt, objects=objects,
                notes=['Кристалл F: ДИНАМИка + САМОСОГЛАСОВАННАЯ ГЕОМЕТРИя — темп N=1+Φ из текущей плотности |ψ|² (счёт массы), H=√N·H₀·√N+U (§467, операторно); вещество гнёт срез, срез ведёт вещество. Темп N∈[%.3f, %.3f].' % (Nrange[0], Nrange[1]),
                       'Эволюция ψ(t)=e^{−iHt}ψ₀ Чебышёвым на модах среза мир31: суперпозиция 1s+2p осциллирует, облака ЗАМЕТНО движутся (T=70 = 2–4 периода дыхания, размах ⟨z⟩/rms 0.5–0.8, A2 §691); барионы — малая КВ с выведенными массами кварков. Не архивный engine31.',
                       'Масштаб атомов — иллюстративная калибровка (m=2 водород / m=1 гелий⁺ — названный выбор для видимого движения, 2p связан; темп видим); физический атом (выведенные m_e+α, гравитация ничтожна) — §633. Полная перестройка среза bent.world_on_cut из плотности (unified.step) — offline-сектор F.'])


def grow_world_full(T=12.0, samples=160, frames=12, geom_steps=2, m=0.1, Rs0=3.0, cache=True, force=False, progress=None, verbose=False):
    """Заселённый мир на кристалле: ПОЛНАЯ самосогласованная геометрия (единый оператор F, план IV A1; журнал §635).
    В отличие от grow_world_crystal (темп N=1+Φ на ФИКСИРОВАННЫХ событиях среза), здесь СРЕЗ ПЕРЕСТРАИВАЕТСЯ из текущей
    плотности вещества: unified.step → bent.world_on_cut (события/порядок/моды заново) → ψ переносится на новые моды
    пространственной интерполяцией + проекцией (норма сохранена, качество переноса F.transfer_norm). Гравитация — в самой геометрии среза (моды на изогнутых
    событиях), без отдельного темпа. Один центральный самосогласованный квантовый облако (суперпозиция двух нижних уровней —
    дышит); его сферическая плотность rho_r(r) задаёт срез. Дорого: полная сборка среза ~минуты на мир (world_counts O(n²));
    траектория считается один раз и кэшируется (work/engine/objects), живой режим воспроизводит кэш. Между перестройками —
    дешёвая эволюция ψ Чебышёвым на текущем срезе (адиабатически). Масса облака m — начальные данные (количество вещества, как T_μν);
    умеренный изгиб (m=0.1, 2M/Rs≈0.07) держит сборку среза tractable (~минуты, ~0.3 ГБ); сильный изгиб самосогласованной звезды
    (m~1, сосредоточенной) задирает ромб порядка до ~26 ГБ — тяжелее, это план IV A4. Физический атом (выведенная m_e, гравитация ничтожна) — §633. Не архивный engine31."""
    import os, json, time
    from goldlab.world import store, unified as U
    from goldlab.world.mir import cheb, c_exp
    objdir = os.path.join(store.ROOT, 'engine', 'objects'); os.makedirs(objdir, exist_ok=True)
    cp = os.path.join(objdir, 'geomfull31_m%g_G%d.json' % (m, geom_steps))
    if cache and not force and os.path.exists(cp):
        with open(cp, encoding='utf-8') as f: return json.load(f)
    sub = -(-frames // (geom_steps + 1))                              # дешёвых кадров на одну геометрию (ceil)
    F = U.UnifiedF(source={'M': m, 'Rs': Rs0}, h=12.0, R=9.0, T=3.0)
    _t = time.time(); F.solve_slice(verbose=verbose)
    if verbose: print('F full: начальная геометрия %.0f с, событий %d, мод %d, f0=%.4f' % (time.time() - _t, len(F.slice['XA']), F._Vb.shape[1], F.slice['tabf'][0]), flush=True)
    Vb = F._Vb; k = F._k
    H0 = Vb.T @ (F._wall_v[:, None] * Vb) + np.diag(np.sqrt(k ** 2 + m * m))
    e, EV = np.linalg.eigh(H0); c = (EV[:, 0] + EV[:, 1]) / np.sqrt(2.0)
    rng = np.random.default_rng(7)
    fr = []; st = []; r0 = None; t = 0.0; dt = T / max(frames - 1, 1)
    for g in range(geom_steps + 1):
        Vb = F._Vb; k = F._k; xa = F.slice['XA'][:, 1:4] - F.slice['xc'][1:4]
        H0 = Vb.T @ (F._wall_v[:, None] * Vb) + np.diag(np.sqrt(k ** 2 + m * m))
        R = 1.05 * float(np.abs(np.linalg.eigvalsh(H0)).max())
        d0 = np.abs(Vb @ c) ** 2; d0 = d0 / d0.sum()
        take = rng.choice(len(xa), min(samples, len(xa)), replace=False, p=d0)
        ng = min(360, len(xa)); gtake = rng.choice(len(xa), ng, replace=False)
        for _ in range(sub):
            if len(fr) >= frames: break
            dens = np.abs(Vb @ c) ** 2; dens = dens / dens.sum()
            d = dens[take]; d = d / max(float(d.max()), 1e-30)
            cloud = dict(kind='самосогласованное облако', pts=np.round(xa[take], 3).tolist(), dens=np.round(d, 4).tolist())
            gcloud = dict(kind='срез (геометрия)', pts=np.round(xa[gtake], 3).tolist(), dens=[0.12] * ng)
            rms = float(np.sqrt((dens * (xa ** 2).sum(1)).sum())); r0 = rms if r0 is None else r0
            fr.append(dict(clouds=[cloud, gcloud], nuclei=[], particles=[], links=[]))
            st.append(dict(eta=float(t), r=rms, a=rms / r0, N=1, nuclei=0, electrons=1, quarks=0, molecules=0, baryons=0, norm=1.0,
                           f0=float(F.slice['tabf'][0]), M=float(m), nev=int(len(xa)), nm=int(Vb.shape[1]), transfer=float(F.transfer_norm)))
            if progress and progress(len(fr) / frames) is False: break
            if len(fr) >= frames: break
            c = cheb(lambda v: H0 @ v, R, c_exp(R, dt), c); t += dt
        if g < geom_steps and len(fr) < frames:
            _t = time.time(); c, _ = F.step(c, 0.0, m)
            if verbose: print('F full: перестройка %d/%d %.0f с, перенос ‖ψ‖=%.4f, f0=%.4f, событий %d, мод %d' % (g + 1, geom_steps, time.time() - _t, F.transfer_norm, F.slice['tabf'][0], len(F.slice['XA']), F._Vb.shape[1]), flush=True)
    out = dict(kind='matter', solver='full', frames=fr, stats=st, bodies=[], T=T, dt=dt,
               objects=[dict(kind='самосогласованное облако', electrons=1, nuclei=0)],
               notes=['ПОЛНАЯ самосогласованная геометрия (F, план IV A1): срез перестраивается из текущей плотности вещества (bent.world_on_cut, unified.step), ψ переносится на новые моды интерполяцией + проекцией (норма сохранена). Гравитация — в геометрии среза, без отдельного темпа.',
                      'Одно самосогласованное квантовое облако (суперпозиция уровней дышит); события среза показаны фоном — при перестройке геометрии они меняются. Темп N=1+Φ на фиксированных событиях — grow_world_crystal (solver=crystal).',
                      'Дорого: сборка среза ~минуты на мир; траектория кэшируется (work/engine/objects), живой режим воспроизводит кэш. Между перестройками — адиабатическая эволюция ψ на текущем срезе.',
                      'Масса облака m=0.1 — начальные данные (количество вещества); умеренный изгиб держит сборку tractable. Сильный изгиб самосогласованной звезды (m~1 сосредоточенной, ромб порядка ~26 ГБ) — план IV A4. Физический атом (выведенная m_e) — §633.'])
    if cache:
        with open(cp, 'w', encoding='utf-8') as f: json.dump(out, f, ensure_ascii=False)
    return out
