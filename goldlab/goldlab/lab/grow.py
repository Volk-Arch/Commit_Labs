"""Заселённый мир: архивный engine31/sandbox считает атомы и молекулы, play — кварки и цвет.
Предметы выращиваются один раз и берутся из work/engine/objects; перенос, скорость, растяжение H₂ и внешнее поле —
операции той же архивной Scene, не новые декоративные правила.
"""
import numpy as np
from goldlab.lab import sandbox as SB


class GrowScene(SB.Scene):
    """Scene с чтением отдельных электронных облаков на каждом штатном кадре движка."""
    def __init__(self, *args, samples=100, **kwargs):
        super().__init__(*args, **kwargs)
        self.groups = []; self.cloud_frames = []; self.samples = samples
    def add_tracked(self, kind, pos, vel=(0, 0, 0), **kw):
        before_e, before_n = len(self.electrons), len(self.nuclei)
        self.add(kind, pos=pos, vel=vel, **kw)
        self.groups.append(dict(kind=kind, pos=np.array(pos, float), vel=np.array(vel, float),
                                electrons=list(range(before_e, len(self.electrons))), nuclei=list(range(before_n, len(self.nuclei))),
                                stretch=float(kw.get('stretch', 0.0))))
    def _cloud(self, group, frame_index):
        center = group['pos'] + group['vel'] * self.t
        cutoff = 17 if group['kind'] == 'молекула H₂' else 14
        mask = np.all(np.abs(self.W.X - center) <= cutoff, axis=-1)
        xyz = self.W.X[mask]
        dens = np.zeros(len(xyz))
        for ei in group['electrons']: dens += np.abs(self.electrons[ei]['psi'][mask]) ** 2
        if not len(xyz) or dens.sum() <= 0: return dict(kind=group['kind'], pts=[], dens=[])
        k = min(self.samples, len(xyz)); rng = np.random.default_rng(1000 + 37 * frame_index + len(group['kind']))
        take = rng.choice(len(xyz), k, replace=False, p=dens / dens.sum())
        d = dens[take]; d = d / max(float(d.max()), 1e-30)
        return dict(kind=group['kind'], pts=np.round(xyz[take], 3).tolist(), dens=np.round(d, 4).tolist())
    def frame(self, axis=1):
        k = len(self.cloud_frames)
        clouds = [self._cloud(g, k) for g in self.groups]
        nuclei = []
        for gi, g in enumerate(self.groups):
            for ni in g['nuclei']:
                n = self.nuclei[ni]
                nuclei.append(dict(group=gi, Z=n['Z'], p=np.round(g['pos'] + g['vel'] * self.t + (n['pos'] - g['pos']), 3).tolist()))
        self.cloud_frames.append(dict(clouds=clouds, nuclei=nuclei))
        return super().frame(axis)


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


def grow_world(T=12.0, samples=100):
    """Атомы и H₂ архивной Scene, КВ-протон/нейтрон и классические кварки play."""
    from goldlab.lab import play as PL
    from goldlab.physics.baryons import proton, neutron
    sc = GrowScene(N=80, samples=samples)
    sc.hartree = True
    sc.add_tracked('молекула H₂', (-14, -10, 0), vel=(0.010, 0, 0))
    sc.add_tracked('водород', (0, -10, 0), vel=(0, -0.015, 0))
    sc.add_tracked('гелий', (14, -10, 0), vel=(0.010, 0.005, 0))
    sc.add_tracked('литий', (-10, 12, 0), vel=(0, -0.010, 0))
    sc.add_tracked('молекула H₂', (12, 12, 0), vel=(-0.005, 0.010, 0), stretch=1.0)
    items, links = _quarks()
    sim = PL.simulate(items, T=T, frames=12, alpha=0.0, sigma=0.03, kappa=0.0,
                      on_crystal=False, decays=False, vertices=False, box=80.0)
    baryons = [('протон uud (КВ)', proton(K=5, cache=True), np.array([-22, 18, -12], float)),
               ('нейтрон udd (КВ)', neutron(K=5, cache=True), np.array([22, 18, -12], float))]
    norm0 = SB.INSTRUMENTS['норма'](sc)
    sc.frame()                                                     # настоящий t = 0; дальше движок даёт t = 0.5, 1, 2, …
    engine_frames = []
    hist = sc.run(T=T, dt=0.5, every=2, measure=('норма',), frames=engine_frames)
    norms = [norm0] + [h['норма'] for h in hist]
    clouds = [sc.cloud_frames[0]] + sc.cloud_frames[2:]             # 0, 1, 2, … — как у кварковых кадров
    if len(clouds) != len(sim['frames']): raise RuntimeError((len(clouds), len(sim['frames'])))
    frames, stats = [], []
    rms0 = None
    for k, (cloud, qpos) in enumerate(zip(clouds, sim['frames'])):
        extra = [dict(kind=label, pts=(np.asarray(b['cloud']['pts']) + center).tolist(), dens=b['cloud']['dens']) for label, b, center in baryons]
        nuc_xyz = np.array([n['p'] for n in cloud['nuclei']], float)
        q_xyz = np.array([p[1:] for p in qpos], float)
        b_xyz = np.array([center for _, _, center in baryons], float)
        all_xyz = np.concatenate([nuc_xyz, q_xyz, b_xyz])
        rms = float(np.sqrt(np.mean(np.sum(all_xyz ** 2, axis=1)))); rms0 = rms if rms0 is None else rms0
        frames.append(dict(clouds=cloud['clouds'] + extra, nuclei=cloud['nuclei'], particles=qpos, links=links))
        stats.append(dict(eta=float(sim['times'][k]), r=rms, a=rms / rms0, N=len(qpos) + len(cloud['nuclei']) + len(baryons),
                          nuclei=len(cloud['nuclei']), electrons=len(sc.electrons), quarks=len(qpos), molecules=2, baryons=len(baryons),
                          norm=float(norms[k])))
    objects = [dict(kind=g['kind'], electrons=len(g['electrons']), nuclei=len(g['nuclei']), stretch=g['stretch']) for g in sc.groups]
    objects += [dict(kind=label, mass=b['mass'], rms_fm=b['rms_fm'], determinants=b['determinants'], cache=b['cache']) for label, b, _ in baryons]
    return dict(kind='matter', frames=frames, stats=stats, bodies=sim['bodies'], T=T, dt=T / 12, objects=objects,
                notes=['Архивный engine31/sandbox: H, He, Li и две H₂ на решётке 80³; электронные амплитуды меняются движком, не перебором картинок.',
                       'uud и udd — малые КВ с вычисленными облаками; ещё два мезона и барион — кварки с цветом play. Гравитационная самосогласованность не заявляется.'])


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
    from goldlab.world.lab import Lab31
    from goldlab.world.mir import cheb, c_exp
    from goldlab.world import law
    from goldlab.physics.baryons import proton, neutron
    L = Lab31(); xa = L.W['XA'][:, 1:] - L.W['xc'][1:]
    D = L.W['Dord']; D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan)))
    K = law.static31(D, 1.0, 0.75, L.g)                              # ядро Φ гравитации: static31 (конвенция body_count, отношения; гравитацию не трогаем)
    rng = np.random.default_rng(7)
    specs = [('водород', 1.0, 2.0, [-12.0, -6.0, 0.0]), ('гелий⁺', 1.6, 1.0, [12.0, -6.0, 0.0]), ('водород', 0.8, 2.0, [0.0, 10.0, 0.0])]
    ts = np.linspace(0.0, T, frames); dt = T / (frames - 1)
    atom_frames = []; nuclei0 = []; electrons = 0; Nrange = [1.0, 1.0]
    for kind, al, m, pos in specs:
        U = L.field(al, how='резольвента'); E = np.sqrt(L.k ** 2 + m * m); Uw = (U + L.wall)[:, None] * L.Vb
        H0 = L.Vb.T @ Uw + np.diag(E); e, EVb = np.linalg.eigh(H0)
        c = (EVb[:, 0] + EVb[:, 1]) / np.sqrt(2.0)                   # суперпозиция 1s+2p — нестационарна
        d0 = np.abs(L.Vb @ c) ** 2
        take = rng.choice(len(xa), min(samples, len(xa)), replace=False, p=d0 / d0.sum())
        pts = np.round(xa[take] + np.asarray(pos), 3).tolist(); cf = []
        for k in range(frames):
            dens = np.abs(L.Vb @ c) ** 2; dens = dens / dens.sum()
            Phi = m * (K @ dens)                                     # Φ из текущей плотности вещества (счёт массы)
            N = np.maximum(1.0 + Phi, 0.01); sN = np.sqrt(N)         # темп N=1+Φ, оператор H=√N·H₀·√N
            Nrange = [min(Nrange[0], float(N.min())), max(Nrange[1], float(N.max()))]
            S = L.Vb.T @ (sN[:, None] * L.Vb)
            Hb = S @ (E[:, None] * S) + L.Vb.T @ Uw                  # самосогласованный H на этом кадре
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
    _t = time.time(); F.solve_slice(verbose=verbose)                  # начальная геометрия (шар-догадка); дальше — из плотности вещества
    if verbose: print('F full: начальная геометрия %.0f с, событий %d, мод %d, f0=%.4f' % (time.time() - _t, len(F.lab.W['XA']), F.lab.Vb.shape[1], F.lab.W['tabf'][0]), flush=True)
    lab = F.lab; Vb = lab.Vb; k = lab.k
    H0 = Vb.T @ (lab.wall[:, None] * Vb) + np.diag(np.sqrt(k ** 2 + m * m))
    e, EV = np.linalg.eigh(H0); c = (EV[:, 0] + EV[:, 1]) / np.sqrt(2.0)   # суперпозиция — нестационарна (дышит)
    rng = np.random.default_rng(7)
    fr = []; st = []; r0 = None; t = 0.0; dt = T / max(frames - 1, 1)
    for g in range(geom_steps + 1):
        lab = F.lab; Vb = lab.Vb; k = lab.k; xa = lab.W['XA'][:, 1:] - lab.W['xc'][1:]
        H0 = Vb.T @ (lab.wall[:, None] * Vb) + np.diag(np.sqrt(k ** 2 + m * m))
        R = 1.05 * float(np.abs(np.linalg.eigvalsh(H0)).max())
        d0 = np.abs(Vb @ c) ** 2; d0 = d0 / d0.sum()
        take = rng.choice(len(xa), min(samples, len(xa)), replace=False, p=d0)   # точки облака фиксированы на эту геометрию
        ng = min(360, len(xa)); gtake = rng.choice(len(xa), ng, replace=False)   # события среза — виден изгиб при перестройке
        for _ in range(sub):
            if len(fr) >= frames: break
            dens = np.abs(Vb @ c) ** 2; dens = dens / dens.sum()
            d = dens[take]; d = d / max(float(d.max()), 1e-30)
            cloud = dict(kind='самосогласованное облако', pts=np.round(xa[take], 3).tolist(), dens=np.round(d, 4).tolist())
            gcloud = dict(kind='срез (геометрия)', pts=np.round(xa[gtake], 3).tolist(), dens=[0.12] * ng)
            rms = float(np.sqrt((dens * (xa ** 2).sum(1)).sum())); r0 = rms if r0 is None else r0
            fr.append(dict(clouds=[cloud, gcloud], nuclei=[], particles=[], links=[]))
            st.append(dict(eta=float(t), r=rms, a=rms / r0, N=1, nuclei=0, electrons=1, quarks=0, molecules=0, baryons=0, norm=1.0,
                           f0=float(lab.W['tabf'][0]), M=float(m), nev=int(len(xa)), nm=int(Vb.shape[1]), transfer=float(F.transfer_norm)))
            if progress and progress(len(fr) / frames) is False: break
            if len(fr) >= frames: break
            c = cheb(lambda v: H0 @ v, R, c_exp(R, dt), c); t += dt   # дешёвая эволюция на текущем срезе (гравитация — в геометрии)
        if g < geom_steps and len(fr) < frames:
            _t = time.time(); c, _ = F.step(c, 0.0, m)                # ПОЛНАЯ перестройка среза из текущей плотности + перенос ψ (без лишней эволюции)
            if verbose: print('F full: перестройка %d/%d %.0f с, перенос ‖ψ‖=%.4f, f0=%.4f, событий %d, мод %d' % (g + 1, geom_steps, time.time() - _t, F.transfer_norm, F.lab.W['tabf'][0], len(F.lab.W['XA']), F.lab.Vb.shape[1]), flush=True)
    out = dict(kind='matter', solver='full', frames=fr, stats=st, bodies=[], T=T, dt=dt,
               objects=[dict(kind='самосогласованное облако', electrons=1, nuclei=0)],
               notes=['ПОЛНАЯ самосогласованная геометрия (F, план IV A1): срез перестраивается из текущей плотности вещества (bent.world_on_cut, unified.step), ψ переносится на новые моды интерполяцией + проекцией (норма сохранена). Гравитация — в геометрии среза, без отдельного темпа.',
                      'Одно самосогласованное квантовое облако (суперпозиция уровней дышит); события среза показаны фоном — при перестройке геометрии они меняются. Темп N=1+Φ на фиксированных событиях — grow_world_crystal (solver=crystal).',
                      'Дорого: сборка среза ~минуты на мир; траектория кэшируется (work/engine/objects), живой режим воспроизводит кэш. Между перестройками — адиабатическая эволюция ψ на текущем срезе.',
                      'Масса облака m=0.1 — начальные данные (количество вещества); умеренный изгиб держит сборку tractable. Сильный изгиб самосогласованной звезды (m~1 сосредоточенной, ромб порядка ~26 ГБ) — план IV A4. Физический атом (выведенная m_e) — §633.'])
    if cache:
        with open(cp, 'w', encoding='utf-8') as f: json.dump(out, f, ensure_ascii=False)
    return out
