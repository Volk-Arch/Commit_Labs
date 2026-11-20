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


def grow_world_crystal(T=12.0, samples=140, frames=12):
    """Заселённый мир на КРИСТАЛЛЕ (единый оператор F), ДИНАМИКА: электроны атомов эволюционируют ψ(t)=e^{−iHt}ψ₀
    на модах среза мир31 (Чебышёв, как F-пробы §626/§628); облака |ψ|² на событиях среза меняются во времени
    (суперпозиция 1s+2p нестационарна — облако осциллирует). Барионы — малая КВ с выведенными массами кварков.
    Не архивный engine31. Геометрия среза пока фиксирована (самосогласованная перестройка из вещества unified.step — следующий шаг);
    масштаб атомов — калибровка atom31s (атом помещается в срез R=9), физическое предсказание из выведенных m_e+α — §633."""
    from goldlab.world.lab import Lab31
    from goldlab.world.mir import cheb, c_exp
    from goldlab.physics.baryons import proton, neutron
    L = Lab31(); xa = L.W['XA'][:, 1:] - L.W['xc'][1:]
    rng = np.random.default_rng(7)
    specs = [('водород', 0.8, 1.0, [-12.0, -6.0, 0.0]), ('гелий⁺', 1.6, 1.0, [12.0, -6.0, 0.0]), ('водород', 0.8, 1.0, [0.0, 10.0, 0.0])]
    ts = np.linspace(0.0, T, frames)
    atom_frames = []; nuclei0 = []; electrons = 0
    for kind, al, m, pos in specs:
        U = L.field(al, how='σ̂')
        Hb = L.Vb.T @ ((U + L.wall)[:, None] * L.Vb) + np.diag(np.sqrt(L.k ** 2 + m * m))
        e, EVb = np.linalg.eigh(Hb)
        c0 = (EVb[:, 0] + EVb[:, 1]) / np.sqrt(2.0)                  # суперпозиция 1s+2p — нестационарна, облако осциллирует
        R = 1.05 * float(np.abs(e).max()); mul = lambda v: Hb @ v
        d0 = np.abs(L.Vb @ c0) ** 2
        take = rng.choice(len(xa), min(samples, len(xa)), replace=False, p=d0 / d0.sum())   # фиксированные события — плавная анимация
        pts = np.round(xa[take] + np.asarray(pos), 3).tolist(); cf = []
        for t in ts:
            c = cheb(mul, R, c_exp(R, float(t)), c0) if t > 0 else c0
            d = np.abs(L.Vb @ c) ** 2
            cf.append(dict(kind=kind, pts=pts, dens=np.round(d[take] / d[take].max(), 4).tolist()))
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
    return dict(kind='matter', frames=fr, stats=stats, bodies=[], T=T, dt=T / (frames - 1), objects=objects,
                notes=['Кристалл F, ДИНАМИКА: электроны атомов эволюционируют ψ(t)=e^{−iHt}ψ₀ на модах среза мир31 (Чебышёв), облака |ψ|² осциллируют (суперпозиция 1s+2p). Не архивный engine31.',
                       'Барионы — малая КВ с выведенными массами кварков. Геометрия среза пока фиксирована; самосогласованная перестройка из вещества (unified.step) — следующий шаг.',
                       'Масштаб атомов — калибровка atom31s (атом помещается в срез); физическое предсказание из выведенных m_e+α — §633.'])
