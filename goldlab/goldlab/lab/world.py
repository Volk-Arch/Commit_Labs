"""МИР ДЛЯ СЧЁТА: кусок мира, в который кладут частицы. Описание опыта со страницы (что положить, условия, приборы, сколько считать) → сцена движка → кадры и приборы.
Всё, что движок раньше спрашивал (взаимодействие электронов, отдача ядер, спины), здесь включается само — по тому, что положено в мир."""
from goldlab import sandbox as S
from . import particles as P, instruments as I

import os, time, math
import numpy as np
SIZES = {'малый': dict(N=48, what='48³ узлов — быстро (минуты)'), 'большой': dict(N=80, what='80³ узлов — точнее (до получаса)')}
NS = [32, 48, 64, 80, 96, 112, 128]                                            # размер куска мира (узлов на ребро): чётные, удобные для БПФ
NEED = {'водород': 'Hlev_N%d_m1_k0.25', 'гелий': 'He_hartree_N%d_m1_k0.25', 'молекула H₂': 'H2_hartree_N%d_m1_k0.25'}   # готовые предметы на каждом размере
DURATIONS = {'короткое': 160.0, 'среднее': 480.0, 'длинное': 1200.0}       # в единицах шага; атомная единица времени = 16
KAP = 0.25                                                                     # масштаб атома: a₀ = 4 шага (условность счёта, core.HAND)
A0 = 1 / KAP; T_AU = 1 / KAP ** 2

def to_spec(d):
    """описание со страницы → сценарий движка. Позиции — в a₀, скорости — в атомных единицах."""
    N = size_of(d); objs = []; names = []
    for it in d.get('items', []):
        c = P.CATALOG[it['name']]; names.append(it['name']); pos = [round(float(x) * A0) for x in it.get('pos', (0, 0, 0))]; vel = [float(x) * KAP for x in it.get('vel', (0, 0, 0))]
        o = dict(kind=c['engine'], pos=pos, vel=vel)
        if 'Z' in c: o['Z'] = c['Z']
        objs.append(o)
    for cd in d.get('conditions', []):
        c = P.CONDITIONS[cd['name']]; names.append(cd['name'])
        if c['engine'] in ('пары', 'поле частиц'): continue                     # условия мира кристалла — не для решётки атомов
        objs.append(dict(kind='поле', F=float(cd.get('F', 0.01)) * KAP ** 3, axis=0) if c['engine'] == 'поле' else dict(kind='поглощающая граница', width=10, strength=0.05))
    ne = sum({'водород': 1, 'электрон': 1, 'гелий': 2, 'молекула H₂': 2}.get(n, 0) for n in names)
    T = DURATIONS[d.get('duration', 'короткое')]; dt = 0.25
    spec = dict(world=dict(N=N, kap=KAP), objects=objs, hartree=ne >= 2, spins=names.count('водород') >= 2, recoil='молекула H₂' in names, Mp=1836.15,
                run=dict(T=T, dt=dt, every=max(1, int(round(T / dt / 100)))), measure=list(d.get('instruments') or I.suggest(names)))
    spec["_volume"] = True; spec["_vstride"] = max(2, N // 48)               # объём для 3D-вида (не больше ~48³ точек на кадр)
    return spec

def size_of(d):
    N = int(d.get('N') or SIZES[d.get('size', 'малый')]['N']); return min(NS, key=lambda n: abs(n - N))

def missing(N, names):
    """каких готовых предметов нет для этого размера (соберутся при первом расчёте)."""
    from goldlab import engine31 as E
    return sorted({n for n in names if n in NEED and not os.path.exists(os.path.join(E._DIR, 'objects', NEED[n] % N + '.npz'))})

_BENCH = {}
def bench():
    """скорость этого компьютера: мс на один шаг одного электрона на 48³ (БПФ туда-обратно + два умножения)."""
    if 'ms' not in _BENCH:
        from goldlab.sandbox import fftn, ifftn
        a = (np.random.rand(48, 48, 48) + 1j * np.random.rand(48, 48, 48)); e = np.exp(1j * np.random.rand(48, 48, 48)); ifftn(e * fftn(a))
        t0 = time.time()
        for _ in range(8): a = e * ifftn(e * fftn(e * a))
        _BENCH['ms'] = (time.time() - t0) / 8 * 1e3
    return _BENCH['ms']

def estimate(d):
    """оценка времени расчёта (с) и памяти (МБ) на этом компьютере; плюс время сборки недостающих предметов."""
    if _pairs(d) is not None: return dict(N=16, box=8.0, run_s=90.0 * (1 + 3 * max(1.0, _alpha(d)) * (_alpha(d) > 0)), build_s=0.0, missing=[], mem=200.0, ms48=bench())
    spec = to_spec(d); N = spec['world']['N']; names = [it['name'] for it in d.get('items', [])]
    ne = max(1, sum({'водород': 1, 'электрон': 1, 'гелий': 2, 'молекула H₂': 2}.get(n, 0) for n in names)); nn = len([o for o in spec['objects'] if o['kind'] in ('ядро', 'протон', 'водород')]) + 2 * names.count('молекула H₂')
    k = (N / 48) ** 3 * math.log(N) / math.log(48); per = ne * (1 + (2 if spec['hartree'] else 0)) + (1.5 * nn if spec['recoil'] else 0) + 0.3
    run_s = spec['run']['T'] / spec['run']['dt'] * per * bench() * k / 1e3 * 1.15 + 1.0 + 0.6 * k   # + подготовка мира и запись кадров
    build = {'водород': 50 * (N / 64) ** 4, 'гелий': 160 * 4 * bench() * k / 1e3, 'молекула H₂': 160 * 4 * bench() * k / 1e3}
    miss = missing(N, names); build_s = sum(build[m] for m in miss) * bench() / 4.0 if miss else 0.0
    mem = (3 * ne + 12) * 16 * N ** 3 / 2 ** 20
    return dict(N=N, box=N / A0, run_s=run_s, build_s=build_s, missing=miss, mem=mem, ms48=bench())

def _pairs(d):
    for cd in d.get('conditions', []):
        if P.CONDITIONS[cd['name']]['engine'] == 'пары': return float(cd.get('E', cd.get('F') or 0.12))   # страница шлёт параметр условия как F
    return None

def _alpha(d):
    for cd in d.get('conditions', []):
        if P.CONDITIONS[cd['name']]['engine'] == 'поле частиц': return float(cd.get('alpha', cd.get('F') or 1.0))
    return 0.0

def describe(d):
    """что будет посчитано — простыми словами."""
    if _pairs(d) is not None:
        return ['Срез t = 0 кристалла 3+1 (куб ±4, около 490 событий) — мир ядра, без решётки счёта.', 'Как считается: оператор на нитях (lab.core.order_op) с поворотом на каждом событии (масса κ = 0.3); вакуум — заполненное море; импульс поля E = %g вдоль x; точная эволюция.' % _pairs(d),
                'Что увидим: из пустоты рождаются частица и античастица и разлетаются в разные стороны; после выключения поля остаются только настоящие пары.'] + (
                ['Частицы видят друг друга: поле их заряда α = %g (заряд события размазан по его ячейке); море поляризуется и гасит внешнее поле.' % _alpha(d)] if _alpha(d) > 0 else [])
    spec = to_spec(d); names = [it['name'] for it in d.get('items', [])]; conds = [c['name'] for c in d.get('conditions', [])]
    parts = []
    for it in d.get('items', []):
        v = it.get('vel', (0, 0, 0)); mv = any(abs(float(x)) > 0 for x in v)
        parts.append('%s в (%s) a₀%s' % (it['name'], ', '.join('%g' % float(x) for x in it.get('pos', (0, 0, 0))), ', летит со скоростью (%s) ат. ед' % ', '.join('%g' % float(x) for x in v) if mv else ''))
    N = spec['world']['N']; lines = ['Кусок мира %d³ узлов — куб со стороной %g a₀ (шаг ā, атом — %d шага), время 0 … %.0f ат. ед. времени.' % (N, N / A0, A0, spec['run']['T'] / T_AU),
             'Что лежит: ' + ('; '.join(parts) if parts else 'ничего') + ('. Условия опыта: ' + ', '.join(conds) if conds else '') + '.',
             'Как считается: электроны — волны на решётке среза (уравнение Шрёдингера), ядра — точечные заряды из битов; поле — Пуассон того же оператора.']
    extra = []
    if spec['hartree']: extra.append('электроны отталкиваются (среднее поле)')
    if spec['spins']: extra.append('спины двух атомов обмениваются (J из Гайтлера — Лондона той же решётки)')
    if spec['recoil']: extra.append('ядра движутся сами (отдача, масса нуклона 1836)')
    if extra: lines.append('Включено само: ' + '; '.join(extra) + '.')
    lines.append('Приборы: ' + ', '.join(spec['measure']) + '.')
    return lines

def run(d, progress=None):
    if _pairs(d) is not None: return crystal_pairs(E=_pairs(d), alpha=_alpha(d), progress=progress)
    spec = to_spec(d); rec, sc, hist = S.record(spec, d.get('title') or 'своя сцена', progress=progress); rec['about'] = describe(d); return rec

# ---------- мир кристалла: вакуум, время, поле, рождение пар (track31-doc §271) ----------
def crystal_pairs(A=4.0, rho=1.0, kap=0.3, E=0.12, T=40.0, ramp=8.0, frames=24, ngrid=16, alpha=0.0, progress=None):
    """срез t = 0 кристалла 3+1 (куб ±A); оператор на нитях с поворотом κ на каждом событии (масса κ); вакуум — заполненное море; импульс поля E вдоль x
    (потенциал E·x: включается за ramp, держится, выключается за ramp — после него частицы считаются по вакууму без поля, поляризация уходит, пары остаются);
    шаг времени — точная эволюция e^{−iHdt} (поле — ступеньками по 1/20). Кадры: где частицы и где античастицы относительно моря в данный момент.
    alpha > 0 — частицы видят друг друга: поле их заряда, α·Σ_j δρ_j/|x_i − x_j| (дальняя форма поля среза, канон 03), пересчитывается на каждом шаге.
    Заряд события размазан по его ячейке (радиус a из плотности, (3/4πρ)^⅓): поле α/√(r² + a²) — положительно определено (у голого 1/r на точках есть моды «одноимённые
    притягиваются» — от них среднее поле разваливалось при α ~ 1, §289).
    Шаг — самосогласованный (потенциал — среднее начала и конца шага, 3 итерации), h ≤ 0.5/α: энергия сохраняется (явный шаг при α ≳ 1 раскачивался, §289)."""
    import base64
    from goldlab.core import crystal, r_for_density
    from .core import order_op, sea
    X = crystal([(-1e-6, 1e-6)] + [(-A, A)] * 3, r_for_density(rho, 4)); n = len(X); d = 4
    H0 = order_op(X, [1, 2, 3], kap * np.ones(n)).toarray(); xs = np.repeat(X[:, 1], d)
    _, _, Psi0 = sea(H0); Psi = Psi0.copy(); dt = T / (frames - 1); sub = max(1, int(np.ceil(dt / min(0.5, 0.5 / max(alpha, 1e-9))))); h = dt / sub; cache = {}
    def f(t): return round(20 * min(1.0, t / ramp, max(T - t, 0.0) / ramp)) / 20
    Gc = None
    if alpha > 0:
        Dx = np.linalg.norm(X[:, None, 1:] - X[None, :, 1:], axis=2); a_ = (3 / (4 * np.pi * rho)) ** (1 / 3); Gc = alpha / np.sqrt(Dx ** 2 + a_ ** 2)   # заряд размазан по ячейке
        rho0 = (np.abs(Psi0) ** 2).sum(1).reshape(-1, d).sum(1)
        e0, V0 = np.linalg.eigh(H0); U0 = V0 @ (np.exp(-1j * e0 * h)[:, None] * V0.conj().T)
    def drho(Ps): return (np.abs(Ps) ** 2).sum(1).reshape(-1, d).sum(1) - rho0
    def vself(Ps):
        if Gc is None: return 0.0
        return np.repeat(Gc @ drho(Ps), d)
    def eig(s_):
        if s_ not in cache: cache[s_] = np.linalg.eigh(H0 + E * s_ * np.diag(xs))
        return cache[s_]
    idx = np.clip(np.floor((X[:, 1:] + A) / (2 * A) * ngrid).astype(int), 0, ngrid - 1)
    def grid(v):
        g = np.zeros((ngrid,) * 3); np.add.at(g, (idx[:, 0], idx[:, 1], idx[:, 2]), v); return g
    rec = dict(t=[], part=[], hole=[], vol=[], vol_p=[], vol_h=[], np=[], nh=[], fld=[], dip=[]); t = 0.0
    for k in range(frames):
        e, V = eig(f(t)); x = P.excitations(Psi, e, V, d)
        rec['t'].append(t); rec['np'].append(x['n_particles']); rec['nh'].append(x['n_holes']); rec['fld'].append(E * f(t)); rec['dip'].append(float(((np.abs(Psi) ** 2).sum(1) - (np.abs(Psi0) ** 2).sum(1)) @ xs))
        gp, gh = grid(x['particles']), grid(x['holes']); rec['part'].append(gp.sum(2)); rec['hole'].append(gh.sum(2)); rec['vol'].append(gp + gh); rec['vol_p'].append(gp); rec['vol_h'].append(gh)
        if progress and progress((k + 1) / frames) is False: break
        for _ in range(sub):                                                      # шаг времени
            if Gc is None:
                e2, V2 = eig(f(t + h / 2)); Psi = V2 @ (np.exp(-1j * e2 * h)[:, None] * (V2.conj().T @ Psi))
            else:                                                                 # поле и заряд диагональны ⇒ расщепление e^{−iVh/2} e^{−iH₀h} e^{−iVh/2},
                Vext = E * f(t + h / 2) * xs; Va = Vext + vself(Psi)                  # потенциал — среднее начала и конца шага (самосогласованно, энергия сохраняется, §289)
                def step(V): ph = np.exp(-0.5j * h * V)[:, None]; return ph * (U0 @ (ph * Psi))
                Pn = step(Va)
                for _ in range(3): Pn = step(0.5 * (Va + Vext + vself(Pn)))
                Psi = Pn
            t += h
    F = np.array([np.c_[p, q] for p, q in zip(rec['part'], rec['hole'])])           # слева частицы, справа античастицы (вид сверху)
    U8 = np.round(255 * np.sqrt(F / max(float(F.max()), 1e-30))).astype(np.uint8)
    Vv = np.array(rec['vol']); Vv = np.round(255 * np.sqrt(Vv / max(float(Vv.max()), 1e-30))).astype(np.uint8)
    return dict(name='рождение пар в кристалле', N=ngrid, a0=None, t=rec['t'], frames=base64.b64encode(U8.tobytes()).decode(), shape=list(U8.shape),
                vol=base64.b64encode(Vv.tobytes()).decode(), vshape=list(Vv.shape), nuclei=[[] for _ in rec['t']], tm=rec['t'],
                series={'частиц над морем': rec['np'], 'античастиц (дырок)': rec['nh'], 'поле': rec['fld'], 'разнесённость зарядов': rec['dip']}, objects=[], grids=dict(part=rec['vol_p'], hole=rec['vol_h'], step=2 * A / ngrid),
                about=['Срез t = 0 кристалла 3+1, куб ±%g (%d событий); оператор на нитях, масса κ = %g; вакуум — заполненное море; импульс поля E = %g вдоль x.' % (A, n, kap, E),
                       'Кадр: слева — частицы, справа — античастицы (вид сверху); объём — где они есть. После выключения поля остаются только настоящие пары.'])
