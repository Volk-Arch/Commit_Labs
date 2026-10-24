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
    spec = to_spec(d); N = spec['world']['N']; names = [it['name'] for it in d.get('items', [])]
    ne = max(1, sum({'водород': 1, 'электрон': 1, 'гелий': 2, 'молекула H₂': 2}.get(n, 0) for n in names)); nn = len([o for o in spec['objects'] if o['kind'] in ('ядро', 'протон', 'водород')]) + 2 * names.count('молекула H₂')
    k = (N / 48) ** 3 * math.log(N) / math.log(48); per = ne * (1 + (2 if spec['hartree'] else 0)) + (1.5 * nn if spec['recoil'] else 0) + 0.3
    run_s = spec['run']['T'] / spec['run']['dt'] * per * bench() * k / 1e3 * 1.15 + 1.0 + 0.6 * k   # + подготовка мира и запись кадров
    build = {'водород': 50 * (N / 64) ** 4, 'гелий': 160 * 4 * bench() * k / 1e3, 'молекула H₂': 160 * 4 * bench() * k / 1e3}
    miss = missing(N, names); build_s = sum(build[m] for m in miss) * bench() / 4.0 if miss else 0.0
    mem = (3 * ne + 12) * 16 * N ** 3 / 2 ** 20
    return dict(N=N, box=N / A0, run_s=run_s, build_s=build_s, missing=miss, mem=mem, ms48=bench())

def describe(d):
    """что будет посчитано — простыми словами."""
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
    spec = to_spec(d); rec, sc, hist = S.record(spec, d.get('title') or 'своя сцена', progress=progress); rec['about'] = describe(d); return rec
