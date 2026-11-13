"""МИР ДЛЯ СЧЁТА: кусок мира, в который кладут частицы. Описание опыта со страницы (что положить, условия, приборы, сколько считать) → сцена движка → кадры и приборы.
Всё, что движок раньше спрашивал (взаимодействие электронов, отдача ядер, спины), здесь включается само — по тому, что положено в мир."""
from goldlab.lab import sandbox as S
from . import particles as P, instruments as I

import os, time, math
import numpy as np
SIZES = {'малый': dict(N=48, what='48³ узлов — быстро (минуты)'), 'большой': dict(N=80, what='80³ узлов — точнее (до получаса)')}
NS = [32, 48, 64, 80, 96, 112, 128]                                            # размер куска мира (узлов на ребро): чётные, удобные для БПФ
NEED = {'водород': 'Hlev_N%d_m1_k0.25', 'гелий': 'He_hartree_N%d_m1_k0.25', 'молекула H₂': 'H2_hartree_N%d_m1_k0.25', 'литий': 'Li_hartree_N%d_m1_k0.25'}   # готовые предметы на каждом размере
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
        if c['engine'] in ('пары', 'поле частиц', 'свет'): continue                     # условия мира кристалла — не для решётки атомов
        objs.append(dict(kind='поле', F=float(cd.get('F', 0.01)) * KAP ** 3, axis=0) if c['engine'] == 'поле' else dict(kind='поглощающая граница', width=10, strength=0.05))
    ne = sum({'водород': 1, 'электрон': 1, 'позитрон': 1, 'гелий': 2, 'молекула H₂': 2, 'литий': 3}.get(n, 0) for n in names)
    T = DURATIONS[d.get('duration', 'короткое')]; dt = 0.25
    spec = dict(world=dict(N=N, kap=KAP), objects=objs, hartree=ne >= 2, spins=names.count('водород') >= 2, recoil='молекула H₂' in names, Mp=1836.15,
                run=dict(T=T, dt=dt, every=max(1, int(round(T / dt / 100)))), measure=list(d.get('instruments') or I.suggest(names)))
    spec["_volume"] = True; spec["_vstride"] = max(2, N // 48)               # объём для 3D-вида (не больше ~48³ точек на кадр)
    return spec

def size_of(d):
    N = int(d.get('N') or SIZES[d.get('size', 'малый')]['N']); return min(NS, key=lambda n: abs(n - N))

def missing(N, names):
    """каких готовых предметов нет для этого размера (соберутся при первом расчёте)."""
    from goldlab.physics import engine31 as E
    return sorted({n for n in names if n in NEED and not os.path.exists(os.path.join(E._DIR, 'objects', NEED[n] % N + '.npz'))})

_BENCH = {}
def bench():
    """скорость этого компьютера: мс на один шаг одного электрона на 48³ (БПФ туда-обратно + два умножения)."""
    if 'ms' not in _BENCH:
        from goldlab.lab.sandbox import fftn, ifftn
        a = (np.random.rand(48, 48, 48) + 1j * np.random.rand(48, 48, 48)); e = np.exp(1j * np.random.rand(48, 48, 48)); ifftn(e * fftn(a))
        t0 = time.time()
        for _ in range(8): a = e * ifftn(e * fftn(e * a))
        _BENCH['ms'] = (time.time() - t0) / 8 * 1e3
    return _BENCH['ms']

def estimate(d):
    """оценка времени расчёта (с) и памяти (МБ) на этом компьютере; плюс время сборки недостающих предметов."""
    if d.get('world') == 'кристалл 1+1': return dict(N=200, box=200.0, run_s=(30.0 if len(d.get('items', [])) < 2 else 60.0) * (5 if any('тяготение' in c['name'] for c in d.get('conditions', [])) else 1), build_s=0.0, missing=[], mem=60.0, ms48=bench())
    if d.get('world') == 'срез 3+1 из порядка': return dict(N=0, box=0.0, run_s=(480.0 if len(d.get('items', [])) >= 2 and any(any(float(v) != 0 for v in (it.get('vel') or [0])) for it in d['items']) else 60.0), build_s=0.0, missing=[], mem=900.0, ms48=bench())
    if _pairs(d) is not None: return dict(N=16, box=8.0, run_s=(300.0 if _light(d) else 90.0 * (1 + 3 * max(1.0, _alpha(d)) * (_alpha(d) > 0))), build_s=0.0, missing=[], mem=200.0, ms48=bench())
    spec = to_spec(d); N = spec['world']['N']; names = [it['name'] for it in d.get('items', [])]
    ne = max(1, sum({'водород': 1, 'электрон': 1, 'позитрон': 1, 'гелий': 2, 'молекула H₂': 2, 'литий': 3}.get(n, 0) for n in names)); nn = len([o for o in spec['objects'] if o['kind'] in ('ядро', 'протон', 'водород')]) + 2 * names.count('молекула H₂')
    k = (N / 48) ** 3 * math.log(N) / math.log(48); per = ne * (1 + (2 if spec['hartree'] else 0)) + (1.5 * nn if spec['recoil'] else 0) + 0.3
    run_s = spec['run']['T'] / spec['run']['dt'] * per * bench() * k / 1e3 * 1.15 + 1.0 + 0.6 * k   # + подготовка мира и запись кадров
    build = {'водород': 50 * (N / 64) ** 4, 'гелий': 160 * 4 * bench() * k / 1e3, 'молекула H₂': 160 * 4 * bench() * k / 1e3, 'литий': 1500 * (N / 80) ** 3}
    miss = missing(N, names); build_s = sum(build[m] for m in miss) * bench() / 4.0 if miss else 0.0
    mem = (3 * ne + 12) * 16 * N ** 3 / 2 ** 20
    return dict(N=N, box=N / A0, run_s=run_s, build_s=build_s, missing=miss, mem=mem, ms48=bench())

def _pairs(d):
    for cd in d.get('conditions', []):
        if P.CONDITIONS[cd['name']]['engine'] == 'пары': return float(cd.get('E', cd.get('F') or 0.12))   # страница шлёт параметр условия как F
    return None

def _light(d):
    return any(P.CONDITIONS[cd['name']]['engine'] == 'свет' for cd in d.get('conditions', []))

def _alpha(d):
    for cd in d.get('conditions', []):
        if P.CONDITIONS[cd['name']]['engine'] == 'поле частиц': return float(cd.get('alpha', cd.get('F') or 1.0))
    return 0.0

def describe(d):
    """что будет посчитано — простыми словами."""
    from goldlab.lab import orderworlds as OW
    if d.get('world') == 'кристалл 1+1': return OW.describe11(d)
    if d.get('world') == 'срез 3+1 из порядка': return OW.describe31(d)
    if _pairs(d) is not None:
        return ['Срез t = 0 кристалла 3+1 (куб ±4, около 490 событий) — мир ядра, без решётки счёта.', 'Как считается: оператор на нитях (world.threads.order_op) с поворотом на каждом событии (масса κ = 0.3); импульс поля E = %g вдоль x; точная эволюция. Пара — вершиной: событие забирает квант поля и выпускает частицу и античастицу (ноги — отрицательные частоты, которые поле может перевернуть; при очень сильном поле — все).' % _pairs(d),
                'Что увидим: из пустоты рождаются частица и античастица и разлетаются в разные стороны; после выключения поля остаются только настоящие пары.'] + (
                ['Частицы видят друг друга: поле их заряда α = %g (заряд события размазан по его ячейке); ноги поляризуются и гасят внешнее поле.' % (_alpha(d) or 1.0)] if _alpha(d) > 0 or _light(d) else []) + (
                ['Свет: поперечное поле — фазы на нитях, волна того же оператора (кусок ±3); видно запаздывание и излучение пар; полная энергия сохраняется.'] if _light(d) else [])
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
    from goldlab.lab import orderworlds as OW
    if d.get('world') == 'кристалл 1+1': return OW.run11(d, progress)
    if d.get('world') == 'срез 3+1 из порядка': return OW.run31(d, progress)
    if _pairs(d) is not None: return crystal_pairs(A=3.0 if _light(d) else 4.0, E=_pairs(d), alpha=_alpha(d) or (1.0 if _light(d) else 0.0), light=_light(d), progress=progress)
    spec = to_spec(d); rec, sc, hist = S.record(spec, d.get('title') or 'своя сцена', progress=progress); rec['about'] = describe(d); return rec

# ---------- мир кристалла: вакуум, время, поле, рождение пар (track31-doc §271) ----------
def crystal_pairs(A=4.0, rho=1.0, kap=0.3, E=0.12, T=40.0, ramp=8.0, frames=24, ngrid=16, alpha=0.0, light=False, progress=None, vertex=True):
    """срез t = 0 кристалла 3+1 (куб ±A); оператор на нитях с поворотом κ на каждом событии (масса κ); вакуум — заполненное море; импульс поля E вдоль x
    (потенциал E·x: включается за ramp, держится, выключается за ramp — после него частицы считаются по вакууму без поля, поляризация уходит, пары остаются);
    шаг времени — точная эволюция e^{−iHdt} (поле — ступеньками по 1/20). Кадры: где частицы и где античастицы относительно моря в данный момент.
    alpha > 0 — частицы видят друг друга: поле их заряда, α·Σ_j δρ_j/|x_i − x_j| (дальняя форма поля среза, канон 03), пересчитывается на каждом шаге.
    Заряд события размазан по его ячейке (радиус a из плотности, (3/4πρ)^⅓): поле α/√(r² + a²) — положительно определено (у голого 1/r на точках есть моды «одноимённые
    притягиваются» — от них среднее поле разваливалось при α ~ 1, §289).
    Шаг — самосогласованный (потенциал — среднее начала и конца шага, 3 итерации), h ≤ 0.5/α: энергия сохраняется (явный шаг при α ≳ 1 раскачивался, §289).
    light — свет (§290): кулон мгновенный (калибровка Кулона), поперечное поле A — фазы на нитях: перескок i → j по нити оси a множится на e^{i∫A} (интеграл
    вдоль нити — калибровочно честно); A живёт волновым уравнением того же оператора нитей Ä = −L A + 4πα j (L = Σ D_aᵀD_a, только поперечные моды; как §16),
    ток j = −∂E/∂A из состояния; запаздывание, магнетизм и излучение — отсюда. Энергия (вещество + кулон + свет) сохраняется."""
    import base64
    from goldlab.world.core import crystal, r_for_density
    from goldlab.world.threads import order_op, sea
    X = crystal([(-1e-6, 1e-6)] + [(-A, A)] * 3, r_for_density(rho, 4)); n = len(X); d = 4
    H0 = order_op(X, [1, 2, 3], kap * np.ones(n)).toarray(); xs = np.repeat(X[:, 1], d)
    e00, V00, Psi0 = sea(H0); DK = E * (T - ramp); ewin = math.pi - DK - 0.25
    vertex = vertex and ewin > 0.3                                                    # без моря: ноги вершины — отрицательные частоты, которые поле может перевернуть (§515)
    if vertex: Psi0 = V00[:, (e00 < 0) & (e00 > -ewin)]
    LEGS = Psi0 if vertex else None; Psi = Psi0.copy(); dt = T / (frames - 1); sub = max(1, int(np.ceil(dt / min(0.5, 0.5 / max(alpha, 1e-9))))); h = dt / sub; cache = {}
    def f(t): return round(20 * min(1.0, t / ramp, max(T - t, 0.0) / ramp)) / 20
    Gc = None
    if alpha > 0:
        Dx = np.linalg.norm(X[:, None, 1:] - X[None, :, 1:], axis=2); a_ = (3 / (4 * np.pi * rho)) ** (1 / 3); Gc = alpha / np.sqrt(Dx ** 2 + a_ ** 2)   # заряд размазан по ячейке
        rho0 = (np.abs(Psi0) ** 2).sum(1).reshape(-1, d).sum(1)
        e0, V0 = np.linalg.eigh(H0); U0 = V0 @ (np.exp(-1j * e0 * h)[:, None] * V0.conj().T)
    if light and alpha > 0:
        from goldlab.world.threads import threads, gammas
        Gm = gammas(4); Dm, CM = [], []
        for a in (1, 2, 3):
            D = np.zeros((n, n)); Cm = np.zeros((n, n))
            for g in threads(X, a):
                i_, j_ = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); ok = i_ != j_
                D[g[i_[ok]], g[j_[ok]]] = (-1.0) ** (i_[ok] - j_[ok]) / (i_[ok] - j_[ok]); xg = X[g, a]
                for p_ in range(1, len(g)):                                       # C(p) = ∫ A вдоль нити до события p (трапеции)
                    Cm[g[p_]] = Cm[g[p_ - 1]]; ds = xg[p_] - xg[p_ - 1]; Cm[g[p_], g[p_ - 1]] += ds / 2; Cm[g[p_], g[p_]] += ds / 2
            Dm.append(D); CM.append(Cm)
        Lw = sum(D.T @ D for D in Dm); Gr = np.vstack(Dm); PT = np.eye(3 * n) - Gr @ np.linalg.pinv(Lw) @ Gr.T
        wt, vt = np.linalg.eigh(PT); Bt = vt[:, wt > 0.5]; wl, Uc = np.linalg.eigh(Bt.T @ np.kron(np.eye(3), Lw) @ Bt); Ub = Bt @ Uc; om = np.sqrt(np.clip(wl, 1e-12, None))
        def H_of(Af, Vd):
            Hh = np.kron(np.diag(kap * np.ones(n)), Gm[3]).astype(complex)
            for k_ in range(3):
                C = CM[k_] @ Af[k_]; Hh += np.kron(1j * Dm[k_] * np.exp(1j * (C[None, :] - C[:, None])), Gm[k_])
            return Hh + np.diag(np.repeat(Vd, d))
        def current(Af, Ps):
            W = Ps @ Ps.conj().T; J = []
            for k_ in range(3):
                C = CM[k_] @ Af[k_]; Hk = np.kron(1j * Dm[k_] * np.exp(1j * (C[None, :] - C[:, None])), Gm[k_])
                Q = np.real((1j * Hk * W.T).reshape(n, d, n, d).sum((1, 3))); J.append(-(CM[k_].T @ (Q.sum(0) - Q.sum(1))))
            return np.array(J).reshape(-1)
        am = np.zeros(len(om)); vm = np.zeros(len(om)); cw, sw = np.cos(om * h), np.sin(om * h)
        def adv(src): a0 = am - src / om ** 2; return a0 * cw + vm / om * sw + src / om ** 2, -a0 * om * sw + vm * cw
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
    rec = dict(t=[], part=[], hole=[], vol=[], vol_p=[], vol_h=[], np=[], nh=[], fld=[], dip=[], lgt=[], etot=[]); t = 0.0
    for k in range(frames):
        e, V = eig(f(t)); x = P.excitations(Psi, e, V, d, legs=LEGS)
        rec['t'].append(t); rec['np'].append(x['n_particles']); rec['nh'].append(x['n_holes']); rec['fld'].append(E * f(t)); rec['dip'].append(float(((np.abs(Psi) ** 2).sum(1) - (np.abs(Psi0) ** 2).sum(1)) @ xs)); rec['lgt'].append(float(((vm ** 2).sum() + (om ** 2 * am ** 2).sum()) / (8 * np.pi * alpha)) if light and alpha > 0 else 0.0)
        if light and alpha > 0:                                                   # полная энергия: вещество (с фазами) + кулон + свет — проверка
            r_ = drho(Psi); rec['etot'].append(float(np.real(np.trace(Psi.conj().T @ H_of((Ub @ am).reshape(3, n), E * f(t) * X[:, 1]) @ Psi)) + 0.5 * r_ @ Gc @ r_) + rec['lgt'][-1])
        gp, gh = grid(x['particles']), grid(x['holes']); rec['part'].append(gp.sum(2)); rec['hole'].append(gh.sum(2)); rec['vol'].append(gp + gh); rec['vol_p'].append(gp); rec['vol_h'].append(gh)
        if progress and progress((k + 1) / frames) is False: break
        for _ in range(sub):                                                      # шаг времени
            if Gc is None:
                e2, V2 = eig(f(t + h / 2)); Psi = V2 @ (np.exp(-1j * e2 * h)[:, None] * (V2.conj().T @ Psi))
            elif light:                                                           # свет: H зависит от A — шаг точной экспонентой, всё самосогласованно (4 итерации)
                Vx = E * f(t + h / 2) * xs; A0 = (Ub @ am).reshape(3, n); j0 = current(A0, Psi); am2, vm2 = adv(4 * np.pi * alpha * (Ub.T @ j0)); Pn = Psi
                for _ in range(4):
                    Am_ = (Ub @ (0.5 * (am + am2))).reshape(3, n); e2, V2 = np.linalg.eigh(H_of(Am_, Vx[::d] + 0.5 * (vself(Psi)[::d] + vself(Pn)[::d])))
                    Pn = V2 @ (np.exp(-1j * e2 * h)[:, None] * (V2.conj().T @ Psi)); am2, vm2 = adv(4 * np.pi * alpha * (Ub.T @ (0.5 * (j0 + current((Ub @ am2).reshape(3, n), Pn)))))
                Psi = Pn; am, vm = am2, vm2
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
                series={'частиц над морем': rec['np'], 'античастиц (дырок)': rec['nh'], 'поле': rec['fld'], 'разнесённость зарядов': rec['dip'], 'энергия света': rec['lgt'], 'полная энергия': rec['etot']}, objects=[], grids=dict(part=rec['vol_p'], hole=rec['vol_h'], step=2 * A / ngrid),
                about=['Срез t = 0 кристалла 3+1, куб ±%g (%d событий); оператор на нитях, масса κ = %g; импульс поля E = %g вдоль x.' % (A, n, kap, E) + (' Пары — вершиной: ноги — %d состояний отрицательной частоты, которые поле может перевернуть (|E| < %.2f); заполненного моря нет.' % (LEGS.shape[1], ewin) if vertex else ' Ноги вершины — все отрицательные частоты (поле сильное: сдвиг импульса %.1f за импульс, дальние ноги тоже переворачиваются).' % DK),
                       'Кадр: слева — частицы, справа — античастицы (вид сверху); объём — где они есть. После выключения поля остаются только настоящие пары.'])
