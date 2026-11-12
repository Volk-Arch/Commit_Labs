"""РЕЕСТР ОПЫТОВ. Каждый опыт — запись: блок, название, «что это» простыми словами, параметры (с пресетами «быстро» и
«как в документе»), эталон со ссылкой на документ и допуском, функция run(p, region) → результат:
  numbers: [{key, label, value, expected, tol, status}]   series: [{title, xlabel, lines: [{name, x, y, style}]}]
  overlay: {t, x, v, label} (раскраска событий мира 1+1)   notes: [строки]
Статус числа: 'ok' (в допуске), 'near' (в тройном допуске), 'off'. Эталоны — из документов (docs/…)."""
import math, time
TAU_G = (1 + 5 ** 0.5) / 2
import numpy as np
from . import worlds as Wd, causal as Cs, propagate as Pr, fields as Fl, observe as Ob
import os as _os_
_SCRIPTS = _os_.path.join(_os_.path.dirname(_os_.path.abspath(__file__)), 'scripts')   # сценарии опытов (самостоятельные)
_WORK = _os_.environ.get('GOLDLAB_WORK', _os_.path.join(_os_.path.dirname(_os_.path.dirname(_os_.path.abspath(__file__))), 'work'))   # куда сценарии пишут свои файлы
_os_.makedirs(_WORK, exist_ok=True)
def _S(name): return _os_.path.join(_SCRIPTS, name)

import re
REG = {}
def experiment(**meta):
    def deco(fn): REG[meta['id']] = {**meta, 'run': fn}; return fn
    return deco

def num(key, label, value, expected=None, tol=None, rel=False, fmt='{:.4f}'):
    st = None
    if expected is not None and tol is not None and value is not None and np.isfinite(value):
        dev = abs(value - expected) / (abs(expected) if rel else 1.0); st = 'ok' if dev <= tol else ('near' if dev <= 3 * tol else 'off')
    return {'key': key, 'label': label, 'value': None if value is None or not np.isfinite(value) else float(value),
            'expected': expected, 'tol': tol, 'rel': rel, 'status': st, 'fmt': fmt}

def overlay(world, v, label):
    v = np.asarray(v, float); return {'t': world.t.round(4).tolist(), 'x': world.x.round(4).tolist(), 'v': np.nan_to_num(v).round(5).tolist(), 'label': label}

def P(name, label, default, lo=None, hi=None, step=None, choices=None):
    return {'name': name, 'label': label, 'default': default, 'min': lo, 'max': hi, 'step': step, 'choices': choices}

# ======================= МИР, СВЯЗИ, СВЕТ, МАССА =======================
@experiment(id='world', block='Мир, свет, масса', title='Мир и его размерность',
    what='Строит кристалл (или посыпку) и считает события, связи и размерность Майрхейма–Мейера по доле упорядоченных пар в выделенном причинном интервале.',
    params=[P('kind', 'Мир', 'gold11', choices=['gold11', 'poisson11']), P('rho', 'Плотность ρ', 4.0, 1, 8, 1), P('L', 'Размер ромба L', 12.0, 6, 24, 1)],
    region='interval', presets={'быстро': {}, 'как в документе': {'L': 16}}, ref='golden-doc; ARTICLE (размерность 2)', cost='секунды')
def exp_world(p, region=None):
    w = Wd.make(p['kind'], rho=p['rho'], L=p['L']); I, J = Cs.links_dense(w.X)
    t0, t1, xc = (region['t0'], region['t1'], 0.5 * (region['x0'] + region['x1'])) if region else (-0.8 * p['L'], 0.8 * p['L'], 0.0)
    a, b = np.array([t0, xc]), np.array([t1, xc]); dA = w.X - a; dB = b - w.X
    ins = (dA[:, 0] > np.abs(dA[:, 1])) & (dB[:, 0] > np.abs(dB[:, 1]))
    d, f = Cs.mm_dimension(w.X[ins]) if ins.sum() > 10 else (float('nan'), float('nan'))
    deg = np.bincount(J, minlength=w.n)
    return {'numbers': [num('n', 'событий', w.n, fmt='{:.0f}'), num('links', 'связей в прошлое на событие (внутри)', deg[np.abs(w.t) < 0.5 * p['L']].mean(), fmt='{:.2f}'),
                        num('nint', 'событий в интервале', int(ins.sum()), fmt='{:.0f}'), num('dim', 'размерность Майрхейма–Мейера', d, 2.0, 0.05),
                        num('f', 'доля упорядоченных пар (2D: 0.25)', f, 0.25, 0.01)],
            'overlay': overlay(w, ins.astype(float), 'интервал'), 'series': [],
            'notes': ['Интервал — от нижней до верхней точки выделения на одной вертикали. Для 1+1 ожидается 2.']}

@experiment(id='dispersion', block='Мир, свет, масса', title='Закон дисперсии: инерция = масса',
    what='Широкий источник e^{ikx} возбуждает одну волну; частота отклика (спектроскопия) даёт E(k). Если √(E² − k²) одинаково при всех k — инертная масса равна массе покоя.',
    params=[P('m', 'Масса m', 1.0, 0.3, 1.5, 0.1), P('rho', 'ρ', 4.0, 2, 8, 1), P('L', 'Ромб L', 24.0, 16, 40, 2)],
    presets={'быстро': {}, 'как в документе': {'L': 36}}, ref='maxwell-doc §14', cost='~1 мин (L = 24)')
def exp_dispersion(p, region=None):
    w = Wd.gold11(p['rho'], p['L']); t, x = w.t, w.x; ts = -p['L'] + 12; zero = lambda s: 0 * s; m = p['m']
    om = np.linspace(0.2, 3.0, 2801); rows = []; lines = []
    for k in (0.0, 0.5, 1.0, 1.5):
        g = lambda s, k=k: np.exp(-s * s / 72) * np.exp(1j * k * s)
        phi = Pr.corner_respond(w.X, zero, zero, m, p['rho'], np.where(np.abs(t - ts) < 0.45, g(x), 0))
        sel = (t > ts + 2) & (t < p['L'] - 10) & (np.abs(x) < 10); S = Ob.spectrum(t[sel], np.conj(g(x[sel])) * phi[sel], om, 'hann')
        pk = max(Ob.peaks(om, S), key=lambda z: z[1]); rows.append((k, pk[0])); lines.append({'name': f'k = {k}', 'x': om[::4].tolist(), 'y': (S / S.max())[::4].tolist()})
    mass = [math.sqrt(max(E * E - k * k, 0)) for k, E in rows]
    nums = [num(f'E{k}', f'E при k = {k} (КГ {math.sqrt(m * m + k * k):.3f})', E, math.sqrt(m * m + k * k), 0.04, rel=True) for k, E in rows]
    nums += [num('mspread', '√(E² − k²): разброс по k (отн.)', np.std(mass) / np.mean(mass), 0.0, 0.04), num('mrest', '√(E² − k²), среднее', np.mean(mass), m, 0.05, rel=True)]
    return {'numbers': nums, 'series': [{'title': 'Спектры отклика', 'xlabel': 'E', 'lines': lines}], 'notes': ['Эталон (m = 1, L = 36): 1.041 / 1.029 / 1.046 / 0.955.']}

@experiment(id='clock', block='Мир, свет, масса', title='Часы массивной частицы',
    what='Источник «покоя» — полоса внизу выделенной области; поле в её центре колеблется с частотой ≈ m (пропагатор Джонстона).',
    params=[P('m', 'Масса m', 1.0, 0.3, 1.5, 0.1), P('rho', 'ρ', 4.0, 2, 8, 1), P('L', 'Ромб L', 12.0, 8, 18, 1)],
    region='interval', presets={'быстро': {}, 'как в документе': {}}, ref='mass-doc §2 (золото: 1.078 при m = 1)', cost='секунды')
def exp_clock(p, region=None):
    w = Wd.gold11(p['rho'], p['L']); t, x = w.t, w.x; m = p['m']
    t0, t1, xc = (region['t0'], region['t1'], 0.5 * (region['x0'] + region['x1'])) if region else (-0.67 * p['L'], 0.5 * p['L'], 0.0)
    f = ((np.abs(t - t0) < 0.45) & (np.abs(x - xc) < 0.4 * p['L'])).astype(float)
    phi = Pr.johnston11(w.X, p['rho'], m).T @ f
    c = (np.abs(x - xc) < 1.0) & (t > t0 + 0.6) & (t < t1); tt, yy = t[c] - t0, phi[c]
    best = (0, 0)
    for om in np.arange(0.05, 3.0, 0.005):
        A = np.c_[np.sin(om * tt), np.cos(om * tt), np.ones_like(tt)]; r = yy - A @ np.linalg.lstsq(A, yy, rcond=None)[0]
        ex = 1 - (r @ r) / ((yy - yy.mean()) @ (yy - yy.mean()))
        if ex > best[1]: best = (om, ex)
    o = np.argsort(tt)
    return {'numbers': [num('freq', 'частота часов', best[0], m, 0.1, rel=True), num('expl', 'объяснено синусом', best[1], fmt='{:.3f}')],
            'series': [{'title': 'Поле в центре против времени', 'xlabel': 'время от источника', 'lines': [{'name': 'φ', 'x': tt[o].tolist(), 'y': yy[o].tolist(), 'style': 'dots'}]}],
            'overlay': overlay(w, phi / max(np.abs(phi).max(), 1e-12), 'поле φ'), 'notes': ['Частота завышена на ~8 % из-за ширины источника (mass-doc).']}

@experiment(id='light31', block='Мир, свет, масса', title='Свет и масса в 3+1 (вакуум SJ)',
    what='Причинный ромб 3+1, пропагатор по связям, вакуум SJ. Медленные моды подгоняются плоской волной: ω = |k| у света и √(m² + k²) у массы.',
    params=[P('m', 'Масса m', 0.0, 0, 1.5, 0.5), P('rho', 'ρ', 4.0, 1, 4, 1), P('H', 'Высота ромба H', 8.0, 6, 10, 1)],
    presets={'быстро': {}, 'как в документе': {'H': 10}}, ref='mass-doc §9 (83 % / 92 %)', cost='~1 мин (H = 8), ~4 мин (H = 10)')
def exp_light31(p, region=None):
    w = Wd.gold31(p['rho'], 'diamond', H=p['H']); X = w.X; n = w.n; I, J = Cs.links_dense(X)
    L = np.zeros((n, n)); L[I, J] = 1; Phi = (math.sqrt(p['rho']) / (2 * math.pi * math.sqrt(6))) * L; b = -p['m'] ** 2 / p['rho']
    K = np.linalg.solve((np.eye(n) - b * Phi).T, Phi.T).T; lam, V = np.linalg.eigh(1j * (K - K.T)); o = np.argsort(-lam); lam, V = lam[o], V[:, o]
    dirs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]], float)
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]; kmag = np.linspace(0, 2.4, 25); oms = np.linspace(-3, 3, 241); Et = np.exp(1j * np.outer(oms, X[:, 0]))
    rows = []
    for i in range(12):
        v = V[:, i]; best = (0, 0, 0)
        for di, dv in enumerate(dirs):
            pr = X[:, 1:] @ dv
            for km in (kmag if di == 0 else kmag[1:]):
                z = np.abs(Et.conj() @ (v * np.exp(-1j * km * pr))); j = int(np.argmax(z))
                if z[j] > best[0]: best = (z[j], oms[j], km)
        rows.append((best[1], best[2]))
    ok = np.mean([abs(abs(om) - math.sqrt(p['m'] ** 2 + k * k)) < 0.2 for om, k in rows]); same = max(np.mean([om > 0 for om, _ in rows]), np.mean([om < 0 for om, _ in rows]))
    return {'numbers': [num('n', 'событий', n, fmt='{:.0f}'), num('disp', 'доля мод с |ω| = √(m² + k²) (±0.2)', ok, 0.85, 0.1), num('sign', 'доля мод одного знака частоты', same, 1.0, 0.1)],
            'series': [{'title': 'Медленные моды: |ω| против |k|', 'xlabel': '|k|', 'lines': [{'name': 'кристалл', 'x': [k for _, k in rows], 'y': [abs(om) for om, _ in rows], 'style': 'dots'},
                        {'name': 'теория √(m² + k²)', 'x': kmag.tolist(), 'y': np.sqrt(p['m'] ** 2 + kmag ** 2).tolist()}]}],
            'notes': ['Эталон (H = 10): свет 83 %, масса 1 — 92 %, один знак частоты.']}

# ======================= ПОЛЕ, АТОМ, ВОДОРОД =======================
@experiment(id='coulomb31', block='Поле, атом, водород', title='Закон Кулона из связей 3+1',
    what='Неподвижный заряд — трубка событий вдоль времени. Потенциал = (функция Грина Джонстона) × (число связей точки с трубкой); континуум требует r·n(r) = const.',
    params=[P('rho', 'ρ', 1.5, 1, 2, 0.5), P('a', 'Радиус трубки', 1.2, 0.8, 1.6, 0.1), P('nf', 'Точек поля на радиус', 30, 10, 80, 10)],
    presets={'быстро': {}, 'как в документе': {'nf': 60}}, ref='maxwell-doc §2 (наклон −1.04); отношение 1.07 → 0.99 после поправки плотности (22 окт., track31-doc §24)', cost='~1–3 мин')
def exp_coulomb31(p, region=None):
    RS = (2.5, 4.0, 6.0, 8.0); rho, a = p['rho'], p['a']; TL = -(max(RS) + 4.5); S = max(RS) + 2.5
    G = Wd.points_in_box31([(TL, 0.6), (-S, S), (-S, S), (-S, S)], Wd.r_for_density31(rho)); vol = np.prod(G.max(0) - G.min(0)); dens = len(G) / vol   # объём — по фактическому месту событий (22 окт.: номинальная коробка занижала плотность на 9 %)
    tube = G[np.linalg.norm(G[:, 1:], axis=1) < a]; rng = np.random.default_rng(1); rr = np.linalg.norm(G[:, 1:], axis=1); rows = []
    for R in RS:
        idx = np.nonzero((np.abs(G[:, 0]) < 0.3) & (np.abs(rr - R) < 0.25))[0]; F = G[rng.choice(idx, min(int(p['nf']), len(idx)), replace=False)]; cnt = []
        for xx in F:
            d = xx - G; Px = G[d[:, 0] > np.linalg.norm(d[:, 1:], axis=1) + 1e-12]; dy = xx - tube
            cand = tube[dy[:, 0] > np.linalg.norm(dy[:, 1:], axis=1) + 1e-12]; nl = 0
            for y in cand:
                e = Px - y; nl += not (e[:, 0] > np.linalg.norm(e[:, 1:], axis=1) + 1e-12).any()
            cnt.append(nl)
        rows.append((np.linalg.norm(F[:, 1:], axis=1).mean(), np.mean(cnt), np.std(cnt) / math.sqrt(len(cnt))))
    formula = 4 / 3 * math.pi * a ** 3 * math.sqrt(6 * dens) / 2; ratio = np.mean([r * n / formula for r, n, _ in rows])
    slope = np.polyfit(np.log([r for r, _, _ in rows]), np.log([n for _, n, _ in rows]), 1)[0]
    return {'numbers': [num('ratio', 'r·n(r) / формула (среднее)', ratio, 1.0, 0.15), num('slope', 'наклон log n / log r', slope, -1.0, 0.15), num('dens', 'плотность', dens, fmt='{:.3f}')],
            'series': [{'title': 'r·n(r) / формула', 'xlabel': 'r', 'lines': [{'name': 'кристалл', 'x': [r for r, _, _ in rows], 'y': [r * n / formula for r, n, _ in rows], 'style': 'dots'},
                        {'name': 'Кулон', 'x': [2, 8.5], 'y': [1, 1]}]}], 'notes': ['Ошибка одной точки ~10 %; трубка одна, её флуктуации общие.']}

def _packet_force(w, Pfun, dUfun, m, rho, x0, t0=-6.0, steps=(2.0, 4.0, 6.0, 8.0)):
    Phi, B = Pr.corner_dense(w.X, Pfun, dUfun, m, rho); K = Pr.johnston11(w.X, rho, m, Phi, B); Wp, _, _ = Pr.sj(K)
    f = np.where(np.abs(w.t - t0) < 0.45, np.exp(-(w.x - x0) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex); psi = Wp.T @ f
    return Ob.centers(w.t, w.x, psi, [t0 + s for s in steps]), psi

@experiment(id='charge_force', block='Поле, атом, водород', title='Сила между зарядами',
    what='Заряд-источник в Xc (поле в 1+1 — V-образный потенциал), пробный массивный квант заряда ±q (пакет SJ, связь — световой уголок). Одноимённые расходятся, разноимённые сходятся.',
    params=[P('qE', 'Сила qE', 0.042, 0.01, 0.1, 0.002), P('Xc', 'Положение заряда', -3.0, -6, 6, 0.5), P('x0', 'Старт пакета', 1.0, -6, 6, 0.5), P('L', 'Ромб L', 16.0, 12, 20, 2)],
    presets={'быстро': {'L': 14}, 'как в документе': {'L': 16}}, ref='maxwell-doc §9 (нечётная 0.834, чётная 0.017); после исправления сумматора 21 окт. goldlab даёт 0.826 / 0.009', cost='~1 мин')
def exp_charge_force(p, region=None):
    w = Wd.gold11(4.0, p['L']); steps = (2.0, 4.0, 6.0, 8.0); res = {}
    for sgn in (+1, 0, -1):
        Pf, dU, _ = Fl.vshape(-sgn * p['qE'], p['Xc'])          # sgn = +1: одноимённые (U убывает от заряда — отталкивание)
        res[sgn], psi = _packet_force(w, Pf, dU, 1.0, 4.0, p['x0'])
        if sgn == 0: ov = np.abs(psi)
    away = np.sign(p['x0'] - p['Xc']); like = (res[1] - res[0]) * away; unlike = (res[-1] - res[0]) * away
    odd = (like - unlike) / 2; even = (like + unlike) / 2
    return {'numbers': [num('like', 'одноимённые: сдвиг от заряда к t = 8', like[-1]), num('unlike', 'разноимённые: сдвиг от заряда', unlike[-1]),
                        num('odd', 'нечётная часть (сила)', odd[-1], 0.834, 0.1, rel=True), num('even', 'чётная часть (должна быть ≈ 0)', even[-1], 0.0, 0.03)],
            'series': [{'title': 'Сдвиг центра от заряда', 'xlabel': 'время от старта', 'lines': [{'name': 'одноимённые', 'x': list(steps), 'y': like.tolist()}, {'name': 'разноимённые', 'x': list(steps), 'y': unlike.tolist()}]}],
            'overlay': overlay(w, ov / ov.max(), '|ψ| свободного пакета'), 'notes': ['Знак «одноимённые» задан энергией: E = m + qV (maxwell-doc §5).']}

def _spectro(w, Pf, dU, U, m, rho, parity, sig, om, ts, Lw, kind='odd'):
    g = (lambda s: s * np.exp(-s * s / (2 * sig * sig))) if parity == 'odd' else (lambda s: np.exp(-s * s / (2 * sig * sig)))
    phi = Pr.corner_respond(w.X, Pf, dU, m, rho, np.where(np.abs(w.t - ts) < 0.45, g(w.x), 0))
    sel = (w.t > ts + 1.5) & (w.t < Lw - 8) & (np.abs(w.x) < 8); S = Ob.spectrum(w.t[sel], g(w.x[sel]) * phi[sel], om)
    return S / S.max(), phi

@experiment(id='atom11', block='Поле, атом, водород', title='Спектр атома 1+1',
    what='Тяжёлое ядро, потенциал U = F|x| (поле ядра в 1+1). Удар у ядра — отклик звенит на уровнях; сравнение с уравнением Клейна–Гордона.',
    params=[P('F', 'Сила F', 0.117, 0.03, 0.3, 0.01), P('parity', 'Удар', 'odd', choices=['odd', 'even']), P('L', 'Ромб L', 30.0, 20, 36, 2)],
    presets={'быстро': {'L': 24}, 'как в документе': {'L': 36}}, ref='maxwell-doc §10 (до 1–3 %)', cost='~1–2 мин')
def exp_atom11(p, region=None):
    w = Wd.gold11(4.0, p['L']); Pf, dU, U = Fl.vshape(p['F']); om = np.linspace(0.5, 2.6, 1051)
    S, phi = _spectro(w, Pf, dU, U, 1.0, 4.0, p['parity'], 1.0, om, -p['L'] + 10, p['L'])
    pk = [e for e, h in Ob.peaks(om, S) if h > 0.1]; kg = Ob.kg_levels_linear(p['F'], 1.0, p['parity'], 2.6)
    nums = [num(f'E{i}', f'уровень {i + 1} (КГ {kg[i]:.3f})', min(pk, key=lambda e: abs(e - kg[i])) if pk else None, kg[i], 0.03, rel=True) for i in range(min(2, len(kg)))]
    return {'numbers': nums, 'series': [{'title': 'Спектр отклика', 'xlabel': 'E', 'lines': [{'name': 'кристалл', 'x': om.tolist(), 'y': S.tolist()}], 'marks': kg}],
            'overlay': overlay(w, np.abs(phi) / np.abs(phi).max(), '|φ|'), 'notes': [f'Пики: {", ".join(f"{e:.3f}" for e in pk)}']}

@experiment(id='hydrogen11', block='Поле, атом, водород', title='Водород, s-уровни (радиальная задача)',
    what='Нечётный сектор одномерной задачи с U = −α/√(x² + a²) — ровно s-волна водорода. Связь — световой уголок (точно при сильном поле).',
    params=[P('alpha', 'α', 0.45, 0.2, 0.49, 0.01), P('a', 'Размер ядра a', 0.1, 0.05, 1.5, 0.05), P('L', 'Ромб L', 44.0, 30, 56, 2)],
    presets={'быстро': {'L': 36}, 'как в документе': {'L': 56}}, ref='maxwell-doc §13 (1s 0.878 / 0.871 против КГ 0.8755)', cost='~1–3 мин')
def exp_hydrogen11(p, region=None):
    w = Wd.gold11(4.0, p['L']); Pf, dU, U = Fl.coulomb_soft(p['alpha'], p['a']); a0 = 1 / p['alpha']; om = np.linspace(0.55, 1.2, 1301)
    g = lambda s: s * np.exp(-np.abs(s) / a0); ts = -p['L'] + 8
    phi = Pr.corner_respond(w.X, Pf, dU, 1.0, 4.0, np.where(np.abs(w.t - ts) < 0.45, g(w.x), 0))
    sel = (w.t > ts + 1.5) & (w.t < p['L'] - 8) & (np.abs(w.x) < 8); S = Ob.spectrum(w.t[sel], g(w.x[sel]) * phi[sel], om); S /= S.max()
    kg = Ob.kg_levels(U, 1.0, 'odd', 0.55, 0.9995)
    pk = [e for e, h in Ob.peaks(om, S, 0.03) if e < 0.995]; best = min(pk, key=lambda e: abs(e - kg[0])) if pk else None
    return {'numbers': [num('E1s', f'1s на кристалле (КГ {kg[0]:.4f})', best, kg[0], 0.01, rel=True)],
            'series': [{'title': 'Спектр отклика (ниже 1 — связанные)', 'xlabel': 'E', 'lines': [{'name': 'кристалл', 'x': om.tolist(), 'y': S.tolist()}], 'marks': kg[:3]}],
            'notes': [f'Пики ниже 1: {", ".join(f"{e:.4f}" for e in pk)}; ядро острее зерна (a ≲ 0.05) не разрешается.']}

@experiment(id='hydrogen31', block='Поле, атом, водород', title='Водород в 3+1',
    what='Трёхмерный кристалл, пропагатор по связям, прямая нить Вильсона; удар формой 1s. Уровень 1s против Клейна–Гордона (s-волна, тот же потенциал).',
    params=[P('alpha', 'α', 0.45, 0.2, 0.49, 0.05), P('H', 'Окно H', 20.0, 12, 20, 2), P('Rc', 'Радиус цилиндра', 7.0, 5, 7, 1)],
    presets={'быстро': {'H': 12, 'Rc': 6}, 'как в документе': {'H': 20, 'Rc': 7}}, ref='maxwell-doc §16 (0.9044 против 0.9041 — ↺ понижено 16 окт.: при ρ = 1 отклик растёт, уровень гуляет ±5 % по окну и плотности; см. spin31)', cost='~2 мин (быстро), ~6 мин (документ)')
def exp_hydrogen31(p, region=None):
    w = Wd.gold31(1.0, 'cylinder', H=p['H'], Rc=p['Rc'], Rs=3.0); I, J = Cs.links_sparse(w.X, 1.0, 1.6); X = w.X; a, al = 0.5, p['alpha']; a0 = 1 / al
    f = np.where(X[:, 0] < 0.45, np.exp(-np.linalg.norm(X[:, 1:], axis=1) / a0), 0)
    def level(phase):
        phi = Pr.johnston31_respond(w.n, I, J, 1.0, 1.0, f, phase)
        sel = (X[:, 0] > 1.5) & (X[:, 0] < p['H'] - 0.3); tt = X[sel, 0]; g = np.exp(-np.linalg.norm(X[sel, 1:], axis=1) / a0)
        om = np.linspace(0.5, 1.6, 2201); S = Ob.spectrum(tt, g * phi[sel], om, 'hann'); return Ob.peaks(om, S, 0.0)[np.argmax([h for _, h in Ob.peaks(om, S, 0.0)])][0], om, S / S.max()
    E0, om, S0 = level(None); E1, _, S1 = level(Pr.wilson31(X, I, J, lambda r: -al / np.sqrt(r * r + a * a))); E2, _, S2 = level(Pr.wilson31(X, I, J, lambda r: al / np.sqrt(r * r + a * a)))
    kg = Ob.kg_levels(lambda s: -al / math.sqrt(s * s + a * a), 1.0, 'odd', 0.5, 0.9995)
    return {'numbers': [num('n', 'событий / связей', w.n, fmt='{:.0f}'), num('E1s', f'1s на кристалле (КГ {kg[0]:.4f}; систематика ±5 %)', E1, kg[0], 0.05, rel=True),
                        num('free', 'без ядра (кинетика источника, выше 1)', E0, fmt='{:.4f}'), num('rep', 'отталкивающее ядро (выше свободного)', E2, fmt='{:.4f}')],
            'series': [{'title': 'Спектр (ветвь частицы)', 'xlabel': 'E', 'lines': [{'name': 'притяжение', 'x': om.tolist(), 'y': S1.tolist()}, {'name': 'без ядра', 'x': om.tolist(), 'y': S0.tolist()}, {'name': 'отталкивание', 'x': om.tolist(), 'y': S2.tolist()}], 'marks': kg[:1]}],
            'notes': [f'Связей {len(I)}. Мера — абсолютный уровень (сдвиг от свободного пика — не энергия связи).', '↺ 16 окт.: при ρ = 1 масса m = 1 равна масштабу зерна — отклик растёт со временем, уровень почти не слушает массу (dE/dm² 0.13 против 0.49). Совпадение до 0.03 % — удача точки m = 1; честная систематика ±5 % (dirac-doc §20).']}

@experiment(id='geom_charge', block='Поле, атом, водород', title='Заряд из геометрии',
    what='Квант с целым числом оборотов m фазы вокруг окна в поле закрученного среза (связность нормалей). Без «q»: ускорение ∝ m. Контроль — тот же опыт во внешнем однородном поле той же силы: отношение должно быть 1.',
    params=[P('kappa', 'Закрутка κ', 0.055, 0.03, 0.06, 0.005), P('L', 'Ромб L', 16.0, 12, 16, 2)],
    region='point', presets={'быстро': {'L': 12}, 'как в документе': {'L': 16}}, ref='maxwell-doc §22 (поправка 15 окт.: срез / внешнее = 1.00 ± 0.03 на оси); после исправления сумматора 21 окт.: 0.968 / 0.934 / 0.922 при m = 1 / 2 / 3', cost='~3–8 мин')
def exp_geom_charge(p, region=None):
    from scipy.interpolate import RegularGridInterpolator
    from .core import layers
    w = Wd.gold11(4.0, p['L']); t, x, X = w.t, w.x, w.X; h = Fl.slice_twist(p['kappa']); L = p['L']
    g = np.linspace(-L - 1, L + 1, 161); AT = np.zeros((161, 161)); Ax = np.zeros((161, 161))
    for i, Tq in enumerate(g):
        for j, xq in enumerate(g):
            try: a_, b_ = Fl.connection(h, Tq, xq); AT[i, j], Ax[i, j] = a_[0, 1], b_[0, 1]
            except ValueError: pass
    fAT = RegularGridInterpolator((g, g), AT); fAx = RegularGridInterpolator((g, g), Ax); dg = g[1] - g[0]
    fF = RegularGridInterpolator((g, g), np.gradient(Ax, dg, axis=0) - np.gradient(AT, dg, axis=1))
    gx, gw = np.polynomial.legendre.leggauss(6)
    def seg(t0_, x0_, t1_, x1_):
        tot = 0
        for xg, wg in zip(gx, gw):
            s = 0.5 * (xg + 1); pts = np.stack([t0_ + s * (t1_ - t0_), x0_ + s * (x1_ - x0_)], -1); tot = tot + 0.5 * wg * (fAT(pts) * (t1_ - t0_) + fAx(pts) * (x1_ - x0_))
        return tot
    C = Cs.causal(X); I, J = np.nonzero(C); ty, xy, tx, xx = t[I], x[I], t[J], x[J]; tc = 0.5 * ((ty - xy) + (tx + xx)); xc = 0.5 * ((ty + xy) - (tx - xx))
    W1 = np.empty(len(I))
    for s0 in range(0, len(I), 300000):
        sl = slice(s0, s0 + 300000); W1[sl] = seg(ty[sl], xy[sl], tc[sl], xc[sl]) + seg(tc[sl], xc[sl], tx[sl], xx[sl])
    Ev = fF(np.stack([t, x], -1))
    t0, x0 = ((region['t0'] + region['t1']) / 2, (region['x0'] + region['x1']) / 2) if region else (-0.375 * L, 0.0)
    span = min(8.0, L - 3 - t0); LT = np.array([q for q, _ in layers(X)]); tl = LT[(LT > t0 + 1.0) & (LT < t0 + span)]; s_ = tl - t0
    Fpath = float(np.mean(fF(np.stack([np.linspace(t0, t0 + span, 40), np.full(40, x0)], -1))))
    def cent(Wp, A0, mq):                                                   # центр |ψ|² на точных слоях времени
        f = np.where(np.abs(t - t0) < 0.45, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)) * np.exp(1j * mq * A0 * (x - x0)), 0); psi = Wp.T @ f; out = []
        for q in tl:
            S = np.abs(t - q) < 1e-9; pp = np.abs(psi[S]) ** 2; out.append((pp * x[S]).sum() / pp.sum())
        return np.array(out)
    def geom(mq):
        Phi = np.zeros((w.n, w.n), complex); Phi[I, J] = 0.5 * np.exp(1j * mq * W1); B = -(1 - 1j * mq * (-Ev)) / 4.0
        return cent(Pr.sj(Pr.johnston11(X, 4.0, 1.0, Phi, B))[0], fAx(np.array([[t0, x0]]))[0], mq)
    def ext(mq):                                                            # внешнее однородное поле той же силы (F на пути), световой уголок
        P_, dU, _ = Fl.uniform(mq * abs(Fpath)); Phi, B = Pr.corner_dense(X, P_, dU, 1.0, 4.0); return cent(Pr.sj(Pr.johnston11(X, 4.0, 1.0, Phi, B))[0], 0.0, mq)
    acc = lambda y: np.linalg.lstsq(np.c_[0.5 * s_ * s_, s_], y, rcond=None)[0][0]
    cg = {mq: geom(mq) for mq in (0, 1, -1, 2, -2, 3, -3)}; odd = {mq: (cg[mq] - cg[-mq]) / 2 for mq in (1, 2, 3)}; a = {mq: acc(odd[mq]) for mq in (1, 2, 3)}
    ce = {mq: ext(mq) for mq in (1, -1, 2, -2, 3, -3)}; oe = {mq: (ce[mq] - ce[-mq]) / 2 for mq in (1, 2, 3)}; ae = {mq: acc(oe[mq]) for mq in (1, 2, 3)}
    Fc = Fl.curvature(h, 0.3, 0.2)[0, 1]
    return {'numbers': [num('F', 'кривизна нормальной связности у центра', Fc, -2 * p['kappa'] ** 2, 1e-3, rel=True, fmt='{:.6f}'),
                        num('Fpath', 'поле на пути пакета (вдали от центра ромба оно сильнее)', Fpath, fmt='{:.5f}'),
                        num('ratio', 'срез / внешнее поле, m = 1', abs(a[1]) / abs(ae[1]), 1.0, 0.05, rel=True),
                        num('ratio2', 'срез / внешнее поле, m = 2 (внешнее — заряд 2)', abs(a[2]) / abs(ae[2]), 1.0, 0.05, rel=True),
                        num('ratio3', 'срез / внешнее поле, m = 3', abs(a[3]) / abs(ae[3]), 1.0, 0.05, rel=True),
                        num('r2', f'ускорение m = 2 / m = 1 (во внешнем поле {ae[2] / ae[1]:.2f})', a[2] / a[1], fmt='{:.2f}'), num('r3', f'ускорение m = 3 / m = 1 (во внешнем {ae[3] / ae[1]:.2f})', a[3] / a[1], fmt='{:.2f}'),
                        num('probe', 'зонд-пакет: ускорение / F (метод, не физика)', abs(ae[1]) / abs(Fpath), fmt='{:.2f}')],
            'series': [{'title': 'Сдвиг (нечётная часть) по слоям времени', 'xlabel': 'время от старта', 'lines': [{'name': f'срез, m = {mq}', 'x': s_.tolist(), 'y': np.abs(odd[mq]).tolist(), 'style': 'dots'} for mq in (1, 2, 3)] +
                        [{'name': 'внешнее поле, m = 1', 'x': s_.tolist(), 'y': np.abs(oe[1]).tolist(), 'style': 'dots'}]}],
            'notes': [f'Старт (t, x) = ({t0:.1f}, {x0:.1f}); точку можно выделить на мире. Ускорение — подгонка a·s²/2 + v·s по {len(tl)} слоям.',
                      'Центр пакета SJ — шумный зонд силы: даже во внешнем однородном поле его ускорение зависит от места старта (0.4–0.9 от F). Поэтому физика — отношение к внешнему полю при том же старте.',
                      'Вне оси (x₀ = ±1) отношение уходит в 0.8 / 1.2 (в среднем 1.0) — не объяснено.']}

# ======================= ПАРЫ И БЕЛЛ =======================
@experiment(id='light_point', block='Пары и Белл', title='Квант из точки (полярное событие)',
    what='Свет из события, ближайшего к центру выделения: каждое событие переводит амплитуды входящих связей в выходящие ближайшей изометрией; лишнее уходит в тень. Мир + тень + край = 1 точно.',
    params=[P('kind', 'Мир', 'gold11', choices=['gold11', 'poisson11']), P('rho', 'ρ', 4.0, 2, 8, 1), P('L', 'Ромб L', 10.0, 8, 14, 1), P('m0', 'Масштаб ядра m₀', 2.0, 0.5, 4, 0.5)],
    region='point', presets={'быстро': {}, 'как в документе': {}}, ref='closedsym / песочница (норма точная)', cost='секунды')
def exp_light_point(p, region=None):
    w = Wd.make(p['kind'], rho=p['rho'], L=p['L']); la, lb = Cs.staircase11(w.X); PL = Ob.PolarLight(w.X, la, lb, p['m0'])
    tc, xc = ((region['t0'] + region['t1']) / 2, (region['x0'] + region['x1']) / 2) if region else (-0.72 * p['L'], 0.0)
    src = int(np.argmin(np.abs(w.t - tc) + np.abs(w.x - xc))); amp, shadow = PL.run(src)
    ev = np.zeros(w.n); np.add.at(ev, lb, amp ** 2)
    edge = sum((amp[PL.inL[k]] ** 2).sum() for k in range(w.n) if not PL.outL[k])
    return {'numbers': [num('total', 'мир + тень + край (всё учтено)', shadow + edge, 1.0, 1e-9, fmt='{:.9f}'), num('shadow', 'ушло в тень', shadow), num('edge', 'ушло за край', edge)],
            'overlay': overlay(w, np.sqrt(ev / max(ev.max(), 1e-30)), '|амплитуда| на входе события'), 'series': [], 'notes': [f'Источник: событие ({w.t[src]:.2f}, {w.x[src]:.2f}).']}

@experiment(id='bell', block='Пары и Белл', title='Алиса и Боб: синглет и CHSH',
    what='Пара рождается в неизвестном месте полосы накачки (сумма по местам), кванты летят полярным светом к портам Алисы и их зеркалам у Боба. Нечётная накачка + точное зеркало золота ⇒ синглет.',
    params=[P('kind', 'Мир', 'gold11', choices=['gold11', 'poisson11']), P('pump', 'Накачка', 'odd', choices=['odd', 'even']), P('rho', 'ρ', 4.0, 2, 8, 1), P('L', 'Ромб L', 10.0, 8, 14, 1)],
    presets={'быстро': {}, 'как в документе': {}}, ref='песочница v0.3 (1.0000, 2.828); bell-chain-doc', cost='секунды')
def exp_bell(p, region=None):
    w = Wd.make(p['kind'], rho=p['rho'], L=p['L']); t, x = w.t, w.x; L = p['L']; la, lb = Cs.staircase11(w.X); PL = Ob.PolarLight(w.X, la, lb, 2.0)
    strip = np.nonzero((np.abs(t + 0.6 * L) < 0.45) & (np.abs(x) <= 3) & (np.abs(x) > 1e-9))[0]
    near = lambda tt, xx: int(np.argmin(np.where(np.abs(t - tt) < 0.6, np.abs(x - xx) + 0.3 * np.abs(t - tt), np.inf)))
    A1 = near(0.3 * L, -0.3 * L); A2 = int(np.argmin(np.where((np.abs(t - t[A1]) < 0.6) & (np.arange(w.n) != A1), np.abs(x - (x[A1] - 1.3)), np.inf)))
    def mirror(k):
        m = np.nonzero((np.abs(t - t[k]) < 1e-9) & (np.abs(x + x[k]) < 1e-9))[0]
        return (int(m[0]), True) if len(m) else (near(t[k], -x[k]), False)
    (B1, e1), (B2, e2) = mirror(A1), mirror(A2); M = np.zeros((2, 2)); field = np.zeros(PL.E)
    for s in strip:
        pv = np.sign(x[s]) if p['pump'] == 'odd' else 1.0; amp, _ = PL.run(s); a = [PL.arrival(amp, A1), PL.arrival(amp, A2)]; b = [PL.arrival(amp, B1), PL.arrival(amp, B2)]
        M += pv * np.outer(a, b); field += pv * amp
    psi = (M / np.linalg.norm(M)).ravel(); singlet = (psi[1] - psi[2]) ** 2 / 2; S = Ob.chsh_max(psi)
    betas = np.arange(0, 181, 2.5); ev = np.zeros(w.n); np.add.at(ev, lb, np.abs(field))
    exp_s = (1.0 if (p['pump'] == 'odd' and p['kind'] == 'gold11') else None)
    return {'numbers': [num('singlet', 'доля синглета', singlet, exp_s, 1e-3), num('S', 'CHSH, наибольшее S (классика ≤ 2)', S, 2 * math.sqrt(2) if exp_s else None, 0.01), num('mirror', 'порты Боба — точные зеркала', float(e1 and e2), fmt='{:.0f}')],
            'series': [{'title': 'Корреляция E(0°, β)', 'xlabel': 'угол Боба β (°)', 'lines': [{'name': 'кристалл', 'x': betas.tolist(), 'y': [Ob.correlation(psi, 0, b) for b in betas]}, {'name': 'синглет −cos 2β', 'x': betas.tolist(), 'y': (-np.cos(2 * np.radians(betas))).tolist()}]}],
            'overlay': overlay(w, ev / max(ev.max(), 1e-30), 'поле пары'), 'notes': ['Измерение — идеальный поворот базиса (в полной модели — делитель-событие).']}

@experiment(id='pair', block='Пары и Белл', title='Пара частица + античастица (пропагатор Фейнмана)',
    what='Амплитуда пары на «одновременных» парах событий, на каждой линии — пропагатор Фейнмана (частица вперёд, античастица назад, из вакуума SJ), мгновенная вершина F|x₁ − x₂|. Решение — GMRES.',
    params=[P('m1', 'm₁', 1.0, 0.5, 1.4, 0.1), P('m2', 'm₂', 1.0, 0.5, 1.4, 0.1), P('parity', 'Канал', 'odd', choices=['odd', 'even']), P('L', 'Ромб L', 16.0, 12, 20, 2),
            P('measure', 'Мера вершины', 'strip', choices=['strip', 'level'])],
    presets={'быстро': {'L': 14}, 'как в документе': {'L': 20}}, ref='maxwell-doc §21, §25 (точный c, 15 окт.: 0.389 против 0.425; нормировка открыта)', cost='~5–25 мин')
def exp_pair(p, region=None):
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator, gmres
    w = Wd.gold11(4.0, p['L']); t, x, n = w.t, w.x, w.n; rho, dl, F = 4.0, 0.3, 0.08
    I1, I2 = np.nonzero((np.abs(t[:, None] - t[None, :]) < dl) & (np.abs(x[:, None] - x[None, :]) < 10.0))
    tb = 0.5 * (t[I1] + t[I2]); o = np.argsort(tb, kind='stable'); I1, I2, tb = I1[o], I2[o], tb[o]; M = len(I1)
    G1, c1, r1 = Pr.feynman(Pr.johnston11(w.X, rho, p['m1']), t); G2, c2, r2 = (G1, c1, r1) if p['m2'] == p['m1'] else Pr.feynman(Pr.johnston11(w.X, rho, p['m2']), t)
    def A(v):
        Zt = csr_matrix((v, (I1, I2)), shape=(n, n)).T @ G1; out = np.empty(M, complex)
        for s in range(0, M, 6000): sl = slice(s, s + 6000); out[sl] = (Zt[:, I1[sl]] * G2[:, I2[sl]]).sum(0)
        return out
    r = x[I1] - x[I2]; R = 0.5 * (x[I1] + x[I2]); ts = -p['L'] + 7; h = (r if p['parity'] == 'odd' else 1.0) * np.exp(-r * r / 4.5)
    f = np.where((np.abs(t[I1] - ts) < 0.45) & (np.abs(t[I2] - ts) < 0.45), h * np.exp(-R * R / 18), 0).astype(complex); b = A(f)
    meas = rho * Cs.time_levels(t, rho)[I1] if p['measure'] == 'level' else 2 * dl * rho ** 2
    wv = -1j * 4 * p['m1'] * p['m2'] * F * np.abs(r) / meas
    op = LinearOperator((M, M), matvec=lambda v: v - A(wv * v), dtype=complex); it = [0]
    psi, info = gmres(op, b, rtol=1e-4, restart=250 if p['measure'] == 'level' else 60, maxiter=3, callback=lambda rk: it.__setitem__(0, it[0] + 1), callback_type='pr_norm')
    res = np.linalg.norm(op @ psi - b) / np.linalg.norm(b)
    sel = (tb > ts + 1.5) & (tb < p['L'] - 5); om = np.linspace(p['m1'] + p['m2'] - 0.4, p['m1'] + p['m2'] + 1.2, 1601)
    S = Ob.spectrum(tb[sel], (h * np.exp(-R * R / 18))[sel] * psi[sel], om); S /= S.max(); pk = Ob.peaks(om - p['m1'] - p['m2'], S, 0.1)
    sal = Ob.salpeter_levels(p['m1'], p['m2'], F, p['parity']); main = max(pk, key=lambda z: z[1])[0] if pk else None
    return {'numbers': [num('c', '|c| в K_вперёд = c(W₊ − W₋) — тождество (K запаздывающий), проверка счёта', abs(c1), 1.0, 1e-6), num('resid', 'невязка того же тождества (не физика)', r1, 0.0, 1e-9, fmt='{:.1e}'),
                        num('gmres', f'невязка GMRES ({it[0]} итераций)', res, 0.0, 1e-3, fmt='{:.1e}'), num('E', f'главный уровень E − m₁ − m₂ (Солпитер {sal[0]:.3f}; измеритель ±0.1, §26)', main, sal[0], 0.25, rel=True)],
            'series': [{'title': 'Спектр пары', 'xlabel': 'E − m₁ − m₂', 'lines': [{'name': 'кристалл', 'x': (om - p['m1'] - p['m2']).tolist(), 'y': S.tolist()}], 'marks': sal}],
            'notes': ['Нормировка вершины не установлена (maxwell-doc §25): мера «полоса» даёт устойчиво −8.5…−10 % (мир 16: 0.381, 20: 0.389); мера «уровень» дрейфует с размером (16: 0.425, 18: 0.525, 20: не сходится).',
                      'Мера «полоса», ромб 20: 0.389. Прежние 0.422 (§21) — от подгонки множителя c по спектру (c = 0.076 − 1.029i вместо точного −i): с той же подгонкой воспроизводится 0.422 ровно (maxwell-doc §21, поправка 15 окт.).',
                      'Измеритель уровня пары ненадёжен: даже у свободной пары пик прыгает 0.07…0.29 с размером мира (maxwell-doc §26) — числа сравнивать с теорией пока нельзя.']}

# ======================= ГРАВИТАЦИЯ СРЕЗА И ЦВЕТ =======================
@experiment(id='slice_rt', block='Гравитация среза и цвет', title='Уравнения среза (Редже–Тейтельбойм)',
    what='Лист мира гнётся в тень; закон «экстремум действия по форме» даёт Эйнштейна плюс «материю вложения». Отклонение от Шварцшильда на δA даёт добавочное притяжение, растущее как r^{3/2}.',
    params=[P('dA', 'Отклонение δA/A', 0.01, -0.05, 0.05, 0.005), P('w', 'Скорость поворота в тени ω', 1.0, 0.5, 2, 0.5), P('r1', 'До радиуса', 200.0, 60, 300, 20)],
    presets={'быстро': {'r1': 120}, 'как в документе': {'r1': 290}}, ref='slice-doc §5–6 (q = 1/4; наклон 1.45 на r = 30…160, растёт к 3/2 — поправка 15 окт.)', cost='~10–30 с')
def exp_slice_rt(p, region=None):
    o = Fl.rt_integrate(1.0, p['w'], 10.0, p['r1'], dA=p['dA'], n=800); r = o[:, 0]; v2 = o[:, 3]; ex = v2 * r - r / (r - 2)
    rhi = min(160.0, r[-1]); band = (r >= 30) & (r <= rhi)                  # r = 30…160: здесь решение устойчиво к шагу (slice-doc §5, поправка 15 окт.)
    ok = band & np.isfinite(ex) & (np.abs(ex) > 1e-6); slope = np.polyfit(np.log(r[ok]), np.log(np.abs(ex[ok])), 1)[0] if ok.sum() > 5 else float('nan')
    qv = o[band, 4]; qv = qv[np.isfinite(qv)]
    return {'numbers': [num('q', f'p_t / p_r, медиана на r = 30…{rhi:.0f}', float(np.median(qv)) if len(qv) else None, 0.25, 0.01), num('slope', f'наклон log M_доп / log r на r = 30…{rhi:.0f} (асимптота 3/2)', slope, 1.45, 0.03), num('rmax', 'досчитано до r (зависит от шага — не физика)', r[-1], fmt='{:.0f}')],
            'series': [{'title': 'Скорость на орбите v²', 'xlabel': 'r', 'lines': [{'name': 'срез (Р–Т)', 'x': r.tolist(), 'y': v2.tolist()}, {'name': 'Кеплер (Шварцшильд)', 'x': r.tolist(), 'y': (1 / (r - 2)).tolist()}]}],
            'notes': ['Плоские кривые вращения требуют q → 0; в винтовом классе q → 1/4 притягивает — плоских кривых нет (slice-doc §6).', 'M_доп = v²r − r/(r − 2): добавка к кеплеровой (шварцшильдовой) скорости. Где решение «рвётся», зависит от шага (161…300+) — это не физический результат.']}

@experiment(id='nonabelian', block='Гравитация среза и цвет', title='Неабелево поле из формы среза',
    what='Срез 1+1 в тени R⁴. Связность нормалей — so(4). Если плоскости изгиба поворачиваются от места к месту, обходы двух петель в разном порядке не коммутируют (признак глюонного поля); контроль — неподвижные плоскости.',
    params=[P('k', 'Изгиб κ', 0.15, 0.05, 0.2, 0.01), P('om', 'Скорость поворота плоскостей', 1.0, 0, 1.5, 0.1)],
    presets={'быстро': {}, 'как в документе': {}}, ref='gauge-doc (1.5·10⁻³…10⁻² против 10⁻¹⁴)', cost='~1 мин')
def exp_nonabelian(p, region=None):
    from scipy.linalg import logm
    out = {}
    for name, h in (('rot', Fl.slice_rotating(p['k'], p['om'])), ('fix', Fl.slice_fixed4(p['k']))):
        F0, R0 = Fl.curvature(h, 0.0, 0.0), Fl.ricci(h, 0.0, 0.0)
        UA = Fl.holonomy(h, Fl.lasso((1.2, 1.2)), 30); UB = Fl.holonomy(h, Fl.lasso((-1.2, -1.2)), 30)
        LA, LB = np.real(logm(UA)), np.real(logm(UB))
        out[name] = (np.abs(F0 + R0).max() / max(np.abs(R0).max(), 1e-12), np.abs(UA @ UB - UB @ UA).max(), (LA * LB).sum() / math.sqrt((LA * LA).sum() * (LB * LB).sum()))
    return {'numbers': [num('ricci', 'уравнение Риччи |F + R|/|R|', out['rot'][0], 0.0, 1e-3, fmt='{:.1e}'), num('comm', 'коммутатор голономий (поворот плоскостей)', out['rot'][1], fmt='{:.1e}'),
                        num('commfix', 'то же, контроль (плоскости неподвижны)', out['fix'][1], 0.0, 1e-10, fmt='{:.1e}'), num('cos', 'cos между log U_A и log U_B (контроль: +1)', out['rot'][2], fmt='{:+.2f}')],
            'series': [], 'notes': ['Сравнивать F в разных точках нельзя — разные калибровки рамки; честный признак — голономия.']}

@experiment(id='color', block='Гравитация среза и цвет', title='Квант с цветом',
    what='Амплитуда — 4-вектор «цвета». Перенос вдоль светового уголка — упорядоченная экспонента so(4), вставка — матрица поля. Цвета (e₁ ± ie₂)/√2 — заряды ∓, e₃ нейтрален; в неабелевом поле «заряд по полю» не сохраняется.',
    params=[P('case', 'Срез', 'fix', choices=['fix', 'rot']), P('L', 'Ромб L', 12.0, 10, 14, 1)],
    presets={'быстро': {'L': 10}, 'как в документе': {'L': 14}}, ref='gauge-doc (абелево: q = ±1.000; неабелево: −0.913…−0.984)', cost='~2–16 мин')
def exp_color(p, region=None):
    from scipy.interpolate import RegularGridInterpolator
    from scipy.linalg import expm
    w = Wd.gold11(4.0, p['L']); t, x, n = w.t, w.x, w.n; L = p['L']
    h = Fl.slice_fixed4(0.05) if p['case'] == 'fix' else Fl.slice_rotating(0.04, 0.12); N = 61; g = np.linspace(-L - 0.5, L + 0.5, N)
    AT = np.zeros((N, N, 4, 4)); Ax = np.zeros((N, N, 4, 4))
    for i, Tq in enumerate(g):
        for j, xq in enumerate(g):
            if abs(Tq) + abs(xq) <= L + 1.5: AT[i, j], Ax[i, j] = Fl.connection(h, Tq, xq)
    dg = g[1] - g[0]; Fg = np.gradient(Ax, dg, axis=0) - np.gradient(AT, dg, axis=1) + np.einsum('ijab,ijbc->ijac', AT, Ax) - np.einsum('ijab,ijbc->ijac', Ax, AT)
    fAT, fAx, fF = (RegularGridInterpolator((g, g), Q) for Q in (AT, Ax, Fg))
    C = Cs.causal(w.X); I, J = np.nonzero(C); Ut = np.empty((len(I), 4, 4))
    for s0 in range(0, len(I), 200000):
        sl = slice(s0, s0 + 200000); ty, xy, tx, xx = t[I[sl]], x[I[sl]], t[J[sl]], x[J[sl]]
        tc = 0.5 * ((ty - xy) + (tx + xx)); xc = 0.5 * ((ty + xy) - (tx - xx)); U = np.broadcast_to(np.eye(4), (len(ty), 4, 4)).copy()
        for (a0, b0, a1, b1) in ((ty, xy, tc, xc), (tc, xc, tx, xx)):
            for k in range(8):
                sm = (k + 0.5) / 8; pts = np.stack([a0 + sm * (a1 - a0), b0 + sm * (b1 - b0)], -1)
                Mx = -(fAT(pts) * ((a1 - a0) / 8)[:, None, None] + fAx(pts) * ((b1 - b0) / 8)[:, None, None]); U = (np.eye(4) + Mx + 0.5 * Mx @ Mx + Mx @ Mx @ Mx / 6) @ U
        Ut[sl] = U
    Phi = np.zeros((4 * n, 4 * n))
    for a in range(4):
        for b in range(4): Phi[4 * I + a, 4 * J + b] = 0.5 * Ut[:, b, a]
    Fz = fF(np.stack([t, x], -1)); Bz = np.zeros((4 * n, 4 * n))
    for z in range(n): Bz[4 * z:4 * z + 4, 4 * z:4 * z + 4] = (-(np.eye(4) - Fz[z]) / 4.0).T
    K = np.linalg.solve(np.eye(4 * n) - Phi @ Bz, Phi); Wp, _, _ = Pr.sj(K)          # K = (I − ΦB)⁻¹Φ (исправлено 21 окт.: было Φ(I − ΦB)⁻¹)
    t0, x0 = -0.36 * L, 0.0; steps = [1.5, 3.0, 4.5, 6.0]; res = {}
    for nm, c in (('+', np.array([1, 1j, 0, 0]) / math.sqrt(2)), ('−', np.array([1, -1j, 0, 0]) / math.sqrt(2)), ('0', np.array([0, 0, 1.0, 0]))):
        A0 = fAx(np.array([[t0, x0]]))[0]; f = np.zeros(4 * n, complex)
        for z in np.nonzero(np.abs(t - t0) < 0.45)[0]: f[4 * z:4 * z + 4] = math.exp(-(x[z] - x0) ** 2 / 2.88) * (expm(-A0 * (x[z] - x0)) @ c)
        psi = (Wp.T @ f).reshape(n, 4); qs, cs = [], []
        for s in steps:
            S = np.nonzero(np.abs(t - (t0 + s)) < 0.5)[0]; Pp = (np.abs(psi[S]) ** 2).sum(1); Fn = fF(np.stack([t[S], x[S]], -1))
            Fn = Fn / np.maximum(np.abs(Fn).max(axis=(1, 2)), 1e-12)[:, None, None]; qs.append(np.einsum('za,zab,zb->z', psi[S].conj(), Fn, psi[S]).imag.sum() / Pp.sum()); cs.append((Pp * x[S]).sum() / Pp.sum())
        res[nm] = (np.array(qs), np.array(cs))
    exq = -1.0 if p['case'] == 'fix' else None
    return {'numbers': [num('qplus', 'заряд по полю цвета (e₁ + ie₂)/√2, в конце', res['+'][0][-1], exq, 0.01), num('qzero', 'заряд по полю цвета e₃', res['0'][0][-1], 0.0, 0.02),
                        num('qvar', 'изменение q цвета + за время', np.ptp(res['+'][0]), 0.0 if p['case'] == 'fix' else None, 0.005, fmt='{:.3f}')],
            'series': [{'title': 'Заряд по полю q(t)', 'xlabel': 'время', 'lines': [{'name': f'цвет {nm}', 'x': steps, 'y': res[nm][0].tolist()} for nm in res]},
                       {'title': 'Сдвиг центра', 'xlabel': 'время', 'lines': [{'name': f'цвет {nm}', 'x': steps, 'y': (res[nm][1] - res['0'][1]).tolist()} for nm in ('+', '−')]}],
            'notes': ['Источник ковариантный; лист проверен на лоренцевость во всём ромбе (det g < 0).']}


# ======================= ФЕРМИОНЫ И АТОМЫ (dirac-doc, 15 окт.) =======================
@experiment(id='onebody_long', block='Фермионы и атомы', title='Измеритель: одно тело на длинном окне',
    what='Скаляр (Джонстон, световой уголок) в поле F|x|. На мирах ≥ 24 уровень сходится; отличие от КГ — перенормировка массы кристалла (1.041, по дисперсии).',
    params=[P('F', 'Сила F', 0.08, 0.04, 0.15, 0.01), P('L', 'Ромб L', 28.0, 20, 44, 4)],
    presets={'быстро': {'L': 24}, 'как в документе': {'L': 36}}, ref='maxwell-doc §26 (0.371 = КГ при m = 1.041)', cost='~0.5–2 мин')
def exp_onebody_long(p, region=None):
    L = p['L']; w = Wd.gold11(4.0, L); t, x = w.t, w.x; ts = -L + 7; Pf, dU, U = Fl.vshape(p['F'])
    g = x * np.exp(-x * x / 4.5); phi = Pr.corner_respond(w.X, Pf, dU, 1.0, 4.0, np.where(np.abs(t - ts) < 0.45, g, 0))
    sel = (t > ts + 1.5) & (t < L - 5); k = np.round(t[sel], 6); tu, inv = np.unique(k, return_inverse=True); sg = np.zeros(len(tu), complex); np.add.at(sg, inv, (g * phi)[sel])
    om = np.linspace(0.6, 2.2, 1601); S = Ob.spectrum(tu, sg, om); S /= S.max(); pk = Ob.peaks(om - 1, S, 0.1); E = max(pk, key=lambda z: z[1])[0]
    kg1 = Ob.kg_levels_linear(p['F'], 1.0, 'odd', 2.8)[0] - 1; kgm = Ob.kg_levels_linear(p['F'], 1.041, 'odd', 2.8)[0] - 1
    return {'numbers': [num('E', f'уровень E − 1 (КГ при m = 1: {kg1:.3f})', E, kgm, 0.03, rel=True), num('kg', 'КГ при массе кристалла 1.041', kgm, fmt='{:.4f}')],
            'series': [{'title': 'Спектр', 'xlabel': 'E − 1', 'lines': [{'name': 'кристалл', 'x': (om - 1).tolist(), 'y': S.tolist()}], 'marks': [kg1, kgm]}],
            'notes': ['На мирах ≤ 20 измеритель недосчитывает (окно короче расстояния между уровнями).']}

@experiment(id='dirac_walk', block='Фермионы и атомы', title='Частица со спином: блуждание по нитям',
    what='Каждое событие — на одной нити вправо и одной влево; в событии монета (смешение компонент). Проверки: норма сохраняется точно, две ветви ±m, обе с положительной нормой; у скаляра вторая ветвь — отрицательная норма. Отсюда (Паули, 1940): частица со спином — фермион.',
    params=[P('m', 'Масса m', 1.0, 0.5, 1.5, 0.1), P('L', 'Ромб L', 16.0, 12, 24, 2)],
    presets={'быстро': {'L': 12}, 'как в документе': {'L': 16}}, ref='dirac-doc §1–3', cost='~10–40 с')
def exp_dirac_walk(p, region=None):
    from . import fermions as Fe
    L = p['L']; m = p['m']; w = Wd.gold11(4.0, L); t, x = w.t, w.x; W = Fe.Walk(w)
    lv = np.unique(np.round(t, 9)); ts = lv[np.argmin(np.abs(lv - (-L + 4)))]; src = np.abs(t - ts) < 1e-9; g = np.where(src, np.exp(-x * x / 50), 0)
    sel, tu, proj = Fe.readout(w, ts, L, 8.0); res = {}
    for nm, cr, cl in (('+', 1, 1), ('−', 1, -1)):
        aR, aL, leak = W.run(m, cr * g, cl * g); inj = 2 * (g ** 2).sum(); h = np.exp(-x * x / 50)
        sp = proj(h, aR, aL) + proj(h, aR, -aL) if False else None
        s_ = np.zeros(len(tu), complex); kk = np.round(t[sel], 6); _, inv = np.unique(kk, return_inverse=True)
        np.add.at(s_, inv, (h * (cr * aR + cl * aL))[sel]); om = np.linspace(-2.5, 2.5, 2501); S = Ob.spectrum(tu, s_, om); S /= S.max()
        res[nm] = (abs(inj - leak) / inj, max(Ob.peaks(om, S, 0.1), key=lambda z: z[1])[0], om, S)
    lam = np.linalg.eigvalsh(1j * (Pr.johnston11(w.X, 4.0, m) - Pr.johnston11(w.X, 4.0, m).T)) if w.n < 2500 else np.array([0.0])
    return {'numbers': [num('c', 'скорость безмассовой частицы на нитях (должна быть 1 — открыто)', W.c, 1.0, 0.05, rel=True, fmt='{:.3f}'),
                        num('full', 'доля событий с полным набором нитей', W.full, 1.0, 0.03, fmt='{:.3f}'),
                        num('norm', 'норма: |вход − выход| / вход', max(res['+'][0], res['−'][0]), 0.0, 1e-12, fmt='{:.1e}'),
                        num('wp', 'частота ветви (1, 1) — частица (ожидание −m)', res['+'][1], -m, 0.03, rel=True, fmt='{:+.3f}'),
                        num('wm', 'частота ветви (1, −1) — античастица (ожидание +m)', res['−'][1], m, 0.03, rel=True, fmt='{:+.3f}'),
                        num('neg', 'скаляр: доля отрицательных собственных iΔ (бозоны: 0.5)', float((lam < -1e-9).sum() / max((np.abs(lam) > 1e-9).sum(), 1)), 0.5, 0.01, fmt='{:.3f}')],
            'series': [{'title': 'Спектры ветвей (норма обеих положительна)', 'xlabel': 'ω', 'lines': [{'name': 'ветвь (1, 1)', 'x': res['+'][2].tolist(), 'y': res['+'][3].tolist()}, {'name': 'ветвь (1, −1)', 'x': res['−'][2].tolist(), 'y': res['−'][3].tolist()}]}],
            'notes': ['Положительная норма обеих ветвей ⇒ согласованно только антикоммутатор ⇒ фермионы ⇒ Паули (фаза π за пересечение историй).', 'Скорость нитей ≈ 0.76: нити выбраны в системе кристалла (dirac-doc §8, §10).']}

@experiment(id='field11', block='Фермионы и атомы', title='Поле заряда из порядка (1+1)',
    what='Неподвижный заряд — трубка событий. Потенциал = ½ за каждое её событие в прошлом конусе (пропагатор света Джонстона). В 1+1 — линейный по |x| с наклоном −q/2: сила между зарядами из одного порядка.',
    params=[P('L', 'Ромб L', 24.0, 12, 24, 4), P('a', 'Радиус трубки', 1.0, 0.5, 2, 0.5)],
    presets={'быстро': {'L': 16}, 'как в документе': {'L': 24}}, ref='dirac-doc §7 (−0.49 против −0.5)', cost='секунды')
def exp_field11(p, region=None):
    L, a = p['L'], p['a']; w = Wd.gold11(4.0, L); X, t, x = w.X, w.t, w.x; tube = np.nonzero(np.abs(x) < a)[0]
    Np = Cs.causal(X)[tube].sum(0); lam = len(tube) / (2 * L - 2 * a) / (2 * a); phi = 0.5 * Np / (lam * 2 * a)
    S = (np.abs(t) < 0.5) & (np.abs(x) > a + 0.5) & (np.abs(x) < L - 2); k, b = np.polyfit(np.abs(x[S]), phi[S] - t[S], 1)
    o = np.argsort(x[S])
    return {'numbers': [num('slope', 'наклон потенциала по |x| (континуум −0.5)', k, -0.5, 0.05, rel=True)],
            'series': [{'title': 'Потенциал на слое t ≈ 0', 'xlabel': 'x', 'lines': [{'name': 'кристалл', 'x': x[S][o].tolist(), 'y': (phi[S] - t[S])[o].tolist(), 'style': 'dots'}]}],
            'overlay': overlay(w, phi - t, 'потенциал заряда'), 'notes': ['Руками остаётся только величина заряда.']}

@experiment(id='pauli_atom', block='Фермионы и атомы', title='Паули в атоме: два фермиона',
    what='Две одинаковые частицы со спином в поле ядра −α/√(x² + a²), без взаимного отталкивания. Фермионы: «обе внизу» — ноль, низшая пара E₁ + E₂; бозоны — 2E₁.',
    params=[P('alpha', 'α', 0.5, 0.3, 0.7, 0.05), P('L', 'Ромб L', 30.0, 20, 30, 2)],
    presets={'быстро': {'L': 24}, 'как в документе': {'L': 30}}, ref='dirac-doc §4', cost='~0.5 мин')
def exp_pauli_atom(p, region=None):
    from . import fermions as Fe
    L, al = p['L'], p['alpha']; w = Wd.gold11(4.0, L); t, x = w.t, w.x; W = Fe.Walk(w); V = lambda xx: -al / np.sqrt(xx * xx + 1.0)
    ph = W.phases(Fe.step_integral(V)); lv = np.unique(np.round(t, 9)); ts = lv[np.argmin(np.abs(lv - (-L + 4)))]; src = np.abs(t - ts) < 1e-9
    sel, tu, proj = Fe.readout(w, ts, L, 8.0); he, ho = np.exp(-x * x / 4), x * np.exp(-x * x / 4); A = {}
    for k, x0 in ((1, -1.5), (2, 1.5)):
        g = np.where(src, np.exp(-(x - x0) ** 2 / 2), 0); aR, aL, _ = W.run(1.0, g, g, ph); A[k] = (proj(he, aR, aL), proj(ho, aR, aL))
    top = lambda s_: max(Fe.energies(tu, s_, 0.3, 1.0), key=lambda z: z[1])[0]
    E1 = top(A[1][0] + A[2][0]); E2 = top(A[1][1] + A[2][1])
    Fee = A[1][0] * A[2][0] - A[2][0] * A[1][0]; Bee = 2 * A[1][0] * A[2][0]; Feo = A[1][0] * A[2][1] - A[2][0] * A[1][1]
    xg, Ec, _, _, _ = Fe.dirac_orbitals(V, W.c, nlev=2)
    return {'numbers': [num('E1', f'E₁ (непрерывный Дирак {Ec[0]:.4f})', E1, Ec[0], 0.05, rel=True), num('E2', f'E₂ (непрерывный {Ec[1]:.4f})', E2, Ec[1], 0.05, rel=True),
                        num('zero', 'фермионы «обе внизу»: |амплитуда|', float(np.abs(Fee).max()), 0.0, 1e-12, fmt='{:.1e}'),
                        num('Bee', 'бозоны «обе внизу»: энергия пары (ждём 2E₁)', top(Bee) if False else max(Fe.energies(tu, Bee, 0.6, 2.2), key=lambda z: z[1])[0], 2 * E1, 0.01, rel=True),
                        num('Feo', 'фермионы, низшая пара (ждём E₁ + E₂)', max(Fe.energies(tu, Feo, 0.6, 2.2), key=lambda z: z[1])[0], E1 + E2, 0.015, rel=True)],
            'series': [], 'notes': ['Взаимное отталкивание не включено (см. «гелий»).', 'Нижний уровень чётный, следующий нечётный: чтение формами e^{−x²/4} и x·e^{−x²/4}.']}

@experiment(id='helium_field', block='Фермионы и атомы', title='«Гелий»: отталкивание из поля зарядов',
    what='Ядро +2 и два электрона действуют друг на друга только линейным полем из порядка: ядро (Ze²/2)|x|, электроны −(e²/2)|Δx|. Двухчастичное блуждание по нитям; сдвиг энергии пары от отталкивания против первого порядка J − K непрерывного Дирака.',
    params=[P('e2', 'e²', 0.1, 0.05, 0.2, 0.01), P('L', 'Ромб L', 24.0, 16, 30, 2)],
    presets={'быстро': {'L': 16}, 'как в документе': {'L': 24}}, ref='dirac-doc §7 (−0.141 / −0.122 против −0.142)', cost='~0.5–2 мин')
def exp_helium_field(p, region=None):
    from . import fermions as Fe
    L, e2 = p['L'], p['e2']; Zn = 2.0; al = Zn * e2 / 2; be = e2 / 2; w = Wd.gold11(4.0, L); W = Fe.Walk(w); V = lambda xx: al * np.abs(xx)
    ph = W.phases(Fe.step_integral(V)); lv = np.unique(np.round(w.t, 9)); ts = lv[np.argmin(np.abs(lv - (-L + 4)))]
    xg, Ec, shapes, dens, vec = Fe.dirac_orbitals(V, W.c, nlev=2, locmax=30.0); h = xg[1] - xg[0]
    he = lambda xx: np.interp(xx, xg, shapes[0]); ho = lambda xx: np.interp(xx, xg, shapes[1])
    Ux = -be * np.abs(xg[:, None] - xg[None, :]); N = len(xg); p1, p2 = vec[:, 0], vec[:, 1]
    dd = lambda u, v: (np.conj(u[:N]) * v[:N] + np.conj(u[N:]) * v[N:]) / h
    J = float(np.real(dd(p1, p1) @ Ux @ dd(p2, p2)) * h * h); K = float(np.real(dd(p1, p2) @ Ux @ dd(p2, p1)) * h * h)
    out = {}
    for nm, U in (('0', None), ('U', lambda d: -be * np.abs(d))):
        tt, s1, s2 = Fe.pair_run(W, ph, 1.0, ts, L, U, he, ho); out[nm] = (max(Fe.energies(tt, s1, 1.8, 3.6, npts=3601), key=lambda z: z[1])[0], float(np.abs(s2).max() / np.abs(s1).max()))
    return {'numbers': [num('E0', f'пара без отталкивания (непрерывный {Ec[0] + Ec[1]:.4f})', out['0'][0], Ec[0] + Ec[1], 0.03, rel=True),
                        num('shift', f'сдвиг от отталкивания (первый порядок J − K = {J - K:+.4f})', out['U'][0] - out['0'][0], J - K, 0.15, rel=True),
                        num('zero', '«обе внизу» / основной сигнал', out['U'][1], 0.0, 1e-6, fmt='{:.1e}')],
            'series': [], 'notes': [f'J = {J:+.4f} (прямое), K = {K:+.4f} (обмен). Чтение — формой непрерывных орбиталей (фильтр, частоту не задаёт).']}

@experiment(id='lithium_scf', block='Фермионы и атомы', title='«Литий»: самосогласованное поле',
    what='Ядро +3, три электрона, поле только из порядка. Метод Хартри: каждый электрон в среднем поле остальных; уровни — из блуждания, орбитали — Фурье отклика. Опора — тот же метод в непрерывном Дираке.',
    params=[P('NIT', 'Итераций', 10, 4, 16, 1), P('L', 'Ромб L', 30.0, 24, 30, 2)],
    presets={'быстро': {'NIT': 6}, 'как в документе': {'NIT': 14}}, ref='dirac-doc §9 (3.7441 против 3.7927)', cost='~3–8 мин')
def exp_lithium_scf(p, region=None):
    from . import fermions as Fe
    L = p['L']; NIT = int(p['NIT']); e2, Zn, Ne, m = 0.1, 3.0, 3, 1.0; w = Wd.gold11(4.0, L); t, x = w.t, w.x; W = Fe.Walk(w)
    xb = np.linspace(-40, 40, 641); dxb = xb[1] - xb[0]; VH_of = lambda rho: -(e2 / 2) * (np.abs(xb[:, None] - xb[None, :]) @ rho) * dxb
    lv = np.unique(np.round(t, 9)); ts = lv[np.argmin(np.abs(lv - (-L + 4)))]; src = np.abs(t - ts) < 1e-9
    sel = (t > ts + 2) & (t < L - 4) & (np.abs(x) < 12); kk = np.round(t[sel], 6); tu, inv = np.unique(kk, return_inverse=True)
    win = np.sin(np.pi * (t[sel] - t[sel].min()) / np.ptp(t[sel])) ** 2
    def cont(Vtab):
        xg, Ec, shapes, dens, _ = Fe.dirac_orbitals(lambda xx: np.interp(xx, xb, Vtab), W.c, nlev=3, N=384, Lg=48.0)
        return xg, Ec, shapes, [np.interp(xb, xg, d) for d in dens]
    def cryst(Vtab):
        ph = W.phases(Fe.step_integral(lambda xx: np.interp(xx, xb, Vtab), k=6)); xg, Ec, shapes, _ = cont(Vtab); Es, dens = [], []
        for k in range(3):
            g = np.interp(x, xg, shapes[k]); gs = np.where(src, g, 0); aR, aL, _ = W.run(m, gs, gs, ph); psi = (aR + aL)[sel]
            s_ = np.zeros(len(tu), complex); np.add.at(s_, inv, g[sel] * psi); pk = Fe.energies(tu, s_, 0.6, 2.2)
            E = min(pk, key=lambda z: abs(z[0] - Ec[k]))[0]; Es.append(E)
            b = np.clip(np.round((x[sel] - xb[0]) / dxb).astype(int), 0, len(xb) - 1); prof = np.zeros(len(xb), complex); cnt = np.zeros(len(xb))
            np.add.at(prof, b, win * psi * np.exp(1j * E * t[sel])); np.add.at(cnt, b, win); d = np.convolve(np.abs(prof / np.maximum(cnt, 1e-9)) ** 2, np.ones(5) / 5, 'same'); dens.append(d / (d.sum() * dxb))
        return Es, dens
    Vnuc = (Zn * e2 / 2) * np.abs(xb); out = {}
    for nm, solver in (('кристалл', cryst), ('непрерывный', lambda V_: cont(V_)[1:4:2])):
        Veff = Vnuc.copy(); hist = []
        for it in range(NIT):
            Es, dens = solver(Veff); rho = sum(dens); VH = VH_of(rho) * (Ne - 1) / Ne; hist.append(sum(Es) - 0.5 * (rho @ VH) * dxb); Veff = 0.5 * Veff + 0.5 * (Vnuc + VH)
        out[nm] = (hist, Es)
    return {'numbers': [num('Ec', f'полная энергия, кристалл (непрерывный {out["непрерывный"][0][-1]:.4f})', out['кристалл'][0][-1], out['непрерывный'][0][-1], 0.03, rel=True),
                        num('conv', 'сходимость: последний шаг', abs(out['кристалл'][0][-1] - out['кристалл'][0][-2]), 0.0, 2e-3, fmt='{:.1e}')],
            'series': [{'title': 'Итерации самосогласования', 'xlabel': 'итерация', 'lines': [{'name': nm, 'x': list(range(1, NIT + 1)), 'y': out[nm][0]} for nm in out]}],
            'notes': [f'Уровни в конце: кристалл {", ".join(f"{e:.4f}" for e in out["кристалл"][1])}; непрерывный {", ".join(f"{e:.4f}" for e in out["непрерывный"][1])}.', 'Хартри (без обмена); вклад отталкивания различается сильнее, чем полная энергия (−0.51 против −0.39) — открыто.']}

@experiment(id='onerule', block='Фермионы и атомы', title='Одно правило на разных уровнях',
    what='Подкристалл «тень в r/τ» — тот же кристалл ×τ внутри мелкого. Амплитуды мелкого уровня между событиями крупного: снова ли правило Джонстона? Без массы — точно; с массой — нет: масса ломает самоподобие. Контроль — случайное прореживание.',
    params=[P('m', 'Масса m', 0.5, 0.0, 1.0, 0.25), P('L', 'Ромб L', 12.0, 8, 12, 2)],
    presets={'быстро': {'L': 10}, 'как в документе': {'L': 12}}, ref='git-dictionary-doc (без массы 10⁻¹⁵; m = 0.5: остаток 0.25)', cost='~10–30 с')
def exp_onerule(p, region=None):
    from scipy.optimize import least_squares
    from . import core
    L, rho, m = p['L'], 4.0, p['m']; r = core.r_for_density(rho, 2)
    c, cp = core.numbers(-L / core.ST, L / core.ST, -r / core.SI, r / core.SI); d, dp = core.numbers(-L, L, -r, r)
    i, j = np.nonzero((cp * core.SI)[:, None] ** 2 + dp[None, :] ** 2 <= r * r); X = np.stack([(c * core.ST)[i], d[j]], 1); sh = (cp * core.SI)[i] ** 2 + dp[j] ** 2
    keep = np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L; X, sh = X[keep], sh[keep]; o = np.argsort(X[:, 0], kind='stable'); X, sh = X[o], sh[o]
    coarse = sh <= (r / core.TAU) ** 2 + 1e-12; Phi = 0.5 * Cs.causal(X).astype(float); n = len(X); b = -m * m / rho
    K = np.linalg.solve((np.eye(n) - b * Phi).T, Phi.T).T
    def fit(idx):
        Ks = K[np.ix_(idx, idx)]; Pc = 0.5 * Cs.causal(X[idx]).astype(float); iu = np.triu_indices(len(idx), 1)
        f = lambda q: (Ks - q[0] * Pc - q[1] * (Pc @ Ks))[iu]; sol = least_squares(f, [1.0, -0.1]); return sol.x, np.linalg.norm(f(sol.x)) / np.linalg.norm(Ks[iu])
    (z, bb), res = fit(np.nonzero(coarse)[0]); (zr, br), resr = fit(np.sort(np.random.default_rng(5).choice(n, coarse.sum(), replace=False)))
    rho_c = rho / core.TAU ** 2
    return {'numbers': [num('ratio', 'событий мелкий / крупный (τ² = 2.618)', n / coarse.sum(), core.TAU ** 2, 0.02, rel=True),
                        num('res', 'остаток правила на крупном уровне (золото)', res, 0.0 if m == 0 else None, 1e-10, fmt='{:.2e}'),
                        num('resr', 'то же, случайное прореживание', resr, fmt='{:.2e}'),
                        num('mprime', 'масса на крупном уровне m′', float(np.sqrt(max(-bb * rho_c, 0))), m if m > 0 else None, 0.05, rel=True)],
            'series': [], 'notes': ['Без массы правило «½ за отношение» одинаково на любом уровне (и любом подмножестве); масса — то, что не повторяется.']}


@experiment(id='whytau', block='Мир, свет, масса', title='Почему именно золотое сечение',
    what='То же правило «тень в шаре», но с другим числом вместо τ: дроби Фибоначчи (периодический мир) или серебряное/бронзовое. Буст η = arcch θ переводит мир в себя точно только при τ: лишь тогда он вращает тень (условие — само уравнение τ² = τ + 1), и круглое окно сохраняется.',
    params=[P('number', 'Число', 'τ', choices=['τ', '3/2', '5/3', '8/5', '13/8', '1+√2', '(3+√13)/2']), P('L', 'Ромб L', 12.0, 8, 16, 2)],
    presets={'быстро': {}, 'как в документе': {}}, ref='golden-doc (добавление 15 окт.): τ 0.99, серебро 0.59, дроби и бронза 0.01', cost='секунды')
def exp_whytau(p, region=None):
    th, thc = {'τ': ((1 + 5 ** .5) / 2, -2 / (1 + 5 ** .5)), '3/2': (1.5, -2 / 3), '5/3': (5 / 3, -0.6), '8/5': (1.6, -0.625), '13/8': (13 / 8, -8 / 13),
               '1+√2': (1 + 2 ** .5, 1 - 2 ** .5), '(3+√13)/2': ((3 + 13 ** .5) / 2, (3 - 13 ** .5) / 2)}[p['number']]
    w, sh = Wd.unit_crystal(th, thc, 4.0, p['L']); X = w.X; eta = math.acosh(th); ch, sn = math.cosh(eta), math.sinh(eta)
    inner = np.abs(X[:, 0]) + np.abs(X[:, 1]) < 0.35 * p['L']; P_ = X[inner]; Q = np.c_[P_[:, 0] * ch - P_[:, 1] * sn, -P_[:, 0] * sn + P_[:, 1] * ch]
    S = {tuple(q) for q in np.round(X, 6)}; frac = float(np.mean([tuple(q) in S for q in np.round(Q, 6)]))
    I, J = Cs.links_dense(X); a, b = np.array([-0.8 * p['L'], 0.0]), np.array([0.8 * p['L'], 0.0]); dA = X - a; dB = b - X
    ins = (dA[:, 0] > np.abs(dA[:, 1])) & (dB[:, 0] > np.abs(dB[:, 1])); d, f = Cs.mm_dimension(X[ins])
    gold = p['number'] == 'τ'
    return {'numbers': [num('n', 'событий', w.n, fmt='{:.0f}'), num('dim', 'размерность Майрхейма–Мейера', d, 2.0, 0.05),
                        num('boost', 'доля событий, которые буст η = arcch θ переводит в события', frac, 1.0 if gold else None, 0.02, fmt='{:.2f}'),
                        num('cond', 'условие вращения тени: 1/θ + 1/θ² (= 1 только у τ)', 1 / th + 1 / th ** 2, 1.0 if gold else None, 1e-9, fmt='{:.4f}')],
            'overlay': overlay(w, (sh <= (w.meta['window_r'] / th) ** 2).astype(float), 'крупный уровень (тень в r/θ)'), 'series': [],
            'notes': ['Синглет Белла и размерность 2 — у всех чисел; скорость нитей ≈ 0.75 и сдвиг массы кристалла от числа не зависят (golden-doc, 15 окт.).']}

@experiment(id='nonull', block='Мир, свет, масса', title='Световых пар нет: наименьший интервал',
    what='Если интервал пары равен нулю, то по Галуа равна нулю и её «тень» — а тень у разности двух событий нулём быть не может. Значит, в золотом кристалле нет ни одной точно световой пары (ни в 1+1, ни в 3+1), а интервалы принимают дискретный набор значений с наименьшим ≥ 1/(4r²).',
    params=[P('rho', 'ρ', 4.0, 2, 8, 1), P('L', 'Ромб L', 12.0, 8, 14, 2)],
    presets={'быстро': {'L': 10}, 'как в документе': {'L': 12}}, ref='dirac-doc §12 (ρ = 4: 0 пар, min q = τ⁻⁵ = 0.0902, оценка 0.039)', cost='секунды')
def exp_nonull(p, region=None):
    from .core import r_for_density
    w = Wd.gold11(p['rho'], p['L']); X = w.X; r = r_for_density(p['rho'], 2); d = X[None] - X[:, None]; q = d[..., 0] ** 2 - d[..., 1] ** 2
    q = q[np.triu_indices(w.n, 1)]; tl = q[q > 1e-12]; vals = np.unique(np.round(tl[tl < 2], 6))
    return {'numbers': [num('zero', 'пар с нулевым интервалом', float(np.sum(np.abs(q) <= 1e-9)), 0.0, 0.5, fmt='{:.0f}'),
                        num('qmin', 'наименьший времениподобный интервал² q', tl.min(), fmt='{:.4f}'), num('bound', 'оценка снизу по норме Галуа 1/(4r²)', 1 / (4 * r * r), fmt='{:.4f}'),
                        num('ok', 'q_min ≥ оценки (1 = да)', float(tl.min() >= 1 / (4 * r * r) - 1e-12), 1.0, 0.5, fmt='{:.0f}'),
                        num('nvals', 'разных значений q в (0, 2) — дискретный набор', float(len(vals)), fmt='{:.0f}')],
            'series': [{'title': 'Значения интервала² (первые) — набор не зависит от размера окна', 'xlabel': 'номер', 'lines': [{'name': 'q', 'x': list(range(len(vals))), 'y': vals.tolist()}]}],
            'notes': ['Вывод: q ∈ Z[τ], N(q) = q·q′ — целое ≠ 0, |q′| ≤ 4r² ⇒ |q| ≥ 1/(4r²). Поэтому «нити» по световым лучам невозможны в принципе.',
                      'Наименьшие значения — степени τ: τ⁻⁵ = 0.0902, 2τ⁻⁵, τ⁻³, 2τ⁻³, τ⁻¹ … (при ρ = 4).']}

@experiment(id='lightspin', block='Фермионы и атомы', title='Спин без нитей: компоненты Дирака из светового уголка',
    what='Компонента Дирака подчиняется уравнению 4D_uD_v + m² — у него функция Грина ровно «световой уголок» Джонстона без вставки напряжённости. Скаляр КГ — тот же уголок плюс вставка −iU′. Зеркальный уголок (сначала вправо, потом влево) — другая компонента. Проверка: в атоме U = F|x| уровни компонент сдвинуты от КГ ровно на спиновую поправку Дирака; безмассовый фронт идёт со скоростью 1 (у нитей 0.76).',
    params=[P('F', 'Сила F', 0.4, 0.2, 0.6, 0.1), P('L', 'Ромб L', 30.0, 26, 34, 2)],
    presets={'быстро': {'L': 26}, 'как в документе': {'L': 30}}, ref='dirac-doc §12 (F = 0.4: сдвиг 0.033–0.048 против 0.040)', cost='~10–20 с')
def exp_lightspin(p, region=None):
    from . import fermions as Fe
    F, L, m = p['F'], p['L'], 1.0; w = Wd.gold11(4.0, L); t, x = w.t, w.x; Pf, dU, U = Fl.vshape(F); ts = -L + 10
    g = lambda s: (1 + s) * np.exp(-s * s / 2); om = np.linspace(m - 0.1, m + 1.2, 2601); E, lines = [], []
    for nm, side, ins in (('КГ: уголок + вставка −iU′', 1, 1.0), ('Дирак: уголок', 1, 0.0), ('Дирак: зеркальный уголок', -1, 0.0)):
        phi = Pr.corner_respond(w.X, Pf, dU, m, 4.0, np.where(np.abs(t - ts) < 0.45, g(x), 0), side, ins)
        sel = (t > ts + 1.5) & (t < L - 8) & (np.abs(x) < 8); S = Ob.spectrum(t[sel], g(x[sel]) * phi[sel], om); S /= S.max()
        E.append(max(Ob.peaks(om, S, 0.05), key=lambda z: z[1])[0]); lines.append({'name': nm, 'x': om[::4].tolist(), 'y': S[::4].tolist()})
    kg = sorted(Ob.kg_levels_linear(F, m, 'even', m + 0.9, n=300) + Ob.kg_levels_linear(F, m, 'odd', m + 0.9, n=300))[0]
    _, ev, _, _, _ = Fe.dirac_orbitals(lambda s: F * np.abs(s), 1.0, m, nlev=1, N=512, Lg=80, locmax=60); dth = ev[0] - kg
    zero = lambda s: 0 * s; f0 = np.where((np.abs(t - ts) < 1e-6) | ((np.abs(t - ts) < 0.45) & (np.abs(x) < 0.6)), np.abs(x) < 0.6, 0).astype(float)
    ph0 = np.abs(Pr.corner_respond(w.X, zero, zero, 0.0, 4.0, f0)); ss, xs = [], []
    for s_ in np.arange(4.0, L - 4, 3.0):                                                       # длинная база (22 окт.): на s = 4…13 дрожание фронта ±0.15 давало 0.976
        b = np.abs(t - (ts + s_)) < 0.3
        if b.any() and ph0[b].max() > 0: on = b & (ph0 > 0.5 * ph0[b].max()); ss.append(s_); xs.append(0.5 * (x[on].max() - x[on].min()))
    c0 = float(np.polyfit(ss, xs, 1)[0])
    return {'numbers': [num('kg', f'основной уровень КГ на кристалле (непрерывный {kg:.4f})', E[0], kg, 0.03, rel=True),
                        num('dR', f'компонента «уголок» (непрерывный Дирак {ev[0]:.4f})', E[1], ev[0], 0.03, rel=True),
                        num('dL', 'компонента «зеркальный уголок»', E[2], ev[0], 0.03, rel=True),
                        num('shift', f'спиновый сдвиг: Дирак − КГ на кристалле (непрерывный {dth:+.4f})', 0.5 * (E[1] + E[2]) - E[0], dth, 0.25, rel=True, fmt='{:+.4f}'),
                        num('lr', 'уголок − зеркальный (обе — один Дирак: 0)', E[1] - E[2], 0.0, 0.01, fmt='{:+.4f}'),
                        num('c0', 'скорость безмассового фронта (нити: 0.76)', c0, 1.0, 0.05, rel=True, fmt='{:.3f}')],
            'series': [{'title': 'Спектры отклика: скаляр и две компоненты Дирака', 'xlabel': 'E', 'lines': lines, 'marks': [kg, ev[0]]}],
            'notes': ['Нитей и монеты нет: обе компоненты — сумма по цепочкам (½ на шаг, −m²/ρ на остановку); спин входит только как ориентация уголка (какой световой луч первый), т.е. через напряжённость поля.',
                      'Связь компонент (ψ_L из ψ_R) — производная, нужна только при чтении (рамка наблюдателя). Разброс уголок/зеркальный ±0.005–0.02 — точность измерителя.']}

@experiment(id='orderatom', block='Фермионы и атомы', title='Атом Дирака целиком из порядка',
    what='Ядро — трубка событий. Его поле в каждой точке — ½ за каждое событие ядра в прошлом конусе (то же правило, что даёт Кулона). Электрон — две компоненты Дирака: сумма по цепочкам с фазой этого поля вдоль светового уголка, без нитей и без монеты. Сравнение с непрерывным Дираком при измеренном наклоне поля; спиновый сдвиг — от скаляра КГ в том же поле.',
    params=[P('F', 'Целевая сила (задаёт заряд g = 2F)', 0.4, 0.2, 0.6, 0.1), P('L', 'Ромб L', 30.0, 26, 34, 2)],
    presets={'быстро': {'L': 26}, 'как в документе': {'L': 30}}, ref='dirac-doc §13 (F = 0.389; сдвиг +0.030…+0.044 против +0.038)', cost='~40–60 с')
def exp_orderatom(p, region=None):
    from . import fermions as Fe
    L, m = p['L'], 1.0; w = Wd.gold11(4.0, L); t, x = w.t, w.x; ts = -L + 10
    Uf, dUev, Uev, (al, be, F) = Fl.order_field11(w, 1.0, 2 * p['F'], (ts, L - 4))
    g = lambda s: (1 + s) * np.exp(-s * s / 2); om = np.linspace(m - 0.1, m + 1.2, 2601); E, lines = [], []
    for nm, side, ins in (('КГ: уголок + вставка −iU′', 1, 1.0), ('Дирак: уголок', 1, 0.0), ('Дирак: зеркальный уголок', -1, 0.0)):
        phi = Pr.corner_respond_general(w.X, Uf, dUev, m, 4.0, np.where(np.abs(t - ts) < 0.45, g(x), 0), side, ins)
        sel = (t > ts + 1.5) & (t < L - 8) & (np.abs(x) < 8); S = Ob.spectrum(t[sel], g(x[sel]) * phi[sel], om); S /= S.max()
        E.append(max(Ob.peaks(om, S, 0.05), key=lambda z: z[1])[0]); lines.append({'name': nm, 'x': om[::4].tolist(), 'y': S[::4].tolist()})
    kg = sorted(Ob.kg_levels_linear(F, m, 'even', m + 0.9, n=300) + Ob.kg_levels_linear(F, m, 'odd', m + 0.9, n=300))[0]
    _, ev, _, _, _ = Fe.dirac_orbitals(lambda s: F * np.abs(s), 1.0, m, nlev=1, N=512, Lg=80, locmax=60); dth = ev[0] - kg
    o = np.argsort(x); band = np.abs(t) < 0.5
    return {'numbers': [num('F', f'наклон поля ядра из порядка (цель {p["F"]})', F, p['F'], 0.05, rel=True),
                        num('al', 'однородная часть α (калибровка; ожидание −F)', al, -F, 0.02, rel=True, fmt='{:+.4f}'),
                        num('kg', f'основной уровень КГ (непрерывный при этом F: {kg:.4f})', E[0], kg, 0.03, rel=True),
                        num('dR', f'Дирак, уголок (непрерывный {ev[0]:.4f})', E[1], ev[0], 0.03, rel=True),
                        num('dL', 'Дирак, зеркальный уголок', E[2], ev[0], 0.03, rel=True),
                        num('shift', f'спиновый сдвиг Дирак − КГ (непрерывный {dth:+.4f})', 0.5 * (E[1] + E[2]) - E[0], dth, 0.25, rel=True, fmt='{:+.4f}')],
            'series': [{'title': 'Спектры: скаляр и две компоненты Дирака в поле из порядка', 'xlabel': 'E', 'lines': lines, 'marks': [kg, ev[0]]},
                       {'title': 'Поле ядра на слое t ≈ 0 (после калибровки)', 'xlabel': 'x', 'lines': [{'name': 'из порядка', 'x': x[o][band[o]].tolist(), 'y': Uev[o][band[o]].tolist(), 'style': 'dots'}]}],
            'overlay': overlay(w, Uev, 'поле ядра из порядка'),
            'notes': ['Поле не вставлено готовым: оно посчитано подсчётом событий ядра в прошлых конусах; зёрна поля остаются в фазе.',
                      'Вычтена только однородная часть α·t + β — функция одного времени, т.е. калибровка (выбор нуля энергии).']}

@experiment(id='heliumorder', block='Фермионы и атомы', title='«Гелий» без нитей: Паули и обмен, всё поле из порядка',
    what='Ядро +2 и два электрона. Поле ядра и поле облака каждого электрона — ½ за событие в прошлом конусе (облако — с весом своей плотности). Электроны — компоненты Дирака по световому уголку. Орбитали вынимаются из самого кристалла. Хартри — замер: уровень одного электрона в поле облака другого. Обмен K — по орбиталям кристалла. Пара фермионов E₀ + E₁ + J − K, бозонов в основном 2E₀ + J₀₀: Паули поднимает пару.',
    params=[P('e2', 'e²', 0.2, 0.1, 0.3, 0.05), P('L', 'Ромб L', 30.0, 26, 34, 4)],
    presets={'быстро': {'L': 26}, 'как в документе': {'L': 30}}, ref='dirac-doc §14 (пара фермионов 2.648 / 2.590 / 2.621 против 2.619)', cost='~2–5 мин')
def exp_heliumorder(p, region=None):
    from . import fermions as Fe
    w = Wd.gold11(4.0, p['L']); r = Fe.helium_order(w, p['e2'], log=lambda *a: None); E0, E1 = r['E']; Ec = r['Ec']
    Jd = 0.5 * ((r['Eh'][0] - E0) + (r['Eh'][1] - E1)); EF = E0 + E1 + Jd - r['K']; EFc = Ec[0] + Ec[1] + r['Jc'] - r['Kc']
    EB = 2 * E0 + r['J00']; EBc = 2 * Ec[0] + r['J00c']
    return {'numbers': [num('E0', f'уровень 0 в поле ядра (непр. {Ec[0]:.4f})', E0, Ec[0], 0.03, rel=True), num('E1', f'уровень 1 (непр. {Ec[1]:.4f})', E1, Ec[1], 0.03, rel=True),
                        num('fid', 'совпадение плотностей орбиталей кристалла с непрерывными (хуже из двух)', min(r['fid']), 1.0, 0.02),
                        num('cloud', 'сила поля облака из порядка (e²/2)', float(np.mean(r['cs'])), p['e2'] / 2, 0.08, rel=True),
                        num('H0', f'Хартри: уровень 0 в поле облака 1 (непр. {r["hc"][0]:.4f})', r['Eh'][0], r['hc'][0], 0.03, rel=True),
                        num('H1', f'Хартри: уровень 1 в поле облака 0 (непр. {r["hc"][1]:.4f})', r['Eh'][1], r['hc'][1], 0.03, rel=True),
                        num('J', f'прямое J по орбиталям кристалла (непр. {r["Jc"]:+.4f})', r['J'], r['Jc'], 0.15, rel=True, fmt='{:+.4f}'),
                        num('K', f'обмен K по орбиталям кристалла (непр. {r["Kc"]:+.4f})', r['K'], r['Kc'], 0.2, rel=True, fmt='{:+.4f}'),
                        num('EF', f'пара фермионов E₀ + E₁ + J(дин.) − K (непр. {EFc:.4f})', EF, EFc, 0.02, rel=True),
                        num('EB', f'бозоны в основном 2E₀ + J₀₀ — запрещено Паули (непр. {EBc:.4f})', EB, EBc, 0.02, rel=True),
                        num('pauli', f'подъём пары Паули: фермионы − бозоны (непр. {EFc - EBc:.4f})', EF - EB, EFc - EBc, 0.15, rel=True)],
            'series': [{'title': 'Спектры: в поле ядра; уровень 0 в поле облака 1; уровень 1 в поле облака 0', 'xlabel': 'E',
                        'lines': [{'name': nm, 'x': r['om'][::4].tolist(), 'y': S[::4].tolist()} for nm, S in zip(('ядро', 'ядро + облако 1', 'ядро + облако 0'), r['spec'])], 'marks': [Ec[0], Ec[1], r['hc'][0], r['hc'][1]]}],
            'notes': ['Замер: уровни и сдвиги Хартри (динамика на кристалле). Счёт по ингредиентам кристалла: J, K, J₀₀ (орбитали кристалла × ядро −(e²/2)|Δx|).',
                      'Обмен как динамика (двухчастичная сумма по цепочкам) пока не сделан — K берётся по орбиталям кристалла, первый порядок.']}

@experiment(id='pairexchange', block='Фермионы и атомы', title='Обмен как динамика: пара с взаимодействием, все порядки',
    what='Два электрона в поле ядра (из порядка), без нитей. Двухчастичная амплитуда на парах событий с вершиной i·λ·[события несравнимы] (ковариантная, из порядка) — все порядки прямой развёрткой по слоям, без итераций. Сдвиг пика пары при ±λ в трёх каналах: фермионы, бозоны в тех же орбиталях, бозоны оба внизу. Нормировка вершины неизвестна — сравниваются отношения: фермионы/бозоны = (J − K)/(J + K), оба внизу/бозоны = J₀₀/(J + K).',
    params=[P('L', 'Ромб L', 24.0, 24, 28, 2)],
    presets={'быстро': {'L': 24}, 'как в документе': {'L': 26}}, ref='dirac-doc §15 (Ф/Б 1.64 / 1.73 / 1.39; ББ/Б 0.84 / 0.88 / 0.93; теория 1.747 и 0.897)', cost='~4–8 мин')
def exp_pairexchange(p, region=None):
    from . import fermions as Fe
    w = Wd.gold11(4.0, p['L']); r = Fe.pair_exchange(w, log=lambda *a: None); J, K, J00, Kr = r['J'], r['K'], r['J00'], r['Kret']
    rFB = r['F'][1] / r['B'][1]; rBB = r['BB'][1] / r['B'][1]; Kfb = -J * (rFB - 1) / (rFB + 1); Kbb = J00 / rBB - J
    return {'numbers': [num('pF', f'пик пары фермионов без взаимодействия (E₀ + E₁ = {r["F"][2]:.4f})', r['F'][0], r['F'][2], 0.01, rel=True),
                        num('pBB', f'пик пары «оба внизу» (2E₀ = {r["BB"][2]:.4f})', r['BB'][0], r['BB'][2], 0.015, rel=True),
                        num('rFB', f'фермионы/бозоны: сдвиги (теория мгновенная {(J - K) / (J + K):.3f}, с запаздыванием {(J - Kr) / (J + Kr):.3f})', rFB, (J - K) / (J + K), 0.12, rel=True),
                        num('rBB', f'оба внизу/бозоны (теория {J00 / (J + K):.3f})', rBB, J00 / (J + K), 0.08, rel=True),
                        num('Kfb', f'обмен K из Ф/Б (непр. {K:+.4f}; с запаздыванием {Kr:+.4f})', Kfb, K, 0.3, rel=True, fmt='{:+.4f}'),
                        num('Kbb', 'обмен K из ББ/Б', Kbb, K, 0.3, rel=True, fmt='{:+.4f}'),
                        num('sB', 'наклон dE/dλ, бозоны (нормировка вершины не выведена)', r['B'][1], fmt='{:+.2f}')],
            'series': [], 'notes': ['Знак обмена верный во всех окнах: фермионная пара сдвигается сильнее бозонной в тех же орбиталях (K > 0).',
                                    'Открыто: абсолютная нормировка вершины; мгновенная или запаздывающая (разница 15 % — на пределе точности); разброс между окнами ±10–15 %.']}

@experiment(id='pairnorm', block='Фермионы и атомы', title='Нормировка вершины сшивкой и «гелий» всеми порядками',
    what='Вес вершины пары не подгоняется, а сшивается с одночастичным счётом: той же машиной мерится «вес» каждой частицы (во сколько раз постоянная вставка сдвигает её уровень), и λ = (e²/2)/(2·w_a·w_b). Затем пара считается двигателем эволюции всеми порядками и сравнивается с непрерывной задачей двух тел (конфигурационное взаимодействие).',
    params=[P('L', 'Ромб L', 24.0, 24, 26, 2)],
    presets={'быстро': {'L': 24}, 'как в документе': {'L': 24}}, ref='dirac-doc §16 (фермионы 2.640 / 2.616 против 2.582; бозоны 2.382 / 2.402 против 2.405)', cost='~3–5 мин')
def exp_pairnorm(p, region=None):
    from . import fermions as Fe
    w = Wd.gold11(4.0, p['L']); r = Fe.pair_physical(w, log=lambda *a: None); E0c, E1c, EFc, EBc, EF1, EB1 = r['ci']
    return {'numbers': [num('wa', 'вес частицы a (dE/dδb)', r['w'][0], fmt='{:+.3f}'), num('wb', 'вес частицы b', r['w'][1], fmt='{:+.3f}'),
                        num('EF', f'пара фермионов всеми порядками (непрерывная задача двух тел {EFc:.4f}; первый порядок {EF1:.4f})', r['F'][1], EFc, 0.03, rel=True),
                        num('dF', f'сдвиг пары фермионов (непр. {EFc - (E0c + E1c):+.4f})', r['F'][1] - r['F'][0], EFc - (E0c + E1c), 0.2, rel=True, fmt='{:+.4f}'),
                        num('EB', f'бозоны оба внизу всеми порядками (непр. {EBc:.4f})', r['BB'][1], EBc, 0.03, rel=True),
                        num('dB', f'сдвиг бозонов (непр. {EBc - 2 * E0c:+.4f})', r['BB'][1] - r['BB'][0], EBc - 2 * E0c, 0.2, rel=True, fmt='{:+.4f}'),
                        num('pauli', f'подъём Паули: фермионы − бозоны (непр. {EFc - EBc:.4f})', r['F'][1] - r['BB'][1], EFc - EBc, 0.15, rel=True)],
            'series': [], 'notes': ['Нормировка выведена сшивкой двух счётов (вставка на остановках у одной частицы и пары несравнимых событий у двух) — не подгонкой под ответ.',
                                    'Остаётся: вес зависит от пары состояний (w_a w_b); вершина, одинаковая для всех состояний, должна прийти из калибровочной связи (закон площади).']}

@experiment(id='vectorvertex', block='Фермионы и атомы', title='Одна вершина для всех состояний: векторная связь',
    what='Вес частицы оказался w = −ρ/(2(E − U)) — множитель «энергия минус потенциал», как у заряда, связанного с полем. Отсюда одна вершина пары без измеренных чисел: W = i·(e²/ρ²)·(E − U(x₁))(E − U(x₂))·[несравнимы]. Три канала (фермионы, бозоны в тех же орбиталях, бозоны оба внизу) одной формулой против непрерывной задачи двух тел.',
    params=[P('L', 'Ромб L', 24.0, 24, 26, 2)],
    presets={'быстро': {'L': 24}, 'как в документе': {'L': 24}}, ref='dirac-doc §17 (сдвиги 0.84 / 0.89 / 0.78 и 0.89 / 0.99 / 0.82 от непрерывных)', cost='~3–5 мин')
def exp_vectorvertex(p, region=None):
    from . import fermions as Fe
    w = Wd.gold11(4.0, p['L']); r = Fe.pair_vector(w, log=lambda *a: None); nums = []
    for key, lab in (('F', 'фермионы a∧b'), ('B', 'бозоны a∨b'), ('BB', 'бозоны оба внизу')):
        e0, e1, ref, base = r[key]
        nums += [num(f'E{key}', f'{lab}: энергия пары (непрерывная задача двух тел {ref:.4f})', e1, ref, 0.03, rel=True),
                 num(f'r{key}', f'{lab}: сдвиг / непрерывный сдвиг', (e1 - e0) / (ref - base), 1.0, 0.2, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Вершина одна для всех каналов, нормировка из e² и ρ — без измеренных весов (ср. `pairnorm`).',
                                                    'Приближение «полюсное»: вместо оператора i∂_t берётся энергия канала. Производная по столбцам кристалла не работает (шаги до 3.3).',
                                                    'Недобор 10–15 % у каналов с двумя орбиталями не уходит с плотностью (`pairensemble`); прежнее объяснение «перенормировкой веса» отозвано.']}

@experiment(id='lithiumnew', block='Фермионы и атомы', title='«Литий» на новой основе: три электрона без нитей',
    what='Ядро +3, поле из порядка; три электрона — компоненты Дирака по световому уголку. Энергия = сумма трёх уровней кристалла + сдвиги трёх пар, каждая посчитана двигателем эволюции с векторной вершиной (все порядки внутри пары). Эталон — непрерывная задача трёх тел без пар (конфигурационное взаимодействие) и её парное приближение.',
    params=[P('L', 'Ромб L', 24.0, 24, 26, 2)],
    presets={'быстро': {'L': 24}, 'как в документе': {'L': 24}}, ref='dirac-doc §18 (4.500 / 4.234 против 4.246 трёх тел и 4.337 парного)', cost='~4–6 мин')
def exp_lithiumnew(p, region=None):
    from . import fermions as Fe
    w = Wd.gold11(4.0, p['L']); r = Fe.lithium_pairs(w, log=lambda *a: None)
    nums = [num(f'E{k}', f'уровень {k} кристалла (непр. {r["E"][k]:.4f})', r['Ec'][k], r['E'][k], 0.03, rel=True) for k in range(3)]
    nums += [num(f'p{i}{j}', f'сдвиг пары {i}{j} (непр. {r["pc"][(i, j)]:+.4f})', r['sh'][(i, j)], r['pc'][(i, j)], 0.3, rel=True, fmt='{:+.4f}') for (i, j) in ((0, 1), (0, 2), (1, 2))]
    nums += [num('Etot', f'«литий»: полная энергия (непр. трёх тел {r["E3"]:.4f}; парное приближение {r["Epair"]:.4f})', r['Etot'], r['E3'], 0.05, rel=True)]
    return {'numbers': nums, 'series': [], 'notes': ['Парное приближение: эффекты трёх тел (перестройка орбиталей третьим электроном) в непрерывном −0.09 — не учтены.',
                                                    'Разброс сдвигов пар между окнами ±20 % — предел нынешнего измерителя пары.']}

@experiment(id='eos', block='Гравитация среза и цвет', title='Этапы вселенной: уравнение состояния из порядка',
    what='Посыпки в расширяющейся вселенной 3+1 с разными этапами: излучение (w = 1/3), жёсткая материя (w = 1), экспонента (w = −1/3), тёмная энергия — де Ситтер (w = −1), и плоский контроль. Из порядка мерятся только счёты в причинных ромбах (событий, связанных пар, троек) и сравниваются с точным откликом; подгоняется одно число w.',
    params=[P('arm', 'Этап', 'все', choices=['все', 'lin', 'root', 'exp', 'ds', 'flat']), P('n', 'Точек квадратуры (тыс.)', 300.0, 50, 600, 50)],
    presets={'быстро': {'n': 150.0}, 'как в документе': {'n': 600.0}}, ref='weos-doc, добавление 16 окт. (опора 600 тыс.: +0.371 / +1.18 / −0.330 / −1.07; плоское χ² 6.1)', cost='~8–15 мин')
def exp_eos(p, region=None):
    from . import eos as Eo
    arms = Eo.load_arms(); todo = list(arms) if p['arm'] == 'все' else [p['arm']]; nums, lines = [], []
    for fam in todo:
        r = Eo.measure(fam, arms, n=int(p['n'] * 1000))
        if r['wtrue'] is None:
            nums.append(num(f'chi_{fam}', f'{Eo.NAMES[fam]}: χ²/степень лучшей подгонки (> 3 — отвергнуто)', r['chi2'] / r['dof'], fmt='{:.2f}'))
        else:
            nums.append(num(f'w_{fam}', f'{Eo.NAMES[fam]}: w из порядка (± {r["werr"]:.3f}, {r["worlds"]} миров)', r['w'], r['wtrue'], max(2 * r['werr'], 0.05), fmt='{:+.3f}'))
            nums.append(num(f'chi_{fam}', f'{Eo.NAMES[fam]}: χ²/степень', r['chi2'] / r['dof'], 1.0, 1.5, fmt='{:.2f}'))
        lines.append({'name': Eo.NAMES[fam], 'x': r['grid'], 'y': [v / r['dof'] for v in r['curve']]})
    return {'numbers': nums, 'series': [{'title': 'χ²/степень по сетке параметра семейства (минимум — измеренное значение)', 'xlabel': 'параметр (p или w)', 'lines': lines}],
            'notes': ['Допущения: постоянное w на этапе, известный темп расширения h в середине, конформно-плоская вселенная (как в weos-doc).',
                      'Плечи 1/3, 1, −1/3 — наборы 5–9 окт.; де Ситтер — новый набор (200 миров).']}

@experiment(id='pairensemble', block='Фермионы и атомы', title='Точность измерителя пары: ансамбль сдвигов фазона',
    what='Тот же закон мира, но шар тени сдвинут («сдвиг фазона») — другие события, честный ансамбль. На каждом мире пара в поле ядра считается двигателем эволюции с векторной вершиной; сдвиги трёх каналов усредняются. Ошибка среднего падает как 1/√(число миров).',
    params=[P('nw', 'Миров в ансамбле', 6.0, 3, 8, 1), P('rho', 'Плотность ρ', 4.0, 4, 6, 2)],
    presets={'быстро': {'nw': 3.0}, 'как в документе': {'nw': 6.0}}, ref='dirac-doc §19 (ρ = 4, 6 миров: Ф −0.265 ± 0.004, Б −0.177 ± 0.008, ББ −0.150 ± 0.009; Ф/Б 1.505 ± 0.050)', cost='~8–20 мин')
def exp_pairensemble(p, region=None):
    from . import fermions as Fe
    r = Fe.pair_ensemble(p['rho'], 24.0, int(p['nw']), log=lambda *a: None); nums = []
    for k, lab in (('F', 'фермионы a∧b'), ('B', 'бозоны a∨b'), ('BB', 'бозоны оба внизу')):
        m_, e_, ref = r[k]
        nums += [num(f'd{k}', f'{lab}: средний сдвиг (± {e_:.4f}; непрерывная задача двух тел {ref:+.4f})', m_, ref, 0.15, rel=True, fmt='{:+.4f}'),
                 num(f'r{k}', f'{lab}: среднее / непрерывное', m_ / ref, 1.0, 0.15, fmt='{:.3f}')]
    nums.append(num('FB', f'фермионы / бозоны (± {r["FB"][1]:.3f}; непр. все порядки 1.577, первый порядок с запаздыванием 1.464)', r['FB'][0], 1.577, 0.08, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Недобор живёт в каналах с двумя разными орбиталями и не уходит с плотностью (ρ = 4 → 6) — это не зерно кристалла, а приближение вершины.']}

@experiment(id='spin31', block='Поле, атом, водород', title='Атом со спином в 3+1 и предел зерна',
    what='Спинор Вейля в 3+1 подчиняется Клейну–Гордону с членом Паули: B = −(m² ∓ iσ·∇U)/ρ на каждом событии, Джонстон по связям, нить Вильсона. '
         'При нескольких плотностях: темп роста отклика (неустойчивость при m ~ ρ^¼), наклон уровня по массе dE/dm², знак второго порядка (вставка z·e^{−r/2}) '
         'и спиновый сдвиг 1s Дирак − КГ. Эталон — непрерывная теория ТЕМ ЖЕ прибором (окно, Ханн, вес e^{−αr}).',
    params=[P('rmax', 'Наибольшая плотность ρ', 4.0, 1, 4, 1), P('H', 'Окно H', 12.0, 12, 12, 1)],
    presets={'быстро': {'rmax': 2.0}, 'как в документе': {'rmax': 4.0}}, ref='dirac-doc §20 (ρ = 1 / 2 / 4: рост +0.22 / +0.06 / 0.00; спин −0.0004 / +0.0042 / +0.0039; непрерывная тем же прибором +0.0068)', cost='~1 мин (быстро), ~4 мин (документ)')
def exp_spin31(p, region=None):
    H, Rc, al, a, m = p['H'], 5.0, 0.45, 0.5, 1.0
    REF = {'E': 0.89899, 'slope': 0.511, 'stark': -0.00259, 'spin': +0.00682}          # непрерывная КГ / Дирак тем же прибором, H = 12, шар 5
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex); e = np.array([1, 0], complex)
    nums, rows = [], []
    for rho in [r_ for r_ in (1.0, 2.0, 4.0, 8.0) if r_ <= p['rmax']]:
        w = Wd.gold31(rho, 'cylinder', H=H, Rc=Rc, Rs=3.0); X = w.X; I, J = Cs.links_sparse(X, rho, 1.6)
        r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; prof = np.exp(-al * r); src = np.where((t < 0.45)[:, None], prof[:, None] * e[None, :], 0)
        ph = Pr.wilson31(X, I, J, lambda q: -al / np.sqrt(q * q + a * a)); sel = (t > 1.5) & (t < H - 0.3); om = np.linspace(0.5, 1.3, 1601)
        def go(Bx):
            sig = Pr.johnston31_respond_spinor(w.n, I, J, rho, m, src, ph, Bx) @ e
            S = Ob.spectrum(t[sel], prof[sel] * sig[sel], om, 'hann'); pk = Ob.peaks(om, S, 0.0); return pk[int(np.argmax([h for _, h in pk]))][0], sig
        eye = np.eye(2)[None]; E1, sig = go(-m * m / rho * eye + 0 * r[:, None, None]); E2, _ = go(-0.81 / rho * eye + 0 * r[:, None, None])
        ed = np.arange(0, H + 1e-9, 1.0); k = np.digitize(t, ed) - 1; ok = (k >= 0) & (k < len(ed) - 1)
        amp = np.sqrt(np.bincount(k[ok], np.abs(prof * sig)[ok] ** 2, minlength=len(ed) - 1) / np.maximum(np.bincount(k[ok], minlength=len(ed) - 1), 1))
        tc = 0.5 * (ed[1:] + ed[:-1]); s_ = (tc > 2) & (tc < H - 1); gr = np.polyfit(tc[s_], np.log(amp[s_] + 1e-300), 1)[0]
        g = X[:, 3] * np.exp(-r / 2.0); c = 0.12 / np.abs(g).max(); Es, _ = go((-m * m + c * g)[:, None, None] * eye / rho)
        rh = np.where(r[:, None] > 1e-9, X[:, 1:] / np.maximum(r, 1e-9)[:, None], 0); sr = rh[:, 0, None, None] * sx + rh[:, 1, None, None] * sy + rh[:, 2, None, None] * sz
        dU = al * r / (r * r + a * a) ** 1.5; Ed, _ = go((-m * m * eye + 1j * dU[:, None, None] * sr) / rho)
        sl = (E1 - E2) / 0.19; rows.append((rho, E1, gr, sl, Es - E1, Ed - E1)); tag = f'ρ = {rho:g}'
        nums += [num(f'E{rho:g}', f'{tag}: 1s КГ (непрерывная тем же прибором {REF["E"]:.4f})', E1, REF['E'], 0.04, rel=True),
                 num(f'g{rho:g}', f'{tag}: темп роста отклика (0 — устойчиво)', gr, 0.0, 0.05, fmt='{:+.3f}'),
                 num(f'sl{rho:g}', f'{tag}: наклон dE/dm² (тем же прибором {REF["slope"]:.3f})', sl, REF['slope'], 0.3, rel=True, fmt='{:.3f}'),
                 num(f'st{rho:g}', f'{tag}: второй порядок, вставка z (тем же прибором {REF["stark"]:+.5f}; знак обязан быть минус)', Es - E1, REF['stark'], 0.6, rel=True, fmt='{:+.5f}'),
                 num(f'sp{rho:g}', f'{tag}: спиновый сдвиг Дирак − КГ (тем же прибором {REF["spin"]:+.5f})', Ed - E1, REF['spin'], 0.5, rel=True, fmt='{:+.5f}')]
    xs = [r_[0] for r_ in rows]
    return {'numbers': nums, 'series': [{'title': 'Спиновый сдвиг 1s (Дирак − КГ) по плотности; непрерывная тем же прибором +0.0068', 'xlabel': 'ρ', 'lines': [
                {'name': 'кристалл', 'x': xs, 'y': [r_[5] for r_ in rows]}, {'name': 'непрерывная', 'x': xs, 'y': [REF['spin']] * len(xs)}]}],
            'notes': ['При ρ = 1 масса m = 1 равна масштабу зерна (m ≈ ρ^¼): отклик растёт со временем, уровень почти не слушает массу, второй порядок с обратным знаком — спиновый сдвиг не разрешён.',
                      'С плотностью знаки встают на место: спиновый сдвиг +0.0038…+0.0043 при ρ = 2, 4, 8 — но это миры с шаром тени в нуле (особые); на сдвинутых мирах разброс ±0.003–0.005 (опыт ens31, dirac-doc §21).',
                      'Структура спина (две киральности, спин ↑/↓) совпадает при любой плотности. Тонкая структура 2p (~0.0015) ниже нынешней точности.']}

@experiment(id='ens31', block='Поле, атом, водород', title='Ансамбль сдвигов фазона в 3+1: атом со спином',
    what='Тот же закон мира 3+1, но шар тени сдвинут на случайный вектор — другие события. На каждом мире: уровень 1s, темп роста отклика, наклон по массе, '
         'второй порядок и спиновый сдвиг Дирак − КГ. Средние по ансамблю и экстраполяция к нулевому росту (линейно по темпу роста — приближение).',
    params=[P('nw', 'Миров', 6.0, 3, 8, 1), P('rho', 'Плотность ρ', 4.0, 2, 4, 2)],
    presets={'быстро': {'nw': 3.0, 'rho': 2.0}, 'как в документе': {'nw': 6.0, 'rho': 4.0}},
    ref='dirac-doc §21 (ρ = 4, 6 миров: 1s 0.892 ± 0.021, спин +0.0057 ± 0.0019; все 18 миров при нулевом росте: спин +0.0060 ± 0.0014 против +0.0068)', cost='~1 мин (быстро), ~10 мин (документ)')
def exp_ens31(p, region=None):
    from . import atom31 as At
    rng = np.random.default_rng(int(p['rho'] * 100 + 12)); R = []
    for k in range(int(p['nw'])):
        R.append(At.Atom(p['rho'], shift=At.random_shift(p['rho'], rng)).measure())
    REF = At.CONT_SAME_INSTRUMENT; g = np.array([r['growth'] for r in R]); nums = []
    for key, lab, tol in (('E', '1s КГ', 0.03), ('slope', 'наклон dE/dm²', 0.3), ('spin', 'спиновый сдвиг Дирак − КГ', 0.5), ('stark', 'второй порядок (вставка z)', 1.0)):
        y = np.array([r[key] for r in R]); m_, se = y.mean(), y.std(ddof=1) / math.sqrt(len(y))
        nums.append(num(key, f'{lab}: среднее ± {se:.4f} (разброс по мирам {y.std(ddof=1):.4f}; непрерывная тем же прибором {REF[key]:+.4f})', m_, REF[key], tol, rel=True, fmt='{:+.4f}'))
        if len(y) >= 3:
            c = np.polyfit(g, y, 1); nums.append(num(key + '0', f'{lab}: при нулевом росте (экстраполяция)', c[1], REF[key], tol, rel=True, fmt='{:+.4f}'))
    nums.append(num('growth', f'темп роста отклика: среднее (разброс {g.std(ddof=1):.3f})', g.mean(), 0.0, 0.03, fmt='{:+.3f}'))
    return {'numbers': nums, 'series': [{'title': 'Спиновый сдвиг против темпа роста (мир = точка)', 'xlabel': 'темп роста', 'lines': [
                {'name': 'миры', 'x': g.tolist(), 'y': [r['spin'] for r in R], 'style': 'dots'}, {'name': 'непрерывная', 'x': [float(g.min()), float(g.max())], 'y': [REF['spin']] * 2}]}],
            'notes': ['Миры с центром шара тени в нуле особые (лишняя симметрия): их совпадения не представительны.',
                      'Рост («разгон» суммы по цепочкам) не исчезает до ρ = 8 и тянет уровень вверх, а спиновый сдвиг вниз; уровень растёт с плотностью (+0.08 на удвоение ρ) — не сошёлся. Второй порядок (вставка z) не воспроизводится.']}

@experiment(id='pauli31', block='Поле, атом, водород', title='Паули в 3+1 и «гелий» в первом порядке',
    what='Два электрона со спином в поле ядра. (1) Без взаимодействия: амплитуда двух фермионов — антисимметризованное произведение откликов кристалла; '
         'проекция на 1s ⊗ 1s: ↑↑ — тождественный ноль, ↑↓ — частота 2·E₁ₛ. (2) «Гелий» 1s² (синглет): сдвиг уровня второго электрона в поле облака первого — J; '
         'поле облака точное или ИЗ ПОРЯДКА (связи, как Кулон 3+1).',
    params=[P('rho', 'Плотность атома ρ', 4.0, 2, 4, 2), P('frho', 'Плотность мира поля', 2.0, 2, 4, 2)],
    presets={'быстро': {'rho': 2.0}, 'как в документе': {'rho': 4.0, 'frho': 4.0}},
    ref='dirac-doc §22 (↑↑ ≤ 10⁻¹⁶; ↑↓ 1.790 = 2E; J: кристалл с точным полем 0.0687, с полем из порядка 0.0573 (ρ поля 4), непрерывная тем же прибором 0.0690, точно 0.0593)', cost='~3 мин (быстро), ~25 мин (документ)')
def exp_pauli31(p, region=None):
    from . import atom31 as At
    at = At.Atom(p['rho']); Bx = at.B(pauli=1.0); X = at.X
    def src(x0, spin):
        rr = np.linalg.norm(X[:, 1:] - np.array([x0, 0, 0]), axis=1); return np.where(at.src0[:, None], np.exp(-At.AL * rr)[:, None] * np.eye(2)[spin][None, :], 0)
    A_ = at.respond(Bx, src(+1.5, 0)); Bu = at.respond(Bx, src(-1.5, 0)); Bd = at.respond(Bx, src(-1.5, 1))
    ed = np.arange(1.5, at.H - 0.3 + 1e-9, 0.25); k = np.digitize(at.t, ed) - 1; ok = (k >= 0) & (k < len(ed) - 1); tc = 0.5 * (ed[1:] + ed[:-1])
    sl_ = lambda ps, c: np.bincount(k[ok], (at.prof * ps[:, c])[ok].real, minlength=len(tc)) + 1j * np.bincount(k[ok], (at.prof * ps[:, c])[ok].imag, minlength=len(tc))
    def pk(sig, om):
        w_ = np.sin(np.pi * (tc - tc.min()) / np.ptp(tc)) ** 2; S = np.abs(np.exp(-1j * np.outer(om, tc)) @ (w_ * sig)) ** 2; return om[int(np.argmax(S))]
    a0, a1, bu0, bd0, bd1 = sl_(A_, 0), sl_(A_, 1), sl_(Bu, 0), sl_(Bd, 0), sl_(Bd, 1)
    Fuu = a0 * bu0 - bu0 * a0; Buu = a0 * bu0 + bu0 * a0; Fud = a0 * bd1 - bd0 * a1; om2 = np.linspace(1.4, 2.2, 1601)
    E1 = pk(a0, np.linspace(0.6, 1.3, 1401))
    r, sg, Uc, Ec, Jc = At.cloud(); F = At.field_from_order(r, sg, rho=p['frho'])
    last = F[-1, 1] / np.interp(F[-1, 0], r, Uc); Uord = lambda q: np.where(q <= F[-1, 0], np.interp(q, F[:, 0], F[:, 1]), np.interp(q, r, Uc) * last)
    f = np.where(at.src0, at.prof, 0); om = np.linspace(0.6, 1.3, 1401)
    def level(Uf):
        phi = Pr.johnston31_respond(at.n, at.I, at.J, at.re, At.M, f, Pr.wilson31(X, at.I, at.J, Uf)); return at.peak(phi, om)
    E0 = level(At.U_NUC); Je = level(lambda q: At.U_NUC(q) + np.interp(q, r, Uc)) - E0; Jo = level(lambda q: At.U_NUC(q) + Uord(q)) - E0
    REF = At.CONT_SAME_INSTRUMENT['J']; ratio = F[:, 1] / np.interp(F[:, 0], r, Uc)
    return {'numbers': [num('uu', 'фермионы ↑↑ в 1s ⊗ 1s: max|Ψ| / бозоны (Паули: ноль)', np.abs(Fuu).max() / np.abs(Buu).max(), 0.0, 1e-12, fmt='{:.1e}'),
                        num('ud', f'фермионы ↑↓ в 1s ⊗ 1s: частота (2·E₁ₛ = {2 * E1:.4f})', pk(Fud, om2), 2 * E1, 0.02, rel=True),
                        num('bb', 'бозоны ↑↑: частота', pk(Buu, om2), 2 * E1, 0.02, rel=True),
                        num('Je', f'J на кристалле, точное поле облака (непрерывная тем же прибором {REF:.4f}; точно {Jc:.4f})', Je, REF, 0.05, rel=True),
                        num('Jo', f'J на кристалле, поле облака из порядка (ρ поля {p["frho"]:g})', Jo, REF, 0.2, rel=True),
                        num('field', 'поле облака из порядка / точное (среднее по радиусам)', float(ratio.mean()), 1.0, 0.1, rel=True, fmt='{:.3f}')],
            'series': [{'title': 'Поле облака электрона: из порядка против точного', 'xlabel': 'r', 'lines': [
                {'name': 'из порядка', 'x': F[:, 0].tolist(), 'y': F[:, 1].tolist(), 'style': 'dots'}, {'name': 'точное', 'x': r[r < 7].tolist(), 'y': Uc[r < 7].tolist()}]}],
            'notes': ['Без взаимодействия ↑↑ = 0 — алгебра антисимметрии; содержательно то, что на одной орбитали помещаются два электрона с разным спином (2·E₁ₛ).',
                      'Обмен (1s2s синглет/триплет) требует уровня 2s — не разрешён на нынешнем окне; полная пара в 3+1 (n² амплитуд) не помещается в память.',
                      'Поле из порядка внутри облака занижено (0.6–0.9 при ρ поля 2, 0.8–0.9 при 4): ближняя зона функции Грина по связям.']}

@experiment(id='grow31', block='Поле, атом, водород', title='Откуда «разгон» в 3+1: средняя связь и шум',
    what='(1) Средняя теория: среднее ядро связи c·e^{−ρV}, его хвост t·δ(t) → −0.78/√ρ и корень моды массы 1 + m²F(ω) = 0 (Im ω > 0 — рост). '
         'То же для выведенных слоёв (3, −7, 4). (2) Замер: рост отклика при m² = 1 на кристалле и на случайной посыпке той же плотности, связи против слоёв.',
    params=[P('rho', 'Плотность ρ', 1.0, 1, 2, 1)],
    presets={'быстро': {'rho': 1.0}, 'как в документе': {'rho': 1.0}},
    ref='dirac-doc §23 (средняя теория ρ = 1, m = 1: связи ω = 0.93 + 0.33i, слои 1.165 + 0.056i; замер: посыпка тоже растёт, слои хуже связей)', cost='~3 мин')
def exp_grow31(p, region=None):
    rho = p['rho']; c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6)); nums = []
    def delta(h, T=8.0, N=1500):
        t = np.linspace(1e-6, T, N); A = np.array([np.trapezoid(4 * np.pi * np.linspace(0, tt, 1501) ** 2 * h(rho * np.pi * (tt * tt - np.linspace(0, tt, 1501) ** 2) ** 2 / 24), np.linspace(0, tt, 1501)) for tt in t])
        return t, c * A - t
    from scipy.optimize import fsolve
    def root(t, d, m):
        G = lambda w: np.trapezoid(np.exp(1j * w * t) * d, t); f = lambda v: (lambda w: [(1 + m * m * (-1 / w ** 2 + G(w))).real, (1 + m * m * (-1 / w ** 2 + G(w))).imag])(v[0] + 1j * v[1])
        v = fsolve(f, [m, 0.0]); return v[0] + 1j * v[1]
    for nm, w in (('связи', (1.0,)), ('слои (3, −7, 4)', (3.0, -7.0, 4.0))):
        h = lambda s_, w=w: sum(wn * s_ ** n * np.exp(-s_) / math.factorial(n) for n, wn in enumerate(w))
        t, d = delta(h); om = root(t, d, 1.0)
        nums += [num('tail' + nm[:2], f'{nm}: хвост t·δ(t) (связи — теория −0.783/√ρ)', float(np.mean((t * d)[-100:])), -0.783 / math.sqrt(rho) if len(w) == 1 else 0.0, 0.05, fmt='{:+.3f}'),
                 num('g' + nm[:2], f'{nm}: средняя теория, рост моды m = 1 (Im ω; Re ω = {om.real:.3f})', om.imag, fmt='{:+.3f}')]
    H, Rc, Rs = 12.0, 5.0, 3.0
    def worldX(kind):
        if kind == 'кристалл': return Wd.gold31(rho, 'cylinder', H=H, Rc=Rc, Rs=Rs).X
        rng = np.random.default_rng(1); n = rng.poisson(rho * (H + 0.7) * (2 * Rc) ** 3); P = np.c_[rng.uniform(-0.6, H + 0.1, n), rng.uniform(-Rc, Rc, (n, 3))]
        rr = np.linalg.norm(P[:, 1:], axis=1); P = P[rr <= np.minimum(Rc, Rs + np.maximum(P[:, 0], 0) + 0.6)]; return P[np.argsort(P[:, 0])]
    for kind in ('кристалл', 'посыпка'):
        X = worldX(kind); I, J, N = Cs.layers31(X, rho, 2, 3.0); n = len(X); r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; prof = np.exp(-0.45 * r); f = np.where(t < 0.45, prof, 0)
        for nm, w in (('связи', (1.0,)), ('слои', (3.0, -7.0, 4.0))):
            Wt = np.zeros(len(I))
            for k, wk in enumerate(w): Wt[N == k] = wk
            keep = Wt != 0; phi = Pr.johnston31_respond(n, I[keep], J[keep], rho, 1.0, f, Wt[keep])
            ed = np.arange(0, H + 1e-9, 1.0); kk = np.digitize(t, ed) - 1; ok = (kk >= 0) & (kk < len(ed) - 1); cnt = np.bincount(kk[ok], minlength=len(ed) - 1)
            amp = np.sqrt(np.bincount(kk[ok], np.abs(prof * phi)[ok] ** 2, minlength=len(ed) - 1) / np.maximum(cnt, 1)); tc = 0.5 * (ed[1:] + ed[:-1]); s_ = (tc > 2) & (tc < H - 1) & (cnt > 0)
            nums.append(num(f'm_{kind[:3]}_{nm[:2]}', f'замер, {kind}, {nm}: рост отклика при m² = 1 (непрерывная тем же измерителем ≈ 0)', float(np.polyfit(tc[s_], np.log(amp[s_] + 1e-300), 1)[0]), fmt='{:+.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Разгон есть и на случайной посыпке — это свойство суммы по цепочкам связей с массой в 3+1, а не кристалла.',
                                                    'Выведенные слои убирают хвост средней связи (средняя теория устойчива), но на настоящих мирах раздувают шум — рост больше, чем у связей.',
                                                    'В широкой области (R = 7) разгон сильнее: рост +0.15…+0.17 при ρ = 2 и 4; узкая область R = 5 его отчасти скрывала.']}

@experiment(id='fuzzy31', block='Поле, атом, водород', title='Симметрично размытый световой конус в 3+1',
    what='У кристалла нет световых пар, поэтому острый свет 3+1 можно только размыть на зерно. Связи размывают его с одной стороны (внутри конуса) — '
         'отсюда поправка δ′ и разгон. Здесь — в обе стороны: все почти световые пары, сравнимые и несравнимые, вес (c/2)·e^{−ρπτ⁴/24}·(1 ∓ β). '
         'β ≈ 0.115 (средняя теория) гасит остаток раскачки; голая масса выводится из того же ядра. Сравнение: кристалл и случайная посыпка.',
    params=[P('rho', 'Плотность ρ', 1.0, 1, 2, 1), P('R', 'Радиус области', 9.0, 5, 9, 4)],
    presets={'быстро': {'rho': 1.0, 'R': 5.0}, 'как в документе': {'rho': 1.0, 'R': 9.0}},
    ref='dirac-doc §24–25 (посыпка, β = 0.115 + голая масса: рост ≈ 0, наклон 0.514 против 0.534; кристалл: наклон 0.11 — гребёнка времён)', cost='~20 с (быстро), ~2.5 мин (документ)')
def exp_fuzzy31(p, region=None):
    from . import fuzzy as Fz
    R = p['R']; Rs = 3.0 if R <= 5 else 50.0; rho = p['rho']
    REF = {'E': 0.89899, 'slope': 0.511, 'stark': -0.00259, 'spin': 0.00682} if R <= 5 else {'E': 0.90078, 'slope': 0.534, 'stark': -0.00232, 'spin': 0.00528}
    mb = (Fz.bare_mass2(rho, 0.115, 1.0), Fz.bare_mass2(rho, 0.115, 0.9)); nums = []
    for lab, kw in (('кристалл, симметрично (β = 0)', dict(beta=0.0)), ('кристалл, β = 0.115 + голая масса', dict(beta=0.115, mb2=mb)),
                    ('посыпка, β = 0.115 + голая масса', dict(beta=0.115, mb2=mb, shift='poisson'))):
        r = Fz.measure(rho, 12.0, R, Rs, REF, label=None, **kw)
        nums += [num(f'g{len(nums)}', f'{lab}: темп роста (0 — устойчиво)', r['growth'], 0.0, 0.05, fmt='{:+.3f}'),
                 num(f'E{len(nums)}', f'{lab}: 1s ({REF["E"]:.4f})', r['E'], REF['E'], 0.05, rel=True),
                 num(f's{len(nums)}', f'{lab}: наклон dE/dm² ({REF["slope"]:.3f})', r['slope'], REF['slope'], 0.3, rel=True, fmt='{:.3f}'),
                 num(f'st{len(nums)}', f'{lab}: второй порядок, поле z ({REF["stark"]:+.5f})', r['stark'], REF['stark'], 0.5, rel=True, fmt='{:+.5f}'),
                 num(f'sp{len(nums)}', f'{lab}: спиновый сдвиг ({REF["spin"]:+.5f})', r['spin'], REF['spin'], 0.5, rel=True, fmt='{:+.5f}')]
    return {'numbers': nums, 'series': [], 'notes': [f'Голая масса из средней теории: m_b² = {mb[0]:.4f} (m = 1), {mb[1]:.4f} (m² = 0.81).',
                                                    'На посыпке рецепт работает целиком (рост 0, наклон по массе как в теории). На кристалле наклон сжат: почти световые пары идут «гребёнкой» по времени (разности времён кристалла — множество Мейера).',
                                                    'Цена: несравнимые почти световые пары берутся по координатному времени — нарушение причинности на масштабе зерна.']}

@experiment(id='ladder31', block='Поле, атом, водород', title='Лестница частот золотого кристалла и резонанс по массе',
    what='(1) Спектр «гребёнки»: почти световые пары кристалла приходят на избранных разностях времён; их преобразование Фурье даёт брэгговские частоты (у посыпки — нет). '
         '(2) Свободная частица (размытый конус, β = 0.115, голая масса из ядра) по массам: посыпка идёт за теорией, кристалл залипает на ступенях лестницы.',
    params=[P('R', 'Радиус области', 9.0, 7, 9, 2)],
    presets={'быстро': {'R': 7.0}, 'как в документе': {'R': 9.0}},
    ref='dirac-doc §26 (кристалл при m ≥ 1.1 залипает на ≈ 1.75 и ≈ 2.8; при m = 1/τ² кристалл ≈ посыпка: уровень +1.5 %, наклон +6 %)', cost='~1 мин (быстро), ~3 мин (документ)')
def exp_ladder31(p, region=None):
    from . import fuzzy as Fz
    rho, R, H, al, beta = 1.0, p['R'], 12.0, 0.45, 0.115
    ms = np.array([0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4]); t_, d_ = Fz.mean_kernel_delta(rho, beta)
    Gf = lambda w: np.trapezoid(np.exp(1j * w * t_) * d_, t_); mb2 = [m * m / (1 - m * m * Gf(m).real) for m in ms]
    def world(kind):
        if kind == 'кристалл': return np.ascontiguousarray(Wd.gold31(rho, 'cylinder', H=H, Rc=R, Rs=50.0).X)
        rng = np.random.default_rng(1); n = rng.poisson(rho * (H + 0.7) * (2 * R) ** 3); P_ = np.c_[rng.uniform(-0.6, H + 0.1, n), rng.uniform(-R, R, (n, 3))]
        P_ = P_[np.linalg.norm(P_[:, 1:], axis=1) <= R]; return np.ascontiguousarray(P_[np.argsort(P_[:, 0])])
    res = {}; om = np.linspace(0.05, 3.2, 3151)
    for kind in ('кристалл', 'посыпка'):
        X = world(kind); n = len(X); r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]; prof = np.exp(-al * r); sel = (t > 1.5) & (t < H - 0.3); e = np.array([1, 0], complex)
        f = np.ascontiguousarray(np.where((t < 0.45)[:, None], prof[:, None] * e[None, :], 0).astype(np.complex128))
        alpha = rho * math.pi / 24; coef = math.sqrt(rho) / (2 * math.pi * math.sqrt(6)); tc2 = (2.8 * rho ** -0.25) ** 2; out = []
        for m2 in mb2:
            B = np.ascontiguousarray(np.broadcast_to(np.eye(2) * (-m2 / rho), (n, 2, 2)), dtype=np.complex128)
            sg = Fz.respond_fly(X, tc2, alpha, coef, 0.0, 0.5, Fz.GX, Fz.GW, f, B, False, beta) @ e; S = Fz._spec(t[sel], prof[sel] * sg[sel], om)
            out.append(float(om[int(np.argmax(S * (om > 0.12)))]))
        res[kind] = np.array(out)
    nums = []
    for i, m in enumerate(ms):
        nums.append(num(f'c{i}', f'm = {m:.2f}: частота покоя, кристалл (посыпка {res["посыпка"][i]:.3f})', res['кристалл'][i], res['посыпка'][i], 0.1, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [{'title': 'Частота покоя свободной частицы против массы', 'xlabel': 'm', 'lines': [
                {'name': 'кристалл', 'x': ms.tolist(), 'y': res['кристалл'].tolist()}, {'name': 'посыпка', 'x': ms.tolist(), 'y': res['посыпка'].tolist()}]}],
            'notes': ['Залипание кристалла на ступенях лестницы — резонанс с брэгговскими частотами гребёнки; у посыпки его нет.',
                      'Точное самоподобие τ·Мир(r) = Мир(r/τ): масса m при ρ·τ⁴ ≡ масса m/τ при ρ. При m = 1/τ² (атом, dirac-doc §26) кристалл ведёт себя как посыпка.']}

@experiment(id='lightatom31', block='Поле, атом, водород', title='Атом 3+1 без гребёнки: лёгкая частица m = 1/τ²',
    what='Частица в τ² раз легче зерна (по самоподобию — то же, что m = 1 при ρ = τ⁸ ≈ 47): лестница частот кристалла её не трогает. '
         'Размытый конус (β = 0.115, голая масса из ядра), α = 0.6. Кристалл против посыпки против непрерывной теории тем же прибором; Паули — антисимметрия двух электронов.',
    params=[P('R', 'Радиус области', 11.0, 9, 13, 2)],
    presets={'быстро': {'R': 9.0}, 'как в документе': {'R': 11.0}},
    ref='dirac-doc §27 (R = 11: кристалл 1s 0.370 ± 0.001 (4 мира), посыпка 0.359, теория 0.298; спин 0.0039 / 0.0047 против 0.0144; Паули ↑↑ = 10⁻¹⁷, ↑↓ = 2E)', cost='~6 мин (быстро), ~15 мин (документ)')
def exp_lightatom31(p, region=None):
    from . import atom31f as Af
    Af.AL = 0.6; M = 1 / TAU_G ** 2; R = p['R']; H = 20.0
    ref = Af.cont_refs(M, R, H); nums = []
    for kind in ('кристалл', 'посыпка'):
        at = Af.Atom(Af.make_world(1.0, H, R, poisson_seed=1 if kind == 'посыпка' else None), 1.0, M, H, R); r = at.measure()
        nums += [num(f'E{kind[:2]}', f'{kind}: 1s (теория тем же прибором {ref["E"]:.4f})', r['E'], ref['E'], 0.05, rel=True),
                 num(f'g{kind[:2]}', f'{kind}: темп роста', r['growth'], 0.0, 0.05, fmt='{:+.3f}'),
                 num(f's{kind[:2]}', f'{kind}: наклон dE/dm² ({ref["slope"]:.3f})', r['slope'], ref['slope'], 0.2, rel=True, fmt='{:.3f}'),
                 num(f'sp{kind[:2]}', f'{kind}: спиновый сдвиг ({ref["spin"]:+.5f})', r['spin'], ref['spin'], 0.3, rel=True, fmt='{:+.5f}')]
        if kind == 'кристалл':
            pa = at.pauli(); nums += [num('uu', 'Паули: ↑↑ в 1s⊗1s / бозоны (ноль)', pa['uu'], 0.0, 1e-12, fmt='{:.1e}'), num('ud', f'Паули: ↑↓ — частота (2E₁ₛ = {2 * pa["E1"]:.4f})', pa['ud'], 2 * pa['E1'], 0.03, rel=True)]
    Af.AL = 0.45
    return {'numbers': nums, 'series': [], 'notes': ['Гребёнки нет: кристалл ≈ посыпка, разброс по сдвигам фазона ±0.001, роста нет.',
                                                    'Обе дискретные модели одинаково расходятся с теорией (уровень +15…24 %, спин ~30 %): форма ядра и глубина ядра атома не влияют, область — отчасти (R = 9/11/13: 0.369/0.359/0.352). Открыто.']}

@experiment(id='energyatom31', block='Поле, атом, водород', title='Атом 3+1: потенциал как вставка при энергии E',
    what='Лёгкая частица m = 1/τ² (без гребёнки), α = 0.6. Фаза Вильсона на длинных шагах размытого конуса даёт только прямолинейный пролёт; '
         'здесь потенциал — вставка в каждом событии m² → m² + 2EU − U² (точна для стационарного состояния), уровень — неподвижная точка ω(E) = E. '
         'Эталон — непрерывная теория тем же методом и прибором (источник и поле только внутри области).',
    params=[P('R', 'Радиус области', 11.0, 9, 11, 2)],
    presets={'быстро': {'R': 9.0}, 'как в документе': {'R': 11.0}},
    ref='dirac-doc §28 (R = 11: непрерывная 0.3358 / спин +0.0190; посыпка 0.3475 / +0.0132; кристалл 0.3555 / +0.0102)', cost='~8 мин (быстро), ~25 мин (документ)')
def exp_energyatom31(p, region=None):
    from . import atom31f as Af
    Af.AL = 0.6; M = 1 / TAU_G ** 2; R = p['R']; H = 20.0
    Ec = Af.energy_level_cont(M, R, H); Ecd = Af.energy_level_cont(M, R, H, pauli=1.0, E0=Ec); nums = []
    for kind in ('кристалл', 'посыпка'):
        at = Af.Atom(Af.make_world(1.0, H, R, poisson_seed=1 if kind == 'посыпка' else None), 1.0, M, H, R)
        E = Af.energy_level(at); Ed = Af.energy_level(at, pauli=1.0, E0=E)
        nums += [num(f'E{kind[:2]}', f'{kind}: 1s (непрерывная тем же методом {Ec:.4f})', E, Ec, 0.05, rel=True),
                 num(f's{kind[:2]}', f'{kind}: спиновый сдвиг ({Ecd - Ec:+.5f})', Ed - E, Ecd - Ec, 0.4, rel=True, fmt='{:+.5f}')]
    Af.AL = 0.45
    return {'numbers': nums, 'series': [], 'notes': ['Свободный свет и свободная массивная частица совпадают с теорией по временному ряду до 3–6 %; ошибка была в связи с ядром через фазу на длинных шагах.',
                                                    'Уровень здесь — пик спектра в окне ≈ одного периода (смесь уровня и порога), поэтому сравнивается с непрерывной теорией ТЕМ ЖЕ методом; истинный уровень 0.298.']}

@experiment(id='hinvatom31', block='Поле, атом, водород', title='Атом 3+1: один проход и гармоническая инверсия',
    what='Лёгкая частица m = 1/τ², α = 0.6. Уровень — не пиком спектра (в окне один период — смесь уровня и порога), а многоканальной гармонической '
         'инверсией по шаровым слоям. Потенциал — вставкой при энергии E; для сравнения — фазой Вильсона. Эталон — непрерывная теория тем же прибором.',
    params=[P('R', 'Радиус области', 11.0, 9, 11, 2)],
    presets={'быстро': {'R': 9.0}, 'как в документе': {'R': 11.0}},
    ref='dirac-doc §29 (R = 11: кристалл 0.3027 / спин 0.0114; непрерывная с обрезкой 0.3079 / 0.0123, без обрезки 0.2984 / 0.0108; истинный 0.2978; фазой — 0.344)', cost='~6 мин (быстро), ~20 мин (документ)')
def exp_hinvatom31(p, region=None):
    from . import atom31f as Af
    Af.AL = 0.6; M = 1 / TAU_G ** 2; R = p['R']; H = 20.0
    Ct = Af.cont_level_hinv(M, R, H); Cts = Af.cont_level_hinv(M, R, H, pauli=1.0) - Ct; Cu = Af.cont_level_hinv(M, R, H, trunc=False)
    at = Af.Atom(Af.make_world(1.0, H, R), 1.0, M, H, R); e = np.array([1, 0])
    Eph = Af.level_hinv(at, at.respond(at.B(M)) @ e); E = Af.energy_level_hinv(at); Es = Af.energy_level_hinv(at, pauli=1.0, E0=E) - E
    Af.AL = 0.45
    return {'numbers': [num('E', f'кристалл, вставка при E: 1s (непрерывная с обрезкой {Ct:.4f}; без обрезки {Cu:.4f})', E, Ct, 0.03, rel=True),
                        num('S', f'кристалл: спиновый сдвиг (непрерывная {Cts:+.5f})', Es, Cts, 0.25, rel=True, fmt='{:+.5f}'),
                        num('P', f'для сравнения — фазой Вильсона: 1s (неверно на длинных шагах; эталон {Ct:.4f})', Eph)],
            'series': [], 'notes': ['Гармоническая инверсия на непрерывной теории: окно 20 → 0.2992, окно 30 → 0.2971 при истинном 0.2978 (пик спектра давал 0.338).']}

@experiment(id='ordercone31', block='Поле, атом, водород', title='Свет 3+1 из порядка: две стороны конуса',
    what='Вес размытого конуса e^{−ρπτ⁴/24} = e^{−ρV}, V — наименьший причинный ромб, содержащий обе точки. Сравнимая сторона: V — счёт событий '
         'в интервале. Несравнимая: наименьший ромб с вершинами-событиями. Плюс средняя теория одностороннего конуса (только сравнимые пары).',
    params=[P('H', 'Высота ромба-мира', 15.0, 13, 15, 2)],
    presets={'быстро': {'H': 13.0}, 'как в документе': {'H': 15.0}},
    ref='dirac-doc §30 (H = 15: сравнимые n ≈ 1.15·ρV, разброс 0.8; несравнимые n ≈ 2.1·ρV + 2.0, разброс 2.8, вес занижен в 2.6 раза; Im G одностороннего −0.08 / −0.19 при ω = 0.7 / 1)', cost='~10 с')
def exp_ordercone31(p, region=None):
    from . import ordercone as Oc
    H = p['H']; X = Wd.gold31(1.0, 'diamond', H=H).X; X = X[np.argsort(X[:, 0])]
    A = Oc.pair_stats(X, 1.0, np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= H / 2 - 3.5)
    T, S = A[A[:, 0] > 0], A[A[:, 0] < 0]; pt = np.polyfit(T[:, 1], T[:, 2], 1); ps = np.polyfit(S[:, 1], S[:, 2], 1)
    ws = np.exp(-S[:, 2]).mean() / np.exp(-S[:, 1]).mean(); oms = [0.382, 0.7, 1.0]
    g1 = Oc.mean_G(Oc.kernel_S1(), oms); h, _ = Oc.kernel_onesided(); g2 = Oc.mean_G(h, oms)
    return {'numbers': [num('ts', 'сравнимые: наклон n по ρV (счёт = объём)', pt[0], 1.0, 0.2),
                        num('tsd', 'сравнимые: разброс n', float(np.std(T[:, 2] - np.polyval(pt, T[:, 1]))), fmt='{:.2f}'),
                        num('ss', 'несравнимые, наименьший ромб: наклон n по ρV (должно быть 1)', ps[0], 1.0, 0.2),
                        num('sw', 'несравнимые: вес e^{−n} / e^{−ρV} (должно быть 1)', ws, 1.0, 0.2),
                        num('g1', 'S1 (обе стороны): Im G при ω = 1 (0 — нет раскачки)', float(g1[2].imag), 0.0, 0.03),
                        num('g2', 'односторонний (только сравнимые): Im G при ω = 1', float(g2[2].imag), 0.0, 0.03)],
            'series': [], 'notes': ['Сравнимая сторона света читается из порядка (счёт ≈ объём); несравнимая — нет (дискретные вершины ромба «съедают» объём, шум 2–3 события).',
                                    'Односторонний конус (только сравнимые пары, вес меняет знак) в средней теории раскачивается на частотах ~ зерна: обе стороны конуса нужны.',
                                    'Атом в шаре R = 6 с односторонним ядром (координаты и порядок) — неустойчив / шумит (order_dbg.py), S1 — чистая мода.']}

@experiment(id='boxorder31', block='Поле, атом, водород', title='Ящик □ из слоёв прошлого: вывод весов Соркина и проверка на кристалле',
    what='Ящик □ = Σ_k c_k Σ_{слой k}(φ(y) − φ(x)), слой k — прошлые события с k событиями в интервале. Веса — из обнуления моментов по гиперболоидам: '
         '4 слоя дают ровно веса Соркина (1, −9, 16, −8), 5 слоёв точнее. Проверка: сокращаются ли слои на кристалле в каждом событии.',
    params=[P('H', 'Высота ромба-мира', 15.0, 13, 15, 2)],
    presets={'быстро': {'H': 13.0}, 'как в документе': {'H': 15.0}},
    ref='dirac-doc §31 (веса 1, −9.00, 16.01, −8.01; 5 слоёв Im B̂/ω² = −0.010 при ω = 0.382; на кристалле W(x) = 179 ± 342 при окне 4 вместо ≈ 0.5)', cost='~30 с')
def exp_boxorder31(p, region=None):
    from . import box31 as Bx, ordercone as Oc
    P_ = [Bx.Pk_poisson(k) for k in range(5)]; c4 = Bx.design(P_[:4], 4); c5 = Bx.design(P_, 5)
    _, s4, mb4, im4 = Bx.coeffs(4); _, s5, mb5, im5 = Bx.coeffs(5)
    H = p['H']; X = Wd.gold31(1.0, 'diamond', H=H).X; X = X[np.argsort(X[:, 0])]; U, C, Cnt = Oc.causal(X); dt = X[:, 0][None, :] - X[:, 0][:, None]
    L = np.where(C & (Cnt < 5) & (dt <= 4.0), Cnt, -1).astype(int); W = np.array([c5[L[:, x][L[:, x] >= 0]].sum() for x in range(len(X))])
    ok = (np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= H / 2 - 0.5) & (X[:, 0] > -H / 2 + 4.5)
    return {'numbers': [num('w1', '4 слоя: второй вес (Соркин: −9)', c4[1], -9.0, 0.002, rel=True), num('w2', '4 слоя: третий вес (Соркин: 16)', c4[2], 16.0, 0.002, rel=True),
                        num('w3', '4 слоя: четвёртый вес (Соркин: −8)', c4[3], -8.0, 0.002, rel=True),
                        num('i4', 'средняя теория, 4 слоя: Im B̂/ω² при ω = 0.382 (затухание)', im4(0.382) / 0.382 ** 2),
                        num('i5', 'средняя теория, 5 слоёв: Im B̂/ω² при ω = 0.382', im5(0.382) / 0.382 ** 2, 0.0, 0.02),
                        num('wm', 'кристалл: местный член W(x), окно 4 — среднее (должно быть ~ α ≈ 0.5)', float(W[ok].mean()), 0.5, 0.5, fmt='{:.1f}'),
                        num('ws', 'кристалл: разброс W(x) по событиям', float(W[ok].std()), fmt='{:.1f}')],
            'series': [], 'notes': ['Веса Соркина выводятся одним условием: ядро слоёв не должно иметь моментов M0, M1, M2 по τ² (иначе — масса, трение, поправка к □).',
                                    'На кристалле слои распределены не по Пуассону и сильно меняются от события к событию: сокращение не происходит, марш расходится.',
                                    'Симметричный конус с весами из счёта (сравнимые — интервал, несравнимые — наименьший ромб) и обходом по высоте: свободная частица 0.915 против 0.926 по координатам; атом пока расходится (osym.py).']}

@experiment(id='massive31', block='Поле, атом, водород', title='Массивная частица 3+1 без цепочки по массе: только сравнимые пары',
    what='G_m = δ(τ²)/2π − m J1(mτ)/(4πτ): край конуса — один шаг по связям, внутренность — по сравнимым парам с τ из счёта интервала. Масса в весе, а не '
         'повторением безмассового шага. Атом (M = 0.7, α = 0.6, ядро смягчено a = 1) в шаре R, вставка при энергии E, гармоническая инверсия. Сравнение: τ из координат, размытый конус S1, непрерывная теория.',
    params=[P('R', 'Радиус шара', 6.0, 5, 6, 1)],
    presets={'быстро': {'R': 5.0}, 'как в документе': {'R': 6.0}},
    ref='dirac-doc §32 (R = 6: по счёту 0.6415 / спин +0.0015; по координатам 0.6177 / +0.0018; S1 0.6527 / +0.0063; непрерывная 0.6240 / +0.0112)', cost='~3 мин, ~3 ГБ памяти')
def exp_massive31(p, region=None):
    from . import atom31f as Af, massive31 as Ms
    Af.AL = 0.6; Af.A = 1.0; M = 0.7; R = p['R']; H = 14.0
    try:
        ref = Af.cont_level_hinv(M, R, H); refs = Af.cont_level_hinv(M, R, H, pauli=1.0) - ref; X = Af.make_world(1.0, H, R)
        Eo, So = Ms.level_and_spin(X, 1.0, M, H, R, 'order'); Ec, Sc = Ms.level_and_spin(X, 1.0, M, H, R, 'coord', spin=False); E1, S1 = Ms.level_and_spin(X, 1.0, M, H, R, 's1')
    finally:
        Af.AL = 0.45; Af.A = 0.5
    return {'numbers': [num('Eo', f'по счёту (только порядок): 1s (непрерывная {ref:.4f})', Eo, ref, 0.03, rel=True),
                        num('Ec', 'то же, τ из координат: 1s', Ec, ref, 0.03, rel=True),
                        num('E1', 'размытый конус S1 (координаты): 1s', E1, ref, 0.03, rel=True),
                        num('So', f'по счёту: спиновый сдвиг (непрерывная {refs:+.5f})', So, refs, 0.25, rel=True, fmt='{:+.5f}'),
                        num('S1', 'S1: спиновый сдвиг (для сравнения)', S1, fmt='{:+.5f}')],
            'series': [], 'notes': ['Масса — в весе (Бессель от τ из счёта), а не повторением безмассового шага: разгонять нечему; несравнимые пары не нужны.',
                                    'Уровень лучше, чем у S1; спин-орбита — нет: короткие расстояния у ядра идут через край конуса (связи), а связи на масштабе зерна грубы.',
                                    'Плотные матрицы: мир до ~1.5·10⁴ событий. Для атома m = 1/τ² (R = 11, 10⁵ событий) нужен дешёвый счёт интервалов.']}

@experiment(id='rules31', block='Поле, атом, водород', title='Единые правила 1–5 в 3+1 одним кодом (большой мир)',
    what='Свет — шаг по связям; частица — связи + Бессель по сравнимым парам; остановка — вставка при энергии E; спин — σ·∇U; поле ядра — счёт событий '
         'источника по связям. Мир ~10⁵ событий, лёгкий атом m = 1/τ², α = 0.6, a = 0.5. Эталон — непрерывная теория тем же прибором.',
    params=[P('R', 'Радиус области', 11.0, 9, 11, 2), P('rho', 'Плотность ρ', 1.0, 1, 2, 1)],
    presets={'быстро': {'R': 9.0, 'rho': 1.0}, 'как в документе': {'R': 11.0, 'rho': 1.0}, 'плотность 2 (~40 мин)': {'R': 11.0, 'rho': 2.0}},
    ref='dirac-doc §33–34 (ρ = 2: свободно 0.471, 1s +4.4 %; R = 11, ρ = 1: свободно 0.455 против 0.466; 1s 0.3336 против 0.3079 — +8 %; спин +0.0053 против +0.0123; поле из связей вдали 1.10, у ядра 0.30)', cost='~5 мин')
def exp_rules31(p, region=None):
    from . import atom31f as Af, rules31 as Ru, hinv as Hv
    Af.AL = 0.6; Af.A = 0.5; M = 1 / TAU_G ** 2; R = p['R']; H = 20.0; rho = p.get('rho', 1.0)
    try:
        ref = Af.cont_level_hinv(M, R, H); refs = Af.cont_level_hinv(M, R, H, pauli=1.0) - ref
        W = Ru.World(Af.make_world(rho, H, R), rho, M, H, R); N = len(W.X); rr = np.linalg.norm(W.X[:, 1:], axis=1); Un = -Af.AL / np.sqrt(rr ** 2 + Af.A ** 2)
        Y, _ = Af.shell_channels(W.at, W.run(np.zeros(N))); o, g, w = Hv.pencil(Y, 0.5, 8); k = (o > 0.2) & (o < 1.0) & (np.abs(g) < 0.1); fr = o[np.nonzero(k)[0][0]] if k.any() else np.nan
        W.order_setup(Af.AL); E = W.level_order(); Es = W.level_order(pauli=1.0, E0=E) - E; Ef = W.level(Un)   # канон — из порядка; формула — для сравнения
        gq = 3 * Af.A ** 2 / (4 * math.pi) * (rr ** 2 + Af.A ** 2) ** -2.5; t = W.X[:, 0]; gq /= gq[(t > 2) & (t < H - 2)].sum() / (rho * (H - 4))
        UL = W.field_links(gq, Af.AL); far = (t > 8) & (rr > 2) & (rr < R - 1); near = (t > 8) & (rr < 1)
    finally:
        Af.AL = 0.45; Af.A = 0.5
    return {'numbers': [num('f', 'свободная частица: частота (непрерывная в шаре 0.466)', fr, 0.466, 0.03, rel=True),
                        num('E', f'атом из порядка (ядро — события у оси, поле по связям, пинок по начальному срезу): 1s (непрерывная {ref:.4f})', E, ref, 0.03, rel=True),
                        num('Ef', 'для сравнения — поле ядра формулой, гладкий пинок', Ef, ref, 0.03, rel=True),
                        num('S', f'спиновый сдвиг (непрерывная {refs:+.5f})', Es, refs, 0.25, rel=True, fmt='{:+.5f}'),
                        num('Uf', 'правило 5: поле из связей / Кулон вдали (r > 2)', float(np.mean(UL[far] / Un[far])), 1.0, 0.1),
                        num('Un', 'правило 5: поле из связей / Кулон у ядра (r < 1)', float(np.mean(UL[near] / Un[near])), 1.0, 0.1)],
            'series': [], 'notes': ['Связи ищутся точно по порядку; τ внутренних пар пока из объёма (поштучный счёт для 10⁵ событий дорог).',
                                    'Заряд ядра нормирован счётом событий источника: у кристалла есть события точно на оси.',
                                    'У кристалла недобор связей на коротких промежутках: поле у ядра и связь атома слабее (открыто).']}

@experiment(id='atomorder31', block='Поле, атом, водород', title='Атом 3+1 из порядка: ядро, пинок, часы, связь без E',
    what='Шаги плана «атом из порядка» на мире 10⁵ событий (m = 1/τ², α = 0.6): Ф1 — ядро = события на оси (цепочка), заряд — их число, поле — счёт по связям; '
         'Ф2 — пинок по минимальным событиям (начальный срез); Ф3 — часы ядра из счёта интервалов; Ф6 — связь без энергии E (∂t по прошлым соседям). Эталон — непрерывная теория с полем шара.',
    params=[P('R', 'Радиус области', 11.0, 11, 11, 1)],
    presets={'как в документе': {'R': 11.0}},
    ref='dirac-doc §36 (поле шара формулой +10.1 %; Ф1 поле из связей +8.4 %; Ф1+Ф2 +7.3 %; Ф6 без E 0.364 против 0.325 при E; часы из счёта = истинное время до 3 %)', cost='~7 мин')
def exp_atomorder31(p, region=None):
    from . import atom31f as Af, rules31 as Ru, hinv as Hv
    Af.AL = 0.6; M = 1 / TAU_G ** 2; R = p['R']; H = 20.0; ref = 0.3026
    try:
        X = Af.make_world(1.0, H, R); W = Ru.World(X, 1.0, M, H, R); N = len(W.X); rr = np.linalg.norm(W.X[:, 1:], axis=1); t = W.X[:, 0]
        g, nuc = Ru.nucleus(W.X, 1.0); UL = W.field_links(g, Af.AL); Ub = np.where(rr < 1, -Af.AL * (3 - rr * rr) / 2, -Af.AL / np.maximum(rr, 1e-9))
        lev = lambda phi: Af.level_hinv(W.at, phi) if np.all(np.isfinite(phi)) else np.nan
        E0 = Af._fixed_point(lambda E: lev(W.run(-(2 * E * Ub - Ub * Ub))), 0.85 * M, tol=3e-4)
        E1 = Af._fixed_point(lambda E: lev(W.run(-(2 * E * UL - UL * UL))), 0.85 * M, tol=3e-4)
        f = np.zeros((N, 2), complex); f[np.diff(W.ptr) == 0, 0] = 1.0
        E2 = Af._fixed_point(lambda E: lev(W.run(-(2 * E * UL - UL * UL), f=f)), 0.85 * M, tol=3e-4)
        phi = Ru.run_dyn(W, UL, f=f[:, 0]); Y, dtb = Af.shell_channels(W.at, phi); om, ga, w = Hv.pencil(Y, dtb, 10)
        k = (np.abs(om) > 0.05) & (np.abs(om) < M) & (np.abs(ga) < 0.15); E6 = abs(om[np.nonzero(k)[0][0]]) if k.any() else np.nan
        far = (t > 8) & (rr > 2) & (rr < R - 1); fr = float(np.mean(UL[far] / Ub[far])); nn = (t > 8) & (rr < 1)
    finally:
        Af.AL = 0.45
    return {'numbers': [num('E0', f'база: поле шара формулой, пинок профилем — 1s (непрерывная {ref})', E0, ref, 0.03, rel=True),
                        num('E1', 'Ф1: поле ядра из связей (ядро — цепочка на оси)', E1, ref, 0.03, rel=True),
                        num('E2', 'Ф1+Ф2: + пинок по минимальным событиям', E2, ref, 0.03, rel=True),
                        num('E6', 'Ф6: связь без E (сравнить с Ф1+Ф2)', E6, E2, 0.03, rel=True),
                        num('Uf', 'поле из связей / поле шара вдали (r > 2)', fr, 1.0, 0.05),
                        num('Un', 'поле из связей / поле шара у ядра (r < 1)', float(np.mean(UL[nn] / Ub[nn])), 1.0, 0.1)],
            'series': [], 'notes': ['Ядро кристалла на оси — цепочка из 27 событий: мировая линия частицы сама собой.',
                                    'Шаги Ф1 и Ф2 точность не ухудшают (ошибка — зерно, падает с плотностью); Ф6 даёт связанное состояние, но слабее на 10–17 %: производная по времени на зерне.',
                                    'Часы ядра из счёта интервалов совпадают с истинным временем на том же ряду до 3 % (atom_order3, отдельный прогон).']}

@experiment(id='chaingeom31', block='Поле, атом, водород', title='Углы живут внутри цепочек: излом и поворот спина из счёта',
    what='У цепочки все вершины сравнимы, поэтому её форма читается счётом интервалов: излом (быстрота между шагами — лоренцев треугольник) и поворот '
         'Вигнера при обходе (площадь треугольника скоростей, по нему идёт прецессия Томаса). Несравнимые пары не нужны. Сверка с координатами.',
    params=[P('H', 'Высота ромба-мира', 17.0, 15, 17, 2)],
    presets={'быстро': {'H': 15.0}, 'как в документе': {'H': 17.0}},
    ref='dirac-doc §37 (H = 17: излом — корреляция 0.98–0.995, ошибка ±0.05–0.14; поворот Вигнера — 0.973, ±0.033 рад)', cost='~1 мин')
def exp_chaingeom31(p, region=None):
    import importlib.util, sys as _s, io, contextlib
    spec = importlib.util.spec_from_file_location('cg', _S('chain_geometry.py')); m = importlib.util.module_from_spec(spec)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): spec.loader.exec_module(m)
    R_ = m.R_; c_w = float(np.corrcoef(R_[:, 0], R_[:, 1])[0, 1]); e_w = float((R_[:, 1] - R_[:, 0]).std())
    return {'numbers': [num('cw', 'поворот Вигнера из счёта: корреляция с истинным', c_w, 1.0, 0.05), num('ew', 'поворот Вигнера: разброс ошибки, рад', e_w, fmt='{:.3f}')],
            'series': [], 'notes': buf.getvalue().strip().splitlines()}

@experiment(id='observers31', block='Поле, атом, водород', title='Наблюдатели-цепочки: GPS, прибор и спин из порядка',
    what='Семь цепочек-наблюдателей (ядро и шесть стоянок) на длинном мире; часы каждой — счёт интервалов коротких отрезков, расстояния между стоянками — '
         'тоже радаром. Положение события — пересечение радарных сфер (GPS, как в gps-doc). Атом живёт в под-мире «одновременность по часам ядра». '
         'Ф3: уровень читает радарный прибор (слои по радарному расстоянию, отсчёт — сумма φ по событиям). Ф7: член Паули с r̂ из GPS и |∇U| — наклон поля из связей '
         'по радарному расстоянию. Сверка: координатный прибор и координатные r̂, ∇U.',
    params=[P('R', 'Радиус области', 11.0, 11, 11, 1)],
    presets={'как в документе': {'R': 11.0}},
    ref='dirac-doc §39 (cos(r̂_GPS, r̂) = 0.996; спин с r̂ из GPS = координатному до 10 %; радарный прибор = координатному в пределах ±4 %, непрерывная 0.308)', cost='~12 мин')
def exp_observers31(p, region=None):
    from . import atom31f as Af, rules31 as Ru
    Af.AL = 0.6; Af.A = 0.5; M = 1 / TAU_G ** 2; R = p['R']
    SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)
    try:
        W, obs = Ru.observed_world(M, Af.AL, R); X = W.X; rr = np.linalg.norm(X[:, 1:], axis=1); ok = obs['ok']; m8 = ok & (rr > 1.5) & (rr < 8)
        Rm = Ru.procrustes_check(obs['P'][m8], X[m8, 1:]); rh = obs['P'] / np.maximum(np.linalg.norm(obs['P'], axis=1), 1e-9)[:, None]
        cs = float(np.median(((rh @ Rm) * X[:, 1:]).sum(1)[m8] / rr[m8]))
        U = W.U_order; D = obs['D']; g = np.isfinite(D); e = np.linspace(0, 10, 41); c = (e[1:] + e[:-1]) / 2
        prof = np.array([U[g & (D >= e[i]) & (D < e[i + 1])].mean() if (g & (D >= e[i]) & (D < e[i + 1])).sum() > 20 else np.nan for i in range(40)])
        q = np.isfinite(prof); dp = np.gradient(np.interp(c, c[q], prof[q]), c); dp = np.convolve(np.r_[dp[0], dp, dp[-1]], np.ones(3) / 3, 'valid')
        dU_o = np.where(g, np.interp(np.nan_to_num(D), c, np.maximum(dp, 0)), 0.0)
        lev_c = lambda phi: Af.level_hinv(W.at, phi); lev_r = lambda phi: Ru.level_radar(W, phi, obs)
        E_c = Af._fixed_point(lambda E: lev_c(W.run(-(2 * E * U - U * U), f=W.f_order)), 0.85 * M, tol=3e-4)
        E_r = Af._fixed_point(lambda E: lev_r(W.run(-(2 * E * U - U * U), f=W.f_order)), E_c, tol=3e-4)
        S_c = W.level_order(pauli=1.0, E0=E_c) - E_c
        W.at.sr = (rh @ Rm)[:, 0, None, None] * SX + (rh @ Rm)[:, 1, None, None] * SY + (rh @ Rm)[:, 2, None, None] * SZ
        W.at.sr = W.at.sr * ok[:, None, None]
        S_g = W.level_order(pauli=1.0, E0=E_c) - E_c
        S_o = W.level_order(pauli=1.0, E0=E_c, dU=dU_o) - E_c
    finally:
        Af.AL = 0.45
    return {'numbers': [num('cs', 'направление к ядру: cos(r̂ из GPS, истинное) — медиана', cs, 1.0, 0.02),
                        num('Ec', '1s, координатный прибор (слои по r)', E_c, 0.3079, 0.08, rel=True),
                        num('Er', '1s, Ф3: радарный прибор из порядка', E_r, 0.3079, 0.08, rel=True),
                        num('Sc', 'спин: r̂ и ∇U по координатам', S_c, fmt='{:+.5f}'),
                        num('Sg', 'Ф7: спин, r̂ из GPS (тот же |∇U|) — направление из порядка', S_g, S_c, 0.15, rel=True),
                        num('So', 'спин, r̂ из GPS и |∇U| — наклон поля по радару (☐: наклон у ядра искажён)', S_o, fmt='{:+.5f}')],
            'series': [], 'notes': ['Направление «в точке» читается не полем (дробовой шум), а наблюдателями: радар по цепочкам. Стоянки цепей — тоже радаром; выбор осей — калибровка.',
                                    'Направление из порядка ✓: при одном и том же |∇U| спин с r̂ из GPS = координатному до 10 %. |∇U| из порядка ☐: профиль по грубому радару искажает наклон у ядра (r < 2); '
                                    'спин с наклоном поля связей по истинному r +0.0100 (непр. +0.0123), по радару +0.0065, с формулой +0.0038 — Паули на кристалле решает |∇U| у ядра.',
                                    'Масштаб: часы цепей идут верно до ~5 %; GPS-ошибка положения ~0.7ℓ (тик ядра 0.79).']}

@experiment(id='algebra31', block='Поле, атом, водород', title='Алгебра порядка: свет в квадрате = счёт, дефект у вершины',
    what='В инцидентной алгебре порядка (функции на парах, умножение — сумма по промежуточным событиям) свет 3+1 обязан быть «корнем из счёта»: '
         'первый порядок массы через связи c²/ρ·N2 (N2 — число путей из двух связей) должен равняться внутреннему весу канона m²/8π, т.е. N2 = 3π на любой '
         'сравнимой паре. Замер N2 по числу событий в интервале n; затем рост локального правила (связи + остановки) без и с поправкой счётом путей.',
    params=[P('rho', 'Плотность ρ', 1.0, 1, 2, 1)],
    presets={'быстро': {'rho': 1.0}, 'как в документе': {'rho': 1.0}},
    ref='algebra-doc (N2/3π: n 1–3 — 0.16, 3–10 — 0.43, 10–30 — 0.73–0.80, 100–300 — 0.97–1.07, одинаково при ρ = 1 и 2; рост +0.26 → +0.07 с поправкой)', cost='~2 мин')
def exp_algebra31(p, region=None):
    from . import algebra as Al
    R_ = Al.light_squared(p['rho']); n, n2 = R_[:, 0], R_[:, 1]; ratio = lambda lo, hi: float(n2[(n >= lo) & (n < hi)].mean() / (3 * math.pi))
    gA, gB, N = Al.defect_growth(p['rho'])
    return {'numbers': [num('d13', 'N2/3π при n ∈ [1, 3) (у вершины)', ratio(1, 3), fmt='{:.2f}'), num('d310', 'N2/3π при n ∈ [3, 10)', ratio(3, 10), fmt='{:.2f}'),
                        num('d1030', 'N2/3π при n ∈ [10, 30)', ratio(10, 30), fmt='{:.2f}'), num('dfar', 'N2/3π при n ∈ [100, 300) (глубоко — свет в квадрате = счёт)', ratio(100, 300), 1.0, 0.1),
                        num('gA', 'рост локального правила (связи + остановки), m = 1', gA, fmt='{:+.3f}'), num('gB', 'рост с поправкой счётом путей (n ≤ 30)', gB, fmt='{:+.3f}')],
            'series': [], 'notes': ['Глубоко свет в квадрате даёт счёт (3π); у вершины не может: в интервале с n событиями не больше n промежуточных — это «пустая вершина» (§34) и δ′ (§23).',
                                    'Поправка из самого порядка (число путей) убирает большую часть разгона; поправка «безмассового света» — нет (условие на n ≤ 3 недостижимо).']}

@experiment(id='domain31', block='Поле, атом, водород', title='Улетевший свет держать не нужно: атом на меньшем мире',
    what='Порядок запаздывающий: события вне прошлого области чтения на атом не влияют, а ушедшая волна назад не приходит. Тот же канон атома на мирах '
         'R = 11, 9, 7.5 при одном приборе (слои до r = 7).',
    params=[P('R', 'Радиус малого мира', 7.5, 7.5, 9, 1.5)],
    presets={'как в документе': {'R': 7.5}},
    ref='algebra-doc (R = 11: 0.3296; 9: 0.3292; 7.5: 0.3281 — событий 114 тыс. → 38 тыс.)', cost='~6 мин')
def exp_domain31(p, region=None):
    from . import algebra as Al, atom31f as Af
    Af.AL = 0.6; M = 1 / TAU_G ** 2
    try:
        E11, N11 = Al.domain_level(11.0, M); Es, Ns = Al.domain_level(p['R'], M)
    finally:
        Af.AL = 0.45
    return {'numbers': [num('E11', '1s, мир R = 11', E11, 0.3079, 0.08, rel=True), num('Es', f'1s, мир R = {p["R"]}', Es, E11, 0.01, rel=True),
                        num('frac', 'доля событий малого мира', Ns / N11, fmt='{:.2f}')], 'series': [],
            'notes': ['Атом держит только своё прошлое: мир можно резать по области чтения — втрое меньше событий, сумма по парам в ~9 раз дешевле.']}

@experiment(id='localrule31', block='Поле, атом, водород', title='Точное локальное правило массы 3+1: устойчиво, но масса в глубоком хвосте',
    what='Канон G и локальное правило (пропагатор K + остановки −m²/ρ) связаны точно: K = G(I + bG)⁻¹. Поправка ΔK = K − cL, усреднённая по числу событий '
         'в интервале n ≤ 30, даёт порядково-локальное правило «связи + f(n) + остановки». Сравнение частоты свободной моды (масса) и роста: канон, '
         'локальное, чистый Джонстон.',
    params=[P('m', 'Масса', 1.0, 0.382, 1.0, 0.618)],
    presets={'как в документе': {'m': 1.0}},
    ref='algebra-doc §4.1 (m = 1: частота канон 1.171, локальное 1.654, Джонстон 1.167; рост −0.16 / −0.05 / +0.26)', cost='~1 мин')
def exp_localrule31(p, region=None):
    from . import algebra as Al
    out, fn = Al.exact_local(m=p['m'])
    return {'numbers': [num('fC', 'частота свободной моды, канон', out['канон'][0], fmt='{:.3f}'),
                        num('fL', 'частота, локальное правило f(n) (n ≤ 30)', out['локальное'][0], out['канон'][0], 0.1, rel=True),
                        num('gL', 'рост, локальное правило', out['локальное'][1], fmt='{:+.3f}'), num('gJ', 'рост, Джонстон (связи + остановки)', out['джонстон'][1], fmt='{:+.3f}')],
            'series': [], 'notes': ['Таблица f(n)/c: ' + ' '.join(f'{k}:{fn[k]:+.3f}' for k in (0, 1, 2, 3, 5, 8, 12, 20, 30)),
                                    'Устойчивость достижима локально (у вершины), масса — нет: её держит глубокий хвост поправки (мал на паре, но пар много). ✗ ожидаем на частоте.']}

@experiment(id='density31', block='Поле, атом, водород', title='Атом из порядка на малой области: ρ = 1 и 2',
    what='Канон с наблюдателями (observed_world) на мире R = 7.5 (только прошлое области чтения) при плотности 1 и 2: уровень 1s координатным и радарным '
         'прибором, направление к ядру по GPS.',
    params=[P('rho', 'Плотность ρ', 2.0, 1, 2, 1)],
    presets={'как в документе': {'rho': 2.0}},
    ref='dirac-doc §41 (ρ = 1: 1s 0.3227 коорд. / 0.3377 радар; ρ = 2: 0.3007 / 0.3392; непрерывная 0.3079; GPS cos 0.995–0.996)', cost='~4 мин')
def exp_density31(p, region=None):
    from . import atom31f as Af, rules31 as Ru
    Af.AL = 0.6; Af.A = 0.5; M = 1 / TAU_G ** 2
    try:
        W, obs = Ru.observed_world(M, 0.6, 7.5, rho=p['rho']); U = W.U_order
        lev = lambda phi: Af.level_hinv(W.at, phi) if np.all(np.isfinite(phi)) else np.nan
        E_c = Af._fixed_point(lambda E: lev(W.run(-(2 * E * U - U * U), f=W.f_order)), 0.85 * M, tol=1e-4, it=8)
        E_r = Af._fixed_point(lambda E: Ru.level_radar(W, W.run(-(2 * E * U - U * U), f=W.f_order), obs), E_c, tol=1e-4, it=8)
    finally:
        Af.AL = 0.45
    return {'numbers': [num('Ec', '1s, координатный прибор', E_c, 0.3079, 0.05, rel=True), num('Er', '1s, радарный прибор', E_r, 0.3079, 0.05, rel=True),
                        num('N', 'событий', float(len(W.X)), fmt='{:.0f}')], 'series': [],
            'notes': ['Радарный прибор на малой области смещён вверх (~+10 %): радарные слои у края области обрезаны — прибору нужен запас мира.']}

@experiment(id='phase31', block='Поле, атом, водород', title='Атом 3+1 без энергии E: поле — фаза на каждом шаге',
    what='Развилка 3+1 (algebra-doc §7): как в 1+1, поле ядра входит фазой e^{−iŪΔT} на каждом шаге канона (связи и внутренность), ΔT — по часам ядра; '
         'вставки при энергии E нет, частица сама находит частоту (ветвь ω < 0; ветвь ω > 0 — античастица, её поле отталкивает). Ядро существует до пинка. '
         'Сравнение с каноном + E и непрерывной теорией тем же прибором; поле — гладкая формула и счёт по связям.',
    params=[P('M', 'Масса', 0.618, 0.382, 1.0, 0.618)],
    presets={'как в документе': {'M': 0.618}},
    ref='dirac-doc §42 (M = 0.618, гладкое поле: без E 0.5102, канон+E 0.5019, непр. 0.5076; поле по связям — без E мода не читается; M = 0.382 — тоже)', cost='~3 мин')
def exp_phase31(p, region=None):
    from . import algebra as Al, atom31f as Af
    try:
        Ec, EA, Ep, _ = Al.phase_vs_E(p['M'], 'formula'); _, EAl, Epl, _ = Al.phase_vs_E(p['M'], 'links')
    finally:
        Af.AL = 0.45
    return {'numbers': [num('Ec', '1s, непрерывная теория (тот же прибор)', Ec, fmt='{:.4f}'), num('EA', '1s, канон + вставка E (гладкое поле)', EA, Ec, 0.05, rel=True),
                        num('Ep', '1s БЕЗ E — фаза на шагах (гладкое поле)', Ep, Ec, 0.05, rel=True),
                        num('EAl', '1s, канон + E (поле по связям)', EAl, Ec, 0.08, rel=True), num('Epl', '1s БЕЗ E (поле по связям) — не читается: дробовой шум поля × длинные шаги', Epl if np.isfinite(Epl) else -1.0, fmt='{:.4f}')],
            'series': [], 'notes': ['Энергия не нужна как вход: частица находит частоту сама, а античастица появляется на другой ветви и отталкивается.',
                                    'Ломается там, где шаги длинные: лёгкий атом (M = 0.382) и поле с дробовым шумом (по связям) — сила и гладкость нужны на коротких шагах.']}

@experiment(id='spinflip31', block='Поле, атом, водород', title='Спин из порядка первым порядком: поле «спин вниз»',
    what='Член Паули рождает из пинка «спин вверх» компоненту «вниз» — это первый порядок, без неподвижной точки и без чтения частот (сдвиг уровня — второй порядок '
         'и зависит от прибора). Сравниваем поле «вниз» с эталоном (r̂ по координатам, наклон самого поля связей по истинному r): r̂ из GPS по цепям-наблюдателям '
         'и наклон по радару ядра — целиком из порядка.',
    params=[P('rho', 'Плотность ρ', 2.0, 1, 2, 1)],
    presets={'как в документе': {'rho': 2.0}},
    ref='dirac-doc §43 (ρ = 1 / 2: из порядка совпадение 0.938 / 0.978, нормы 0.834 / 1.063; r̂ из GPS 0.977 / 0.989)', cost='~4 мин')
def exp_spinflip31(p, region=None):
    from . import algebra as Al
    o = Al.spin_flip(p['rho'])
    return {'numbers': [num('og', 'r̂ из GPS (наклон истинный): совпадение поля «вниз»', o['gps_true'][0], 1.0, 0.05),
                        num('oo', 'целиком из порядка (r̂ — GPS, наклон — радар): совпадение', o['order'][0], 1.0, 0.05),
                        num('no', 'целиком из порядка: отношение норм', o['order'][1], 1.0, 0.1),
                        num('of', 'для сравнения: |∇U| формулой — совпадение', o['formula'][0], fmt='{:.3f}')], 'series': [],
            'notes': ['Спин надо мерить первым порядком (спин-флип), а не сдвигом уровня: сдвиг — второй порядок и ловит смесь мод прибора.',
                      'С плотностью спин из порядка сходится к эталону (ρ = 1 → 2: 0.938 → 0.978).']}

@experiment(id='cornerspin31', block='Поле, атом, водород', title='Спин как ориентация уголка в 3+1 — не заменяет Паули',
    what='Попытка перенести механизм 1+1 (спин — какой луч первым): шаг y → x несёт матрицу exp(−iσ·d), d — «диполь» фаз поля по уголкам z (y ⋖ z ⋖ x). '
         'Сравнение поля «спин вниз» с вставкой Паули iσ·∇U в событиях (малый плотный мир, без E).',
    params=[P('M', 'Масса', 0.618, 0.618, 1.0, 0.382)],
    presets={'как в документе': {'M': 0.618}},
    ref='dirac-doc §43 (совпадение поля «вниз» с Паули 0.21 / 0.34 при M = 0.618 / 1, нормы 0.47–0.49 — механизм не тот)', cost='~2 мин')
def exp_cornerspin31(p, region=None):
    import subprocess, sys as _s, re
    out = subprocess.run([_s.executable, _S('corner_flip.py'), str(p['M'])], capture_output=True, text=True, cwd=_WORK).stdout
    m = re.findall(r'совпадение\| ([0-9.]+), фаза [-+0-9.]+ рад, отношение норм ([0-9.]+)', out)
    ov, nr = (float(m[0][0]), float(m[0][1])) if m else (np.nan, np.nan)
    return {'numbers': [num('ov', 'совпадение поля «вниз»: уголки против Паули', ov, 1.0, 0.1), num('nr', 'отношение норм', nr, fmt='{:.3f}')], 'series': [],
            'notes': ['В 1+1 напряжённость поля — одно число (одна плоскость), и спин — знак уголка. В 3+1 напряжённость — бивектор (6 чисел), спин связан с ней через σ^{μν}: '
                      'нужна рамка наблюдателя. Вставка Паули в событиях — прямой аналог −iU′ из 1+1; уголки её не заменяют.']}

@experiment(id='moving31', block='Поле, атом, водород', title='Ф8, первый шаг: атом с движущимся ядром по часам ядра',
    what='Энергия — частота по часам наблюдателя. Ядро движется (заданный путь, v = 0.447 — «золотой» буст); поле — фаза на шагах по часам ядра (A = U′u, без E). '
         'Уровень по часам и радару движущейся цепочки ядра обязан совпасть с уровнем при покое, а по лабораторному времени — уменьшиться в γ раз.',
    params=[P('v', 'Скорость ядра', 0.447, 0.0, 0.447, 0.25)],
    presets={'как в документе': {'v': 0.447}},
    ref='dirac-doc §44 (по часам ядра: покой 0.5217, v = 0.25 — 0.5064, v = 0.447 — 0.5260; по лаб. времени 0.538 → 0.491, отношение 0.913 при 1/γ = 0.894)', cost='~3 мин')
def exp_moving31(p, region=None):
    from . import algebra as Al
    E0, L0, _ = Al.moving_nucleus(0.0); Ev, Lv, g = Al.moving_nucleus(p['v'])
    return {'numbers': [num('E0', 'покой: уровень по часам ядра', E0, fmt='{:.4f}'), num('Ev', 'движется: уровень по часам ядра (радар)', Ev, E0, 0.04, rel=True),
                        num('lab', 'по лабораторному времени: отношение движется / покой', Lv / L0, 1 / g, 0.04, rel=True)], 'series': [],
            'notes': ['Радарный прибор едет с ядром сам: слои по радарному расстоянию, отсчёты по часам цепочки. Энергия относительна наблюдателю, как и должно быть.',
                      'Ядро — заданный путь, не частица со своей амплитудой (это следующий шаг Ф8).']}

@experiment(id='twobody31', block='Поле, атом, водород', title='Ф8: две частицы на порядке P×P — обмен светом по связям, приведённая масса',
    what='Ядро — частица со своей амплитудой. Две частицы на парах событий: свободно — G1⊗G2 (свёртка без перебора N⁴: строка ψ(x1,·) = Σ G1(x1,y1)·V(y1,·), '
         'V = S·G2ᵀ — ~N³/2 в BLAS); взаимодействие — обмен светом по связям между событиями двух частиц (модель Вика–Каткоски), K = 16π·m1·m2·α·½c/ρ² на связанных парах. '
         'Проверка: энергия связи пары против одной частицы приведённой массы μ в поле ядра-цепочки по связям, тем же прибором, на том же малом мире.',
    params=[P('m', 'Масса каждой частицы', 1.0, 1.0, 1.0, 1.0)],
    presets={'как в документе': {'m': 1.0}},
    ref='dirac-doc §45 (m1 = m2 = 1: B пары 0.1740, одна частица μ = 0.5 — 0.1776, отношение 0.98; 1.0 + 1.3: 1.19 — чтение на грани)', cost='~7 мин')
def exp_twobody31(p, region=None):
    import subprocess, sys as _s, re, os
    env = dict(os.environ, ALPHA='0.6', DTB='0.5'); spec = f"{p['m']}:{p['m']}"
    out = subprocess.run([_s.executable, _S('two_body_wc.py'), spec], capture_output=True, text=True, cwd=_WORK, env=env).stdout
    m = re.search(r'одна частица μ: B = ([0-9.nan]+).*?пара: B = ([0-9.nan]+)', out)
    Bs, Bp = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    return {'numbers': [num('Bs', 'энергия связи одной частицы приведённой массы', Bs, fmt='{:.4f}'), num('Bp', 'энергия связи пары (две частицы, обмен светом по связям)', Bp, Bs, 0.1, rel=True)],
            'series': [], 'notes': ['Мгновенная вставка на одновременных парах (нерелятивистская, с множителем i) разгоняется — смешивает ветви (+,+) и (+,−); обмен по связям вещественен и устойчив.',
                                    'Неравные массы на мире ρ = 1 читаются плохо (тяжёлая — зерно, лёгкая — мир мал): нужен мир плотнее/больше и экономное хранение.']}

@experiment(id='abcorner11', block='Поле, атом, водород', title='Эффект Ааронова — Бома на световом уголке 1+1',
    what='Пара событий (y, x) в 1+1 соединяется путями из двух связей — уголками ромба (у левого и правого края; в среднем 2.1 уголка на пару). Поле — только на '
         'отрезке линии внутри ромба (по ногам не проходит); правые пути получают фазу Φ = поток поля сквозь ромб. Пропускание пары |A(Φ)|²/|A(0)|² = cos²(Φ/2): '
         'при Φ = π пути гасят друг друга (как в опыте Оксфорда, Nature Physics).',
    params=[P('L', 'Размер ромба-мира', 10.0, 10, 10, 1)],
    presets={'как в документе': {'L': 10.0}},
    ref='dirac-doc §46 (Φ = 0, π/2, π, 3π/2, 2π: 1.000 / 0.511 / 0.010 / 0.483 / 0.994; у симметричных пар при π — 0.001)', cost='~1 мин')
def exp_abcorner11(p, region=None):
    import subprocess, sys as _s, re
    out = subprocess.run([_s.executable, _S('ab_corner.py')], capture_output=True, text=True, cwd=_WORK).stdout
    v = [float(x) for x in re.findall(r'среднее ([0-9.]+)', out)]
    v += [np.nan] * (5 - len(v))
    return {'numbers': [num('t0', 'Φ = 0', v[0], 1.0, 0.02), num('t1', 'Φ = π/2 (ожидание 0.5)', v[1], 0.5, 0.1), num('t2', 'Φ = π (ожидание 0)', v[2], fmt='{:.3f}'),
                        num('t4', 'Φ = 2π (ожидание 1)', v[4], 1.0, 0.02)], 'series': [],
            'notes': ['В 1+1 световой уголок и есть двухпутевой интерферометр: разность фаз двух уголков = поток поля сквозь ромб пары (dirac-doc §12.2).']}

@experiment(id='helium31', block='Фермионы и атомы', title='«Гелий» 3+1 по канону 1+1: два электрона, ядро-цепочка, отталкивание светом по связям',
    what='Тот же двигатель пары, что в 1+1 (dirac-doc §15–17): каждый электрон в поле ядра — канон (вставка при собственной энергии E, точное «одевание» '
         'G^U = (I − GB)⁻¹G); пара — G^U⊗G^U свёрткой; вершина — правило 5 между электронами (обмен светом по связям) с зарядом через «энергию минус потенциал»; '
         'прибор — проекция на орбиталь, измеренную на кристалле. Сверка сдвига от отталкивания с первым порядком J по тому же правилу 5 (поле облака 1s по связям).',
    params=[P('ae', 'α_e (заряд ядра Z = 2)', 0.4, 0.4, 0.4, 0.1)],
    presets={'как в документе': {'ae': 0.4}},
    ref='dirac-doc §47; ↺ §48: «0.69» отозвано как измерение — разброс приборов больше эффекта, калибровочный тест мира не пройден', cost='~6 мин')
def exp_helium31(p, region=None):
    import subprocess, sys as _s, re, os
    env = dict(os.environ, AE=str(p['ae']), HW='18')
    out = subprocess.run([_s.executable, _S('he_pole.py')], capture_output=True, text=True, cwd=_WORK, env=env).stdout
    m = re.search(r'сдвиг от отталкивания ([+-][0-9.]+).*?J\(связи\) = ([+-][0-9.]+)', out)
    dE, J = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    return {'numbers': [num('J', 'первый порядок J по правилу 5', J, fmt='{:.4f}'), num('dE', 'сдвиг от отталкивания (все порядки, относительно контроля без вершины)', dE, fmt='{:+.4f}'),
                        num('ratio', 'сдвиг / J (нерелятивистский гелий: 0.88)', dE / J if J else np.nan, 0.88, 0.25, rel=True)], 'series': [],
            'notes': ['Контроль без вершины совпадает с произведением одиночных откликов тем же прибором, но пик пары смещён от 2E на 6 % (разрешение окна) — сдвиг берём относительно контроля.']}

@experiment(id='gauge31', block='Фермионы и атомы', title='Калибровочный тест 3+1: постоянный сдвиг потенциала обязан сдвинуть уровень ровно на δU',
    what='Критерий без подгонок для правила, мира и прибора сразу: U → U + δU (постоянная) — это просто другие часы, уровень обязан сместиться ровно на δU '
         '(тождество Уорда; вершина 2(E − U) — фаза на шагах, записанная на одной частоте). Электрон m = 1 в поле ядра-цепочки (Zα = 0.6), вставка при '
         'собственной E (неподвижная точка), прибор — гармоническая инверсия по слоям. Отклонение от 1 — признак неверной конфигурации (обрезанное прошлое, '
         'масса у зерна, прибор на неравномерных срезах времени кристалла).',
    params=[P('rc', 'радиус мира', 5.0, 4.0, 6.0, 1.0)],
    presets={'как в документе': {'rc': 5.0}},
    ref='dirac-doc §48–49 (R = 5: 0.95–0.97; R = 6: 0.89–0.95; R = 4: 0.76–0.79; ρ = 2, R = 4: 0.85–1.01; канонический мир: 0.95 при H = 20, 0.54–0.71 при H = 36 — зависит от окна прибора)', cost='~2 мин')
def exp_gauge31(p, region=None):
    import subprocess, sys as _s, re, os
    env = dict(os.environ, M='1.0', AE='0.3', HW='18', RC=str(p['rc']), RHO='1')
    out = subprocess.run([_s.executable, _S('he_single4.py')], capture_output=True, text=True, env=env, cwd=_WORK).stdout
    v = {float(a): float(b) for a, b in re.findall(r'δU=([+-][0-9.]+): dE/dδU = ([0-9.]+)', out)}
    return {'numbers': [num('g05', 'dE/dδU при δU = −0.05 (обязано быть 1)', v.get(-0.05, np.nan), 1.0, 0.1, rel=True),
                        num('g10', 'dE/dδU при δU = −0.10', v.get(-0.1, np.nan), fmt='{:.3f}')], 'series': [],
            'notes': ['Время кристалла ρ = 1 — цепочка Фибоначчи (24 среза за 18 единиц): прибор на равномерных корзинах шумит на ±0.01–0.02 по уровню.']}

@experiment(id='phasonmass11', block='Поле, атом, водород', title='Масса как дефект (1+1): остановки только на «глубоких» событиях — массы лестницей ×τ',
    what='Идея пользователя «масса — дефект». Правило 1+1: свет — ½ за пару; масса — остановки, но не на каждом событии с весом −m²/ρ, а только на событиях, '
         'чья тень лежит во внутреннем круге r·τ^{−k} (это снова золотой кристалл, плотность ρ·τ^{−2k}), с одним безразмерным весом κ. Предсказание без подгонки: '
         'm_k = √(κρ_k), массы соседних k — в отношении τ. Сравнение со случайной выборкой той же плотности и с кольцом у края окна.',
    params=[P('kap', 'вес остановки κ', 0.25, 0.1, 1.0, 0.05)],
    presets={'как в документе': {'kap': 0.25}},
    ref='dirac-doc §50 (ρ = 4: k = 1/2/3 — 0.650/0.400/0.252 при √(κρ_k) = 0.618/0.385/0.236; эталон Джонстона на всех событиях даёт тот же сдвиг +3…5 %)', cost='~20 с')
def exp_phasonmass11(p, region=None):
    import subprocess, sys as _s, re, os
    env = dict(os.environ, KAP=str(p['kap']), KMIN='1', KMAX='4', KD='1', RHO='4', TT='40', XH='20')
    out = subprocess.run([_s.executable, _S('phason_mass.py')], capture_output=True, text=True, env=env, cwd=_WORK).stdout
    rows = re.findall(r'k = (\d): .*?предсказание √\(κρ_k\) = ([0-9.]+); частота покоя ([0-9.]+)', out)
    nums = [num(f'm{k}', f'масса k = {k} (предсказание {float(pr):.4f})', float(w), float(pr), 0.08, rel=True) for k, pr, w in rows]
    if len(rows) >= 2:
        rat = float(rows[0][2]) / float(rows[1][2]); nums.append(num('ratio', 'отношение масс k = 1 и 2 (обязано быть τ)', rat, 1.6180, 0.05, rel=True))
    return {'numbers': nums, 'series': [], 'notes': ['Масса = вес остановки × плотность событий, на которых частица «останавливается»; глубина в окне тени (k) задаёт тип частицы.',
                                                    'Случайная выборка той же плотности даёт моду грязнее и сдвиг больше (+8…13 %): важна гипероднородность под-кристалла.']}

def _run_script(path, env_extra, cwd=_WORK, args=()):
    import subprocess, sys as _s, os
    env = dict(os.environ, **env_extra); env['PYTHONIOENCODING'] = 'utf-8'; env['PYTHONUTF8'] = '1'          # Windows: вывод сценариев — в UTF-8
    import threading
    p = subprocess.Popen([_s.executable, path, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', env=env, cwd=cwd)
    RUNNING[threading.get_ident()] = p                                  # пульт может отменить идущий опыт (server: /api/cancel)
    try: out, _ = p.communicate()
    finally: RUNNING.pop(threading.get_ident(), None)
    return out

RUNNING = {}

@experiment(id='geomatom11', block='Фермионы и атомы', title='Атом Дирака 1+1 с массой из глубоких событий (масса как дефект, шаг А1)',
    what='Атом Дирака/КГ из порядка (как orderatom), но масса электрона — не −m²/ρ на каждом событии, а остановки только на событиях с тенью в круге r·τ^{−1} '
         '(κ = m²/ρ_k). Тот же мир, поле ядра из порядка и прибор; сравнение уровня и спинового сдвига с обычной массой и непрерывной теорией.',
    params=[P('k', 'глубина окна k', 1, 1, 2, 1)], presets={'как в документе': {'k': 1}},
    ref='dirac-doc §50.1 (КГ 1.4476 против 1.4191 у обычной массы; спиновый сдвиг 0.0338 против 0.0391, непр. 0.0377)', cost='~6 мин')
def exp_geomatom11(p, region=None):
    import re
    out = _run_script(_S('phason_atom.py'), {'KK': str(int(p['k']))})
    r = {nm: tuple(map(float, re.search(nm + r'\s+КГ ([0-9.]+), Дирак ([0-9.]+) / ([0-9.]+), спиновый сдвиг ([+-][0-9.]+)', out).groups())) for nm in ('обычная масса \\(все события\\)', 'масса из глубоких событий')} if 'глубоких событий' in out else {}
    vals = list(r.values())
    if len(vals) < 2: return {'numbers': [], 'series': [], 'notes': ['прогон не дал чисел']}
    u, g = vals
    return {'numbers': [num('kg', 'КГ: масса из глубоких событий (эталон — обычная масса)', g[0], u[0], 0.03, rel=True),
                        num('sp', 'спиновый сдвиг (эталон — непрерывный 0.0377)', g[3], 0.0377, 0.25, rel=True, fmt='{:+.4f}')], 'series': [],
            'notes': ['Два уголка Дирака расходятся сильнее (0.050 против 0.013): редкие остановки острее чувствуют, какой луч первый.']}

@experiment(id='pairgeo11', block='Фермионы и атомы', title='Ядро как частица: пара двух «геометрических» масс с запирающим притяжением (А2) — тупик постановки',
    what='Ядро (k = 0) и электрон (k = 2) с массами из глубины окна при одном κ, притяжение — вершина из порядка (F/2)·[несравнимы]·4m₁m₂/ρ², пара — P×P. '
         'Пара с притяжением растёт экспоненциально (смешанная ветвь; в 1+1 «струна рвётся» при r > 2m/F; прибор видит свет × колебание).',
    params=[P('F', 'сила F', 0.06, 0.012, 0.06, 0.012)], presets={'как в документе': {'F': 0.06}},
    ref='dirac-doc §50.2 (амплитуда пары с притяжением ×400 к свободной; отдача ядра — после модели Швингера)', cost='~1 мин')
def exp_pairgeo11(p, region=None):
    import re
    out = _run_script(_S('pair_geo11.py'), {'FF': str(p['F'])})
    am = [float(v) for v in re.findall(r'амплитуда ([0-9.e+]+)\)', out)]
    return {'numbers': [num('grow', 'амплитуда пары с притяжением / без (рост)', am[1] / am[0] if len(am) > 1 else np.nan, fmt='{:.1f}')], 'series': [],
            'notes': ['Отрицательный результат: двухчастичная постановка без поля в 1+1 несамосогласованна; для химии — Борн — Оппенгеймер.']}

@experiment(id='h2vertex11', block='Фермионы и атомы', title='Диагноз вершины пары: событийная вершина теряет дальнюю часть взаимодействия (H₂, первый порядок)',
    what='H₂ в 1+1: два неподвижных ядра (поле из порядка), синглет σg². Первый порядок отталкивания электронов лестницей при силе λ = 0.1 против ⟨−(e²/2)|x₁ − x₂|⟩ '
         'по непрерывным орбиталям. Отношение падает с расстоянием R — вершина (Ē − U)·[несравнимы] не даёт линейной по |Δx| части.',
    params=[P('R', 'дальнее R', 6.0, 4.0, 6.0, 2.0)], presets={'как в документе': {'R': 6.0}},
    ref='dirac-doc §51.2 (0.84 / 0.56 / 0.54 / 0.42 при R = 1 / 2 / 4 / 6)', cost='~2 мин')
def exp_h2vertex11(p, region=None):
    import re
    out = _run_script(_S('h2_first.py'), {'RF': '1,%g' % p['R']})
    rr = [float(v) for v in re.findall(r'отношение ([0-9.]+)', out)]
    return {'numbers': [num('r1', 'первый порядок / непрерывный при R = 1', rr[0] if rr else np.nan, 0.84, 0.15, rel=True),
                        num('rR', f'то же при R = {p["R"]:g} (падение — потеря дальней части)', rr[1] if len(rr) > 1 else np.nan, fmt='{:.3f}')], 'series': [],
            'notes': ['Исправление — вершина как фаза: в 1+1 кулон точно мгновенный (нет поперечных фотонов), V на орбиталях кристалла (опыт h2phase11).']}

@experiment(id='h2phase11', block='Фермионы и атомы', title='Вершина как фаза: «гелий» и H₂ — одночастичное с кристалла, мгновенный V, полная КВ',
    what='Одночастичное — целиком с кристалла (поле ядер из порядка, уголок Дирака), орбитали — пинки чистой чётности + МНК по уровням + Грам — Шмидт; '
         'взаимодействие — мгновенный закон V = −F|x₁ − x₂| (в 1+1 точный), F — наклон поля самого кристалла; полная КВ по 4–6 орбиталям. '
         'Электроны бесспиновые (как в 1+1) и со спином ½ как внутренней меткой (для синглета H₂).',
    params=[P('R', 'расстояние ядер H₂', 2.0, 1.0, 4.0, 1.0)], presets={'как в документе': {'R': 2.0}},
    ref='dirac-doc §51.4, §63 (после исправления КВ комплексных орбиталей 19 окт.: гелий 2.384 / 2.607 против 2.405 / 2.582; литий 3.887 / 4.324 против 3.896 / 4.246; молекулярный базис у H₂ — см. h2ao11; H₂ R = 2: синглет −0.073 против −0.043, триплет +0.113 против +0.084)', cost='~3 мин')
def exp_h2phase11(p, region=None):
    import re
    out = _run_script(_S('crystal_ci4.py'), {'RF': '%g' % p['R'], 'NIT': '3', 'TD': '12', 'NPER': '3'})
    he = re.search(r'Z = 2, N = 2:.*?со спином: кристалл ([0-9.]+), непр. ([0-9.]+) \| бесспиновые: кристалл ([0-9.]+), непр. ([0-9.]+)', out)
    h2 = re.search(r'H₂ R = [0-9.]+:.*?синглет кристалл ([+-][0-9.]+) \(непр. ([+-][0-9.]+)\); триплет/бесспиновые кристалл ([+-][0-9.]+) \(непр. ([+-][0-9.]+)\)', out)
    nums = []
    if he:
        a, b, c, d = map(float, he.groups()); nums += [num('hes', 'гелий, спин ½ (синглет)', a, b, 0.03, rel=True), num('hel', 'гелий, бесспиновые фермионы', c, d, 0.03, rel=True)]
    li = re.search(r'Z = 3, N = 3:.*?со спином: кристалл ([0-9.]+), непр. ([0-9.]+) \| бесспиновые: кристалл ([0-9.]+), непр. ([0-9.]+)', out)
    if li:
        a, b, c, d = map(float, li.groups()); nums += [num('lis', 'литий, спин ½', a, b, 0.03, rel=True), num('lil', 'литий, бесспиновые (канон 1+1: 4.246)', c, d, 0.05, rel=True)]
    if h2:
        a, b, c, d = map(float, h2.groups()); nums += [num('h2t', 'H₂: триплет − 2E_H', c, d, 0.4, rel=True, fmt='{:+.4f}'), num('h2s', 'H₂: синглет − 2E_H (пересвязан: прибор орбиталей)', a, d * 0 + b, 0.5, rel=True, fmt='{:+.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Прибор орбиталей — резонансный: раскачка на частоте уровня формой предыдущей оценки (3 итерации); перекрытия ≤ 0.1, совпадение с непрерывными 0.97–0.99. Предел диссоциации H₂ ещё сдвинут (+0.1 при R = 6): σg кристалла компактнее (⟨|x|⟩ на 11 %).',
                                                    'В 1+1 электроны Дирака бесспиновые: без внутренней метки синглета нет, и H₂ не связывается (только антисимметричный канал).']}

@experiment(id='schwinger11', block='Фермионы и атомы', title='Швингер: эталон (пара + аннигиляция) и фермионное море кристалла как знак спектра SJ',
    what='Эталон в непрерывной форме тем же языком, что машина пары: фермион + антифермион, линейный обмен и аннигиляция (уравнение Бергкноффа, '
         'Галёркин). Без аннигиляции при m = 0 «пион» безмассовый (т’Хоофт), с ней μ = e/√π ровно. Кристалл: фермионное море = проектор на моды iΔ '
         'с λ < 0 (знак спектра, а не сам спектр — тот бозонный); дальняя часть моря −(1/2πρL)(1/Δu + 1/Δv) — счёт 1/2π на киральность выходит сам.',
    params=[P('L', 'размер ромба для моря', 16.0, 10.0, 16.0, 2.0)], presets={'как в документе': {'L': 16.0}},
    ref='dirac-doc §53 (μ(0) = 1.0000; m/g = 0.25: 1.8075 против DMRG 1.8064; счёт моря 1.036 при L = 16)', cost='~2 мин')
def exp_schwinger11(p, region=None):
    import re
    out = _run_script(_S('schwinger_lf.py'), {})
    m0 = re.search(r'm = 0\.00 .*?μ² = ([0-9.]+) \(μ = ([0-9.]+)\).*?т’Хоофт\) μ² = ([0-9.-]+)', out)
    sys_path = _SCRIPTS
    import sys as _s
    if sys_path not in _s.path: _s.path.insert(0, sys_path)
    from schwinger_lf import solve
    mu = float(np.sqrt(solve(0.25 * np.sqrt(np.pi), 14, 400)[0][0]))
    out2 = _run_script(_S('sea_free.py'), {'RL': '4:%g' % p['L']})
    sc = re.search(r'все моды ([0-9.]+)', out2)
    nums = []
    if m0: nums += [num('mu0', 'μ при m = 0 с аннигиляцией (единицы e/√π)', float(m0.group(2)), 1.0, 0.001, rel=True), num('th0', 'μ² при m = 0 без аннигиляции (т’Хоофт)', float(m0.group(3)), 0.0, 0.01, fmt='{:.4f}')]
    nums.append(num('mu25', 'μ при m/g = 0.25 против DMRG (Byrnes 2002)', mu, 1.8064, 0.005, rel=True))
    if sc: nums.append(num('sea', f'счёт моря кристалла / (1/2π) при L = {p["L"]:g}', float(sc.group(1)), 1.0, 0.08, rel=True))
    if sc: nums.append(num('mucr', 'масса Швингера кристалла μ/(e/√π) = √(счёт моря) (аномалия — из бозонизации, решение 19 окт.)', float(np.sqrt(float(sc.group(1)))), 1.0, 0.04, rel=True))
    return {'numbers': nums, 'series': [], 'notes': ['Масса Швингера целиком из канала аннигиляции. Решение 19 окт. (вариант 3): масса² = e² × счёт моря; счёт — с кристалла, связь «аномалия → масса» — точная бозонизация 1+1. Прямое чтение поляризации моря на кристалле не выходит (§53.1: второе «дно» λ ≈ 0 — дискретное удвоение фермионов).']}

@experiment(id='nopair11', block='Фермионы и атомы', title='Отдача ядра (А2): пара без пар на вакууме из порядка, вершина на срезе с трапецией',
    what='Ядро (k = 0) и «электрон» (k = 2) при одном κ; вакуум частиц — из порядка: W₊ как функция интервала, интервал — счётом (сравнимые — события внутри, '
         'несравнимые — ромб «встреча–слияние» по счётам прошлого и будущего). Вершина — на срезе, ·i, шаг Кэли (трапеция). Нормы по Уорду не нужно: тест Уорда '
         'проверяется и проходит сам. Сверка — непрерывная пара тем же прибором.',
    params=[P('F', 'натяжение F', 0.03, 0.015, 0.06, 0.015)], presets={'как в документе': {'F': 0.03}},
    ref='dirac-doc §57 (вакуум целиком из порядка: Уорд 1.03; F = 0.015 / 0.03 / 0.06: 0.0455 / 0.091 / 0.1585 против 0.0443 / 0.0923 / 0.1609)', cost='~3 мин')
def exp_nopair11(p, region=None):
    import re, subprocess
    env = {'WORDER': '1', 'OA': '1', 'OCOORD': '1', 'OKFORM': '1', 'SMTH': '1', 'VF': '1j', 'LL': '20'}
    rx = r'одна мода e\^\{\+iΩt\} \+ const: [0-9.]+ \(([+-][0-9.]+)\)'
    g = re.findall(rx, _run_script(_S('pair_nopair11.py'), dict(env, VTX='const', V0='0.05')))
    sh = re.findall(rx, _run_script(_S('pair_nopair11.py'), dict(env, VTX='eqt', FF='%g' % p['F'], ONS='1')))
    em = subprocess.run(['python', _S('pair_emulate.py'), '1.0', '0.382', '%g' % p['F'], '20', '192'], capture_output=True, text=True, env=dict(__import__('os').environ, CLEAN='1'), cwd=_WORK).stdout
    e = re.search(r'свободная пара ([+-][0-9.]+), пара с F ([+-][0-9.]+); истинный уровень \(Солпитер\) ([+-][0-9.]+)', em)
    nums = []
    if len(g) >= 2: nums.append(num('ward', 'Уорд на вакууме из порядка (без поправки): сдвиг от V0 / V0', (float(g[1]) - float(g[0])) / 0.05, 1.0, 0.1, rel=True, fmt='{:.3f}'))
    if sh and e and g: nums.append(num('pair', 'пара с притяжением против непрерывной тем же прибором', float(sh[0]) - float(g[0]), float(e.group(2)) - float(e.group(1)), 0.1, rel=True, fmt='{:+.4f}'))
    if e: nums.append(num('sal', 'истинный уровень (Солпитер; прибор читает ниже)', float(e.group(3)), fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['На вакууме SJ ромба тот же опыт требовал «нормы Уорда» 1.38 — это была ошибка вакуума, а не мира (§55.1). На вакууме из порядка Уорд проходит сам.']}

@experiment(id='color11', block='Фермионы и атомы', title='Цвет-1+1: тяжёлый мезон на вакууме из порядка (синглет связан, октет нет) против т’Хоофта',
    what='Кварк и антикварк (масса из порядка, k = 0) без пар, вершина «настоящее» (несравнимые) ·i; цвет — метка на вершине (в 1+1 глюонов нет, обмен мгновенный): '
         'синглет — натяжение σ = (π/2)g², октет — −σ/8 (N = 3). Норма по Уорду меряется на том же мире. Эталоны: т’Хоофт (большое N) и пара «без пар» (Солпитер), '
         'и непрерывная пара тем же прибором.',
    params=[P('g', 'связь g', 0.2, 0.15, 0.25, 0.05)], presets={'как в документе': {'g': 0.2}},
    ref='dirac-doc §54, §58 (вакуум из порядка, ρ = 8, L = 16: Уорд 0.96; синглет +0.1115 против +0.116 тем же прибором, истина +0.142 / т’Хоофт +0.145; октет — не связан)', cost='~12 мин')
def exp_color11(p, region=None):
    import re, subprocess, os as _o
    env = {'RHO': '8', 'LL': '16', 'KE': '0', 'VF': '1j', 'WORDER': '1', 'OA': '1', 'OCOORD': '1', 'OKFORM': '1', 'SMTH': '1'}; sig = math.pi / 2 * p['g'] ** 2
    rx = r'одна мода e\^\{\+iΩt\} \+ const: [0-9.]+ \(([+-][0-9.]+)\)'
    g = re.findall(rx, _run_script(_S('pair_nopair11.py'), dict(env, VTX='const', V0='0.05')))
    if len(g) < 2: return {'numbers': [], 'series': [], 'notes': ['калибровочный прогон не прочитан']}
    f0 = float(g[0]); rw = (float(g[1]) - f0) / 0.05
    s1 = re.findall(rx, _run_script(_S('pair_nopair11.py'), dict(env, VTX='eqt', FF='%g' % sig, ONS='1')))
    s8 = re.findall(rx, _run_script(_S('pair_nopair11.py'), dict(env, VTX='eqt', FF='%g' % (-sig / 8), ONS='1')))
    m = math.sqrt(0.25 * 8)
    em = subprocess.run(['python', _S('pair_emulate.py'), '%g' % m, '%g' % m, '%g' % sig, '16', '192'], capture_output=True, text=True, env=dict(_o.environ, CLEAN='1'), cwd=_WORK).stdout
    e = re.search(r'свободная пара ([+-][0-9.]+), пара с F ([+-][0-9.]+); истинный уровень \(Солпитер\) ([+-][0-9.]+)', em)
    import sys as _s
    if _SCRIPTS not in _s.path: _s.path.insert(0, _SCRIPTS)
    from thooft_ref import thooft
    mg = m / p['g']; th = (thooft(math.sqrt(mg * mg + 1))[0] - 2 * mg) * p['g']
    nums = [num('ward', 'Уорд на этом мире: сдвиг от постоянного V0 / V0', rw, 1.0, 0.1, rel=True, fmt='{:.3f}')]
    if s1 and e: nums.append(num('sing', 'синглет: M − 2m против непрерывной пары тем же прибором', float(s1[0]) - f0, float(e.group(2)) - float(e.group(1)), 0.1, rel=True, fmt='{:+.4f}'))
    if e: nums.append(num('true', 'истина «без пар» (Солпитер)', float(e.group(3)), th, 0.05, rel=True, fmt='{:+.4f}'))
    if s8: nums.append(num('oct', 'октет: сдвиг (связанного уровня нет — уходит ниже порога)', float(s8[0]) - f0, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Лёгкие кварки — нет: у т’Хоофта при m → 0 пион безмассовый (вакуум, конденсат), у пары «без пар» его нет (§54).']}

@experiment(id='baryon11', block='Фермионы и атомы', title='Цвет-1+1: барион из трёх тяжёлых кварков (машина трёх тел на срезах)',
    what='Три кварка (k = 0, масса из порядка) без пар; нужны только амплитуды «все трое в одном слое»: слой = свободное произведение + Σ по ранним слоям K₊⊗K₊⊗K₊ '
         '(вершина × амплитуда). Цвет ε_abc → натяжение пары в барионе σ/2. Норма вершины трёх тел — тест Уорда (постоянный V0 → V0). Сверка — непрерывная тройка '
         'тем же прибором; контроль — «мезон + свободный третий» той же машиной.',
    params=[P('g', 'связь g', 0.2, 0.15, 0.25, 0.05)], presets={'как в документе': {'g': 0.2}},
    ref='dirac-doc §55 (Уорд 1.03; мезон в тройке +0.122 против +0.116; барион +0.157 против +0.185 тем же прибором, истина +0.236)', cost='~10 мин')
def exp_baryon11(p, region=None):
    import re
    env = {'RHO': '8', 'LL': '16', 'XW': '16', 'PH': '1', 'G': '%g' % p['g']}
    rd = lambda v: float(re.search(r'над 3m = ([+-][0-9.]+)', _run_script(_S('baryon11.py'), dict(env, VTX=v))).group(1))
    f0, c, b, mz = rd('free'), rd('const'), rd('baryon'), rd('meson2')
    import subprocess
    em = subprocess.run(['python', _S('baryon_emulate.py'), '%g' % math.sqrt(2.0), '%g' % p['g'], '16', '64', '40'], capture_output=True, text=True, cwd=_WORK).stdout
    e = re.search(r'барион ([+-][0-9.]+), мезон\+свободный ([+-][0-9.]+)', em)
    nums = [num('ward', 'Уорд трёх тел: сдвиг от постоянного V0 / V0', (c - f0) / 0.05, 1.0, 0.1, rel=True, fmt='{:.3f}')]
    if e:
        nums += [num('mes', 'контроль: мезон + свободный третий против той же тройки в непрерывной', mz - f0, float(e.group(2)), 0.1, rel=True, fmt='{:+.4f}'),
                 num('bar', 'барион против непрерывной тройки тем же прибором', b - f0, float(e.group(1)), 0.1, rel=True, fmt='{:+.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Барион на кристалле ниже эталона на ~15 % при верных Уорде и мезоне в той же машине — открыто (§55).']}

@experiment(id='vacuum11', block='Фермионы и атомы', title='Вакуум: SJ ромба неверен; вакуум Минковского (контроль) и вакуум из порядка (счёт интервалов) на машине трёх тел',
    what='Тот же кристалл, та же вершина (на срезе, с трапецией — шаг Кэли), та же машина трёх тел; меняется только вакуум частиц: вместо положительной части SJ '
         'всего ромба — вакуумная функция Минковского W₊(s²) на тех же событиях (функция только интервала: K0(mσ)/2π вне конуса, −¼Y0(mτ) ± (i/4)J0(mτ) внутри). '
         'Это контроль, не канон: W₊ взята из непрерывной теории. Сверка — непрерывная тройка тем же прибором.',
    params=[P('g', 'связь g', 0.2, 0.15, 0.25, 0.05)], presets={'как в документе': {'g': 0.2}},
    ref='dirac-doc §55.1, §57 (Минковский: барион +0.194 / +0.185; вакуум из порядка: Уорд 1.00, мезон +0.115 / +0.116, барион +0.181 / +0.185)', cost='~4 мин')
def exp_vacuum11(p, region=None):
    import re, subprocess
    env = {'RHO': '8', 'LL': '16', 'XW': '16', 'PH': '1', 'G': '%g' % p['g'], 'WFRAME': '1', 'TRAP': '1'}
    rd = lambda v: float(re.search(r'над 3m = ([+-][0-9.]+)', _run_script(_S('baryon11.py'), dict(env, VTX=v))).group(1))
    f0, c, b, mz = rd('free'), rd('const'), rd('baryon'), rd('meson2')
    env.pop('WFRAME'); env.update(WORDER='1', OA='1', OCOORD='1', OKFORM='1', SMTH='1'); o0, oc, ob, om_ = rd('free'), rd('const'), rd('baryon'), rd('meson2')
    em = subprocess.run(['python', _S('baryon_emulate.py'), '%g' % math.sqrt(2.0), '%g' % p['g'], '16', '64', '40'], capture_output=True, text=True, cwd=_WORK).stdout
    e = re.search(r'свободная ([+-][0-9.]+) над 3m; барион ([+-][0-9.]+), мезон\+свободный ([+-][0-9.]+)', em)
    nums = [num('ward', 'Уорд трёх тел (постоянный V0)', (c - f0) / 0.05, 1.0, 0.1, rel=True, fmt='{:.3f}')]
    nums.append(num('oward', 'вакуум ИЗ ПОРЯДКА: Уорд трёх тел', (oc - o0) / 0.05, 1.0, 0.05, rel=True, fmt='{:.3f}'))
    if e: nums += [num('obar', 'вакуум ИЗ ПОРЯДКА: барион', ob - o0, float(e.group(2)), 0.05, rel=True, fmt='{:+.4f}'), num('omes', 'вакуум из порядка: мезон + свободный третий', om_ - o0, float(e.group(3)), 0.05, rel=True, fmt='{:+.4f}'),
                   ]
    if e:
        nums += [num('free', 'свободная тройка над 3m (кристалл против непрерывной тем же прибором)', f0, float(e.group(1)), 0.1, rel=True, fmt='{:+.4f}'),
                 num('mes', 'мезон + свободный третий', mz - f0, float(e.group(3)), 0.1, rel=True, fmt='{:+.4f}'),
                 num('bar', 'барион', b - f0, float(e.group(2)), 0.1, rel=True, fmt='{:+.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['С вакуумом SJ всего ромба тот же барион −15 % (опыт baryon11), и пара по времени идёт неверно: фаза вначале в 1.6–1.8 раза быстрее, амплитуда тает. '
                                                      'Значит, виноват вакуум, а не кристалл и не вершина. Нужен вакуум из порядка, равный вакууму Минковского (§55.1) — до 3+1.']}

@experiment(id='scatter11', block='Фермионы и атомы', title='Рассеяние частица–частица (В7): две тяжёлые частицы, обмен массивным бозоном, вакуум из порядка',
    what='Две тяжёлые частицы (масса из порядка) летят навстречу с импульсами ±p; отталкивание — обмен массивным бозоном (масса μ, как бозон Швингера): '
         'потенциал Юкавы 1+1 g²e^{−μ|r|}/2μ. Вакуум частиц — из порядка, вершина — на срезе с трапецией. Читается доля прошедших T (x₁ > x₂) после встречи; '
         'эталон — та же пара в непрерывной среде тем же источником и чтением.',
    params=[P('p', 'импульс', 0.9, 0.5, 1.4, 0.1)], presets={'как в документе': {'p': 0.9}},
    ref='dirac-doc §58, §60 (p = 0.5 / 0.9 / 1.4: мгновенный 0.305 / 0.635 / 0.915, запаздывающий 0.274 / 0.615 / 0.916, непрерывная 0.286 / 0.638 / 0.928)', cost='~3 мин')
def exp_scatter11(p, region=None):
    import re, subprocess
    out = _run_script(_S('scatter11.py'), {'PS': '%g' % p['p'], 'D0': '3'})
    c = re.search(r'прошедших T \(поздние слои\) = ([0-9.]+); без взаимодействия ([0-9.]+)', out)
    em = subprocess.run(['python', _S('scatter_emulate.py'), '1.4142', '1.0', '0.8', '3', '16', '%g' % p['p']], capture_output=True, text=True, cwd=_WORK).stdout
    e = re.search(r'прошедших T = ([0-9.]+); без взаимодействия ([0-9.]+)', em)
    nums = []
    if c and e:
        nums = [num('T', 'доля прошедших T против непрерывной тем же чтением', float(c.group(1)), float(e.group(1)), 0.05, fmt='{:.3f}'),
                num('T0', 'то же без взаимодействия (проверка движения пакетов)', float(c.group(2)), float(e.group(2)), 0.05, fmt='{:.3f}')]
    r = re.search(r'прошедших T \(поздние слои\) = ([0-9.]+)', _run_script(_S('scatter11.py'), {'PS': '%g' % p['p'], 'D0': '3', 'RET': '1'}))
    if r and e: nums.append(num('Tret', 'обмен ЗАПАЗДЫВАЮЩИЙ (сумма цепочек массы μ по сравнимым парам): T против непрерывной (мгновенной)', float(r.group(1)), float(e.group(1)), 0.05, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Обмен двумя способами: мгновенная Юкава на срезе и запаздывающий — сумма цепочек массы μ между событиями двух частиц (½(запазд. + опер.)); различие ≤ 0.03 (§60).']}

@experiment(id='disp11', block='Фермионы и атомы', title='Прибор дисперсии и инерция дефекта (А3): ω(k) из усреднённого пропагатора',
    what='Без источников и пакетов: запаздывающий пропагатор (сумма цепочек) усредняется по всем парам событий с данным (Δt, Δx) — миллионы пар, — затем Фурье по Δx; '
         'в непрерывной теории g_k(Δt) = sin(ω_k Δt)/ω_k. Частота ω_k — одной синусоидой. Сверка: безмассовый (ω = k), равномерная масса и дефект (остановки только '
         'на глубоких событиях): если ω² − k² не зависит от k — у дефекта релятивистская инерция.',
    params=[P('k', 'глубина окна дефекта', 2, 2, 4, 2)], presets={'как в документе': {'k': 2}},
    ref='dirac-doc §59 (k = 2: ω² − k² = 0.156 ± 0.007 у дефекта, 0.151 ± 0.006 у равномерной; безмассовый ω/k = 1.000 ± 0.005)', cost='~3 мин')
def exp_disp11(p, region=None):
    import re
    out = _run_script(_S('disp11.py'), {'KE': '%d' % p['k']})
    v = re.findall(r'ω² − k²: среднее ([0-9.-]+), разброс ([0-9.]+)', out); mg = re.search(r'масса дефекта ([0-9.]+)', out)
    w9 = re.findall(r'k = 0\.90: ω = ([0-9.]+)', out)
    nums = []
    if len(v) >= 3 and mg:
        m2 = float(mg.group(1)) ** 2
        nums = [num('uni', 'равномерная масса: ω² − k² (среднее по k; эталон m²)', float(v[0][0]), m2, 0.1, rel=True, fmt='{:.4f}'),
                num('def', 'дефект: ω² − k² (среднее по k; эталон m²)', float(v[1][0]), m2, 0.1, rel=True, fmt='{:.4f}'),
                num('defs', 'дефект: разброс ω² − k² по k (0 — релятивистская инерция)', float(v[1][1]), 0.0, 0.015, fmt='{:.4f}')]
    if len(w9) >= 3: nums.append(num('ml', 'безмассовый: ω при k = 0.9', float(w9[2]), 0.9, 0.01, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Масса-дефект движется как обычная масса: дисперсия та же, что у остановок на всех событиях (k = 4: 0.0232 против 0.0240). Вывод κ из порядка — открыто.']}

@experiment(id='kappa11', block='Фермионы и атомы', title='Вес остановки κ: выводится ли из порядка (тождество под-кристалла, устойчивость, Мёбиус)',
    what='Частица-дефект (остановки с весом κ только на глубоких событиях) между глубокими событиями — ровно Джонстон с b = κ на под-кристалле глубоких событий '
         '(тождество алгебры). Под-кристалл — снова золотой кристалл, поэтому поведение зависит только от κ = m²/ρ_k: свободное движение κ не фиксирует. '
         'Скан κ прибором дисперсии и ростом огибающей: при κ ≲ 0.22 частица устойчива и релятивистская, выше — растёт; κ = 2 (частица = функция Мёбиуса '
         'порядка, K = ½(I − μ), «ни одного числа») взрывается. Итог: κ — безразмерная константа связи («остановок на ячейку Комптона»), не вывод.',
    params=[], presets={'как в документе': {}},
    ref='dirac-doc §61 (тождество 1e−15; m²/κρ = 1.04 при κ ≤ 0.25 — сдвиг прибора; рост γ/m: −0.06 при κ = 0.125, +0.006 при 0.25, +0.28 при κ = 2)', cost='~2 мин')
def exp_kappa11(p, region=None):
    import re
    out = _run_script(_S('kappa11.py'), {})
    idt = re.search(r'тождество k=2 κ=0.25:.*?= ([0-9.e+-]+) \(max', out); mob = re.search(r'½\(I − μ\)\| вне диагонали = ([0-9.e+-]+)', out)
    sc = {float(a): (float(b), float(c)) for a, b, c in re.findall(r'κ = ([0-9.]+)\s+\(m².*?/κρ = ([0-9.-]+);.*?γ/m = ([+-][0-9.]+)\)', out)}
    nums = []
    if idt: nums.append(num('id', 'тождество: max|K_DD − Джонстон на под-кристалле (b = κ)|', float(idt.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    if mob: nums.append(num('mob', 'κ = 2: max|K − ½(I − μ)| (частица = функция Мёбиуса)', float(mob.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    if 0.125 in sc: nums.append(num('m2', 'κ = 0.125: m²(прибор)/κρ (сдвиг прибора +4 %, §50)', sc[0.125][0], 1.04, 0.03, rel=True, fmt='{:.3f}'))
    if 0.25 in sc: nums.append(num('g25', 'κ = 0.25: рост огибающей γ/m (порог устойчивости)', sc[0.25][1], 0.006, 0.02, fmt='{:+.3f}'))
    if 2.0 in sc: nums.append(num('g2', 'κ = 2 (Мёбиус): рост γ/m — взрыв', sc[2.0][1], 0.275, 0.05, rel=True, fmt='{:+.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['κ из свободного движения не выводится (самоподобие под-кристалла); κ = 2 — функция Мёбиуса — неустойчива; '
            'устойчиво при κ ≲ 0.22. κ — одна безразмерная константа, как α; отношения масс (лестница ×τ) от неё не зависят.']}

@experiment(id='lightq11', block='Фермионы и атомы', title='Лёгкие кварки, эталон на срезе времени: что нужно паре сверх «без пар» (Барс — Грин, КХД₂)',
    what='Непрерывная КХД₂ при большом N в той же равновременной форме, что наши машины пар: (1) вакуум — киральный угол из уравнения щели (конденсат); '
         '(2) мезон с прямой φ₊ и обратной φ₋ амплитудой. Сверка с т’Хоофтом и аналитикой (безмассовый пион, наклон M² = (2π/√3)mg, конденсат −N/√6). '
         'Разбор вкладов: «без пар» (свободный вакуум, φ₋ = 0) — наша нынешняя машина; одетый вакуум без φ₋; полное.',
    params=[], presets={'как в документе': {}},
    ref='dirac-doc §62 (m/g = 0.5: т’Хоофт 1.6454, полное 1.6446, одетый вакуум без φ₋ 1.669 (+1.5 %), «без пар» 1.463 (−11 %); m = 0: M = 0, конденсат −0.405)', cost='~2 мин')
def exp_lightq11(p, region=None):
    import re
    out = _run_script(_S('bars_green.py'), {'PMAX': '30', 'H': '0.06', 'MS': '0,0.01,0.5'})
    rows = {}
    for l in out.splitlines():
        f = [x.strip() for x in l.split('|')]
        if len(f) >= 9 and re.match(r'^[0-9.]+$', f[0]): rows[float(f[0])] = f
    nums = []
    if 0.0 in rows:
        nums.append(num('pi0', 'киральный предел m = 0: масса пиона (голдстоун)', abs(float(rows[0.0][2])), 0.0, 0.01, fmt='{:.4f}'))
        nums.append(num('cond', 'конденсат ⟨ψ̄ψ⟩/N при m = 0 (Житницкий: −1/√6)', float(rows[0.0][7]), -1 / math.sqrt(6), 0.02, rel=True, fmt='{:+.4f}'))
    if 0.01 in rows: nums.append(num('slope', 'наклон пиона M²/(m g) при m/g = 0.01 (аналитика 2π/√3)', float(rows[0.01][8].split()[0]), 2 * math.pi / math.sqrt(3), 0.01, rel=True, fmt='{:.3f}'))
    if 0.5 in rows:
        f = rows[0.5]
        nums.append(num('full', 'm/g = 0.5: полное (вакуум + φ₋) против т’Хоофта', float(f[2]), float(f[1]), 0.01, rel=True, fmt='{:.4f}'))
        nums.append(num('noback', 'm/g = 0.5: одетый вакуум без φ₋ (без пар в мезоне)', float(f[3]), 1.669, 0.01, rel=True, fmt='{:.4f}'))
        nums.append(num('nopair', 'm/g = 0.5: «без пар» (свободный вакуум, φ₋ = 0) — нынешняя машина', float(f[5]), 1.463, 0.01, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Главное у лёгких кварков — одетый вакуум (конденсат): без него −11 % при m/g = 0.5; обратная амплитуда φ₋ нужна только '
            'у кирального предела (безмассовый пион). Галёркинский решатель т’Хоофта (thooft_ref) у m/g < 0.25 неточен — эталон для лёгких теперь этот.']}

@experiment(id='h2ao11', block='Фермионы и атомы', title='Хвост H₂ закрыт: атомный базис кристалла (Гайтлер — Лондон + поляризация), предел диссоциации точен',
    what='Диагноз §51.5: у предела диссоциации молекулярные орбитали двух ядер — плохой базис (в 1+1 между ядрами поле ноль). Базис — орбитали атома H, '
         'посчитанного целиком на кристалле (поле ядра из порядка, уголок Дирака, резонансный прибор), у каждого ядра; одночастичное двух центров — '
         'h|b⟩ = ε_b|b⟩ + V_другого ядра|b⟩ (уровни и формы атома кристалла + закон поля с наклоном кристалла), Лёвдин, полная КВ (комплексные орбитали). '
         'Непрерывная проверка того же базиса против полной КВ на 24 МО.',
    params=[], presets={'как в документе': {}},
    ref='dirac-doc §63 (кристалл, 2 АО/ядро: синглет −0.037 / −0.033 / −0.020 / −0.0007 при R = 2 / 3 / 4 / 8; тот же базис непрерывно −0.041 / −0.039 / −0.026 / −0.0004; полная КВ −0.043 / −0.041 / −0.028)', cost='~2 мин')
def exp_h2ao11(p, region=None):
    import re
    cr = _run_script(_S('h2_ao.py'), {'MODE': 'crystal', 'RF': '2,3,4,8', 'NAO': '2'}); co = _run_script(_S('h2_ao.py'), {'MODE': 'cont', 'RF': '2,3,4,8', 'NAO': '2'})
    c = {float(R): (float(a), float(b)) for R, a, b in re.findall(r'КРИСТАЛЛ R = ([0-9.]+) \| 2 АО/ядро: синглет ([+-][0-9.]+) триплет ([+-][0-9.]+)', cr)}
    q = {float(R): (float(a), float(b)) for R, a, b in re.findall(r'R = ([0-9.]+) \(полная.*?2 АО/ядро ε\+V: синглет ([+-][0-9.]+) триплет ([+-][0-9.]+)', co)}
    full = {2.0: (-0.043, 0.084), 3.0: (-0.041, 0.044), 4.0: (-0.028, 0.020), 8.0: (0.0, 0.0)}
    nums = []
    for R in (2.0, 3.0, 4.0):
        if R in c and R in q: nums.append(num('s%d' % R, 'R = %g: синглет − 2E_H, кристалл против того же базиса непрерывно' % R, c[R][0], q[R][0], 0.008, fmt='{:+.4f}'))
    if 2.0 in q: nums.append(num('qf', 'непрерывно: атомный базис против полной КВ (R = 2, синглет)', q[2.0][0], full[2.0][0], 0.004, fmt='{:+.4f}'))
    if 8.0 in c: nums += [num('d8s', 'предел диссоциации R = 8: синглет (обязан → 0)', c[8.0][0], 0.0, 0.002, fmt='{:+.4f}'),
                          num('d8t', 'предел диссоциации R = 8: триплет (обязан → 0)', c[8.0][1], 0.0, 0.002, fmt='{:+.4f}')]
    if 2.0 in c: nums.append(num('t2', 'R = 2: триплет − 2E_H, кристалл против того же базиса', c[2.0][1], q[2.0][1], 0.015, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Хвост +0.1 был ошибкой базиса, не кристалла: атомный базис кристалла даёт нейтральность на пределе (−0.0007 при R = 8) и связь с минимумом при R ≈ 2–3. '
            'Попутно найдено: КВ отбрасывала мнимую часть интегралов отталкивания у комплексных орбиталей кристалла — исправлено (fci.py).']}

@experiment(id='gap11', block='Фермионы и атомы', title='Лёгкие кварки на срезе кристалла: уравнение щели, конденсат и голдстоун (кварк меряет расстояние счётом)',
    what='Одетый вакуум КХД₂ (большое N) на слое золотого кристалла: море — знак гамильтониана h = h₀ + Σ, Σ = −(σ/2)|x − y|Π (закон поля цвета без нулевой моды), '
         'итерация до самосогласования; мезоны — малые колебания моря (RPA / зависящий от времени ХФ). Кварк меряет расстояние вдоль среза СЧЁТОМ событий — тогда '
         'киральность точная и голдстоун выходит сам; «по линейке» (ядро вакуума на настоящих x квазикристалла) свободный кварк получает ложную щель. Эталон — lightq11.',
    params=[], presets={'как в документе': {}},
    ref='dirac-doc §64 (срез 97 событий: конденсат −0.436 → −0.429 при измельчении (−0.408); мезон m/g = 0.5: 1.665 против т’Хоофта 1.645; по линейке 1.81 и растёт; голдстоун 0.001)', cost='~10 мин')
def exp_gap11(p, region=None):
    import re
    out = _run_script(_S('gap_chain.py'), {})
    c = re.search(r'm = 0, кварк по счёту: конденсат/N = ([+-][0-9.]+)', out); me = re.search(r'm/g = 0.50, кварк по счёту: мезон \(низшая частота отклика\)/g = ([0-9.]+)', out)
    ru = re.search(r'ПО ЛИНЕЙКЕ.*?мезон/g = ([0-9.]+)', out); gs = re.search(r'RPA на срезе [0-9]+ событий: низшие ω/g = ([0-9.]+)', out)
    nums = []
    if c: nums.append(num('cond', 'конденсат ⟨ψ̄ψ⟩/N при m = 0 (Житницкий −1/√6)', float(c.group(1)), -1 / math.sqrt(6), 0.08, rel=True, fmt='{:+.4f}'))
    if gs: nums.append(num('gold', 'm = 0: низшая частота моря (голдстоун, обязан быть 0)', float(gs.group(1)), 0.0, 0.01, fmt='{:.4f}'))
    if me: nums.append(num('mes', 'm/g = 0.5: мезон на срезе против т’Хоофта (Барс — Грин)', float(me.group(1)), 1.6446, 0.03, rel=True, fmt='{:.4f}'))
    if ru: nums.append(num('ruler', 'то же «по линейке» (диагноз: ложная щель свободного кварка)', float(ru.group(1)), 1.81, 0.03, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Чтобы море кварков было киральным на квазикристалле, расстояние вдоль среза надо мерить счётом событий (координата из порядка), '
            'а не настоящими x: на них знак моря путает низкие импульсы с зернистыми (второе дно §53.1 в новом виде). Закон поля можно брать по настоящим x — разница 0.3 %.']}

@experiment(id='slice11', block='Фермионы и атомы', title='Срез и кварк целиком из порядка: антицепь, счёт, вакуум порядка на массовой поверхности (ручные входы §64 сняты)',
    what='Срез — максимальная антицепь (события по времени-счёту, каждое несравнимо со взятыми); порядок вдоль среза проверяется свойством «между» (общее прошлое соседей '
         'лежит в прошлом среднего); длина — из порядка. Кварк: направление моря — Фурье по счёту от ядра вакуума порядка, модуль — массовая поверхность √(k² + m²); '
         'при m = 0 это ровно синк-производная (её не задаём). На этом срезе — уравнение щели и мезон.',
    params=[], presets={'как в документе': {}},
    ref='dirac-doc §65 (антицепь = слой, 0 нарушений «между», длина 27.47 / 27.42; конденсат −0.460; мезон m/g = 0.5: 1.764 при ā = 0.20 → 1.721 при 0.13 → т’Хоофт 1.645 линейно)', cost='~8 мин')
def exp_slice11(p, region=None):
    import re
    out = _run_script(_S('slice_order.py'), {'LL': '14', 'SC': '0.46', 'HVS': 'four', 'MS': '0.5'})
    b = re.search(r'нарушений «между» ([0-9]+).*?монотонно ([0-9.]+); длина из порядка ([0-9.]+) \(настоящая ([0-9.]+)\)', out)
    c = re.search(r'конденсат m = 0 ([+-][0-9.]+); мезон m/g = 0.50: ([0-9.]+)', out)
    nums = []
    if b:
        nums += [num('bet', 'нарушений свойства «между» на срезе (только порядок)', float(b.group(1)), 0, 0.5, fmt='{:.0f}'),
                 num('mono', 'ранг вдоль среза ↔ настоящий x (доля монотонных шагов)', float(b.group(2)), 1.0, 0.001, fmt='{:.3f}'),
                 num('len', 'длина среза из порядка / настоящая', float(b.group(3)) / float(b.group(4)), 1.0, 0.01, rel=True, fmt='{:.4f}')]
    if c:
        nums += [num('cond', 'конденсат при m = 0 (кварк из порядка ≡ синк; ā = 0.20)', float(c.group(1)), -0.4598, 0.01, rel=True, fmt='{:+.4f}'),
                 num('mes', 'мезон m/g = 0.5 (ā = 0.20; к т’Хоофту 1.645 — линейно по ā)', float(c.group(2)), 1.7636, 0.02, rel=True, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Порядок сам выбирает слой кристалла (разброс t ноль) и ставит события по местам. Синк-производная — Фурье-образ вакуума порядка × массовая поверхность.']}

@experiment(id='cov11', block='Фермионы и атомы', title='Ковариантность лёгких кварков: срез в бустованной системе самого кристалла (η = ln τ) — тот же конденсат и мезон',
    what='Равновременная постановка выбирает систему отсчёта. Срез — антицепь вдоль линии t\' = 0 бустованной (скорость 0.447) системы, построенной по координатам из порядка; '
         'на нём та же машина. Обязаны совпасть конденсат и масса мезона с несбустованным срезом. Движущийся мезон (E² − P² = M²) — dirac-doc §67.',
    params=[], presets={'как в документе': {}},
    ref='dirac-doc §67 (мир 3869 событий: конденсат −0.4407 / −0.4404, мезон m/g = 0.5: 1.721 / 1.731; линейная плотность среза одна и та же: шаг 0.130 / 0.131)', cost='~25 мин')
def exp_cov11(p, region=None):
    import re
    out = _run_script(_S('cov_slice.py'), {'PART': 'bc'})
    inv = re.search(r'инвариантная масса по ([0-9]+) модам \(k до ([0-9.]+)\): среднее ([0-9.]+), разброс ([0-9.]+)', out)
    r = re.findall(r'η = ([0-9.]+).*?шаг счётом ([0-9.]+); конденсат m = 0 ([+-][0-9.]+); мезон m/g = 0.50: ([0-9.]+)', out)
    nums = []
    if len(r) >= 2:
        (e0, a0, c0, m0), (e1, a1, c1, m1) = [tuple(map(float, z)) for z in r[:2]]
        nums = [num('dens', 'шаг счётом на бустованном срезе / на обычном (лоренц-инвариантная плотность)', a1 / a0, 1.0, 0.02, rel=True, fmt='{:.4f}'),
                num('cond', 'конденсат: бустованный / обычный', c1 / c0, 1.0, 0.02, rel=True, fmt='{:.4f}'),
                num('mes', 'мезон m/g = 0.5: бустованный / обычный', m1 / m0, 1.0, 0.02, rel=True, fmt='{:.4f}')]
    if inv: nums.append(num('disp', 'движущийся мезон (RPA): разброс √(ω² − k²) по модам / среднее (k до %s)' % inv.group(2), float(inv.group(4)) / float(inv.group(3)), 0.0, 0.015, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Физика лёгких кварков на срезе не зависит от того, в какой системе (из порядка) взят срез.']}

@experiment(id='chiral11', block='Фермионы и атомы', title='κ = 0: кварк без остановок получает массу от взаимодействия — весь спектр от одной связи g',
    what='Кварк без голой массы (ни одной остановки) на срезе из порядка; уравнение щели даёт динамическую массу; мезоны — малые колебания моря: толчок скаляром и '
         'псевдоскаляром. Сверка с эталоном Барса — Грина при m = 0: пион 0, скалярный 2.392g, псевдоскалярный 3.711g, скалярный 4.738g.',
    params=[], presets={'как в документе': {}},
    ref='dirac-doc §68 (срез 97 событий: 2.451g / 3.770g / 4.813g против 2.392g / 3.711g / 4.738g; конденсат −0.441)', cost='~20 мин')
def exp_chiral11(p, region=None):
    import re
    out = _run_script(_S('chiral0.py'), {'LL': '14', 'SC': '0.46', 'TT': '80'})
    c = re.search(r'конденсат ([+-][0-9.]+) \(', out); s_ = re.search(r'скаляр ψ̄ψ: частоты отклика /g = ([0-9.]+)\(', out); ps = re.search(r'псевдоскаляр: частоты отклика /g = (.*?)  ', out)
    nums = []
    if c: nums.append(num('cond', 'конденсат при κ = 0 (−1/√6)', float(c.group(1)), -1 / math.sqrt(6), 0.15, rel=True, fmt='{:+.4f}'))
    if s_: nums.append(num('sc', 'скалярный мезон без голой массы / g', float(s_.group(1)), 2.392, 0.05, rel=True, fmt='{:.3f}'))
    if ps:
        f = [float(z) for z in re.findall(r'([0-9.]+)\(', ps.group(1)) if float(z) > 2.0]
        if f: nums.append(num('ps', 'возбуждённый псевдоскалярный / g', f[0], 3.711, 0.05, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Масса — от взаимодействия: вместо двух данностей (κ, g) — одна (g в единицах зерна).']}

@experiment(id='same31', block='Трек 3+1: перенос', title='Одно правило счёта в 1+1 и 3+1: «вес на сравнимую пару» сам даёт размерность, свет и массу',
    what='Правило переноса: операции порядка не знают размерности. Правило 1+1 — 1 (свет) или J0(mτ̂) (масса) на каждую сравнимую пару — без изменений на мире 3+1, '
         'без связей и без констант 3+1. Размерность d̂ — из доли сравнимых пар (Мирхейм — Мейер), интервал — счётом относительно мира τ̂ = 2h(N/n)^{1/d̂}. '
         'Тождество: Σ J0(mτ) по парам = A_d(□ + m²)^{−d/2} — частица в 1+1 и частица «в квадрате» в 3+1 (тот же полюс, кратность d/2). '
         'Прибор: преобразование Лапласа по парам (без бинов — гребёнка времени кристалла есть и в 1+1), подгонка кратности α, частоты ω, амплитуды; '
         'масса — разностью ω²(m) − ω²(0) на тех же парах.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §3 (d̂ 2.002 / 4.026; α 1.05 / 1.79; изотропия ≤ 1.3 % при k ≤ 2; масса Δω² 0.2435 / 0.153 при m² 0.25 / 0.16)', cost='~25 мин')
def exp_same31(p, region=None):
    import re
    out = _run_script(_S('same31.py'), {'PART': 'all', 'HH': '7.5', 'TMAX': '4', 'KS': '1.0,1.5,2.0,2.5,3.0', 'NW': '2'})
    dd = re.findall(r'd̂ из счёта = .*?\(среднее ([0-9.]+)\)', out); al = re.findall(r'свободная кратность α = ([0-9.]+)', out)
    sp = re.findall(r'разброс ω/ω₀ по направлениям при одном k: ([0-9. ]+)', out); dm = re.findall(r'разностная масса \(k ≤ 2\): ω²\(m\) − ω²\(0\) = ([0-9.]+) ± [0-9.]+ \(m² = ([0-9.]+)\)', out)
    nums = []
    if len(dd) >= 3: nums += [num('d11', 'размерность из счёта, мир 1+1', float(dd[0]), 2.0, 0.02, rel=True, fmt='{:.3f}'),
                              num('d31', 'размерность из счёта, мир 3+1', float(dd[-1]), 4.0, 0.03, rel=True, fmt='{:.3f}')]
    if len(al) >= 3: nums.append(num('alpha', 'кратность полюса счёта 3+1 / 1+1 (размерность, видимая в свете)', float(al[2]) / float(al[0]), 2.0, 0.2, rel=True, fmt='{:.3f}'))
    if len(sp) >= 3: nums.append(num('iso', 'разброс частоты по 6 направлениям, 3+1, k ≤ 2', max(float(v) for v in sp[2].split()[:3]), 0.0, 0.03, fmt='{:.3f}'))
    if len(dm) >= 2:
        nums += [num('m11', 'масса из счёта 1+1: Δω²/m²', float(dm[0][0]) / float(dm[0][1]), 1.0, 0.05, rel=True, fmt='{:.3f}'),
                 num('m31', 'масса из счёта 3+1 (то же правило J0(mτ̂)): Δω²/m²', float(dm[1][0]) / float(dm[1][1]), 1.0, 0.15, rel=True, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Счёт в 3+1 — «свет в квадрате»: тот же полюс, кратность 2. Вакуум зависит только от полюса.',
                                                     'Кратность в 3+1 читается с недобором (1.79 вместо 2) — шум кристалла у счёта 3+1 в 3–4 раза выше, чем в 1+1.']}

@experiment(id='tail31', block='Трек 3+1: перенос', title='Частица 3+1 = счёт, просуммированный по массам: хвост внутри конуса сам даёт оболочку массы',
    what='Тождество: ∫_{m²}^∞ dμ·J0(√μ τ)/8π = δ(τ²)/2π − mJ1(mτ)/(4πτ) = G_ret 3+1. Конус (связи) — предел счёта при больших массах (выживают самые короткие интервалы), '
         'хвост — тот же счёт с весом J1. Разность G_m − G_0 живёт только внутри конуса: вес −2mJ1(mτ̂)/τ̂ на сравнимую пару (τ̂ — счётом относительно мира) обязан дать '
         'полюс кратности 1 на ω = √(k² + m²). Нормировка — та же, что у счёта (8π), свободна только частота; три массы, три направления.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §4 (ω² − k² = 0.088 / 0.197 / 0.348 при m² = 0.09 / 0.2025 / 0.36; ω/ω₀ 0.992…1.005)', cost='~3 мин')
def exp_tail31(p, region=None):
    import re
    out = _run_script(_S('same31.py'), {'PART': 'tail', 'KERNEL': 'tail', 'DIRS': '3', 'NW': '2', 'KS': '1.0,1.5,2.0,2.5', 'MS': '0.3,0.45,0.6'})
    r = re.findall(r'm = ([0-9.]+): ω² − k² \(k ≥ 1\) = ([0-9.]+) ± ([0-9.]+) \(m² = ([0-9.]+)\)', out)
    nums = [num('m%s' % a.replace('.', ''), 'масса частицы из хвоста счёта, m = %s: (ω² − k²)/m²' % a, float(b) / float(d_), 1.0, 0.06, rel=True, fmt='{:.3f}') for a, b, c_, d_ in r]
    return {'numbers': nums, 'series': [], 'notes': ['Связи и хвост — не два правила, а одно: счёт, просуммированный по массам. Конус — его тяжёлый предел.']}

@experiment(id='atom31s', block='Трек 3+1: перенос', title='Атом и «гелий» 3+1 на срезе из порядка: моды — из общего будущего, трёхмерность выходит сама',
    what='Блоки 0–3, 5 плана: мир по кускам (43 тыс. событий); срез — антицепь по t̂ (счёт относительно мира); моды среза — собственные векторы оператора '
         '«общее будущее в слое» Q (диффузионная нормировка), k(λ) — по символу любой размерности с настоящим распределением слоёв; закон Вейля N(<K) ∝ K³ — проверка, '
         'что срез трёхмерный; энергия моды — оболочка √(k² + m²) из счёта. Ядро — самая длинная цепочка (ось). Расстояния на срезе — из того же Q '
         '(ближние) и кратчайшим путём (дальние), масштаб — по радиусу из счёта. Закон поля 1/r (размазка Λ) — руками; поле из самого счёта — сравнение. '
         'Эталон — Солпитер на 3D-сетке с тем же полем и стенкой; «гелий» — КВ на 10 орбиталях среза против КВ на сетке.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §6 (Вейль 1.16 при K = 1; 1s −0.1633 / 2p −0.0465×3 против −0.1616 / −0.0441; «гелий» −0.2318 против −0.2275)', cost='~7 мин')
def exp_atom31s(p, region=None):
    import re
    out = _run_script(_S('slice3.py'), {'RHO': '1', 'HH': '12', 'RR': '9', 'TS': '3', 'SETS': '1.0,0.8,0.75', 'HE': '1.0,0.4,0.75,2,10'})
    w = re.search(r'K=1\.00: \d+/\d+ = ([0-9.]+)', out); nums = []
    if w: nums.append(num('weyl', 'закон Вейля среза при K = 1: N(<K) / (V·K³/6π²) — трёхмерность из порядка', float(w.group(1)), 1.0, 0.25, rel=True, fmt='{:.2f}'))
    so = re.search(r'закон 1/r на расстоянии из порядка: E − m = ([-0-9.]+) ([-0-9.]+) ([-0-9.]+) ([-0-9.]+)', out)
    ref = re.search(r'эталон 3D \(то же поле и стенка\): E − m = ([-0-9.]+) ([-0-9.]+) ([-0-9.]+) ([-0-9.]+)', out)
    if so and ref:
        a = [float(v) for v in so.groups()]; b = [float(v) for v in ref.groups()]
        nums += [num('1s', '1s на срезе из порядка / эталон', a[0] / b[0], 1.0, 0.05, rel=True, fmt='{:.3f}'),
                 num('2p', '2p на срезе из порядка / эталон', a[1] / b[1], 1.0, 0.10, rel=True, fmt='{:.3f}'),
                 num('trip', 'расщепление тройки 2p (изотропия среза)', abs(a[3] - a[1]), 0.0, 0.002, fmt='{:.4f}')]
    he = re.search(r'«гелий» Z = 2 на срезе, из порядка .*?E\(2e\) − 2m = ([-0-9.]+)', out); he3 = re.search(r'эталон 3D \(те же поле, отталкивание.*?E\(2e\) − 2m = ([-0-9.]+)', out)
    if he and he3: nums.append(num('he', '«гелий» E(2e) − 2m: срез из порядка / эталон КВ', float(he.group(1)) / float(he3.group(1)), 1.0, 0.05, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Плоских волн по координатам нет: моды — из оператора порядка, k — по символу с измеренной размерностью.',
                                                     'Закон поля 1/r — руками (как в химии 1+1); поле из счёта пока ±25 % (мир молод: истории ядра мало).']}

@experiment(id='mol31s', block='Трек 3+1: перенос', title='H₂ и кварконий 3+1 на срезе из порядка: кривая связи и конфайнмент прямо из счёта',
    what='Тот же срез, моды и расстояния из порядка, что atom31s. H₂: два ядра — события среза на расстоянии R из порядка, КВ на 8 орбиталях, сравнение с КВ на 3D-сетке. '
         'Кварконий (Корнелл): кинетика 2√(k² + m²), кулоновская часть — закон на расстоянии из порядка, конфайнмент — ПРЯМО СЧЁТ: число событий антикварка '
         '(цепочки) в прошлом конусе события среза, r = ΔN·Δτ (средняя точка звена). Эталон — та же задача на 3D-сетке.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §6 (H₂ при R ≈ 1.4: +0.0502 против +0.0505; кварконий из счёта 1S −2.4 %, 1P −4.2 %, 2S +1 %)', cost='~12 мин')
def exp_mol31s(p, region=None):
    import re
    out = _run_script(_S('slice3.py'), {'RHO': '1', 'HH': '12', 'RR': '9', 'TS': '3', 'SETS': '1.0,0.8,0.75', 'H2': '1.0,0.8,0.75,8:1.5;4.5', 'QQ': '1.0,0.4,0.15,0.75'})
    nums = []; hh = re.findall(r'связь E\(H₂\) − 2E\(H\) = ([+-][0-9.]+) \(срез\) против ([+-][0-9.]+) \(сетка\); нижний возбуждённый \(триплет\) ([+-][0-9.]+)', out)
    if hh:
        a, b, t_ = map(float, hh[0]); nums += [num('h2', 'H₂ при R ≈ 1.4: энергия (срез − сетка)', a - b, 0.0, 0.01, fmt='{:+.4f}'),
                                              num('st', 'H₂: триплет выше синглета (срез)', t_ - a, 0.12, 0.08, fmt='{:+.3f}')]
    e = re.search(r'эталон 3D: M − 2m = ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out); c_ = re.search(r'конфайнмент из счёта .*?M − 2m = ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if e and c_:
        E = [float(v) for v in e.groups()]; Cc = [float(v) for v in c_.groups()]
        nums += [num('1S', 'кварконий 1S, конфайнмент из счёта / эталон', Cc[0] / E[0], 1.0, 0.05, rel=True, fmt='{:.3f}'),
                 num('1P', 'кварконий 1P, конфайнмент из счёта / эталон', Cc[1] / E[1], 1.0, 0.07, rel=True, fmt='{:.3f}'),
                 num('2S', 'кварконий 2S, конфайнмент из счёта / эталон', Cc[4] / E[4], 1.0, 0.05, rel=True, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Конфайнмент — сам счёт событий антикварка в прошлом конусе (статический счёт без массы линеен по r).']}

@experiment(id='poisson31', block='Трек 3+1: перенос', title='Поле без запаздывания: Пуассон на срезе из порядка — Кулон K⁻², конфайнмент K⁻⁴ от одного оператора',
    what='Вместо суммы по истории ядра (запаздывание, ограничено возрастом мира) — мгновенное поле на срезе, как в 1+1 (кулоновская калибровка): '
         'K² = лапласиан среза из оператора «общее будущее» (моды и k — как atom31s), Кулон U = −4πα ρ_s K⁻²[·, ядро], отталкивание — тот же K⁻², конфайнмент −8πσ ρ_s K⁻⁴. '
         'Закона 1/r руками нет. Эталон — шар Неймана (те же поправки r²/R³ и константа нулевого среднего, проверены до 10⁻⁸), кинетика в той же полосе |p| ≤ K. '
         'Контроль разделяет вклад поля и кинетики: кинетика среза + точное поле эталона.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §7 (профиль поля при r = 3–8: −0.028/−0.045, −0.006/−0.014, +0.033/+0.031; уровень с полем Пуассона −0.1115 = с точным полем −0.1122; 2p 0.0780 против 0.0795; 1s −21 % — разрешение кинетики)', cost='~6 мин')
def exp_poisson31(p, region=None):
    import re
    out = _run_script(_S('slice4.py'), {'RHO': '1', 'HH': '12', 'RR': '9', 'TS': '3', 'ATOMS': '1.0,0.8'})
    nums = []; f = re.search(r'поле Пуассона на срезе.*?r∈\[3,4.5\): ([+-][0-9.]+)/([+-][0-9.]+) r∈\[4.5,6\): ([+-][0-9.]+)/([+-][0-9.]+) r∈\[6,8\): ([+-][0-9.]+)/([+-][0-9.]+)', out)
    if f:
        v = [float(x) for x in f.groups()]; nums.append(num('prof', 'поле Пуассона среза против эталона шара Неймана, r = 3–8: наибольшая разность', max(abs(v[0] - v[1]), abs(v[2] - v[3]), abs(v[4] - v[5])), 0.0, 0.03, fmt='{:.3f}'))
    c = re.search(r'контроль: кинетика среза \+ поле эталона на настоящем r: E − m = ([-0-9.]+)', out); hl = re.search(r'срез E − m = ([-0-9.]+) ([-0-9.]+) [-0-9.]+ [-0-9.]+ [-0-9.]+; эталон в той же полосе ([-0-9.]+) ([-0-9.]+)', out)
    if c and hl:
        a = [float(x) for x in hl.groups()]
        nums += [num('ctl', '1s: поле Пуассона из порядка / точное поле (та же кинетика среза)', a[0] / float(c.group(1)), 1.0, 0.03, rel=True, fmt='{:.3f}'),
                 num('2p', '2p: срез / эталон в той же полосе', a[1] / a[3], 1.0, 0.05, rel=True, fmt='{:.3f}'),
                 num('1s', '1s: срез / эталон в той же полосе (разрешение кинетики — открыто)', a[0] / a[2], 1.0, 0.1, rel=True, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Поле Пуассона из порядка по действию на уровни равно точному полю; недобор 1s — разрешение кинетики среза (K ≤ 1.8), а не поле.']}

@experiment(id='count31', block='Трек 3+1: перенос', title='Координата счёта в 3D: события среза — на узлы ровной решётки, как номер вдоль слоя в 1+1; разрешение ×2',
    what='В 1+1 номер события вдоль слоя × шаг (кварки) — это оптимальное сопоставление событий узлам ровной цепочки (сдвиг не больше полушага). 3D — то же: '
         'расстояния на срезе из порядка → шкалирование (три равных собственных числа — размерность 3 видна сама) → оптимальное сопоставление узлам Z³·ā той же плотности. '
         'На узлах — точная синк-производная по осям (полоса до π/ā), кинетика √(−Δ + m²), Кулон (−Δ)⁻¹, конфайнмент (−Δ)⁻², граница Дирихле. '
         'Эталон — 3D-сетка с той же полосой и той же границей.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §8 (1s −0.0931 / 2p 0.0583 против −0.0904 / 0.0594; «гелий» −0.4363 против −0.4186; кварконий 1S −0.5515 против −0.5309)', cost='~10 мин')
def exp_count31(p, region=None):
    import re
    out = _run_script(_S('count3d.py'), {'RHO': '1', 'HH': '12', 'RR': '9', 'TS': '3', 'ATOMS': '1.0,0.5', 'MANY': '1.0,0.4', 'QQ': '1.0,0.4,0.15'})
    nums = []; ev = re.search(r'собственные числа \(норм\. на первое\) ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if ev: nums.append(num('dim', 'шкалирование расстояний из порядка: 4-е собственное число / 3-е (размерность 3)', float(ev.group(4)) / float(ev.group(3)), 0.0, 0.1, fmt='{:.3f}'))
    a = re.search(r'уровни E − m срез ([-0-9.]+) ([-0-9.]+) [-0-9.]+ [-0-9.]+ [-0-9.]+; эталон в той же полосе ([-0-9.]+) ([-0-9.]+)', out)
    if a:
        v = [float(x) for x in a.groups()]; nums += [num('1s', '1s на узлах счёта / эталон', v[0] / v[2], 1.0, 0.06, rel=True, fmt='{:.3f}'), num('2p', '2p на узлах счёта / эталон', v[1] / v[3], 1.0, 0.05, rel=True, fmt='{:.3f}')]
    he = re.search(r'«гелий»: срез ([-0-9.]+) [-0-9.]+; эталон ([-0-9.]+)', out)
    if he: nums.append(num('he', '«гелий» E(2e) − 2m: узлы счёта / эталон', float(he.group(1)) / float(he.group(2)), 1.0, 0.06, rel=True, fmt='{:.3f}'))
    q = re.search(r'кварконий на узлах счёта .*?срез ([-0-9.]+) .*?; эталон ([-0-9.]+)', out)
    if q: nums.append(num('qq', 'кварконий 1S: узлы счёта / эталон', float(q.group(1)) / float(q.group(2)), 1.0, 0.06, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Координата счёта — недостающий инструмент переноса: разрешение кинетики π/ā = 3.4 против 1.8 у оператора «общее будущее»; 1s −21 % → +3 %.']}

@experiment(id='dirac31', block='Трек 3+1: перенос', title='Спин 3+1: Дирак на узлах счёта — тонкая структура 2p½ / 2p3/2 из порядка',
    what='Узлы счёта (count31) — часть полной кубической решётки; оси — своя симметрия кристалла (24 поворота куба, спин — подъём в SU(2), канон 04). '
         'Импульс — Фурье полной решётки (компоненты коммутируют точно; обрезанные на шаре синк-импульсы не коммутировали на 28–31 % и давали ложные лёгкие уровни), '
         'H = α·p + βm + U, море Дирака — знак спектра (без пар); поле — Пуассон (−Δ)⁻¹ на узлах. Эталон — «без пар» Дирак на 3D-сетке с тем же полем, полосой и стенкой.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §9 (2p3/2 − 2p½ = 0.0389 против 0.0394; квартет j = 3/2 точный; 1s½ −0.2458 против −0.2330)', cost='~12 мин')
def exp_dirac31(p, region=None):
    import re
    out = _run_script(_S('spin31.py'), {'RHO': '1', 'HH': '12', 'RR': '7.5', 'ATOMS': '1.0,0.8'})
    gl = lambda line: [(float(a), int(b)) for a, b in re.findall(r'([-0-9.]+)\((\d+)\)', line)]
    a = re.search(r'Дирак на узлах счёта, m = 1, α = 0.8: E − m \(кратность\): (.*)', out); b = re.search(r'эталон «без пар» Дирак на сетке:\s+(.*)', out); nums = []
    def fine(g):
        for i in range(1, len(g)):
            if g[i][1] == 4 and g[i - 1][1] == 2: return g[i][0] - g[i - 1][0]
        return float('nan')
    if a and b:
        ga, gb = gl(a.group(1)), gl(b.group(1))
        nums += [num('fs', 'тонкое расщепление 2p3/2 − 2p½: узлы счёта / эталон', fine(ga) / fine(gb), 1.0, 0.05, rel=True, fmt='{:.3f}'),
                 num('1s', '1s½: узлы счёта / эталон', ga[0][0] / gb[0][0], 1.0, 0.08, rel=True, fmt='{:.3f}'),
                 num('q', 'квартет j = 3/2 есть (кратность 4)', float(any(m_ == 4 for _, m_ in ga[:4])), 1.0, 0.0, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Тонкая структура — разность уровней: систематика ячейки у ядра (+5 % у 1s) в ней сокращается.']}

@experiment(id='gap31', block='Трек 3+1: перенос', title='Лёгкие кварки 3+1: щель и пион на узлах счёта — конденсат, Голдстоун, m_π ∝ √m',
    what='Машина 1+1 (щель + TDHF) на периодической решётке счёта: Дирак с точным импульсом решётки, конфайнмент — символ (−Δ)⁻² того же оператора: 8πσ/q⁴; '
         'C_F = 4/3. Вакуум Π = sign(h) с полной Σ (расходящаяся часть ∝ Π — бесконечная масса одиночного кварка — решает, что занято); в динамике она коммутирует с ρ '
         'и вычитается точно. Пион — аксиальный пинок (поворот конденсата), низшая частота ψ̄iγ5ψ(t).',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §10 (конденсат на цвет −0.0082 / −0.0087 / −0.0088 σ^{3/2} при a√σ = 0.5 / 0.35 / 0.25; m_π²/m = 0.50 / 0.63 / 1.03 / 2.36 при m/√σ = 0.003 / 0.01 / 0.03 / 0.1)', cost='~25 мин')
def exp_gap31(p, region=None):
    import re
    out = _run_script(_S('gap31.py'), {'PION': '1', 'ASQ': '0.5'})
    nums = []; c = re.search(r'конденсат на цвет ([+-][0-9.]+) σ', out); sp = re.search(r'sinφ\(0\) = ([0-9.]+)', out)
    pm = {float(a): (float(b), float(c_)) for a, b, c_ in re.findall(r'm/√σ = ([0-9.]+) — m_π/√σ = ([0-9.]+), m_π²/m = ([0-9.]+)', out)}
    if c: nums.append(num('cond', 'конденсат на цвет / σ^{3/2} (a√σ = 0.5; непрерывный предел −0.0088)', float(c.group(1)), -0.0088, 0.1, rel=True, fmt='{:+.4f}'))
    if sp: nums.append(num('phi', 'киральный угол у нуля sinφ(0) (нарушение симметрии)', float(sp.group(1)), 1.0, 0.1, rel=True, fmt='{:.3f}'))
    if 0.003 in pm and 0.01 in pm:
        nums += [num('gold', 'пион при m/√σ = 0.003: m_π/√σ (Голдстоун → 0)', pm[0.003][0], 0.0, 0.06, fmt='{:.4f}'),
                 num('gmor', 'ГОР: (m_π²/m при 0.01) / (при 0.003) → 1', pm[0.01][1] / pm[0.003][1], 1.0, 0.35, rel=True, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Чисто линейный потенциал ломает киральную симметрию слабо — режим ГОР только при m ≲ 0.01√σ.']}

@experiment(id='baryon31', block='Трек 3+1: перенос', title='Барион 3+1: три кварка с ε на узлах счёта — закон Δ (σ/2 на пару), сверка с непрерывной до 0.05 %',
    what='Цвет — ε_abc на вершине ⇒ пара в барионе весит половину пары кварк — антикварк (как baryon11 в 1+1): σ/2 и (2/3)α_s на пару. Поле пары — тот же оператор порядка '
         'на бесконечной решётке счёта: конфайнмент (−Δ)⁻² → σr − 0.3369σā (константа решётки, энергия от струны), Кулон (−Δ)⁻¹. Три тела — в 6D относительных координатах, '
         'кинетика — точный импульс решётки. Эталоны: мезон — Эйри / радиальное уравнение, барион — гиперсферы K = 0 (верхняя граница). Сравнение: закон Y (не из порядка).',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §11 (струна: барион 3.0661 против 3.0674 (K=0), мезон 1.8557 против 1.8558; Корнелл α_s = 0.3: 2.4639 против 2.4696; Б/М 1.652 / 1.756; Y/Δ 1.052)', cost='~2 мин')
def exp_baryon31(p, region=None):
    import re
    out = _run_script(_S('baryon31.py'), {'RUNS': '10:0.8', 'MQ': '2', 'ALS': '0.3', 'REL': '0', 'YLAW': '1'})
    rows = re.findall(r'мезон ([0-9.]+) \(непр\. ([0-9.]+), [-+0-9.]+ %\), барион ([0-9.]+) \(непр\. K=0 ([0-9.]+)', out); nums = []
    if len(rows) >= 2:
        (m1, m1c, b1, b1c), (m2, m2c, b2, b2c) = [tuple(map(float, r)) for r in rows[:2]]
        nums += [num('ms', 'мезон (струна): узлы счёта / Эйри', m1 / m1c, 1.0, 0.003, rel=True, fmt='{:.4f}'),
                 num('bs', 'барион (струна, закон Δ): узлы счёта / гиперсферы K=0 (верхняя граница)', b1 / b1c, 0.9995, 0.003, rel=True, fmt='{:.4f}'),
                 num('mc', 'мезон (Корнелл): узлы счёта / радиальное', m2 / m2c, 1.0, 0.004, rel=True, fmt='{:.4f}'),
                 num('bc', 'барион (Корнелл): узлы счёта / K=0', b2 / b2c, 0.9975, 0.005, rel=True, fmt='{:.4f}'),
                 num('bm', 'барион / мезон (струна, m = 2√σ)', b1 / m1, 1.652, 0.01, rel=True, fmt='{:.3f}')]
    y = re.search(r'Y/Δ ([0-9.]+)', out)
    if y: nums.append(num('y', 'сравнение: закон Y / закон Δ (струна с узлом — не из порядка)', float(y.group(1)), 1.052, 0.02, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Закон Δ — из счёта с ε (как в 1+1); закон Y решёточной КХД на больших r даёт +5 % — для него нужна струна между цветами (блок 11, Янг — Миллс).']}

@experiment(id='latcheck31', block='Трек 3+1: перенос', title='Решётка счёта не портится с размером среза: размерность 3, масштаб, «фазонный» сдвиг ~0.6ā',
    what='Срез из порядка (slice4) → шкалирование расстояний → сопоставление узлам Z³·ā (как count31). Проверки: спектр шкалирования (3 равных + малое), '
         'сдвиг событий до узлов, верность соседства; прибором (настоящие места — только здесь) — отклонение узла от места события после поворота и масштаба.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §12 (ρ = 1, R = 4.5 / 7.5 / 9: узел против места 0.68 / 0.65 / 0.64 ā, соседи решётки на деле в 1.27 ± 0.43 ā, масштаб 0.99–1.014; ρ = 2: 1.0 ā)', cost='~3 мин')
def exp_latcheck31(p, region=None):
    import re
    out = _run_script(_S('latcheck31.py'), {'WORLDS': '1,7,4.5'}); nums = []
    a = re.search(r'спектр шкалирования ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out); b = re.search(r'с масштабом ×([0-9.]+): ([0-9.]+) ā', out); c = re.search(r'соседи по решётке на деле в ([0-9.]+) ± ([0-9.]+)', out)
    if a: nums.append(num('dim', '4-е собственное число шкалирования / 1-е (размерность 3)', float(a.group(4)), 0.0, 0.06, fmt='{:.3f}'))
    if b: nums += [num('sc', 'масштаб решётки счёта к настоящему', float(b.group(1)), 1.0, 0.03, rel=True, fmt='{:.3f}'),
                   num('dev', 'узел против места события, ā (прибор)', float(b.group(2)), 0.68, 0.15, rel=True, fmt='{:.3f}')]
    if c: nums.append(num('nb', 'соседи по решётке на деле, ā', float(c.group(1)), 1.27, 0.08, rel=True, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Сдвиг ~0.6ā — трёхмерный двойник «фазонного» полушага 1+1; с размером среза не растёт. Места источников (ядер) известны до ~шага.']}

@experiment(id='levels31', block='Трек 3+1: перенос', title='Водород и Дирак 3+1 на решётке счёта: 2s, сходимость по плотности, тонкая структура',
    what='Бесконечная решётка счёта (срез ≫ атома), ядро — событие на узле, поле — (−Δ)⁻¹ той же решётки (G(0) = 2.44, вдали 1/r), кинетика — точный импульс решётки. '
         'Шрёдингер: 1s, 2s, 2p, 3s против Ридберга; ошибка ∝ (ā/a₀)² — контакт у ядра (s-уровни поднимаются, 2s − 2p > 0 — решёточный «лэмбовский» сдвиг, → 0). '
         'Дирак полный: малая компонента исключена точно (энергия — самосогласованно), против формулы Дирака.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §12 (a₀/ā = 1.25 / 2 / 3: 1s −1.18 / −0.44 / −0.18 %; 2s − 2p 0.0011 / 0.0005 Ry; Дирак — см. журнал)', cost='~6 мин')
def exp_levels31(p, region=None):
    import re
    out = _run_script(_S('levels31.py'), {'SRUNS': '1.25:72', 'DRUNS': '1.25:40', 'KAP': '0.5'}); nums = []
    a = re.search(r'1s ([-0-9.]+) \([-+0-9.]+ %\), 2s ([-0-9.]+) \([-+0-9.]+ %\), 2p ×3 ([-0-9.]+)', out); d = re.search(r'2s − 2p \(у Ридберга 0\) ([-+0-9.]+)', out)
    if a: nums += [num('1s', '1s / Ридберг (a₀/ā = 1.25)', -float(a.group(1)), 0.988, 0.004, rel=True, fmt='{:.4f}'),
                   num('2p', '2p / Ридберг', -4 * float(a.group(3)), 1.0, 0.003, rel=True, fmt='{:.4f}'),
                   num('2s', '2s / Ридберг', -4 * float(a.group(2)), 0.995, 0.003, rel=True, fmt='{:.4f}')]
    if d: nums.append(num('ls', 'решёточный сдвиг 2s − 2p, Ry (контакт у ядра; → 0 с плотностью)', float(d.group(1)), 0.0011, 0.0004, fmt='{:+.5f}'))
    f = re.search(r'тонкое 2p3/2 − 2p½: решётка ([-0-9.]+), Дирак ([-0-9.]+)', out)
    if f: nums.append(num('fs', 'тонкое 2p3/2 − 2p½: решётка / Дирак (a₀/ā = 1.25)', float(f.group(1)) / float(f.group(2)), 0.946, 0.03, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Сходимость по плотности = шаг мелок против атома; окно L ≥ 45a₀ для n = 2 (меньшее окно — кристалл атомов, зоны).']}

@experiment(id='twoe31', block='Трек 3+1: перенос', title='Гелий и H₂ 3+1: два электрона целиком на 6D узлах счёта — без орбиталей и КВ',
    what='ψ(r1, r2) на узлах (6D, как барион): ядра — события на узлах, притяжение и отталкивание — (−Δ)⁻¹ той же решётки, кинетика — точный импульс. '
         'Нижнее состояние симметрично — синглет. Непрерывный предел — по шагу (c·h² + d·h³), проверка тем же способом на He⁺ (точно −2).',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §13 (h = 0.667 / 0.571 / 0.5 / 0.444: He −2.7868 / −2.8218 / −2.8435 / −2.8577 → −2.9047 (точно −2.9037); He⁺ → −1.9996)', cost='~4 мин')
def exp_twoe31(p, region=None):
    import re
    out = _run_script(_S('twoe31.py'), {'HERUNS': '1.5:12,1.75:14', 'H2': '0'}); nums = []
    rows = [(float(h), float(a), float(b)) for h, a, b in re.findall(r'h = ([0-9.]+) a₀.*?He ([-0-9.]+) .*?He⁺ ([-0-9.]+)', out)]
    if len(rows) >= 2:
        (h1, a1, b1), (h2, a2, b2) = rows[:2]; ex = lambda e1, e2: (e2 * h1 ** 2 - e1 * h2 ** 2) / (h1 ** 2 - h2 ** 2)
        nums += [num('he', 'He на h = 0.571a₀ / точное', a2 / -2.903724, 0.9718, 0.004, rel=True, fmt='{:.4f}'),
                 num('hex', 'He, предел h → 0 (по h²) / точное', ex(a1, a2) / -2.903724, 1.0, 0.01, rel=True, fmt='{:.4f}'),
                 num('hpx', 'He⁺, тот же предел / точное (проверка способа)', ex(b1, b2) / -2.0, 1.0, 0.005, rel=True, fmt='{:.4f}')]
    ser = []
    if len(rows) >= 2:
        hx = [h * h for h, _, _ in rows]; ser = [{'title': 'Гелий: энергия против шага² — прямая к точному значению при h → 0', 'xlabel': 'h² (a₀²)',
               'lines': [{'name': 'He на решётке счёта (точки)', 'x': hx, 'y': [a for _, a, _ in rows], 'style': 'dots'}, {'name': 'прямая по h² до h = 0', 'x': [0.0] + hx, 'y': [ex(a1, a2)] + [a for _, a, _ in rows]},
                         {'name': 'точное −2.9037', 'x': [0.0, max(hx)], 'y': [-2.903724, -2.903724]}]}]
    return {'numbers': nums, 'series': ser, 'notes': ['Шаг h мерится от a₀/Z: у гелия ядро Z = 2 — решётка вдвое «грубее», чем для водорода.']}

@experiment(id='scat31', block='Трек 3+1: перенос', title='Время на срезе: рассеяние пакета на решётке счёта — сечение против парциальных волн',
    what='Блок 7, первый шаг (время без конуса): гаусс-пакет на решётке счёта, поле — мгновенное, тот же оператор с массой: Юкава (−Δ + μ²)⁻¹. '
         'Шаг по времени — расщепление (кинетика точна). Сечение: рассеянная часть ψ − ψ_своб после пролёта, поток широкого пакета; эталон — парциальные волны непрерывной.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §14 (σ: 0.956 при σ_⊥ = 10, 0.982 при σ_⊥ = 14 — к 1 с шириной пакета; dσ/dΩ на 22–172° до ±3 %)', cost='~3 мин')
def exp_scat31(p, region=None):
    import re
    out = _run_script(_S('scat31.py'), {'NG': '128', 'SPAR': '6', 'SPERP': '8', 'Z0': '26'}); nums = []
    a = re.search(r'отношение ([0-9.]+)', out)
    if a: nums.append(num('sig', 'полное сечение: решётка (время) / парциальные волны (узкий пакет σ_⊥ = 8)', float(a.group(1)), 0.94, 0.05, rel=True, fmt='{:.3f}'))
    l = re.search(r'решётка: ([-0-9. ]+)', out); r = re.search(r'эталон:\s+([-0-9. ]+)', out)
    if l and r:
        L_ = [float(v) for v in l.group(1).split()]; R_ = [float(v) for v in r.group(1).split()]
        nums.append(num('ang', 'dσ/dΩ на 22–52°: решётка / эталон', sum(L_[1:4]) / sum(R_[1:4]), 1.0, 0.06, rel=True, fmt='{:.3f}'))
    ang = re.search(r'по углам \(центры, °\): ([0-9 ]+)', out); ser = []
    if ang and l and r:
        A_ = [float(v) for v in ang.group(1).split()]; ser = [{'title': 'Угловое сечение dσ/dΩ: время на решётке счёта против парциальных волн', 'xlabel': 'угол рассеяния (°)',
               'lines': [{'name': 'решётка счёта', 'x': A_, 'y': L_, 'style': 'dots'}, {'name': 'эталон (парциальные волны)', 'x': A_, 'y': R_}]}]
    return {'numbers': nums, 'series': ser, 'notes': ['Недобор сечения — конечная ширина пакета (0.956 → 0.982 при σ_⊥ 10 → 14), не решётка.']}

@experiment(id='wave31', block='Трек 3+1: перенос', title='Запаздывание и магнетизм: поле между срезами на решётке счёта — Хевисайд, v×B, световой шар',
    what='Поле живёт от среза к срезу волновым уравнением того же оператора (φ̈ = Δφ + 4πρ, Ä = ΔA + 4πJ; мгновенный Пуассон — статический предел); каждая мода решётки — '
         'осциллятор ω = |k| (точно в полосе), эволюция — точно по модам. А: равномерно движущийся заряд — поле Хевисайда, B = v×E, сила на сопутствующий заряд qq′/γρ² '
         '(магнетизм — запаздывание). Б: заряд, внезапно тронувшийся: внутри светового шара — поле движения, снаружи — ещё старое статическое.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §16 (E⊥/Хевисайд 1.0000 ± 10⁻⁴ на ρ = 4–16, сила F/(qq′/γρ²) так же; внутри шара 0.306 / 0.486 против 0.305 / 0.485, снаружи 0.992 / 1.000)', cost='~1 мин')
def exp_wave31(p, region=None):
    import re
    out = _run_script(_S('wave31.py'), {'NG': '128', 'X0': '-24', 'T': '32'}); nums = []
    a = re.search(r'E⊥/Хевисайд ([0-9.]+) ([0-9.]+) ([0-9.]+)', out); f = re.search(r'F/\(qq′/γρ²\) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    b = re.search(r'поле самого заряда \(без покоящихся образов ящика\) / Кулон ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    h = re.search(r'Хевисайд / Кулон \(равномерное движение\) ([0-9.]+) ([0-9.]+)', out)
    if a: nums.append(num('heav', 'равномерное движение: E⊥/Хевисайд (ρ = 8)', float(a.group(3)), 1.0, 0.002, rel=True, fmt='{:.4f}'))
    if f: nums.append(num('mag', 'сила на сопутствующий заряд / (qq′/γρ²) — магнетизм (ρ = 8)', float(f.group(3)), 1.0, 0.002, rel=True, fmt='{:.4f}'))
    if b and h:
        nums += [num('in', 'внутри светового шара: поле / Хевисайд (d = t − 8)', float(b.group(2)) / float(h.group(2)), 1.0, 0.02, rel=True, fmt='{:.3f}'),
                 num('out', 'снаружи шара: поле / старое статическое (d = t + 8)', float(b.group(5)), 1.0, 0.01, rel=True, fmt='{:.3f}')]
    ser = []; aa = re.search(r'E⊥/Хевисайд ([0-9. ]+); B/\(v·E⊥\) ([0-9. ]+); сила на сопутствующий заряд F/\(qq′/γρ²\) ([0-9. ]+)', out)
    if aa:
        rho = [4, 6, 8, 10, 12, 16]; g3 = [[float(v) for v in g.split()] for g in aa.groups()]
        dv = lambda a: [round((v - 1) * 1e4, 3) for v in a]
        ser = [{'title': 'Движущийся заряд: отклонение поля и силы от формул Хевисайда, в десятитысячных (0 — точное совпадение)', 'xlabel': 'расстояние поперёк ρ',
                'lines': [{'name': 'E⊥ / Хевисайд − 1', 'x': rho, 'y': dv(g3[0])}, {'name': 'B / (v·E⊥) − 1', 'x': rho, 'y': dv(g3[1])}, {'name': 'сила / (qq′/γρ²) − 1 — магнетизм', 'x': rho, 'y': dv(g3[2])},
                          {'name': 'ноль', 'x': [rho[0], rho[-1]], 'y': [0.0, 0.0]}]}]
    return {'numbers': nums, 'series': ser, 'notes': ['Заряд — гаусс ~ шага: место источника на решётке счёта известно до ~0.6ā; точечная дельта решётки звенит у края полосы.']}

@experiment(id='rad31', block='Трек 3+1: перенос', title='Излучение атома на решётке счёта: распад 2p → 1s и бетевский логарифм (атомная часть Лэмба)',
    what='Атом — как levels31; фотоны — моды той же решётки (ω = |k|, поперечные), связь — та же κ. Распад: полный элемент ⟨1s|e^{−ik·r}ε·p|2p⟩ по направлениям, '
         'дипольные формы «длина» и «скорость» (калибровочная проверка). Бетевский логарифм — через резольвенту (H − E + k)⁻¹ на решётке.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §15 (Γ_диполь/Γ_точн 0.987 / 0.997 / 0.9999 при a₀/ā = 1.25 / 2 / 3; полный элемент / непрерывный полный 0.988 / 0.998 / 1.000)', cost='~2 мин')
def exp_rad31(p, region=None):
    import re
    out = _run_script(_S('rad31.py'), {'DRUNS': '1.25:40', 'BRUNS': '0:1.25:28', 'KAP': '0.5'}); nums = []
    a = re.search(r'непрерывный полный ([0-9.]+); диполь «длина» ([0-9.]+); «скорость» ([0-9.]+)', out)
    if a: nums += [num('full', 'Γ(2p → 1s): полный элемент / непрерывный (a₀/ā = 1.25)', float(a.group(1)), 0.988, 0.01, rel=True, fmt='{:.4f}'),
                   num('gauge', 'калибровка: «длина» / «скорость»', float(a.group(2)) / float(a.group(3)), 1.0, 0.003, rel=True, fmt='{:.4f}')]
    b = re.search(r'1s, a₀/ā = 1.25 \(окно 28\): ln k₀ = ([-0-9.]+)', out)
    if b: nums.append(num('bethe', 'ln k₀(1s) на решётке, a₀/ā = 1.25 (непрерывная 2.984; полоса режет высокие состояния)', float(b.group(1)), 1.465, 0.05, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Вне диполя Γ ниже на 6 % при κ = 0.5 — это сильная связь (k·a₀ = 3κ/8), не решётка: непрерывная даёт то же.']}

@experiment(id='nucleon31', block='Трек 3+1: перенос', title='Нуклон 3+1: машина лёгкого бариона (вакуум щели → спиноры → три тела → N и Δ по симметрии); контроль',
    what='Три кварка с ε на 6D узлах × 8 спиновых компонент, вершина u†(p′)u(p) из кирального угла щели (gap31), проекторы S₃: Δ — симметричное пространство×спин, '
         'N — смешанное. Контроль (этот пресет): голые тяжёлые кварки без спиновой вершины обязаны дать ровно baryon31, сектора — чистые S = 3/2 и S = ½. '
         'Лёгкий нуклон (m = 0) на доступных окнах бежит с окном — киральный масштаб мгновенного ядра ~0.1√σ ниже ИК-разрешения (журнал §17).',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §17 (контроль 2.8531 = baryon31 на 6⁶; лёгкий: −0.436 → −2.054√σ при L√σ = 6.4 → 8 — нестабилен; N − Δ = 0 без поперечных глюонов)', cost='~3 мин')
def exp_nucleon31(p, region=None):
    import re
    out = _run_script(_S('nucleon31.py'), {'RUNS': '6:0.8', 'MQ': '2', 'NV': '16', 'BARE': '1'}); nums = []
    d = re.search(r'Δ \(симм\., S = 3/2\): ([-0-9.]+)√σ; N \(смеш\., S = ½\): ([-0-9.]+)√σ', out)
    sy = re.search(r'симметричные \(Δ-сектор\): уровни.*?: ([-0-9.]+) \(([0-9.]+)\)', out); mx = re.search(r'смешанные \(N-сектор\): уровни.*?: ([-0-9.]+) \(([0-9.]+)\)', out)
    if d: nums.append(num('ctrl', 'контроль: голые тяжёлые кварки = baryon31 (2.8531 на 6⁶)', float(d.group(1)), 2.8531, 0.001, rel=True, fmt='{:.4f}'))
    if sy and mx: nums += [num('sD', 'Δ-сектор: ⟨S²⟩ (3/2 → 3.75)', float(sy.group(2)), 3.75, 0.02, rel=True, fmt='{:.2f}'),
                           num('sN', 'N-сектор: ⟨S²⟩ (½ → 0.75)', float(mx.group(2)), 0.75, 0.02, rel=True, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Лёгкий нуклон — ◐: мгновенное ядро ломает киральную симметрию слабо; нужен блок 11 (поперечные глюоны).']}

@experiment(id='ym31', block='Трек 3+1: перенос', title='Янг — Миллс SU(3) на решётке счёта: конфайнмент из самодействия глюонов (петли Вильсона), барион — Y или Δ',
    what='Связи SU(3) на рёбрах решётки счёта (три оси среза + ось слоёв, евклидово чтение), действие Вильсона, тепловая ванна Кабиббо — Маринари. Конфайнмент не задаётся: '
         'потенциал кварк — антикварк из петель W(R, T) обязан выйти линейным сам. Барион: три плеча от узла-соединения, ε на концах, 8 октантов; σ₃ по длине Y '
         '(закон Y → σ₃/σ = 1; закон Δ, как у нас из счёта, → 0.866).',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §18 (12⁴, β = 5.7, 100 конф.: ⟨P⟩ 0.5491; σa² 0.164; e 0.275 против π/12; барион σ_Δ/σ = 1.02 ± 0.13)', cost='~2 мин')
def exp_ym31(p, region=None):
    import re
    out = _run_script(_S('ym31.py'), {'L': '10', 'BETA': '5.7', 'NTH': '100', 'NCONF': '20', 'NSKIP': '3', 'RMAX': '4', 'TMAX': '4', 'R3': '2', 'NAPE': '12', 'OCT': '0', 'TFIT': '2'}); nums = []
    a = re.search(r'плакет ⟨P⟩ = ([0-9.]+)', out); b = re.search(r'σa² = ([-0-9.]+).*?e = ([-0-9.]+)', out)
    if a: nums.append(num('plaq', 'плакет ⟨P⟩ при β = 5.7 (решёточная КХД 0.5491)', float(a.group(1)), 0.5491, 0.006, rel=True, fmt='{:.4f}'))
    if b: nums += [num('sig', 'натяжение струны σa² из петель (10⁴, 20 конф.; 12⁴ и 100 конф. дают 0.164)', float(b.group(1)), 0.15, 0.25, rel=True, fmt='{:.3f}'),
                   num('lus', 'кулоновская часть e (струна Люшера π/12 = 0.262)', float(b.group(2)), 0.262, 0.3, rel=True, fmt='{:.3f}')]
    ser = []; v = re.search(r'R = 1…\d+ \(T = \d+→\d+\): ([-0-9.± ]+)', out); fa = re.search(r'e = ([-0-9.]+) \(струна Люшера π/12 = 0.262\), A = ([-0-9.]+)', out)
    if v and b and fa:
        V = [tuple(map(float, x.split('±'))) for x in v.group(1).split()]; Rs = list(range(1, len(V) + 1)); sg, e_, A_ = float(b.group(1)), float(fa.group(1)), float(fa.group(2))
        ok = [i for i, (a_, d_) in enumerate(V) if d_ < 0.2 and a_ == a_]; xs = [1 + 0.1 * k for k in range(10 * (len(V) - 1) + 1)]
        ser = [{'title': 'Потенциал кварк — антикварк V(R): растёт линейно — конфайнмент (никто не задавал)', 'xlabel': 'R (шаги решётки)',
                'lines': [{'name': 'петли Вильсона', 'x': [Rs[i] for i in ok], 'y': [V[i][0] for i in ok], 'style': 'dots'},
                          {'name': 'A + σR − e/R (подгонка)', 'x': xs, 'y': [A_ + sg * x - e_ / x for x in xs]},
                          {'name': 'только кулон A − e/R (без струны)', 'x': xs, 'y': [A_ - e_ / x for x in xs]}]}]
    return {'numbers': nums, 'series': ser, 'notes': ['Конфайнмент здесь — следствие самодействия (некоммутативность связей), а не символ (−Δ)⁻² из счёта.']}

@experiment(id='gamma31', block='Трек 3+1: перенос', title='Гравитация 3+1, прибор γ: пространственная метрика из расстояний порядка на изогнутом срезе (Шварцшильд → γ ≈ 1)',
    what='Тот же кристалл, срез изогнут в объемлющем R^{1,7} (внешность Шварцшильда, bentcut-doc); порядок — «разность в конусе» в объемлющем пространстве (при M = 0 — ядро). '
         'Тот же прибор, что на плоском срезе (антицепь, общее будущее, расстояния из порядка). γ — анизотропная часть растяжения пар: D/|Δx| − 1 ≈ γ(M/r)cos²α '
         '(ОТО +1, Нордстрём −1); плоский мир с той же «ложной» M — контроль.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §21 (ρ = 8, три мира: контроль −0.01 ± 0.02; M = 0.25: 1.02 ± 0.09; M = 0.5: 1.15 ± 0.11)', cost='~4 мин')
def exp_gamma31(p, region=None):
    import re
    out = _run_script(_S('gamma31.py'), {'RHO': '8', 'HH': '6', 'R0': '8', 'RR': '3.5', 'MS': '0,0.25', 'SEEDS': '0'}); nums = []
    g = {float(a): float(b) for a, b in re.findall(r'== M = ([0-9.]+): γ = ([-0-9.]+)', out)}
    if 0.0 in g: nums.append(num('ctrl', 'плоский срез: γ-коэффициент (контроль, должен быть 0)', g[0.0], 0.0, 0.15, fmt='{:+.3f}'))
    if 0.25 in g: nums.append(num('gam', 'изогнутый срез M = 0.25: γ из порядка (ОТО → 1; один мир, разброс ±0.15)', g[0.25], 1.0, 0.3, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Форма среза здесь задана (Шварцшильд) — прибор калибруется; решающий опыт — мир, где масса входит только тем, что есть в ядре.']}

@experiment(id='clock31', block='Трек 3+1: перенос', title='Гравитация 3+1, прибор Φ: ход часов из счёта на изогнутом срезе (Шварцшильд → κ_Φ ≈ 1); вместе с γ — «двойка» из порядка',
    what='Мир — как gamma31. Часы неподвижного наблюдателя: событие a около t = 0, слой t ≈ Δ (время Киллинга — симметрия мира); собственное время — счётом интервала '
         'τ̂ = (24N/πρ)^{1/4}, неподвижный — максимум τ̂ по слою. ОТО: τ/Δ = √(1 − 2M/r) ⇒ κ_Φ = 1; плоский мир с «ложной» M — контроль.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §21 (12 миров: контроль 0.04 ± 0.07; M = 0.25: 0.95 ± 0.08; M = 0.5: 1.06 ± 0.07)', cost='~1 мин')
def exp_clock31(p, region=None):
    import re
    out = _run_script(_S('clock31.py'), {'RHO': '8', 'MS': '0,0.5', 'MFIT': '0.5', 'SEEDS': '0,1,2,3,4,5'}); nums = []
    g = {float(a): float(b) for a, b in re.findall(r'== M = ([0-9.]+): κ_Φ = ([-0-9.]+)', out)}
    if 0.0 in g: nums.append(num('ctrl', 'плоский срез: κ_Φ (контроль, должен быть 0)', g[0.0], 0.0, 0.3, fmt='{:+.3f}'))
    if 0.5 in g: nums.append(num('kphi', 'изогнутый срез M = 0.5: ход часов κ_Φ из счёта (ОТО → 1)', g[0.5], 1.0, 0.3, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Вместе с gamma31: обе части слабого поля (Φ и Ψ) из одного порядка; γ = Ψ/Φ ≈ 1 — «двойка» в отклонении света.']}

@experiment(id='zeeman31', block='Трек 3+1: перенос', title='Магнитный момент из Дирака на решётке счёта: g-фактор связанного 1s½ (Брейт) — спин не задан, выходит сам',
    what='Дирак полный (малая компонента исключена точно) в однородном поле B: π = p − qA, симметричная калибровка; ядро — узел 0, поле −κG. Зеемановское расщепление 1s½ '
         'даёт g; эталон — формула Брейта (1928) g = (2/3)(1 + 2√(1 − κ²)) (нерелятивистски 2).',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §22 (κ = 0.5: g = 1.8405 при a₀/ā = 1.25, Брейт 1.8214, +1.05 %; линейно по B)', cost='~4 мин')
def exp_zeeman31(p, region=None):
    import re
    out = _run_script(_S('zeeman31.py'), {'S1': '1.25:28:2e-3', 'P2': '0', 'KAP': '0.5'}); nums = []
    a = re.search(r'= g = ([0-9.]+) \(Брейт ([0-9.]+)', out)
    if a: nums += [num('g', 'g-фактор 1s½ / Брейт (a₀/ā = 1.25)', float(a.group(1)) / float(a.group(2)), 1.0105, 0.01, rel=True, fmt='{:.4f}'),
                   num('nr', 'g 1s½ (нерелятивистски было бы 2)', float(a.group(1)), 1.84, 0.02, rel=True, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['g < 2 у связанного электрона — релятивистская поправка Брейта; на решётке она выходит сама.']}

@experiment(id='slicelaw31', block='Трек 3+1: перенос', title='Закон среза: Эйнштейн или Редже — Тейтельбойм — материя вложения видна часам из счёта (γ_PPN ≠ 1), пространству почти нет',
    what='Срез — решение Р–Т (экстремум действия по форме вложения): начальные данные Шварцшильда при r = 1.8 с отклонением δA/A — «материя вложения» τ; '
         'δA = 0 — Эйнштейн (τ = 0). Те же приборы, что clock31 / gamma31: ход часов κ_Φ и растяжение пространства γ; эталон — та же подгонка на точном √f(r).',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §23 (12 миров, пары: сдвиг часов 0.75 ± 0.09 при эталоне 0.90 (δA = −0.04); −0.41 ± 0.06 при −0.42 (δA = +0.02))', cost='~4 мин')
def exp_slicelaw31(p, region=None):
    import re
    out = _run_script(_S('slicelaw31.py'), {'RHO': '8', 'DAS': '0,-0.04,0.02', 'SEEDS': '0,1,2,3,4,5', 'GSEEDS': ''}); nums = []
    k = {float(a): (float(b), float(c)) for a, b, c in re.findall(r'итог δA = ([-+0-9.]+): κ_Φ = ([-0-9.]+) ± [0-9.na]+ \(эталон ([-0-9.]+)\)', out)}
    for dA, key in ((-0.04, 'dkm'), (0.02, 'dkp')):
        if 0.0 in k and dA in k:
            nums.append(num(key, 'сдвиг хода часов κ_Φ(Эйнштейн) − κ_Φ(Р–Т, δA = %+g) / эталон тем же прибором (материя вложения видна часам)' % dA,
                            (k[0.0][0] - k[dA][0]) / (k[0.0][1] - k[dA][1]), 1.0, 0.35, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Материя вложения τ меняет ход часов (κ_Φ) и почти не трогает пространство (m_eff ≈ M) ⇒ γ_PPN ≠ 1 (≈ 0.7 при δA = +0.02); '
                                                    'Кассини |γ − 1| < 2·10⁻⁵ ⇒ τ ≈ 0 — Эйнштейн; в общем срезе R^{1,7} τ = 0 и так (slice-doc §6). Калибровка (развязанные миры f, h): см. §23.']}

@experiment(id='ylaw31', block='Трек 3+1: перенос', title='Три кварка на больших расстояниях: закон Y или Δ — петли Вильсона SU(3) с подавлением шума (multihit, многоуровневое чтение)',
    what='Тот же SU(3) на решётке счёта, что ym31. Временные связи заменены средним по окружению (multihit, точное усреднение), барион — три плеча вдоль осей, 8 октантов. '
         'Чтение (ylaw31.py): V₃(R), пара — Корнелл, местный наклон dV₃/dL_Y/σ: закон Δ → 0.866, закон Y → 1. Здесь — малый мир 8⁴ (проверка машины); большой — §25.',
    params=[], presets={'как в документе': {}},
    ref='track31-doc §25 (12⁴, β = 5.7, 350 конф.: V₃(1) = 1.027, V₃(2) = 1.522; местный наклон 0.81 ± 0.09 → 0.97 ± 0.10 → 1.08 ± 0.36; σ₃/σ = 0.864 ± 0.063)', cost='~2 мин')
def exp_ylaw31(p, region=None):
    import re, tempfile
    f = _os_.path.join(tempfile.gettempdir(), 'ylaw31_exp.npz')
    _run_script(_S('ym31.py'), {'L': '8', 'BETA': '5.7', 'NTH': '60', 'NCONF': '16', 'NSKIP': '4', 'RMAX': '4', 'TMAX': '4', 'R3': '3', 'MH': '8', 'OCT': '1', 'TFIT': '2', 'TFIT3': '2', 'SEED': '3', 'SAVE': f})
    out = _run_script(_S('ylaw31.py'), {'RMIN': '1', 'TF': '2', 'TF3': '2', 'BIN': '1'}, args=[f]); nums = []
    m = re.search(r'T = 2→3: V\(R\) = .*?\n\s+V₃\(R\) = ([0-9.]+)±[0-9.]+ ([0-9.]+)±', out)
    if m: nums += [num('v31', 'V₃(R = 1) бариона, 8⁴ (эталон — 12⁴, 110 конф.)', float(m.group(1)), 1.027, 0.03, rel=True, fmt='{:.4f}'),
                   num('v32', 'V₃(R = 2)', float(m.group(2)), 1.522, 0.04, rel=True, fmt='{:.4f}')]
    m = re.search(r'R = 1→2 \(L_Y [^)]*\): ([-0-9.]+) ±', out)
    if m: nums.append(num('loc12', 'местный наклон dV₃/dL_Y / σ на R = 1→2 (Δ → 0.866, Y → 1)', float(m.group(1)), 0.81, 0.25, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Большой мир (§25): до ~0.5 фм между кварками — Δ (0.81 ± 0.09), дальше наклон растёт к Y (0.97 ± 0.10, 1.08 ± 0.36), но не доказуемо (отношение наклонов 1.19 ± 0.21 — 0.9σ); закон Y на больших расстояниях — дорого, отложено.']}

# ---------- показы 3+1: объёмы для 3D-вида пульта (show3d) ----------
def _vol_run(script, env):
    import tempfile
    f = _os_.path.join(tempfile.gettempdir(), script.replace('.py', '') + '_vol.npz')
    if _os_.path.exists(f): _os_.remove(f)
    out = _run_script(_S(script), dict(env, VOLSAVE=f))
    if not _os_.path.exists(f): return out, None
    class _Z(dict):
        files = property(lambda self: list(self.keys()))
    with np.load(f) as z: d = _Z({k: z[k] for k in z.files})                                     # прочитать целиком и закрыть файл (Windows не даёт удалить открытый)
    try: _os_.remove(f)
    except OSError: pass
    return out, d

@experiment(id='atom3d31', block='Трек 3+1: показ', title='Показ: водород на решётке счёта в 3D — орбитали 1s, 2s, 2p',
    what='Ядро — событие на узле, поле — (−Δ)⁻¹ решётки счёта, кинетика — точный импульс решётки (машина levels31). Нижние состояния; 2s — единственная комбинация, '
         'не нулевая в ядре, 2p_z — наибольшее ⟨z²⟩ в тройке (поворот внутри вырожденной тройки). Окно 24a₀ мало для точных уровней n = 2 — их даёт levels31.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §26 (48³, a₀/ā = 2: E/Ry = −0.9956, −0.2523, −0.2490 ×3; ⟨r⟩ 1s = 1.502)', cost='~2–3 мин')
def exp_atom3d31(p, region=None):
    import re
    from . import show3d as V
    out, z = _vol_run('atom3d31.py', {}); nums = []; vols = []
    m = re.search(r'E/Ry = ([-0-9.]+) ([-0-9.]+) ([-0-9.]+) ([-0-9.]+) ([-0-9.]+)', out)
    if m:
        E = [float(v) for v in m.groups()]
        nums += [num('e1', '1s: E/Ry (Ридберг −1)', E[0], -1.0, 0.01, rel=True, fmt='{:.4f}'), num('e2p', '2p: E/Ry (−0.25; окно мало)', E[2], -0.25, 0.02, rel=True, fmt='{:.4f}'),
                 num('deg', 'тройка 2p: разброс (куб — своя симметрия: 0)', max(E[2:5]) - min(E[2:5]), 0.0, 1e-3, fmt='{:.1e}')]
    m = re.search(r'1s ([0-9.]+) \(1.5\)', out)
    if m: nums.append(num('r1', '⟨r⟩ 1s / a₀ (1.5)', float(m.group(1)), 1.5, 0.02, rel=True, fmt='{:.3f}'))
    if z is not None:
        A = float(z['A']); nuc = [{'p': [24, 24, 24], 'c': '#e08a74', 'r': 0.7, 'label': 'ядро — условие опыта: неподвижный источник поля на узле решётки счёта (поле — из порядка, Пуассон на срезе)'}]
        for key, t, n in (('s1', '1s', 'основное: шар радиуса ~a₀ = 2ā'), ('s2', '2s', 'узловая сфера при r = 2a₀'), ('pz', '2p_z', 'две доли вдоль z, узловая плоскость z = 0')):
            vols.append(V.volume('водород: ' + t, [V.crop(z[key], 40)], [t + ' — ' + n], 1.0, [dict(nuc[0], p=[20, 20, 20])], 'Плотность |ψ|² на узлах решётки счёта (ā = a₀/2).', nmax=40, common=False, gamma=0.6))
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': ['Показ формы орбиталей; уровни со сходимостью по плотности — levels31 (§12).']}

@experiment(id='h2show31', block='Трек 3+1: показ', title='Показ: молекула H₂ на решётке счёта — плотность, связь, корреляция электронов',
    what='ψ(r1, r2) — точное нижнее состояние на 6D узлах (синглет; машина twoe31), ядра — события на узлах (R = 2ā = 1.4a₀). Показ: ρ двух электронов; '
         'плотность связи ρ_H₂ − ρ_H(A) − ρ_H(B) (атомы на той же решётке); где второй электрон, если первый у ядра A.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §13, §26 (окно 16³, h = 0.7a₀: D_e на этом шаге 0.2045 при отталкивании ядер решёткой; предел по шагу 0.1730)', cost='~3 мин')
def exp_h2show31(p, region=None):
    import re
    from . import show3d as V
    out, z = _vol_run('h2show31.py', {}); nums = []; vols = []
    m = re.search(r'E\(H₂\) = ([-0-9.]+), атом H ([-0-9.]+), D_e = ([-0-9.]+)', out)
    if m: nums += [num('E', 'E(H₂), хартри (окно 16³, h = 0.7a₀)', float(m.group(1)), None, fmt='{:.5f}'), num('De', 'D_e на этом шаге (§13: 0.203 при R = 2ā; предел по шагу 0.1730)', float(m.group(3)), 0.203, 0.03, rel=True, fmt='{:.4f}')]
    m = re.search(r'перенесённый в связь: ([0-9.]+) e; корреляция: .*? = ([0-9.]+)', out)
    if m: nums += [num('q', 'заряд, перенесённый в связь (e)', float(m.group(1)), None, fmt='{:.3f}'), num('corr', 'корреляция: второй электрон у B / у A, если первый у A (без корреляции 1)', float(m.group(2)), None, fmt='{:.2f}')]
    if z is not None:
        k = int(z['k']); c = 8; mk = [{'p': [c - k / 2, c, c], 'c': '#e08a74', 'r': 0.35, 'label': 'ядро A — условие опыта (событие на узле)'}, {'p': [c + k / 2, c, c], 'c': '#e08a74', 'r': 0.35, 'label': 'ядро B — условие опыта (событие на узле)'}]
        vols += [V.volume('H₂: плотность двух электронов', [z['rho']], ['ρ(r) = 2Σ|ψ(r, r2)|²'], 1.0, mk, 'Ядра — красные. Окно 6D — 16³ узлов на электрон (h = 0.7a₀).', common=False, gamma=0.6),
                 V.volume('H₂: плотность связи', [z['bondp'], z['bondm']], ['ρ_H₂ − ρ_A − ρ_B > 0: заряд пришёл в связь', '< 0: откуда ушёл'], 1.0, mk, 'Разность с двумя атомами H на той же решётке.', common=True, gamma=0.7),
                 V.volume('H₂: корреляция', [z['cond']], ['где второй электрон, если первый у ядра A'], 1.0, mk, 'Электроны избегают друг друга: второй чаще у ядра B.', common=False, gamma=0.6)]
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': ['Точные D_e со сходимостью по шагу — twoe31 (§13: −0.8 %).']}

@experiment(id='scatshow31', block='Трек 3+1: показ', title='Показ: рассеяние пакета на решётке счёта во времени',
    what='Пакет (k₀ = 1 вдоль z) пролетает мимо центра Юкавы того же оператора (машина scat31): кадры |ψ|² и в конце — рассеянная часть ψ − ψ_своб (сферическая волна).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §14, §26 (72³ — показ: сечение 0.923 от непрерывного; большое окно scat31 — 0.982)', cost='~30 с')
def exp_scatshow31(p, region=None):
    import re
    from . import show3d as V
    out, z = _vol_run('scatshow31.py', {}); nums = []; vols = []
    m = re.search(r'норма ([0-9.]+), полное сечение ([0-9.]+) против непрерывного ([0-9.]+)', out)
    if m: nums += [num('norm', 'норма (точная эволюция)', float(m.group(1)), 1.0, 1e-6, fmt='{:.8f}'), num('sig', 'полное сечение / непрерывное (окно 72³)', float(m.group(2)) / float(m.group(3)), 0.923, 0.03, rel=True, fmt='{:.3f}')]
    if z is not None:
        t = z['times']; fr = list(z['frames']); lab = ['t = %.1f' % v if v >= 0 else 'рассеянная часть ψ − ψ_своб (своя шкала)' for v in t]
        c = int(z['Ng']) // 2
        vols.append(V.volume('рассеяние пакета', fr[:-1], lab[:-1], 1.0, [{'p': [c, c, c], 'c': '#e08a74', 'r': 0.6, 'label': 'центр рассеяния — условие опыта (поле Юкавы того же оператора)'}], 'Пакет идёт вдоль z (синяя ось).', nmax=36, common=True, gamma=0.5))
        vols.append(V.volume('рассеянная волна', fr[-1:], lab[-1:], 1.0, [{'p': [c, c, c], 'c': '#e08a74', 'r': 0.6, 'label': 'центр рассеяния — условие опыта (поле Юкавы того же оператора)'}], 'ψ − ψ_своб после пролёта: сферическая волна от центра.', nmax=36, common=False, gamma=0.5))
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': []}

def _slit_scene(wall, z_screen_idx, src_idx, extra=()):
    """сцена двухщелевого опыта для 3D: «твёрдое» = стенка со щелями + плоскость экрана; маркеры — источник пакета и пр. (индексы узлов окна)."""
    solid = wall.copy(); solid[:, :, z_screen_idx] = True
    mk = [{'p': list(src_idx), 'c': '#e3b640', 'r': 1.6, 'label': 'источник: отсюда стартует пакет (летит вдоль z)'}] + list(extra)
    return solid, mk

@experiment(id='twoslit31', block='Трек 3+1: показ', title='Двухщелевой опыт на решётке счёта: полосы, одна щель — без полос, Кирхгоф тем же чтением',
    what='Пакет (k₀ = 1.5 вдоль z) на стенку толщины 10ā с двумя щелями (3×16ā, центры ±6ā); экран — поток j_z через плоскость за всё время. Кинетика — точный импульс решётки. '
         'Контроль: одна щель, стенка без щелей (утечка: точный импульс нелокален). Эталон — дифракция Кирхгофа от тех же щелей со спектром пакета, читаем в той же полосе |y| ≤ 3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §26 (корреляция с Кирхгофом 0.9987 / 0.9994; шаг полос 21.42 против 21.41; видность 0.984; утечка 1.3·10⁻⁵)', cost='~6 мин')
def exp_twoslit31(p, region=None):
    import re
    from . import show3d as V
    out, z = _vol_run('twoslit31.py', {'NF': '12'}); nums = []; vols = []; series = []
    c = [float(v) for v in re.findall(r'корреляция ([0-9.]+)', out)]
    if len(c) >= 2: nums += [num('c2', 'две щели: корреляция картины с Кирхгофом', c[0], 1.0, 0.01, fmt='{:.4f}'), num('c1', 'одна щель: корреляция с Кирхгофом', c[1], 1.0, 0.01, fmt='{:.4f}')]
    m = re.search(r'шаг полос: решётка ([0-9.]+), Кирхгоф ([0-9.]+).*?видность центральной полосы ([0-9.]+)', out)
    if m: nums += [num('dx', 'шаг полос: решётка / Кирхгоф', float(m.group(1)) / float(m.group(2)), 1.0, 0.02, rel=True, fmt='{:.4f}'), num('vis', 'видность центральной полосы', float(m.group(3)), None, fmt='{:.3f}')]
    m = re.search(r'\(утечка\).*?прошло ([0-9.e+-]+)', out)
    if m: nums.append(num('leak', 'стенка без щелей: прошло (нелокальность точного импульса)', float(m.group(1)), None, fmt='{:.1e}'))
    if z is not None:
        x = z['x'].tolist(); n2 = lambda a: (a / a.max()).tolist()
        series = [{'title': 'Экран: две щели — решётка счёта и Кирхгоф', 'xlabel': 'x (ā)', 'lines': [{'name': 'решётка', 'x': x, 'y': n2(z['Ix2']), 'style': 'dots'}, {'name': 'Кирхгоф', 'x': x, 'y': n2(z['ref2'])}]},
                  {'title': 'Экран: одна щель (левая) — полос нет', 'xlabel': 'x (ā)', 'lines': [{'name': 'решётка', 'x': x, 'y': n2(z['Ix1']), 'style': 'dots'}, {'name': 'Кирхгоф', 'x': x, 'y': n2(z['ref1'])}]}]
        fr = list(z['frames']); t = z['times']; sh = fr[0].shape
        Nx, Ny, Nz = sh; sol, mk = _slit_scene(z['wall'], Nz // 2 + 50, (Nx // 2, Ny // 2, Nz // 2 - 55))
        vols.append(V.volume('двухщелевой опыт: пакет во времени', fr, ['t = %.1f' % v for v in t], 1.0, mk, 'Источник — жёлтый шар; пакет идёт вдоль z (синяя ось) на стенку (серая) с двумя щелями; за стенкой — две волны и их интерференция; дальняя серая плоскость — экран.',
                             nmax=40, common=False, gamma=0.45, solid=sol))
        iw = int(np.nonzero(z['wall'].any((0, 1)))[0].max()) + 2                                           # первый слой за стенкой
        vols.append(V.volume('за стенкой: две волны и полосы (своя шкала)', [f[:, :, iw:] for f in fr[4:]], ['t = %.1f' % v for v in t[4:]], 1.0, [], 'Только область за стенкой (z за щелями), шкала — своя для каждого кадра: видно, как из двух щелей выходят две волны и складываются в полосы.',
                             nmax=54, common=False, gamma=0.5))
        I2 = z['I2']; I1 = z['I1']; scr = np.zeros(sh, np.float32); scr1 = np.zeros(sh, np.float32); iz = sh[2] - 30
        scr[:, :, iz - 1:iz + 2] = np.maximum(I2, 0)[:, :, None]; scr1[:, :, iz - 1:iz + 2] = np.maximum(I1, 0)[:, :, None]
        vols.append(V.volume('экран: картина I(x, y)', [scr, scr1], ['две щели — полосы', 'одна щель — полос нет'], 1.0, [], 'Поток через экран за всё время (плоскость z = 50).', nmax=40, common=False, gamma=0.7, solid=z['wall']))
    return {'numbers': nums, 'series': series, 'volumes': vols, 'notes': ['Стенка — 10 узлов: точный импульс решётки нелокален, сквозь стенку в 2 узла «прыгает» 8·10⁻³ — полосы портились бы интерференцией с утечкой.']}

@experiment(id='observer31', block='Показ 3+1 (3D)', title='Две щели с наблюдателем и стирателем: полосы гаснут ровно настолько, насколько путь помечен (V² + D² ≤ 1)',
    what='У частицы — спин; в левой щели поле поворачивает его на угол θ (метка пути), правая не трогает. Метку не читают — картина tr F; различимость меток D — из опыта '
         '«только левая щель». Стиратель: метку читают вдоль y — в каждой половине полосы возвращаются (полосы и антиполосы), сумма — картина без полос.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §27 (θ = 0 / 0.5π / π: V = 0.97 / 0.57 / 0.33, D = 0 / 0.82 / 0.90; стиратель при θ = π: 0.79 / 0.96)', cost='~8 мин')
def exp_observer31(p, region=None):
    import re
    from . import show3d as V
    out, z = _vol_run('observer31.py', {}); nums = []; vols = []; series = []
    rows = re.findall(r'θ = ([0-9.]+)π: .*?D = ([0-9.]+); видность без чтения метки V = ([0-9.]+); V² \+ D² = ([0-9.]+).*?V₊ = ([0-9.]+), V₋ = ([0-9.]+)', out)
    R = {float(a): tuple(map(float, r)) for a, *r in rows}
    if 0.0 in R: nums.append(num('v0', 'θ = 0 (метки нет): видность полос', R[0.0][1], 0.966, 0.03, fmt='{:.3f}'))
    if 1.0 in R: nums += [num('v1', 'θ = π (метка): видность без чтения метки', R[1.0][1], 0.335, 0.08, fmt='{:.3f}'), num('d1', 'θ = π: различимость путей D', R[1.0][0], 0.896, 0.05, fmt='{:.3f}'),
                          num('e1', 'θ = π: стиратель — лучшая половина', max(R[1.0][3], R[1.0][4]), 0.959, 0.05, fmt='{:.3f}')]
    if R: nums.append(num('eng', 'max V² + D² по θ (Энглерт: ≤ 1)', max(r[2] for r in R.values()), None, fmt='{:.3f}'))
    if z is not None:
        x = z['x'].tolist(); I = z['th1']; nm = lambda a: (a / I[0].max()).tolist()
        series = [{'title': 'θ = π: экран без чтения метки и с чтением вдоль y (стиратель)', 'xlabel': 'x (ā)', 'lines': [{'name': 'метку не читают', 'x': x, 'y': nm(I[0])},
                   {'name': 'метка «+y»', 'x': x, 'y': nm(I[1]), 'style': 'dots'}, {'name': 'метка «−y»', 'x': x, 'y': nm(I[2]), 'style': 'dots'}]},
                  {'title': 'θ = 0: метки нет — полосы', 'xlabel': 'x (ā)', 'lines': [{'name': 'экран', 'x': x, 'y': (z['th0'][0] / z['th0'][0].max()).tolist()}]}]
        if 'frames' in z.files:
            Nx, Ny, Nz, d_, w_, hg, zw_, wt_, zs_, z0_ = [float(v) for v in z['geo']]; Nx, Ny, Nz = int(Nx), int(Ny), int(Nz)
            src = (Nx // 2, Ny // 2, Nz // 2 + int(z0_)); fld = {'p': [Nx // 2 - d_ / 2, Ny // 2, Nz // 2 + zw_ + wt_ / 2], 'c': '#a891e0', 'r': 1.4, 'label': 'поле метки: в левой щели спин поворачивается (наблюдатель)'}
            sol, mk = _slit_scene(z['wall'], Nz // 2 + int(zs_), src, [fld])
            vols.append(V.volume('установка и пакет (θ = π)', list(z['frames']), ['t = %.1f' % v for v in z['times']], 1.0, mk,
                                 'Источник — жёлтый; стенка с двумя щелями и экран — серые; фиолетовый — поле в левой щели, которое помечает путь (поворачивает спин).', nmax=48, common=False, gamma=0.45, solid=sol))
        F = z['F1']; ep = np.array([1, 1j]) / np.sqrt(2); em = np.array([1, -1j]) / np.sqrt(2)
        pl = [np.einsum('xyaa->xy', F).real, np.einsum('a,xyab,b->xy', ep.conj(), F, ep).real, np.einsum('a,xyab,b->xy', em.conj(), F, em).real]
        vols.append(V.volume('экран при θ = π: незнание метки и стиратель', [np.maximum(q, 0)[:, :, None] for q in pl], ['метку не читают — полос почти нет', 'метка «+y» — полосы', 'метка «−y» — антиполосы'],
                             1.0, [], 'Сумма двух нижних картин — ровно верхняя: «облако без полос» — это незнание метки.', nmax=96, common=True, gamma=0.8))
    return {'numbers': nums, 'series': series, 'volumes': vols, 'notes': ['Метка неполная (время в щели у частей пакета разное) — поэтому D < 1 и V² + D² чуть меньше 1.']}

@experiment(id='hom31', block='Показ 3+1 (3D)', title='Обмен: опыт Хонга — Оу — Манделя на решётке счёта — бозоны слипаются, фермионы расходятся',
    what='Две одинаковые частицы летят навстречу на делитель (барьер с прохождением ½ — условие опыта). Без взаимодействия — симметризованное произведение одночастичных волн: '
         'бозоны (+) уходят вместе (совпадений нет), фермионы (−) всегда расходятся, различимые — ½. Задержка одной частицы — кривая провала.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §27 (при одновременном приходе: бозоны 0.0003, фермионы 0.9997, различимые 0.5000; провал = ½(1 ∓ e^{−Δ²/4σ²}))', cost='~25 с')
def exp_hom31(p, region=None):
    import re
    from . import show3d as V
    out, z = _vol_run('hom31.py', {}); nums = []; vols = []; series = []
    m = re.search(r'бозоны ([0-9.]+) \(провал ХОМ → 0\), фермионы ([0-9.]+) \(→ 1\), различимые ([0-9.]+)', out)
    if m: nums += [num('b', 'совпадения у бозонов при одновременном приходе (ХОМ → 0)', float(m.group(1)), 0.0, 0.01, fmt='{:.4f}'), num('f', 'у фермионов (→ 1)', float(m.group(2)), 1.0, 0.01, fmt='{:.4f}'),
                   num('d', 'у различимых (|T|⁴ + |R|⁴ = ½)', float(m.group(3)), 0.5, 0.01, fmt='{:.4f}')]
    m = re.search(r'задержка   \+20 ā: совпадения — бозоны ([0-9.]+) \(½\(1 − e\^\{−Δ²/4σ²\}\) = ([0-9.]+)\)', out)
    if m: nums.append(num('d20', 'бозоны при задержке 20ā / ½(1 − e^{−Δ²/4σ²})', float(m.group(1)) / float(m.group(2)), 1.0, 0.02, rel=True, fmt='{:.4f}'))
    if z is not None:
        r = z['rows']; series = [{'title': 'Совпадения против задержки', 'xlabel': 'задержка (ā)', 'lines': [{'name': 'бозоны', 'x': r[:, 0].tolist(), 'y': r[:, 1].tolist()},
                  {'name': 'фермионы', 'x': r[:, 0].tolist(), 'y': r[:, 2].tolist()}, {'name': 'различимые', 'x': r[:, 0].tolist(), 'y': r[:, 3].tolist(), 'style': 'dots'}]}]
        fr = z['frames']; ts = z['ts']; st = z['st']                                          # st: [статистика, x1, x2, t]
        for k, nm in ((0, 'бозоны'), (1, 'фермионы')):
            vols.append(V.volume('ХОМ, %s: пространство-время (x1, x2, t)' % nm, [st[k] / st[k].max(axis=(0, 1), keepdims=True)], ['ось z — время (каждый момент — своя шкала): пакеты сходятся к центру (делитель) и уходят'], 1.0, [],
                                 'Две частицы на одной прямой — это точка на плоскости (x1, x2): красная ось — где первая, зелёная — где вторая; синяя — время. '
                                 '%s' % ('Бозоны после делителя уходят только в углы «обе слева» и «обе справа» (совпадений нет).' if k == 0 else 'Фермионы после делителя уходят только в углы «одна слева, другая справа».'),
                                 nmax=80, common=True, gamma=0.6))
        for k, nm in ((0, 'бозоны'), (1, 'фермионы')):
            vols.append(V.volume('ХОМ, %s: |ψ(x1, x2)|² во времени' % nm, [f[k][:, :, None] for f in fr], ['t = %.0f' % t for t in ts], 1.0, [],
                                 'Оси: x — первая частица, y — вторая; делитель — в центре. Совпадения — квадранты «одна слева, другая справа» (x1 < 0 < x2 и наоборот).', nmax=80, common=False, gamma=0.6))
    return {'numbers': nums, 'series': series, 'volumes': vols, 'notes': ['Обмен здесь — только симметрия волны по перестановке (Паули / Бозе); взаимодействия между частицами нет.']}

@experiment(id='bell31', block='Трек 3+1: перенос', title='Белл и Renou в 3+1: синглет H₂ из 6D, измерение спина — приборы Штерна — Герлаха из поля, Боб — обмен',
    what='Синглет не задан: нижнее состояние двух электронов H₂ симметрично по r1 ↔ r2 и ниже антисимметричного (триплета) на J — обмен. Спин читает прибор Штерна — Герлаха '
         'на решётке счёта (поле вдоль n с градиентом, счётчики — полупространства) ⇒ элементы измерения M±(n). CHSH и Renou (Боб — идеальный Белл или обмен J + повороты полем + приборы z). '
         'Вещественный мир — поля только в плоскости xz.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §28 (|S| = 2.8073 = 2√2·η², η = 0.996; Renou: 8.42 (Белл руками), 8.38 (Боб — обмен); только xz: 6.75 ≤ 7.66)', cost='~5 мин')
def exp_bell31(p, region=None):
    import re
    out = _run_script(_S('bell31.py'), {'H2K': '4'}); nums = []
    m = re.search(r'J = E_T − E_S = ([0-9.]+) хартри; антисимметричная доля нижнего ([0-9.e+-]+)', out)
    if m: nums += [num('J', 'обмен J = E_T − E_S при R = 2.8a₀ (синглет ниже: J > 0)', float(m.group(1)), 0.146, 0.05, rel=True, fmt='{:.4f}'), num('asym', 'антисимметричная доля нижнего (синглет ⇒ 0)', float(m.group(2)), 0.0, 1e-4, fmt='{:.1e}')]
    m = re.search(r'\|S\| = ([0-9.]+)', out)
    if m: nums.append(num('S', 'CHSH |S| (Цирельсон 2√2 = 2.828; реализм ≤ 2)', float(m.group(1)), 2.8073, 0.005, rel=True, fmt='{:.4f}'))
    m = re.search(r'идеальное измерение Белла \(руками\): T = ([0-9.]+)', out)
    if m: nums.append(num('Tid', 'Renou T, Боб — идеальный Белл (комплексная КМ 8.485)', float(m.group(1)), 8.42, 0.01, rel=True, fmt='{:.4f}'))
    m = re.search(r'Боб — обмен \+ поля \+ приборы z: T = ([0-9.]+)', out)
    if m: nums.append(num('Tex', 'Renou T, Боб — обмен + поля (> 7.66)', float(m.group(1)), 8.38, 0.01, rel=True, fmt='{:.4f}'))
    m = re.search(r'лучший T = ([0-9.]+) \(≤ 7.6605\); с осью y: ([0-9.]+)', out)
    if m: nums += [num('Tre', 'вещественный мир (поля в плоскости xz): лучший T (≤ 7.66)', float(m.group(1)), 6.75, 0.03, rel=True, fmt='{:.4f}'), num('Tc', 'те же приборы + ось y', float(m.group(2)), 8.28, 0.02, rel=True, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Комплексные числа здесь — от поля вдоль третьей оси (y): поля только в плоскости xz дают вещественные приборы, и Renou проваливается.']}

@experiment(id='schwslice11', block='Трек 1+1: масса-дефект, химия, Швингер, цвет, вакуум', title='Аннигиляция на кристалле: масса Швингера из канала «пара → свет → пара» на срезе',
    what='Модель Швингера (КЭД₂, один аромат) на срезе: кварк на счётной цепочке-кольце (точный импульс), закон поля — функция Грина без нулевой моды, море — самосогласованное. '
         'Колебания моря (RPA) с обменом (t-канал, т’Хоофт — пион безмассовый) и с прямым членом Хартри — аннигиляцией (s-канал). Масса бозона μ = √(ω² − k²) по модам k = 2πn/L.',
    params=[], presets={'как в документе': {}}, ref='dirac-doc §69 (кольцо 32, ā = 0.25: μ(m = 0) = 0.94–0.95 → 0.966 при ā = 0.20 (Бергкнофф 1); m/g = 0.1: 1.12 (1.133); 0.5: 1.85 (1.914))', cost='~5 мин')
def exp_schwslice11(p, region=None):
    import re
    out = _run_script(_S('schwslice11.py'), {'RING': '1', 'A': '0.25', 'NS': '32', 'MS': '0,0.1'}); nums = []
    for mg, ref, tol in (('0.00', 0.947, 0.02), ('0.10', 1.122, 0.02)):
        m = re.search(r'm/g = %s: .*?обмен \(т’Хоофт\): ([0-9.]+).*?масса μ = √\(ω² − k²\) по k = 2πn/L: ([0-9.]+) ([0-9.]+)' % mg, out)
        if m: nums.append(num('mu' + mg, 'm/g = %s: масса бозона Швингера с аннигиляцией (Бергкнофф %s)' % (mg, '1.000' if mg == '0.00' else '1.133'), float(m.group(3)), ref, tol, rel=True, fmt='{:.3f}'))
    m = re.search(r'm/g = 0.00: .*?обмен \(т’Хоофт\): ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('pi', 'm = 0, без аннигиляции: низшая пара ω/g = k (пион безмассовый, k = 2π/L)', float(m.group(1)), 2 * math.pi / 8.0 / math.sqrt(2), 0.03, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Масса Швингера целиком из канала аннигиляции: без него — безмассовый пион т’Хоофта, с ним — μ ≈ e/√π (0.95 при ā = 0.25, 0.966 при 0.20 → 1).',
                                                    'Мода k = 0 (поворот конденсата целиком) остаётся без массы: мгновенный закон без нулевой моды её не видит — её массу даёт нулевая мода поля (θ-вакуум), здесь не включена.']}

@experiment(id='onen11', block='Трек 1+1: масса-дефект, химия, Швингер, цвет, вакуум', title='Поправка 1/N к конденсату: жёсткость фазы с кристалла (ГОР) против бозонизации, и почему «0.16 против 1»',
    what='Коулмен: конденсат ∝ L^{−1/N}, наклон −1/(4πf²N), f² = N/4π. На срезе: жёсткость f² по Гелл-Ману — Оуксу — Реннеру (m_π²f² = m|⟨ψ̄ψ⟩|), прямая поправка RPA (квазибозоны) и её отклик через '
         'среднее поле — наклоны по ln L; и та же сумма в непрерывном при тех же L — как далеко до асимптотики.',
    params=[], presets={'как в документе': {}}, ref='dirac-doc §70 (f² = 0.0883 / 0.0830 / 0.0786 при ā = 0.4 / 0.3 / 0.2 против 1/4π = 0.0796; наклон RPA −0.17 / −0.155 / −0.149)', cost='~20 мин')
def exp_onen11(p, region=None):
    import re
    out = _run_script(_S('onen11.py'), {'GOR': '0.4:32,0.3:48,0.2:48', 'NS': '16,24,32'}); nums = []
    f = re.findall(r'ā = ([0-9.]+), L = [0-9.]+: .*?→ m → 0: ([0-9.]+)', out)
    if f: nums.append(num('f2', 'жёсткость f² (ГОР, самый мелкий шаг) / бозонизация 1/4π', float(f[-1][1]) * 4 * math.pi, 1.0, 0.08, rel=True, fmt='{:.3f}'))
    m = re.search(r'наклоны по ln L: прямое ([-0-9. ]+) \(', out)
    if m: nums.append(num('sd', 'наклон прямой поправки RPA по ln L (последний; на этих L — до асимптотики)', float(m.group(1).split()[-1]), -0.155, 0.03, fmt='{:+.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Асимптотический коэффициент Коулмена задаёт жёсткость: 1/(4πf²) = 0.90 / 0.96 / 1.01 при ā = 0.4 / 0.3 / 0.2. Малый наклон RPA на L ≤ 20 — до асимптотики (в непрерывном при тех же L 0.4–0.8) и квазибозонная плотность занижает вклад голдстоуна.']}

@experiment(id='ymtube31', block='Показ 3+1 (3D)', title='Показ: трубка поля Янга — Миллса между кварком и антикварком и «звезда» бариона',
    what='SU(3) на решётке счёта (как ym31). Петля Вильсона в каждом узле мира × плотность действия плакетов: где около неподвижных кварков глюонное поле сильнее вакуумного. '
         'Электрическое поле E² (плакеты с осью слоёв, евклидов знак) — на среднем слое петли. Пара: R = 4 вдоль x; барион: три плеча R = 3 вдоль x, y, z.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §29 (E² в середине трубки +0.0108, за кварком +0.0019, вне −0.0001; шум ±0.003)', cost='~15 мин')
def exp_ymtube31(p, region=None):
    import re
    from . import show3d as V
    out, z = _vol_run('ymtube31.py', {'L': '12', 'NCONF': '160', 'R': '4', 'R3': '3', 'T': '4', 'T3': '3'}); nums = []; vols = []
    m = re.search(r'E² вдоль оси \(x = −2 … R \+ 2\) ([-+0-9. ]+); B²', out)
    if m:
        a = [float(v) for v in m.group(1).split()]; mid = a[2 + 2]; outside = a[0]
        nums += [num('emid', 'E² в середине трубки (x = R/2) — поле сильнее вакуумного (> 0)', mid, 0.0108, 0.004, fmt='{:+.4f}'), num('eout', 'E² за кварком (x = −2): поля нет (≈ 0)', outside, 0.0, 0.004, fmt='{:+.4f}')]
    m = re.search(r'E² поперёк в середине \(x = R/2, d = 0 …\): ([-+0-9. ]+);', out)
    if m:
        pr = [float(v) for v in m.group(1).split()]; nums.append(num('w', 'полуширина трубки: E²(d = 1)/E²(d = 0)', pr[1] / pr[0] if pr[0] else float('nan'), None, fmt='{:.3f}'))
    if z is not None:
        L = int(z['L']); R = int(z['R']); R3 = int(z['R3']); sh = lambda a, c: np.roll(np.roll(np.roll(np.maximum(a, 0), L // 2 - c[0], 0), L // 2 - c[1], 1), L // 2 - c[2], 2)
        Cq = np.array(z['Cq'], float); Cq = 0.5 * (Cq + np.roll(Cq[::-1], R + 1, 0))                                    # симметрии установки: x → R − x (заряды меняются местами)
        Cq = 0.5 * (Cq + np.roll(Cq[:, ::-1], 1, 1)); Cq = 0.5 * (Cq + np.roll(Cq[:, :, ::-1], 1, 2)); Cq = 0.5 * (Cq + Cq.transpose(0, 2, 1))   # y → −y, z → −z, y ↔ z
        C3 = np.array(z['C3'], float); C3 = sum(C3.transpose(pm) for pm in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2))) / 6   # барион: перестановки плеч x, y, z
        q = [{'p': [L // 2 - R // 2, L // 2, L // 2], 'c': '#e08a74', 'r': 0.35, 'label': 'кварк (неподвижный источник — условие опыта)'}, {'p': [L // 2 - R // 2 + R, L // 2, L // 2], 'c': '#55b6d6', 'r': 0.35, 'label': 'антикварк'}]
        vols.append(V.volume('трубка: кварк — антикварк', [sh(Cq, (R // 2, 0, 0))], ['E² между кварками (средний слой петли)'], 1.0, q, 'Глюонное поле собирается в трубку между зарядами — это конфайнмент, его никто не задавал (группа SU(3) и β — условия опыта).', nmax=40, gamma=0.7, thr=110))
        c3 = (L // 2 - R3 // 2,) * 3; b = [{'p': [c3[0] + (R3 if i == 0 else 0), c3[1] + (R3 if i == 1 else 0), c3[2] + (R3 if i == 2 else 0)], 'c': '#e08a74', 'r': 0.35, 'label': 'кварк %d' % (i + 1)} for i in range(3)]
        b.append({'p': list(c3), 'c': '#e3b640', 'r': 0.3, 'label': 'соединение плеч (узел петли)'})
        vols.append(V.volume('барион: три кварка', [np.roll(np.roll(np.roll(np.maximum(C3, 0), c3[0], 0), c3[1], 1), c3[2], 2)], ['E² вокруг трёх кварков'], 1.0, b, 'Поле трёх кварков (плечи вдоль x, y, z). На этих расстояниях — закон Δ (§25). Карты усреднены по симметриям установки.', nmax=40, gamma=0.7, thr=110))
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': ['Шум: 160 конфигураций; карта — отношение средних ⟨W·s⟩/⟨W⟩ − ⟨s⟩.']}

@experiment(id='clockshow31', block='Показ 3+1 (3D)', title='Показ: часы из счёта на изогнутом срезе — у дыры идут медленнее (3D)',
    what='Мир — вложенный Шварцшильд (M = 0.5 — условие опыта). Часы неподвижных наблюдателей — счёт интервала (как clock31); каждая точка — часы, цвет — замедление 1 − τ̂/Δ. '
         'Рядом — теория 1 − √(1 − 2M/r) в тех же точках. Дыра — в стороне −x.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §21, §29 (6 миров, 1909 часов: замедление 0.0789 ± 0.0011 у дыры и 0.0533 ± 0.0008 дальше; теория 0.0805 / 0.0539)', cost='~2 мин')
def exp_clockshow31(p, region=None):
    import re
    from . import show3d as V
    out, z = _vol_run('clockshow31.py', {}); nums = []; vols = []
    m = re.search(r'ближе к дыре .*? ([0-9.]+) ± [0-9.]+, дальше .*? ([0-9.]+) ± [0-9.]+; теория \(Шварцшильд\) ([0-9.]+) / ([0-9.]+); κ_Φ = ([0-9.]+)', out)
    if m:
        a, b_, ta, tb, k = map(float, m.groups())
        nums += [num('near', 'замедление часов у дыры / теория', a / ta, 1.0, 0.04, rel=True, fmt='{:.3f}'), num('far', 'вдали / теория', b_ / tb, 1.0, 0.04, rel=True, fmt='{:.3f}'), num('k', 'κ_Φ (ОТО → 1)', k, 1.0, 0.1, rel=True, fmt='{:.3f}')]
    if z is not None:
        P = z['P']; r0 = float(z['r0']); Rs = float(z['Rs']); n = 40; G1 = np.zeros((n,) * 3); G2 = np.zeros((n,) * 3)
        ij = np.clip(((P - np.array([r0, 0, 0]) + Rs) / (2 * Rs) * n).astype(int), 0, n - 1)
        lo = min(float(np.min(z['th'])), float(np.percentile(z['slow'], 2))) - 1e-3                                   # от общего нуля: видна разница «у дыры — вдали»
        for (i, j, k), a, t in zip(ij, z['slow'], z['th']): G1[i, j, k] = max(a - lo, 0); G2[i, j, k] = t - lo
        mk = [{'p': [-3, n / 2, n / 2], 'c': '#e08a74', 'r': 1.0, 'label': 'к дыре: центр r = 0 — в стороне −x (на расстоянии %.0f)' % r0}]
        vols.append(V.volume('часы из счёта: замедление', [G1, G2], ['каждая точка — часы (счёт интервала)', 'теория 1 − √(1 − 2M/r) в тех же местах'], 1.0, mk,
                             'Цвет — насколько часы отстают сверх самых быстрых (ярче — сильнее). Ближе к дыре (−x) — медленнее. Одна шкала для счёта и теории.', nmax=40, common=True, gamma=1.0, thr=2))
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': []}

@experiment(id='arrow31', block='Трек 3+1: перенос', title='Стрела времени: нет в ядре (мир симметричен по t), нет в законе (обратим), есть в начальном условии (энтропия растёт прочь от начала)',
    what='1) Отражение t → −t переводит кристалл в себя (1+1 и 3+1) и порядок — в обратный. 2) Пакет на решётке счёта в беспорядочном поле вперёд и назад — возврат точный. '
         '3) Грубая энтропия (ячейки 4³) от сосредоточенного состояния растёт в обе стороны по времени: стрела — «прочь от момента малой энтропии» (начала роста мира).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §30 (совпало 1.000000 событий; возврат 1·10⁻¹³; S(t) = S(−t) до 10⁻¹⁴; с импульсом — растёт в обе стороны)', cost='~30 с')
def exp_arrow31(p, region=None):
    import re
    out = _run_script(_S('arrow31.py'), {}); nums = []
    m = re.findall(r'совпало ([0-9.]+) событий', out)
    if m: nums.append(num('sym', 'доля событий, переходящих в себя при t → −t (1+1 и 3+1, минимум)', min(map(float, m)), 1.0, 1e-9, fmt='{:.6f}'))
    m = re.search(r'возврат ‖ψ − ψ₀‖ = ([0-9.e+-]+)', out)
    if m: nums.append(num('rev', 'закон движения: вперёд и назад — возврат', float(m.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    m = re.search(r'\|S\(t\) − S\(−t\)\| ≤ ([0-9.e+-]+)', out)
    if m: nums.append(num('Ssym', 'грубая энтропия: |S(t) − S(−t)| (растёт в обе стороны)', float(m.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    m = re.search(r'S\(0\) = ([0-9.]+); вперёд S\(\+t\) = ([0-9. ]+);', out)
    if m: nums.append(num('dS', 'рост грубой энтропии за t = 34 (от сосредоточенного начала)', float(m.group(2).split()[-1]) - float(m.group(1)), None, fmt='{:+.2f}'))
    ser = []; m = re.search(r'ряд: t = ([0-9. ]+); S\+ = ([0-9. ]+); S− = ([0-9. ]+)', out)
    if m:
        t_, a_, b_ = ([float(v) for v in g.split()] for g in m.groups()); S0 = re.search(r'S\(0\) = ([0-9.]+)', out); s0 = [float(S0.group(1))] if S0 else []
        ser = [{'title': 'Грубая энтропия S(t): от момента малой энтропии растёт в обе стороны', 'xlabel': 'время t (назад < 0 < вперёд)',
                'lines': [{'name': 'вперёд S(+t)', 'x': [0.0] * len(s0) + t_, 'y': s0 + a_}, {'name': 'назад S(−t)', 'x': [0.0] * len(s0) + [-v for v in t_], 'y': s0 + b_}], 'marks': [0.0], 'markname': 'момент малой энтропии (t = 0)'}]
    return {'numbers': nums, 'series': ser, 'notes': ['Стрела времени здесь — граничное условие (мир растёт от момента малой энтропии), а не свойство ядра или закона движения.']}

@experiment(id='lepton31', block='Трек 3+1: перенос', title='Масса лептона без конфайнмента: от одного кулона электрон массы не получает (α_c ≈ 3.3 ≫ 1/137)',
    what='Уравнение щели на решётке счёта (как у кварков, gap31), но закон КЭД Ṽ = 4πα/q², один заряд, голая масса 0. Кулон масштабно-инвариантен: щель есть только при α > α_c. '
         'Ищем α_c и смотрим α = 1/137.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §31 (16³: щели нет до α = 3.2, есть с 3.4; при α = 1/137 конденсат 10⁻¹⁴ — ноль)', cost='~1 мин')
def exp_lepton31(p, region=None):
    import re
    out = _run_script(_S('lepton31.py'), {'ALPHAS': '0.0072974,1.0,2.0,3.0,3.2,3.4,3.6,4.0,5.0'}); nums = []
    R = {float(a): float(c) for a, c in re.findall(r'α = ([0-9.]+): конденсат ⟨ψ̄ψ⟩ = ([-+0-9.e]+)', out)}
    a0 = [a for a in R if a < 0.01]
    if a0: nums.append(num('c137', 'α = 1/137: конденсат (масса от взаимодействия)', abs(R[a0[0]]), 0.0, 1e-8, fmt='{:.1e}'))
    if 3.2 in R and 3.4 in R: nums += [num('c32', 'α = 3.2: конденсат (ниже α_c)', abs(R[3.2]), 0.0, 1e-4, fmt='{:.1e}'), num('c34', 'α = 3.4: конденсат (выше α_c)', abs(R[3.4]), 0.0107, 0.5, rel=True, fmt='{:.2e}')]
    ks = sorted(R); ser = [{'title': 'Конденсат (масса от взаимодействия) против связи α: ноль до α_c ≈ 3.3; α = 1/137 — у самого начала оси', 'xlabel': 'α',
            'lines': [{'name': '|⟨ψ̄ψ⟩| на решётке счёта 16³', 'x': ks, 'y': [abs(R[a]) for a in ks]}], 'marks': [3.3], 'markname': 'α_c ≈ 3.3'}] if R else []
    return {'numbers': nums, 'series': ser, 'notes': ['Ковариантная КЭД в лестнице даёт α_c = π/3 ≈ 1.05 (Миранский) — другое приближение, но и оно ≫ 1/137: масса электрона — не от его заряда.']}

@experiment(id='su3_31', block='Трек 3+1: перенос', title='Почему SU(3) — из окна? Кубический кристалл 3+1 есть, но тень несёт только «двойника» Лоренца: внутренней группы в 3+1 нет (✗)',
    what='1) Кубический кристалл (θ = 2cos 2π/7) 3+1: форма θt² − r², тень 8-мерна, плотность = объём шара / 7⁴, бусты из Z[θ] точно. 2) Буст мира — поворот тени; '
         'внутренняя группа обязана коммутировать с Лоренцем (Коулмен — Мандула). Считаем алгебру Ли замыкания образа Лоренца в тени и коммутант образа. '
         '3) Сопряжение Галуа (три вложения → три цвета?) — переводит ли порядок в порядок.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §32 (замыкание: so(4) у золотого, so(4)⊕so(4) у кубического; внутренних поворотов в 3+1 — 0; в 1+1 — U(1))', cost='~20 с')
def exp_su3_31(p, region=None):
    import re
    out = _run_script(_S('su3_31.py'), {}); nums = []
    d = re.search(r'плотность, кубический: .*?\(отношение ([0-9.]+) ± ([0-9.]+)\)', out)
    if d: nums.append(num('dens', 'кубический кристалл 3+1: плотность / (объём шара тени / 7⁴)', float(d.group(1)), 1.0, 0.03, rel=True, fmt='{:.3f}'))
    b = re.search(r'тень сохраняет длину до ([0-9.e+-]+) → в окне (\d+) из (\d+)', out)
    if b: nums += [num('boost', 'буст из Z[θ]: изменение длины тени (кристалл → в себя)', float(b.group(1)), 0.0, 1e-10, fmt='{:.1e}'),
                   num('inwin', 'буст: доля событий, оставшихся в окне', int(b.group(2)) / int(b.group(3)), 1.0, 1e-12, fmt='{:.4f}')]
    R = {(f.split()[0], dd): (int(a), int(c)) for f, dd, a, c in re.findall(r'(золотое|кубическое) Q\S+\s*(?:\S+\s*)?, (\d)\+1: .*?алгебра Ли размерности (\d+) .*?внутренних поворотов (\d+)', out)}
    if ('золотое', '3') in R: nums += [num('lieg', 'золотой 3+1: замыкание образа Лоренца в тени — размерность (so(4) = 6)', R[('золотое', '3')][0], 6, 0.5),
                                      num('intg', 'золотой 3+1: внутренних поворотов тени (коммутируют с Лоренцем)', R[('золотое', '3')][1], 0, 0.5)]
    if ('кубическое', '3') in R: nums += [num('liec', 'кубический 3+1: замыкание образа Лоренца — размерность (so(4)⊕so(4) = 12; so(8) = 28)', R[('кубическое', '3')][0], 12, 0.5),
                                         num('intc', 'кубический 3+1: внутренних поворотов тени — места для SU(3) нет', R[('кубическое', '3')][1], 0, 0.5)]
    if ('золотое', '1') in R: nums.append(num('int11', 'контроль 1+1 (золотой): внутренних поворотов — U(1) есть', R[('золотое', '1')][1], 1, 0.5))
    c = re.search(r'контроль прибора: .*?внутренних поворотов (\d+)', out)
    if c: nums.append(num('ctrl', 'контроль прибора: две одинаковые копии тени — внутренний поворот находится (so(2))', int(c.group(1)), 1, 0.5))
    g = [float(v) for v in re.findall(r'вложение [12] .*?— ([0-9.]+)', out)]
    if g: nums.append(num('galois', 'сопряжения Галуа: доля «времениподобных» пар (порядок не переносится)', max(g), 0.0, 1e-12, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Тень несёт компактного «двойника» группы Лоренца (буст мира — поворот тени); с ним коммутируют только растяжения '
            'на единицы поля (инфляция ×τ), но не повороты. Значит, цвет — не направление в тени: SU(3) остаётся условием опыта.']}

@experiment(id='glueball31', block='Трек 3+1: перенос', title='Щель масс Янга — Миллса: глюбол 0⁺⁺ и 2⁺⁺ на решётке счёта (числовое свидетельство щели, задача Клэя)',
    what='SU(3) на решётке счёта (как ym31), β = 5.7. Оператор 0⁺⁺ — сумма пространственных плакетов по слою на 4 уровнях сглаживания, 2⁺⁺ — разности плоскостей; '
         'корреляция слоёв, обобщённая задача на собственные значения → эффективная масса. Эталон — тот же прибор (действие Вильсона, β = 5.7) и непрерывный предел.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §33 (эталон: am₀₊₊ = 0.98 ± 0.04 при β = 5.7, GF11; непрерывный m/√σ: 0⁺⁺ 3.65 ± 0.11, 2⁺⁺ 5.15 ± 0.21)', cost='~1 мин (с сохранёнными конфигурациями), иначе ~20 мин')
def exp_glueball31(p, region=None):
    import re, os
    dat = os.path.join(_WORK, 'glueball', 'b57_L10.npz')
    out = _run_script(_S('glueball31.py'), {'LOAD': dat} if os.path.exists(dat) else {'L': '8', 'NCONF': '400', 'NTH': '100'}); nums = []
    m = {k: [(float(a), float(b)) for a, b in re.findall(r'Δt=\d: ([-0-9.]+) ± ([0-9.na]+)', ln)] for k, ln in re.findall(r'^(0\+\+|2\+\+): (.*)$', out, re.M)}
    if m.get('0++'): nums += [num('g0', '0⁺⁺: am на полке Δt = 2 (эталон тем же прибором, β = 5.7: 0.98 ± 0.04)', m['0++'][1][0], 0.98, 0.15, rel=True, fmt='{:.3f}'),
                              num('g01', '0⁺⁺: am на Δt = 1 (сверху — примесь возбуждений)', m['0++'][0][0], None, fmt='{:.3f}'),
                              num('g0r', '0⁺⁺: m/√σ на полке (тот же прибор: 0.98/0.405 = 2.42; непрерывный 3.65 — у β = 5.7 «провал» Вильсона)', m['0++'][1][0] / 0.405, 2.42, 0.15, rel=True, fmt='{:.2f}'),
                              num('gap', 'щель: am₀₊₊ / ошибка (сколько σ от нуля)', m['0++'][1][0] / max(m['0++'][1][1], 1e-9), None, fmt='{:.0f}')]
    if m.get('2++'): nums.append(num('g2', '2⁺⁺: am на Δt = 1 (полки на этой статистике нет; непрерывный 5.15√σ = 2.09)', m['2++'][0][0], None, fmt='{:.3f}'))
    ser = []
    if m.get('0++') and m.get('2++'):
        z, t2 = m['0++'][:2], m['2++'][:2]
        ser = [{'title': 'Эффективная масса глюболов am(Δt) (Δt = 3 и дальше тонут в шуме): 0⁺⁺ далеко от нуля — щель масс', 'xlabel': 'Δt (слои)',
                'lines': [{'name': '0⁺⁺: значение и края ошибки', 'x': [1, 1, 1, 2, 2, 2], 'y': [z[0][0] - z[0][1], z[0][0], z[0][0] + z[0][1], z[1][0] - z[1][1], z[1][0], z[1][0] + z[1][1]], 'style': 'dots'},
                          {'name': '2⁺⁺', 'x': [1, 2], 'y': [a for a, _ in t2], 'style': 'dots'}, {'name': '0⁺⁺ эталон тем же прибором (β = 5.7)', 'x': [1, 2], 'y': [0.98, 0.98]},
                          {'name': 'ноль (щели нет)', 'x': [1, 2], 'y': [0.0, 0.0]}]}]
    return {'numbers': nums, 'series': ser, 'notes': ['Счёт — свидетельство щели (лёгчайшее возбуждение вакуума глюонов имеет массу > 0), не доказательство (задача Клэя требует доказательства).',
            'На грубой решётке β = 5.7 0⁺⁺ лежит в известном «провале» действия Вильсона (2.4√σ против непрерывных 3.65√σ) — сравниваем тем же прибором.']}

@experiment(id='doublers31', block='Трек 3+1: перенос', title='Блок Д, шаги Д2–Д2б: Дирак из порядка на решётке счёта — удвоители либо тяжёлые, либо плоские; лёгких релятивистских нет (✗ «удвоители = кварки»)',
    what='Кинетика 3+1 — точный импульс (Фурье) — выбрана, а не выведена. Здесь — оператор самого порядка «общее будущее» в ближайших слоях кристалла на узлах счёта '
         '(тот же срез, что у dirac31): его ядро по сдвигу, символ (разрешение), первый порядок из того же ядра — нули в углах зоны и скорость частиц в углах. '
         'Д2б: первый порядок без сглаживания — ориентированная связь «узел среза → событие следующего слоя»: массы угловых состояний (волновой пакет на узлах; эталон тем же прибором — соседская разность).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §34–35 (ядро локально; L/p² = 0.87 при p = 0.78; скорость в углу 0.09; Д2б: масса² углов 0.23–0.44 (k = 1: 0.40, k = 2: 0.26, k = 3: 0.27), у соседской разности 0)', cost='~2 мин (с кэшем среза), иначе ~5 мин')
def exp_doublers31(p, region=None):
    import re, os
    cache = os.path.join(_WORK, 'doublers', 'slice_r1_h12_R75_L.npz'); os.makedirs(os.path.dirname(cache), exist_ok=True)
    out = _run_script(_S('doublers31.py'), {'QKEY': 'Q_1.5', 'QT': '1.5,3.0', 'FKEY': 'F_1.5', 'KEEPF': '1', 'KEEPL': '1', 'CACHE': cache}); nums = []
    f = re.search(r'доля веса на сдвигах \|d\|∞ ≥ 3: ([0-9.]+)', out)
    if f: nums.append(num('loc', 'ядро оператора порядка: доля веса дальше 2 шагов (локально)', float(f.group(1)), 0.0, 0.05, fmt='{:.3f}'))
    r = re.search(r'разрешение: L/p² вдоль оси при p = [0-9. ]+: ([0-9. ]+)', out)
    if r:
        v = [float(x) for x in r.group(1).split()]; nums += [num('res1', 'символ порядка L/p² при p = 0.78/ā (верен на длинных волнах)', v[1], 0.87, 0.05, rel=True, fmt='{:.2f}'),
                                                           num('res3', 'L/p² при p = 2.35/ā (мягок у края зоны; точный импульс дал бы 1)', v[4], None, fmt='{:.2f}')]
    z = re.search(r'\|s\| в 8 углах зоны \{0, π\}³ — ([0-9e+\-. ]+)\(', out)
    if z: nums.append(num('zero', 'первый порядок из порядка: |s| в 8 углах зоны (теорема — ноль)', max(float(x) for x in z.group(1).split()), 0.0, 1e-12, fmt='{:.0e}'))
    v = re.search(r'по оси с импульсом π — ([0-9.]+), по осям с 0 — ([0-9.]+)', out)
    if v: nums += [num('vpi', 'скорость частицы в углу (π,0,0) по оси с π, доля скорости в нуле (наивная решётка — 1)', float(v.group(1)), None, fmt='{:.3f}'),
                   num('v0', 'та же частица по осям с 0', float(v.group(2)), None, fmt='{:.3f}')]
    k = re.search(r'k = 1: ([0-9.]+) \(([0-9.]+)\); k = 2: ([0-9.]+) \(([0-9.]+)\); k = 3: ([0-9.]+) .*?m = ([0-9.]+)/ā', out)
    if k: nums += [num('mk1', 'Д2б: масса² углов с одной компонентой π (связь F из порядка; соседская — 0)', float(k.group(1)), 0.40, 0.15, rel=True, fmt='{:.3f}'),
                   num('mk2', 'Д2б: масса² углов с двумя π', float(k.group(3)), 0.26, 0.2, rel=True, fmt='{:.3f}'),
                   num('mk3', 'Д2б: масса² угла (π, π, π)', float(k.group(5)), 0.27, 0.2, rel=True, fmt='{:.3f}'),
                   num('mmin', 'наименьшая масса угла, в 1/ā (масштаб шага — тяжёлые)', float(k.group(6)), None, fmt='{:.2f}')]
    cn = re.findall(r'(?:00π|0π0|π00|0ππ|π0π|ππ0|πππ): [0-9.\-]+ / ([0-9.\-]+)', out)
    if cn: nums.append(num('mnaive', 'эталон тем же прибором: масса² углов у соседской разности (удвоители безмассовы)', max(abs(float(x)) for x in cn), 0.0, 0.01, fmt='{:.3f}'))
    vv = re.findall(r'^   (ближайший слой|слой T = 3), (все отношения|только связи) \(([0-9.]+) на узел\): масса² ([-0-9.]+); скорость² у угла ([-0-9.]+)', out, re.M)
    for lay, kind, nper, m2_, v2_ in vv:
        if kind == 'только связи': nums.append(num('lk' + ('1' if lay.startswith('ближ') else '3'), f'связи порядка, {lay} ({nper} на узел): масса² угла (π,0,0) / скорость² у угла = {float(m2_):.3f} / {float(v2_):.3f}',
                                                  float(m2_), None, fmt='{:.3f}'))
    if len(vv) == 4: nums.append(num('nolight', 'ни в одном варианте угол не лёгкий и не быстрый одновременно: max(min(масса², 1 − скорость²))', max(min(float(m2_), 1 - float(v2_)) for *_, m2_, v2_ in vv), None, fmt='{:.2f}'))
    ser = []; a = re.search(r'\|s\(p\)\| вдоль оси при тех же p: ([0-9. ]+);', out)
    if r and a:
        ps = [0.25 + k * (math.pi - 0.25) / 11 for k in range(0, 12, 2)]; sv = [float(x) for x in a.group(1).split()]
        ser = [{'title': 'Первый порядок вдоль оси: из порядка (мягкий) против наивного соседского sin p и точного импульса p', 'xlabel': 'p (в 1/ā)',
                'lines': [{'name': '|s(p)| из порядка (ближайшие слои)', 'x': ps, 'y': sv}, {'name': 'sin p (соседи — удвоитель в π)', 'x': ps, 'y': [math.sin(x) for x in ps]},
                          {'name': 'p (точный импульс — без удвоителя, нелокален)', 'x': ps, 'y': ps}]}]
    return {'numbers': nums, 'series': ser, 'notes': ['Сглаженный оператор «общее будущее» решает только длинные волны (|p| ≲ 1/ā); его первый порядок обнуляется в углах, но частицы там почти без скорости.',
            'Несглаженная связь «узел → событие ближайшего слоя» даёт одну безмассовую частицу и тяжёлые углы (как член Вильсона); со слоем толще (связи порядка в 3+1 тянутся вдоль конуса: '
            '38 на узел при T = 3) углы безмассовые, но без скорости — плоские. Выбор слоя — не из порядка; но лёгких и релятивистских угловых частиц нет ни в одном варианте: '
            '«удвоители = кварки и лептон» — ✗.']}

@experiment(id='vacpol31', block='Трек 3+1: перенос', title='Поляризация вакуума морем Дирака на решётке счёта: Юлинг и сдвиг 2s — нужна локальная кинетика с тяжёлыми удвоителями (как у порядка)',
    what='Отклик моря Дирака (знак спектра) на внешний заряд: χ(q) → Π(q) = 4πα|χ|/q², Π_R = Π(0) − Π(q). Три кинетики: точный импульс (стандарт 3+1, нелокален), '
         'соседская разность (8 удвоителей), Вильсон (локальный, одна лёгкая частица, удвоители тяжёлые — как оператор порядка с ближайшим слоем, §35). Эталон — Юлинг.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §36 (Вильсон/Юлинг 0.90 → 0.93 → 0.96 при mā = 1/4 → 1/8 → 1/16; соседская ×8; точный импульс — нелокальный разрыв, Карстен — Смит)', cost='~1 мин')
def exp_vacpol31(p, region=None):
    import re
    out = _run_script(_S('vacpol31.py'), {'NP': '192', 'MS': '0.0625'}); nums = []
    w = re.search(r'Вильсон \(1 лёгкая \+ тяжёлые\): ([0-9. ]+); отношение к Юлингу: ([0-9. ]+)', out); n_ = re.search(r'отношение к Юлингу на q/m ≥ 2: ([0-9. ]+)', out)
    e = re.search(r'точный импульс\): ([0-9. ]+)', out); u = re.search(r'Юлинг:\s+([0-9. ]+)', out); qm = re.search(r'q/m: ([0-9. ]+)', out)
    if w: rw = [float(x) for x in w.group(2).split()]; nums.append(num('wil', 'Вильсон (одна лёгкая): Π_R / Юлинг при q/m ≥ 2, mā = 1/16 (→ 1 с mā → 0: 0.90, 0.93 при 1/4, 1/8)', float(np.mean(rw[3:])), 1.0, 0.08, rel=True, fmt='{:.3f}'))
    if n_: rn = [float(x) for x in n_.group(1).split()]; nums.append(num('nai', 'соседская разность (8 удвоителей): Π_R / Юлинг — бег константы ×8', float(np.mean(rn)), 8.0, 0.05, rel=True, fmt='{:.2f}'))
    if e and u: re_ = np.array([float(x) for x in e.group(1).split()]); ru = np.array([float(x) for x in u.group(1).split()]); nums.append(num('exa', 'точный импульс (стандарт 3+1): Π_R / Юлинг — нелокальный разрыв на краю зоны (должно быть 1)', float(np.mean(re_[3:] / ru[3:])), None, fmt='{:.0f}'))
    s2 = re.search(r'сдвиг 2s водорода −27.13 МГц × ([0-9.]+) = ([-0-9.]+) МГц', out)
    if s2: nums.append(num('lamb', 'вклад поляризации вакуума в сдвиг 2s водорода, МГц (Юлинг −27.13; решётка mā = 1/16)', float(s2.group(2)), -27.13, 0.08, rel=True, fmt='{:.2f}'))
    ser = []
    if w and n_ and u and qm:
        q_ = [float(x) for x in qm.group(1).split()]; ru = [float(x) for x in u.group(1).split()]; wv = [float(x) for x in w.group(1).split()]
        nv = [float(x) / 8 for x in re.search(r'соседская \(8 удвоителей\): ([0-9. ]+);', out).group(1).split()]
        ser = [{'title': 'Поляризация вакуума Π_R(q)/α: Юлинг, Вильсон (одна лёгкая частица), соседская разность / 8', 'xlabel': 'q/m',
                'lines': [{'name': 'Юлинг (эталон)', 'x': q_, 'y': ru}, {'name': 'Вильсон — как оператор порядка с ближайшим слоем', 'x': q_, 'y': wv, 'style': 'dots'},
                          {'name': 'соседская разность ÷ 8 (8 удвоителей)', 'x': q_, 'y': nv, 'style': 'dots'}]}]
    return {'numbers': nums, 'series': ser, 'notes': ['Точный импульс (стандарт атомов 3+1) для отклика моря непригоден: разрыв на краю зоны даёт нелокальный вклад (Карстен — Смит, 1979). '
            'Для поляризации нужна локальная кинетика с одной лёгкой частицей — ровно то, что дал порядок с ближайшим слоем (§35); с лёгкими удвоителями бег α был бы ×8 — опыт это исключает.']}

@experiment(id='localkin31', block='Трек 3+1: перенос', title='Кварки и лептон на локальной кинетике: граница «киральность против локальности» — масса лептона не защищена (δm ≈ 0.8α/ā)',
    what='Те же уравнения щели (кварки — gap31, лептон — lepton31) при двух кинетиках: точный импульс (киральный, нелокальный) и Вильсон (локальный, удвоители тяжёлые — как оператор порядка с ближайшим слоем). '
         'Масса лептона в p = 0 от собственного заряда и конденсат кварков (минус свободное море) при двух шагах.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §37 (лептон: точный импульс — 0; Вильсон — δm = 0.80α при α = 1/137, 0.84α при 0.1; кварки: −0.0082 → −0.0087 сходится, Вильсон −0.18 → −0.29 не сходится)', cost='~30 с')
def exp_localkin31(p, region=None):
    import re
    out = _run_script(_S('localkin31.py'), {}); nums = []
    L = {k: [float(x) for x in v.split(', ')] for k, v in re.findall(r'лептон, кинетика (\w+): .*?: ((?:[-0-9.e+]+, )*[-0-9.e+]+)   ', out)}
    Q = {k: [float(x) for x in v.split(', ')] for k, v in re.findall(r'кварки, кинетика (\w+): .*?: ([-+0-9., ]+) σ', out)}
    if 'exact' in L: nums.append(num('lexa', 'лептон, точный импульс (киральный): масса от заряда при α = 1/137 (ноль)', abs(L['exact'][1]), 0.0, 1e-8, fmt='{:.0e}'))
    if 'wilson' in L: nums += [num('lwil', 'лептон, локальная кинетика: δm/α при α = 1/137 (масса от заряда, не защищена)', L['wilson'][1] / 0.0072974, 0.80, 0.05, rel=True, fmt='{:.3f}'),
                               num('lwil1', 'то же при α = 0.1: δm/α', L['wilson'][2] / 0.1, 0.84, 0.05, rel=True, fmt='{:.3f}')]
    if 'exact' in Q: nums.append(num('qexa', 'кварки, точный импульс: конденсат при a√σ = 0.35 (сходится: −0.0082 при 0.5)', Q['exact'][1], -0.0087, 0.05, rel=True, fmt='{:+.4f}'))
    if 'wilson' in Q: nums.append(num('qwil', 'кварки, локальная кинетика: отношение конденсатов a√σ = 0.35 / 0.5 (1 — сходится; растёт — расходится)', Q['wilson'][1] / Q['wilson'][0], None, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Дилемма Нильсена — Ниномии в чистом виде: киральная схема (точный импульс) верна для конденсата и нулевой массы, но ломает отклик моря (§36); '
            'локальная (как у порядка) верна для отклика моря, но масса лептона от собственного заряда — δm ≈ 0.8α/ā, масштаб шага: без защиты киральностью лёгкий лептон требует подгонки.',
            'В решёточной физике выход — операторы Гинспарга — Вильсона (стенка в дополнительном измерении, Каплан): точная киральность, одна лёгкая частица, локальность.']}

@experiment(id='arith31', block='Трек 3+1: перенос', title='Где «тройка»: арифметика кристалла по модулю 2 — четыре Лоренц-инвариантных подкристалла 1 + 3, тройку связывает Z₃ инфляции ×τ',
    what='Кристалл Z[τ]⁴ распадается на 256 подкристаллов (классы координат по модулю 2, кольцо F₄). Бусты из Z[τ] и повороты куба переставляют классы; инфляция ×τ (единственное, '
         'что коммутирует с Лоренцем, §32) — тоже. Считаем порядок τ по модулю p, орбиты группы Лоренца на классах, инвариантные классы и действие инфляции на них.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §38 (порядок τ mod 2 — 3 (Фибоначчи по модулю 2 — период 3); 20 орбит, 4 одноэлементные; Z₃ переставляет 3 из них по кругу)', cost='~2 мин')
def exp_arith31(p, region=None):
    import re
    out = _run_script(_S('arith31.py'), {}); nums = []
    o = re.search(r'золотое τ: p = 2 → (\d+); p = 3 → (\d+)', out); c = re.search(r'кубическое θ: p = 2 → (\d+)', out)
    if o: nums += [num('ord2', 'порядок τ на классах по модулю 2 (Фибоначчи mod 2: период 3)', int(o.group(1)), 3, 0.5), num('ord3', 'то же по модулю 3', int(o.group(2)), 8, 0.5)]
    if c: nums.append(num('ordc', 'кубический кристалл: порядок θ по модулю 2 (тройки нет)', int(c.group(1)), 7, 0.5))
    r = re.search(r'орбиты группы Лоренца кристалла на 256 классах: (\d+) орбит, размеры \[([0-9, ]+)\]', out)
    if r: sz = [int(x) for x in r.group(2).split(',')]; nums += [num('norb', 'орбит группы Лоренца на 256 классах', int(r.group(1)), 20, 0.5), num('ninv', 'Лоренц-инвариантных подкристаллов (одноэлементных орбит)', sz.count(1), 4, 0.5)]
    k = re.search(r'коммутирует с бустами и поворотами на всех классах: (\w+)', out)
    if k: nums.append(num('comm', 'инфляция ×τ коммутирует с Лоренцем на классах (1 — да)', 1.0 if k.group(1) == 'True' else 0.0, 1.0, 0.1))
    z = re.search(r'инфляция ×τ на них: (.*)', out)
    if z:
        cyc = z.group(1).count('→') == 4 and '(0, 0, 0, 0) → (0, 0, 0, 0)' in z.group(1); nums.append(num('z3', 'инфляция на четырёх инвариантных: ноль на месте, три по кругу (1 — да)', 1.0 if cyc else 0.0, 1.0, 0.1))
    f = re.search(r'в этих классах: (.*?); в среднем', out)
    if f: fr = [float(x.split()[-1]) for x in f.group(1).split(', (')]; nums.append(num('pop', 'доля событий в инвариантных классах / (1/256) — среднее (заселены как все)', float(np.mean(fr)) * 256, 1.0, 0.25, rel=True, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Факты [замер]: по модулю 2 у золотого кристалла ровно 4 подкристалла, которые все бусты и повороты переводят в себя; три из них — прямая u = (1, τ², τ², τ²) '
            '(изотропная по модулю 2), их по кругу переставляет инфляция ×τ — Z₃, коммутирующая с Лоренцем. У кубического кристалла тройки нет (порядок 7).',
            'Гипотеза [не проверена]: это зародыш «лептон + три цвета» (1 + 3, как у Пати — Салама) с центром Z₃ группы SU(3). Нужна динамика, которая держит частицу в своём подкристалле, и непрерывная SU(3) из Z₃ — пока нет ни того, ни другого.']}

@experiment(id='classes31', block='Трек 3+1: перенос', title='Шаг 1а: видит ли порядок классы по модулю 2 — связи с чётной разностью невозможны (середина), но частицу в «тройке» L не держат',
    what='Мир ядра (ромб ρ = 4): классы разности связанных событий по модулю 2; доля связей и отношений с разностью в L (Лоренц-инвариантная тройка §38), чётность счёта интервала, классы по длине связи.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §39 (связи с разностью ≡ 0 — 0 (теорема середины); в L — 2.95 % против 1.6 % случайно; самые короткие связи — 0 % в L)', cost='~1 мин')
def exp_classes31(p, region=None):
    import re
    out = _run_script(_S('classes31.py'), {}); nums = []
    a = re.search(r'связи ([0-9.]+), все отношения ([0-9.]+); разность ≡ 0 \(случайно [0-9.]+\): связи ([0-9.]+)', out)
    if a: nums += [num('zero', 'связи с чётной разностью (теорема: середина — событие между)', float(a.group(3)), 0.0, 1e-12, fmt='{:.4f}'),
                   num('inL', 'доля связей с разностью в L (случайно 0.0156)', float(a.group(1)), None, fmt='{:.4f}')]
    b = re.findall(r'τ ∈ \[([0-9.]+), ([0-9.]+)\]: связей \d+, в L ([0-9.]+)', out)
    if b: nums.append(num('short', 'самые короткие связи (ближайший слой): доля в L (частицу в тройке не держат)', float(b[0][2]), 0.0, 0.01, fmt='{:.3f}'))
    m = re.search(r'взаимная информация .*?: ([0-9.]+) бит', out)
    if m: nums.append(num('mi', 'взаимная информация «класс разности ↔ чётность счёта», бит', float(m.group(1)), None, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Порядок «видит» чётность через середины (у связи разность не бывает чётной), но его шаги — особенно самые короткие (икосаэдрические направления (1/τ², 1/τ, 1)) — в L не попадают: динамики, держащей частицу в «тройке», порядок не даёт (✗ 1а).']}

@experiment(id='wall31', block='Трек 3+1: перенос', title='Шаг 2: стенка на краю окна тени (Каплан/Шамир) — тень «тонкая»: ~2 шага связи поперёк окна при любой плотности, экспоненциального подавления массы нет',
    what='Шаг связи по миру — это и шаг по тени (сопряжение разности); поперечник окна в шагах — «толщина» дополнительного измерения L_s. Эталон механизма — стенка Шамира: масса лёгкой моды |1 − M|^{L_s}.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §40 (L_s = 2.1 / 1.8 / 1.8 при ρ = 4 / 16 / 64)', cost='~1 мин')
def exp_wall31(p, region=None):
    import re
    out = _run_script(_S('wall31.py'), {}); nums = []
    L = [float(x) for x in re.findall(r'L_s = 2r/шаг тени ≈ ([0-9.]+)', out)]
    if L: nums += [num('ls4', 'толщина тени в шагах связи L_s при ρ = 4', L[0], None, fmt='{:.2f}'), num('ls64', 'L_s при ρ = 64 (не растёт с плотностью)', L[-1], None, fmt='{:.2f}'),
                   num('lsr', 'отношение L_s(ρ = 64)/L_s(ρ = 4) (1 — толщина не растёт)', L[-1] / L[0], 1.0, 0.3, rel=True, fmt='{:.2f}')]
    w = re.search(r'L_s = 12: масса лёгкой моды ([0-9.e+-]+) \(\|1 − M\|\^\{L_s\} = ([0-9.e+-]+)\)', out)
    if w: nums.append(num('sham', 'эталон Шамира: масса лёгкой моды / |1 − M|^{L_s} при L_s = 12', float(w.group(1)) / float(w.group(2)), 1.0, 0.05, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Сопряжение Галуа: чем короче шаг в мире, тем длиннее в тени, а окно растёт с той же скоростью — толщина ~2 шага при любой плотности. Малая масса от стенки потребовала бы подгонки M ≈ 1 (✗ 2 как естественный механизм).']}

@experiment(id='inner31', block='Трек 3+1: перенос', title='Шаг 1б: полная внутренняя группа на классах по модулю 2 — конечная; на тройке L — тетраэдр A₄ (группа поколений, не цвета); непрерывной SU(3) нет',
    what='Точная линейная алгебра над F₄: все линейные и полулинейные преобразования классов, коммутирующие с бустами и поворотами; неподвижные классы; действие на L.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §41 (централизатор: алгебра размерности 2, 12 обратимых; полулинейных — 0; неподвижные — прямая L; на L — Z₃, со сдвигами — A₄, порядок 12)', cost='~5 с')
def exp_inner31(p, region=None):
    import re
    out = _run_script(_S('inner31.py'), {}); nums = []
    a = re.search(r'алгебра размерности (\d+) .*?обратимых — (\d+)', out); b = re.search(r'обратимых (\d+)\s*$', out, re.M); c = re.search(r'подпространство размерности (\d+)', out); d = re.search(r'группа на L порядка (\d+)', out)
    if a: nums += [num('dim', 'размерность алгебры-централизатора над F₄', int(a.group(1)), 2, 0.5), num('inv', 'обратимых элементов централизатора', int(a.group(2)), 12, 0.5)]
    if b: nums.append(num('semi', 'полулинейных (с сопряжением Галуа) — коммутирующих', int(b.group(1)), 0, 0.5))
    if c: nums.append(num('fix', 'размерность неподвижных классов (прямая L)', int(c.group(1)), 1, 0.5))
    if d: nums.append(num('a4', 'порядок группы на L (сдвиги V₄ ⋊ Z₃ = A₄ — 12)', int(d.group(1)), 12, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['Внутренняя группа арифметики конечна; непрерывной SU(3) не возникает. A₄ (неприводимые 1, 1′, 1″, 3) — известная группа поколений лептонов (Ма — Раджасекаран): тройка из арифметики больше похожа на поколения, чем на цвет [гипотеза].']}

@experiment(id='phason31', block='Трек 3+1: перенос', title='Шаг 3: скаляр из порядка — сдвиг окна (фазон) ненаблюдаем: кристаллы с разными сдвигами локально неразличимы, Хиггса в ядре нет',
    what='Миры ядра с разными сдвигами окна: число событий, связи на внутреннее событие, доля коротких связей, медиана собственного времени связи.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §42 (обобщённые сдвиги: 112.7 / 113.8 / 110.5 связей ±1.2–1.6; короткие 0.117–0.119; особый сдвиг 0 — 0.100)', cost='~1 мин')
def exp_phason31(p, region=None):
    import re
    out = _run_script(_S('phason31.py'), {}); nums = []
    rows = [(float(a), float(b), float(c), float(e)) for a, b, c, e in re.findall(r'\|s\| = ([0-9.]+) .*?связей на внутреннее событие ([0-9.]+) ± ([0-9.]+); доля связей с τ < 0.35: ([0-9.]+)', out)]
    gen = [r_ for r_ in rows if r_[0] > 0.1]
    if len(gen) >= 2:
        lk = [g[1] for g in gen]; er = max(g[2] for g in gen); sh = [g[3] for g in gen]
        nums += [num('lk', 'обобщённые сдвиги: разброс связей на событие / ошибка (≲ 2 — неразличимы)', (max(lk) - min(lk)) / (er * math.sqrt(2)), None, fmt='{:.2f}'),
                 num('sh', 'обобщённые сдвиги: разброс доли коротких связей', max(sh) - min(sh), 0.0, 0.01, fmt='{:.3f}')]
    if rows and rows[0][0] < 0.1: nums.append(num('s0', 'особый сдвиг 0 (симметричный центр): доля коротких связей', rows[0][3], None, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Глобальный фазон — как сдвиг всего мира: ненаблюдаем; у ядра нет энергии, которая выбрала бы вакуум. Скаляр-Хиггс в ядре не возникает — его пришлось бы добавить правилом (✗ 3 в ядре).']}

@experiment(id='gen31', block='Трек 3+1: перенос', title='Пункты 1–2: «копий» в кристалле ровно 4 = 1 + 3 (только через двойку); динамика расщепляет тройку по золотой лестнице 1 : τ : τ²',
    what='1) Лоренц-инвариантные подкристаллы по модулю n = 2, 3, 4, 5 (перебор классов). 2) «Ловушка»: частоты связей порядка с разностью u, τu, τ²u (члены тройки, §38) и их собственное время.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §43 (инвариантных: 4 / 1 / 4 / 1 при n = 2 / 3 / 4 / 5; связи u / τu / τ²u: 1.91 / 1.04 / 0 %, собственное время 0.687 / 1.112 / 1.799 — отношения τ)', cost='~1 мин')
def exp_gen31(p, region=None):
    import re
    out = _run_script(_S('gen31_copies.py'), {'NS': '2,3,4,5', 'HW': '9'}); nums = []   # ↺ 24 окт.: исходный скрипт перезаписан К7а, пересобран по §43 (gen31_copies.py)
    inv = {int(a): int(b) for a, b in re.findall(r'n = (\d+): классов \d+, инвариантных (\d+)', out)}
    for n_, e_ in ((2, 4), (3, 1), (4, 4), (5, 1)):
        if n_ in inv: nums.append(num('inv%d' % n_, 'Лоренц-инвариантных подкристаллов по модулю %d' % n_, inv[n_], e_, 0.5))
    a = re.search(r'2\. связи \(\d+\): доля разностей u / τu / τ²u = ([0-9.]+) / ([0-9.]+) / ([0-9.]+) .*?медиана собственного времени ([0-9.]+) / ([0-9.]+)', out)
    b = re.search(r'все отношения \(\d+\): .*?медиана собственного времени ([0-9.]+) / ([0-9.]+) / ([0-9.]+)', out)
    if a: nums += [num('fu', 'связи с разностью u / τu / τ²u: доля u (%)', 100 * float(a.group(1)), None, fmt='{:.2f}'), num('ft2', 'доля τ²u у связей (слишком длинный шаг — между есть событие)', float(a.group(3)), 0.0, 1e-9, fmt='{:.4f}')]
    if b: nums += [num('r1', 'собственное время τu / u (золотая лестница: τ = 1.618)', float(b.group(2)) / float(b.group(1)), 1.618, 0.01, rel=True, fmt='{:.3f}'),
                   num('r2', 'собственное время τ²u / τu', float(b.group(3)) / float(b.group(2)), 1.618, 0.01, rel=True, fmt='{:.3f}')]
    pp = re.search(r'отражение одной оси x → −x: совпало ([0-9.]+)', out); ii = re.search(r'инверсия r → −r: совпало ([0-9.]+)', out)
    if pp: nums.append(num('P', 'чётность: отражение оси переводит мир в себя (доля; слабое нарушает P максимально)', float(pp.group(1)), 1.0, 1e-9, fmt='{:.6f}'))
    if ii: nums.append(num('Pi', 'инверсия r → −r', float(ii.group(1)), 1.0, 1e-9, fmt='{:.6f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Совпадающие копии дают U(N) с N руками; со сдвигом окна копии Лоренц переводит друг в друга. Естественных копий ровно 4 = 1 + 3 (только через двойку).',
            'Динамика порядка тройку не вырождает: члены — шаги длиной 1 : τ : τ² (инфляция). Как поколения — лестница масс ×τ, а для лептонов она не сходится (§31): ✗ как поколения лептонов.',
            'Ядро точно симметрично относительно P (и T, §30): нарушение чётности (слабое) из ядра не выходит — только новым правилом или спонтанным нарушением.']}

@experiment(id='chiral31', block='Трек 3+1: перенос', title='Киральность на золотом кристалле: ручность связи зависит от системы отсчёта; ковариантная — у пути из 4 связей (det), точная; хиральных подрешёток нет; ядро L = R',
    what='Наследник chirality-doc (архив). 1) Ручность связи f(d) = ΔxΔyΔz(Δx² − Δy²)(Δy² − Δz²)(Δz² − Δx²): повороты куба, зеркало, бусты кристалла. 2) Ковариантная ручность пути из 4 связей — '
         'знак det[d₁ d₂ d₃ d₄]: бусты, зеркало, доля левых. 3) (parity31, А) Лоренц-инвариантные подрешётки по модулю p, не сохраняемые отражением.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §46 (связь: поворот 0, зеркало 1, буст 0.48–0.53; путь: буст 1.0000, зеркало 1.0000, левых 0.5000; хиральных подрешёток p ≤ 13 — 0)', cost='~1 мин')
def exp_chiral31(p, region=None):
    import re
    out = _run_script(_S('chiral31.py'), {}); nums = []
    a = re.search(r'повороты куба \(24\): .*?max ([0-9.]+); отражения \(24\): min ([0-9.]+)', out)
    if a: nums += [num('rot', 'ручность связи: смена при поворотах куба (0)', float(a.group(1)), 0.0, 1e-9, fmt='{:.4f}'), num('mir', 'смена при зеркале (1)', float(a.group(2)), 1.0, 1e-9, fmt='{:.4f}')]
    b = re.search(r'буст вдоль x \(\+1 шаг\): ручность сохранилась у ([0-9.]+)', out)
    if b: nums.append(num('bst', 'ручность связи сохранилась при бусте кристалла (0.5 — зависит от системы отсчёта)', float(b.group(1)), 0.5, 0.1, rel=True, fmt='{:.3f}'))
    c = re.findall(r'буст вдоль [xyz]: знак det сохранился у ([0-9.]+)', out); d = re.search(r'зеркало x → −x: знак сменился у ([0-9.]+)', out); e = re.search(r'левых \(det < 0\) ([0-9.]+)', out)
    if c: nums.append(num('pbst', 'путь из 4 связей: знак det сохранился при бустах (ковариантная ручность)', min(float(x) for x in c), 1.0, 1e-9, fmt='{:.4f}'))
    if d: nums.append(num('pmir', 'путь: знак det сменился при зеркале', float(d.group(1)), 1.0, 1e-9, fmt='{:.4f}'))
    if e: nums.append(num('plr', 'путь: доля левых (ядро P-симметрично — 0.5)', float(e.group(1)), 0.5, 0.05, rel=True, fmt='{:.4f}'))
    out2 = _run_script(_S('parity31.py'), {'PART': 'A'}); ch = [int(x) for x in re.findall(r'не держит отражение x → −x: (\d+)', out2)]
    if ch: nums.append(num('chsub', 'хиральных Лоренц-инвариантных подрешёток по модулю p = 2…13', sum(ch), 0, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['Ручность отдельной связи (как в chirality-doc) — не физическая: бусты кристалла переворачивают её у половины связей (там — перешкалирование, здесь — Лоренц).',
            'Ковариантная ручность есть — у пути из 4 связей (знак определителя), точно. Но ядро поровну даёт левые и правые; хиральных подрешёток нет: нарушение P — выбор одного бита ориентации (руками) или спонтанно.']}

@experiment(id='aoki31', block='Трек 3+1: перенос', title='Спонтанное нарушение чётности: фаза Аоки у вильсоновской (как у порядка) кинетики при сильной связи — два вакуума ±⟨ψ̄iγ₅ψ⟩ ниже симметричного',
    what='Машина щели (струна 8πσ/q⁴, C_F), кинетика Вильсона r = 1 (как оператор порядка с ближайшим слоем, §35). Решения без и с псевдоскалярной затравкой и их энергия вакуума Хартри — Фока; '
         'по голой массе m₀ и связи a√σ = 1.5, 2.0.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §47 (a√σ = 2: m₀ ∈ [−4, −2] — вакуумы с P ниже, ⟨ψ̄iγ₅ψ⟩ до ±0.79, ΔE = −0.026 при m₀ = −2.8; a√σ = 1.5 — P = 0 везде)', cost='~2 мин')
def exp_aoki31(p, region=None):
    import re
    out = _run_script(_S('parity31.py'), {'PART': 'B', 'ASQ': '1.5,2.0', 'M0': '-1.0,-2.8,-3.0,-4.2'}); nums = []
    blocks = re.split(r'Б\. фаза Аоки: струна σ \(a√σ = ', out)[1:]
    for b in blocks:
        asq = float(b.split(',')[0]); rows = {float(m): (float(pp), float(de)) for m, pp, de in re.findall(r'm₀ = ([-+0-9.]+): .*?⟨ψ̄iγ₅ψ⟩ = ([-+0-9.]+) \(невязка .*?ΔE = ([-+0-9.]+)', b)}
        if -2.8 in rows:
            if asq > 1.9: nums += [num('p20', 'a√σ = 2, m₀ = −2.8: |⟨ψ̄iγ₅ψ⟩| в вакууме с нарушенной P', abs(rows[-2.8][0]), 0.79, 0.1, rel=True, fmt='{:.3f}'),
                                   num('de20', 'a√σ = 2, m₀ = −2.8: ΔE = E(с P) − E(без P) (< 0 — основное состояние нарушает P)', rows[-2.8][1], -0.0258, 0.2, rel=True, fmt='{:+.4f}')]
            else: nums.append(num('p15', 'a√σ = 1.5, m₀ = −2.8: |⟨ψ̄iγ₅ψ⟩| (слабее порога — 0)', abs(rows[-2.8][0]), 0.0, 1e-4, fmt='{:.1e}'))
        if -1.0 in rows and asq > 1.9: nums.append(num('pk0', 'a√σ = 2, m₀ = −1 (у лёгкой частицы в нуле): |⟨ψ̄iγ₅ψ⟩| (0 — нарушения нет)', abs(rows[-1.0][0]), 0.0, 1e-4, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Нарушение чётности рождается динамикой: вакуум сам выбирает знак ⟨ψ̄iγ₅ψ⟩ (два вакуума равной энергии, оба ниже симметричного) — у вильсоновской кинетики при сильной связи.',
            'Но — в области удвоителей (m₀ ∈ [−4, −2]), на масштабе шага и в среднем поле (лестница Хартри — Фока); у лёгкой частицы в нуле нарушения нет. В решёточной КХД фаза Аоки — артефакт, сжимающийся при a → 0; '
            'у нас решётка физическая (кристалл), но связь со слабым взаимодействием (низкие энергии, CP почти сохраняется) — не показана.']}

@experiment(id='aoki2f31', block='Трек 3+1: перенос', title='Фаза Аоки с двумя сортами: без смешивания сортов синглет и триплет вырождены; канал аннигиляции (знак из 1+1) выбирает триплет — наблюдаемого нарушения P нет',
    what='Машина щели 8×8 (сорт ⊗ Дирак), струна, кинетика Вильсона, a√σ = 2, m₀ = −2.8. Решения: синглет (u+, d+) — настоящее нарушение P; триплет (u+, d−) — цела P × обмен сортов; без P. '
         'Канал аннигиляции — контакт g_A в синглетном псевдоскаляре (g_A > 0 — знак кристалла в 1+1, dirac-doc §69).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §48 (g_A = 0: E синглета = E триплета = −18.7778; g_A = 0.5, 2: синглет рассыпается (−18.7263), триплет −18.7778 — ниже)', cost='~3 мин')
def exp_aoki2f31(p, region=None):
    import re
    out = _run_script(_S('aoki2f31.py'), {'GA': '0,0.5'}); nums = []
    rows = {float(g): (float(a), float(b), float(c)) for g, a, b, c in re.findall(r'g_A = ([0-9.]+): синглет .*?E = ([-0-9.]+),.*?триплет .*?E = ([-0-9.]+),.*?без P: E = ([-0-9.]+)', out)}
    if 0.0 in rows: nums.append(num('deg', 'без смешивания сортов: |E(синглет) − E(триплет)| (вырождены)', abs(rows[0.0][0] - rows[0.0][1]), 0.0, 1e-6, fmt='{:.1e}'))
    if 0.5 in rows: nums += [num('trip', 'канал аннигиляции g_A = 0.5: E(синглет) − E(триплет) (> 0 — выбран триплет, P цела)', rows[0.5][0] - rows[0.5][1], 0.0515, 0.1, rel=True, fmt='{:+.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['С двумя сортами фаза Аоки ломает симметрию сортов (как пионный конденсат), а не чётность: канал аннигиляции с тем знаком, что дал кристалл в 1+1, утяжеляет синглет. '
            'Нарушение P через Аоки — только в мире с одним сортом; ✗ как источник слабого (V − A).']}

@experiment(id='patterns31', block='Трек 3+1: перенос', title='Узоры и циклы графа: валентность не фиксирована (Лоренц), типов связей мало; по модулю 2 внутренняя группа — A₄ × Z₂², по нечётным p — только числа',
    what='У1: сколько у события ближайших предшественников (связей) в 1+1, 2+1, 3+1 — кристалл против посева той же плотности; сколько разных по длине. '
         'Ц1–Ц2: кристалл по модулю p — коммутант группы Лоренца (внутренняя симметрия), его группа обратимых, орбиты классов и циклы инфляции.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §53 (p = 2: коммутант размерности 6 над F₂, 48 обратимых ≅ A₄ × Z₂²; p = 3, 5, 7, 11, 13: размерность 2; по модулю 3 — 10 орбит по значению формы, циклы инфляции длины 4; начало координат: 2 типа связей)', cost='~3 мин')
def exp_patterns31(p, region=None):
    import re
    out = _run_script(_S('patterns31.py'), {}); nums = []
    c = dict((int(a), int(b)) for a, b in re.findall(r'p = +(\d+) \(.*?\): размер коммутанта (\d+)', out))
    if 2 in c: nums.append(num('c2', 'по модулю 2: размер коммутанта группы Лоренца над F₂ (2 — только числа)', c[2], 6, 0.5))
    odd = [v for k, v in c.items() if k > 2]
    if odd: nums.append(num('codd', 'по нечётным p = 3…13: наибольший размер коммутанта (2 — только числа a + bτ)', max(odd), 2, 0.5))
    u = re.search(r'обратимых элементов коммутанта (\d+);.*?центр (\d+); коммутаторная подгруппа (\d+)', out)
    if u: nums += [num('units', 'по модулю 2: обратимых элементов коммутанта (A₄ × Z₂² — 48)', int(u.group(1)), 48, 0.5),
                   num('center', 'их центр (A₄ × Z₂² — 4)', int(u.group(2)), 4, 0.5)]
    o3 = re.search(r'p = 3: классов \d+; орбит группы Лоренца (\d+).*?циклами длины \[([0-9, ]+)\]', out)
    if o3: nums.append(num('cyc3', 'по модулю 3: наибольшая длина цикла инфляции на орбитах (тройки нет — 4)', max(int(x) for x in o3.group(2).split(',')), 4, 0.5))
    q = re.search(r'начало координат \(3\+1, H = 10\): связей \d+, по инварианту Q: (.*)', out)
    if q: nums.append(num('q0', 'начало координат 3+1: число разных длин связей', len(q.group(1).split(',')), 2, 0.5))
    g = re.findall(r'3\+1, ρ = 2, ромб H = (\d+) .*?кристалл — связей ([0-9.]+)', out)
    if len(g) >= 2: nums.append(num('grow', '3+1: связей у события в ромбе H = 10 / H = 6 (растёт — валентность не фиксирована)', float(g[-1][1]) / float(g[0][1]), None, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Конечная валентность «3 предшественника» несовместима с точной лоренц-инвариантностью кристалла: число связей растёт с областью, как у посева. '
            'Тройка живёт только в арифметике по модулю 2: форма Лоренца там — полный квадрат, и внутренняя группа — A₄ × Z₂² (тетраэдр, наименьшая группа с трёхмерным неприводимым представлением; '
            'конечная подгруппа SO(3) ⊂ SU(3), известна как симметрия поколений лептонов). Совпадение «3 цвета / 8 глюонов» с циклами 3 и 8 опровергнуто: по модулю 3 структура четвёрок.']}

@experiment(id='gen_a4_31', block='Трек 3+1: перенос', title='Г1: A₄ как поколения — 4 копии = 1 + 3 (точно), но динамика порядка A₄ не уважает (p ≈ 0); смешивание TM2 — 2.8σ от опыта',
    what='Четыре копии (классы смежности по прямой L) под A₄ = сдвиги Клейна ⋊ Z₃: разложение характерами. Уважает ли порядок эту симметрию: частоты связей с разностями '
         'из одного класса смежности (χ² против равномерного). Стандартное следствие A₄ для поколений (остаточные Z₃ и Z₂) — TM2 против NuFIT 6.0.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §54 (⟨χ₃, χ₃⟩ = 1; связи: разброс внутри класса 2.1–3.4 от среднего, χ² ≈ 1.5·10⁵ на 192; TM2: sin²θ₁₂ = 0.341 против 0.307 ± 0.012)', cost='~1 мин')
def exp_gen_a4_31(p, region=None):
    import re
    out = _run_script(_S('gen_a4_31.py'), {}); nums = []
    a = re.search(r'⟨χ₃, χ₃⟩ = ([0-9.]+)', out)
    if a: nums.append(num('irr', 'тройка копий неприводима под A₄: ⟨χ₃, χ₃⟩', float(a.group(1)), 1.0, 1e-6, fmt='{:.3f}'))
    b = re.search(r'связи: .*?при ℓ ≠ 0 ([0-9.]+) \(медиана\); χ² = (\d+) на (\d+)', out)
    if b: nums += [num('spread', 'связи: разброс частот внутри класса смежности (0 — A₄ уважается)', float(b.group(1)), None, fmt='{:.2f}'),
                   num('chi2', 'связи: χ² / число степеней свободы (1 — симметрия)', int(b.group(2)) / int(b.group(3)), None, fmt='{:.0f}')]
    c = re.search(r'= 1/\(3cos²θ₁₃\) = ([0-9.]+).*?отклонение ([0-9.]+)σ', out)
    if c: nums.append(num('tm2', 'TM2: sin²θ₁₂ (NuFIT 6.0: 0.307 ± 0.012)', float(c.group(1)), 0.3408, 0.002, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['A₄ × Z₂² — симметрия арифметики (классов), но не динамики: порядок различает члены класса смежности в 2–3 раза. '
            'Как ненарушенная симметрия поколений — ✗; стандартное следствие (TM2) и само по себе в напряжении с опытом (2.8σ).']}

@experiment(id='holo31', block='Трек 3+1: перенос', title='Ц3–Ц4: голономия стрелки тени — плоская или случайная с первой связи (закона площади нет); фазон — абелев, квантован; поворот окна — это буст',
    what='Перенос направления тени по связям тремя способами (левый сдвиг кватернионом, кратчайший поворот, кватернион связи), петли из двух цепочек связей, петля Вильсона против размера. '
         'Фазон: сдвиг окна на тень вектора решётки; некруглое окно (куб) и буст.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §54 (стрелки соседей не скоррелированы: 0.03; П1 — плоский (1e-15); П2: W ≈ 0.25–0.33 при любых размерах; фазон: 100 % совпадений; куб: буст сохраняет 0.82)', cost='~1 мин')
def exp_holo31(p, region=None):
    import re
    out = _run_script(_S('holo31.py'), {}); nums = []
    a = re.search(r'по связям ([-0-9.]+) ±', out)
    if a: nums.append(num('corr', 'корреляция стрелок тени у связанных событий (0 — независимы)', float(a.group(1)), 0.0, 0.1, fmt='{:+.3f}'))
    b = re.search(r'от единицы ≤ ([0-9.e+-]+)', out)
    if b: nums.append(num('flat', 'П1 (левый сдвиг): отклонение голономии от единицы', float(b.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    c = re.search(r'П2 кратчайший поворот: −ln W ∝ τ\^([-0-9.]+)', out)
    if c: nums.append(num('p2', 'П2: показатель −ln W по τ (2 — закон площади, ~0 — насыщение)', float(c.group(1)), 0.0, 0.5, fmt='{:+.2f}'))
    d = re.search(r'совпало событий (\d+) из (\d+)', out)
    if d: nums.append(num('phason', 'фазон: доля совпавших событий после сдвига окна на b* и кристалла на b', int(d.group(1)) / int(d.group(2)), 1.0, 1e-9, fmt='{:.4f}'))
    e = re.findall(r'окно — (шар|куб): событий \d+; после буста тень осталась в окне у ([0-9.]+)', out)
    for nm, v in e: nums.append(num('boost_' + ('ball' if nm == 'шар' else 'cube'), 'окно — %s: доля событий, оставшихся событиями после буста' % nm, float(v), 1.0 if nm == 'шар' else 0.82, 1e-9 if nm == 'шар' else 0.05, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Стрелки тени соседних событий независимы, поэтому любой перенос из них либо плоский (калибровка), либо случайный с первой связи — '
            '«бесконечная связь» без зависимости от размера петли: гладкого поля и струны нет. Свобода среды — сдвиги окна (фазон): абелева, голономия — вектор решётки. '
            'Поворот окна — двойник буста: круглое окно его прячет (точный Лоренц), некруглое ломает Лоренц.']}

@experiment(id='n1_31', block='Трек 3+1: перенос', title='Н1: сорта событий из кристалла (ℓ — метка 1 + 3) неравноправны и на больших расстояниях просто стираются; остаточных подгрупп A₄ нет; принцип калибровки — N и β остаются руками',
    what='А: уцелеет ли в динамике хоть одна подгруппа A₄ (три Z₂ и Z₃) — χ² частот связей. Б: лоренц-инвариантная метка событий ℓ = τ²t + x + y + z (mod 2) — 4 сорта 1 + 3; '
         'матрица связей «сорт → сорт», равноправие тройки, восстановление на больших расстояниях. В: N состояний без общей нумерации — инвариантны только петли.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §55 (χ²/ст. св. 430–840 по связям; доли сортов 0.23/0.28/0.28/0.21; разброс тройки ∝ τ^−1.7, к 0.25 у всех четырёх)', cost='~1 мин')
def exp_n1_31(p, region=None):
    import re
    out = _run_script(_S('n1_31.py'), {}); nums = []
    a = re.search(r'связи: Z₂ \(сдвиг на u\) (\d+); Z₂ \(сдвиг на τu\) (\d+); Z₂ \(сдвиг на τ²u\) (\d+); Z₃ \(×τ\) (\d+)', out)
    if a: nums.append(num('resid', 'наименьший χ²/ст. св. среди подгрупп A₄ по связям (~1 — уцелела)', min(int(x) for x in a.groups()), None, fmt='{:.0f}'))
    b = re.search(r'разброс тройки ∝ τ\^([-0-9.]+)', out)
    if b: nums.append(num('ir', 'разброс тройки сортов по длине интервала: показатель (< 0 — стирается)', float(b.group(1)), -1.67, 0.3, fmt='{:+.2f}'))
    c = re.search(r'плакетка ([-0-9.]+) → ([-0-9.]+)', out)
    if c: nums.append(num('gauge', 'плакетка до/после смены базиса в каждом событии (разность)', abs(float(c.group(1)) - float(c.group(2))), 0.0, 1e-9, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Ни одна подгруппа A₄ не уцелела — схема поколений A₄ (TM2) на кристалле даже не ставится. Сорта ℓ неравноправны вблизи и стираются вдали '
            '(все четыре к 0.25) — это украшение на шаге, а не три лёгких вида частиц (лёгкими они были бы только через удвоители, а те тяжёлые, §35). Минимальная добавка для цвета — '
            'N состояний без общей нумерации (дальше поле на связях выводит принцип калибровки) и β; N = 3 кристалл не выбирает.']}

@experiment(id='charges31', block='Трек 3+1: перенос', title='Н2 + Р5: заряды дислокаций окна — ровно Z₂ × Z₂ (ℓ по модулю 2) в 1+1 и 3+1; ни целых, ни «третей»; носители — струны',
    what='Коинварианты группы Лоренца кристалла на решётке Z[τ]^n (нормальная форма Смита над Z) — все аддитивные заряды бюргерсова вектора, не зависящие от системы отсчёта; '
         'явный заряд ℓ(b), действие растяжения ×τ и отражения P.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §56 (кручение [2, 2], целых 0 — в 1+1 и 3+1; ×τ: 1 → τ → τ²; P на зарядах тождественно)', cost='~5 с')
def exp_charges31(p, region=None):
    import re
    out = _run_script(_S('charges31.py'), {}); nums = []
    for nm, tor, fr in re.findall(r'(1\+1|3\+1): .*?кручение \[([0-9, ]*)\], целых \(U\(1\)\) (\d+)', out):
        order = int(np.prod([int(x) for x in tor.split(',') if x.strip()])) if tor.strip() else 1
        nums += [num('ord' + nm[0], '%s: порядок группы зарядов (кручение; Z₂ × Z₂ — 4)' % nm, order, 4, 0.5), num('free' + nm[0], '%s: целых (U(1)) зарядов' % nm, int(fr), 0, 0.5)]
    return {'numbers': nums, 'series': [], 'notes': ['Единственный заряд дислокаций окна, не зависящий от системы отсчёта, — ℓ(b) по модулю 2 (четыре значения, Z₂ × Z₂); Z₃ растяжения переставляет '
            'три ненулевых, но в саму группу зарядов не входит — дробных «третей» нет, путь «N = 3 из аномалий через заряды окна» закрыт. Носители заряда — струны.']}

@experiment(id='icosian31', block='Трек 3+1: перенос', title='Р2: кристалл на икосианах — группа покоя икосаэдр (60) вместо куба, но внутреннего нет: коммутант над Q — только числа, по модулю 2 — снова A₄ × Z₂²',
    what='Икосианы I (Z-оболочка 2I, ранг 8, решётка E₈) с лоренцевой формой q = τx₀² − |x⃗|²: индекс над Z[τ]⁴, группа покоя (сопряжения единицами), бусты, коммутант Лоренца '
         'над Q и по модулю 2, левые умножения.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §57 (индекс 16; сопряжений 60; Λ² сохраняет I; коммутант над Q — 2; по модулю 2 — 6, обратимых 48 ≅ A₄ × Z₂²; левые умножения сохраняют q у 2 % пар)', cost='~1 мин')
def exp_icosian31(p, region=None):
    import re
    out = _run_script(_S('icosian31.py'), {}); nums = []
    a = re.search(r'индекс \[I : Z\[τ\]⁴\] = (\d+)', out)
    if a: nums.append(num('idx', 'индекс икосианов над Z[τ]⁴', int(a.group(1)), 16, 0.5))
    b = re.search(r'сопряжения x ↦ u x ū — различных (\d+)', out)
    if b: nums.append(num('rest', 'группа покоя икосианового кристалла (икосаэдр — 60)', int(b.group(1)), 60, 0.5))
    c = re.search(r'над Q: размерность (\d+)', out)
    if c: nums.append(num('commQ', 'коммутант Лоренца над Q (2 — только числа)', int(c.group(1)), 2, 0.5))
    d = re.search(r'его обратимые: (\d+)', out)
    if d: nums.append(num('units2', 'по модулю 2: обратимых в коммутанте (A₄ × Z₂² — 48)', int(d.group(1)), 48, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['Икосианы дают кристаллу икосаэдрическую группу покоя (пространство), но внутреннего ничего нового: над Q — только числа, по модулю 2 — та же A₄ × Z₂². '
            'Левые умножения на единицы — симметрия множества событий (решётка и окно), но не порядка. E₈ ⊃ SU(3) × E₆ — про непрерывные группы Ли; у решётки симметрии конечны.']}

@experiment(id='nbhd31', block='Трек 3+1: перенос', title='У2: словарь окрестностей — симметричные узоры (3-го и 4-го порядка) бывают только на осях и диагоналях через начало; своих «троек» нет',
    what='Окрестности событий (точные разности в кубе |Δ|∞ ≤ R): сколько разных, стабилизаторы в группе куба, связь поворотов 3-го/4-го порядка с положением события; координационное число.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §57 (поворот 3-го порядка ⟺ событие на диагонали куба через начало или на оси времени: 100 %; 4-го ⟺ на оси: 100 %; координационное 1 > 2 > 3 > 4)', cost='~20 с')
def exp_nbhd31(p, region=None):
    import re
    out = _run_script(_S('nbhd31.py'), {}); nums = []
    m3 = re.findall(r'поворот 3-го порядка ⟺ .*?: совпадение (\d+) из (\d+)', out); m4 = re.findall(r'4-го ⟺ на оси: (\d+) из (\d+)', out)
    if m3: nums.append(num('d3', 'поворот 3-го порядка ⟺ на диагонали через начало (доля совпадений, все R)', sum(int(a) for a, b in m3) / sum(int(b) for a, b in m3), 1.0, 1e-9, fmt='{:.4f}'))
    if m4: nums.append(num('d4', 'поворот 4-го порядка ⟺ на оси через начало (доля совпадений)', sum(int(a) for a, b in m4) / sum(int(b) for a, b in m4), 1.0, 1e-9, fmt='{:.4f}'))
    c = re.search(r'координационное число .*?: \{([^}]*)\}', out)
    if c:
        dct = dict((int(k), int(v)) for k, v in re.findall(r'(\d+): (\d+)', c.group(1))); nums.append(num('c3', 'координационное число 3: доля событий (не выделено — меньше, чем 1 и 2)', dct.get(3, 0) / sum(dct.values()), None, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Вся симметрия окрестностей унаследована от единственного по-настоящему симметричного события — начала координат (тень в центре окна): '
            'поворот 3-го порядка бывает ровно у событий на диагоналях куба через начало, 4-го — на осях. Локальных «троек» нет; координационное число 3 не выделено.']}

@experiment(id='w1_31', block='Трек 3+1: перенос', title='W1: SU(2)_L × SU(2)_R тени — точные образы левой и правой половин Лоренца (Галуа + Вик); окно выбрать левую не может (теорема); склонности к общей ручности у ядра нет',
    what='А: след на самодуальных 2-формах в мире, его образ Галуа против следов на ±-формах в тени (тень — правилом кристалла). Б: углы левой/правой частей тени у случайных слов — плотность '
         'в SU(2)_L × SU(2)_R и следствие для окна. В: ручность путей из 4 связей — среднее и корреляции.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §58 (совпадение 1e-15, 14 из 14 слов в одну половину; корреляция углов −0.003, маргиналы — Хаар; ⟨h⟩ = −0.03 ± 0.03, ⟨hh′⟩ = 0.01 ± 0.02)', cost='~10 с')
def exp_w1_31(p, region=None):
    import re
    out = _run_script(_S('w1_31.py'), {}); nums = []
    a = re.search(r'совпадает с одним из s₊, s₋ с точностью ([0-9.e+-]+)', out)
    if a: nums.append(num('galois', 'А: |σ(c) − s±| — половины тени = образы половин Лоренца', float(a.group(1)), 0.0, 1e-9, fmt='{:.1e}'))
    b = re.search(r'корреляция углов ([-0-9.]+)', out)
    if b: nums.append(num('indep', 'Б: корреляция углов левой и правой частей (0 — независимы)', float(b.group(1)), 0.0, 0.05, fmt='{:+.3f}'))
    c = re.search(r'⟨h⟩ = ([-+0-9.]+) ± ([0-9.]+).*?два пути из одного события ([-+0-9.]+) ± ([0-9.]+)', out)
    if c: nums += [num('h', 'В: средняя ручность путей из 4 связей (P-симметрия — 0)', float(c.group(1)), 0.0, 3 * float(c.group(2)), fmt='{:+.3f}'),
                   num('hh', 'В: корреляция ручностей двух путей из одного события', float(c.group(3)), 0.0, 3 * float(c.group(4)), fmt='{:+.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Две SU(2) тени — не новые поля, а образы левой и правой половин самой группы Лоренца (Галуа √τ ↦ i/√τ + поворот Вика). '
            'Лоренц требует круглого окна, а круглое окно зеркально симметрично: выбрать левую половину кристалл может только динамикой (спонтанно) или новой структурой; '
            'затравки «согласованной ручности» у ядра нет.']}

@experiment(id='w2_31', block='Трек 3+1: перенос', title='W1б + W2: левую половину не выбрать ни полем (в мире половины сопряжены, в тени конденсат ломает Лоренц), ни ручностью путей (= закрученная масса, P только на шаге)',
    what='W1б: само- и антисамодуальные части вещественных 2-форм в мире и в тени; конденсат самодуальной формы в тени под словами Лоренца. W2: тождество Клиффорда (4 шага = γ⁵); '
         'киральный угол θ(p) у оператора с членом Вильсона и P-нечётной добавкой.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §59 (в мире |Σ₊| = |Σ₋| точно; конденсат в тени — орбита по всей сфере; |θ(p) − θ(0)| ∝ p^1.97)', cost='~5 с')
def exp_w2_31(p, region=None):
    import re
    out = _run_script(_S('w2_31.py'), {}); nums = []
    a = re.search(r'в мире \| \|Σ₊\| − \|Σ₋\| \| ≤ ([0-9.e+-]+).*?в тени — в среднем ([0-9.]+)', out)
    if a: nums += [num('mink', 'W1б: в мире ||Σ₊| − |Σ₋|| (половины сопряжены — 0)', float(a.group(1)), 0.0, 1e-9, fmt='{:.1e}'),
                   num('eucl', 'W1б: в тени ||Σ₊| − |Σ₋|| в среднем (независимы — > 0)', float(a.group(2)), None, fmt='{:.2f}')]
    b = re.search(r'остаток \|θ\(p\) − θ\(0\)\| ∝ p\^([0-9.]+)', out)
    if b: nums.append(num('twist', 'W2: показатель остатка кирального угла (2 — исчезает как p²ā²)', float(b.group(1)), 2.0, 0.1, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Выбрать левую половину вещественным полем в мире нельзя (половины сопряжены), в тени можно — но обе SU(2) тени это сам Лоренц, конденсат его ломает. '
            '«Гравислабому» нужна дополнительная внутренняя SU(2) — у кристалла её нет. Ручность пути из 4 связей = псевдоскалярная масса: на решётке — закрученная масса, P нарушается только на шаге. '
            'Слабое, как и цвет, — добавка; V − A — выбор, какая половина спиноров связана с полем.']}

@experiment(id='unify31', block='Трек 3+1: перенос', title='Добавки одной сущностью: «5 битов, чётный набор» (спинор Spin(10)) — ровно одно поколение СМ, заряды-трети и сокращение аномалий автоматически',
    what='16 состояний = чётные наборы из 5 битов (3 цветовых + 2 слабых); гиперзаряд Y = −n_цвет/3 + n_слаб/2; сравнение с полями одного поколения; аномалии; N цветовых битов; Пати — Салам.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §60 (6 типов полей — все ✓; ΣY = ΣY³ = SU(3)²Y = SU(2)²Y = 0; при N битах заряды кварков ½ ± … в долях 1/N)', cost='~1 с')
def exp_unify31(p, region=None):
    import re
    out = _run_script(_S('unify31.py'), {}); nums = []
    nums.append(num('fields', 'полей поколения, совпавших со СМ (6 из 6)', out.count(' ✓'), 6, 0.5))
    a = re.search(r'все сокращаются: (True|False)', out)
    if a: nums.append(num('anom', 'аномалии одного поколения сокращаются (1 — да)', 1 if a.group(1) == 'True' else 0, 1, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['Вставки «SU(3), SU(2), гиперзаряды, сокращение аномалий, состав поколения» сводятся к одной сущности — чётному набору из 5 битов (спинор Spin(10)), '
            'киральность — к тому, что он сидит на левом спиноре. Остаются: принцип калибровки, нарушение (Хиггс), константы, число поколений; N = 3 формула не выбирает.']}

@experiment(id='where31', block='Трек 3+1: перенос', title='Где хранятся биты: 2 слабых — в тени (R⁴ = C²), 2 спиновых — в мире, цвету (R⁶) места нет; чётность всех битов связывает ручность мира с тенью; заряды единственны',
    what='Сигнатура полного пространства кристалла (мир ⊕ тень); алгебра Клиффорда R^{1,3} ⊕ R⁴: Γ₈ = γ⁵_мир·γ⁵_тень и состав киральной половины; единственность гиперзаряда при «ν = 0, e = −1».',
    params=[], presets={'как в документе': {}}, ref='track31-doc §61 (сигнатура (1, 7); в половине Γ₈ = +1: (+,+) 4, (−,−) 4, смешанных 0; решение одно: a = −1/3, b = 1/2)', cost='~1 с')
def exp_where31(p, region=None):
    import re
    out = _run_script(_S('where31.py'), {}); nums = []
    a = re.search(r'\(\+1, \+1\): (\d+), \(\+1, -1\): (\d+), \(-1, \+1\): (\d+), \(-1, -1\): (\d+)', out)
    if a: nums.append(num('lock', 'смешанных пар (ручность мира ≠ ручности тени) в киральной половине (0 — жёстко связаны)', int(a.group(2)) + int(a.group(3)), 0, 0.5))
    b = re.search(r'→ решений (\d+)', out)
    if b: nums.append(num('uniq', 'решений для гиперзаряда при «ν = 0, e = −1» (1 — единственно)', int(b.group(1)), 1, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['Ядро пользуется только длиной тени (окно — шар) и координатами мира, поэтому ориентация тени в каждом событии ненаблюдаема — естественная '
            'локальная свобода SU(2) × SU(2) (лево-правая слабая структура); чётность всех битов связывает её с ручностью частицы. Цвету (3 бита = R⁶) в золотом кристалле места нет.']}

@experiment(id='engine_h2b_31', block='Движок мира', title='Движок мира, опыт 3б: готовые атомы подстраиваются — H₂ в пространстве готовых состояний 3.36 эВ (71 %), с орбиталями H₂⁺ — 4.28 эВ (90 %)',
    what='Полное взаимодействие конфигураций двух электронов в пространстве, натянутом на готовые состояния двух атомов (1s, 2s, 2p ×3 на каждом центре), и с добавкой орбиталей σ_g, σ_u '
         'точного H₂⁺ той же решётки; все интегралы на той же решётке; ядра через κ/R.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §62 ([1s] 3.21 эВ = Вейнбаум; [1s, 2s, 2p] 3.36 эВ; + σ 4.28 эВ при 1.44 a₀; точное 4.75 эВ при 1.401)', cost='~8 мин')
def exp_engine_h2b_31(p, region=None):
    import re
    out = _run_script(_S('engine_h2b_31.py'), {}); nums = []
    for key, nm, ref, tol in (('1s', r'\[1s\] \(ГЛ \+ ионные\)', 0.1179, 0.03), ('ready', r'\[1s, 2s, 2p\] готовые', 0.1234, 0.03), ('sigma', r'\[1s, 2s, 2p\] \+ σ_g, σ_u H₂⁺', 0.1574, 0.03)):
        m = re.search(nm + r': минимум R_e ≈ ([0-9.]+) a₀, D_e = ([0-9.]+) Ha', out)
        if m: nums.append(num('de_' + key, 'D_e, Ha — базис ' + key + ' (точное 0.1745)', float(m.group(2)), ref, tol, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Готовые атомы, деформируясь только своими состояниями (примесь 2s, 2p), добирают с 66 % до 71 %: им не хватает сжатия — масштаба нет среди готовых состояний. '
            'Орбитали, собранные заново под молекулу (H₂⁺ той же решётки), дают 90 %; полный 6D-счёт (twoe31) — 99 %.']}

@experiment(id='engine_p31', block='Движок мира', title='Движок мира, опыт 4: протон из трёх кварков по правилу «5 битов» — заряды p = 1, n = 0 и μ_p/μ_n = −3/2 (опыт −1.46) из битов; радиус 0.59 фм (◐), масса ✗',
    what='Кварки — состояния с одним цветовым и одним слабым битом (заряды из формулы битов). Цветовой синглет трёх кварков — ε (единственен); Паули ⇒ спин × аромат симметричны; '
         'заряды и магнитные моменты протона, нейтрона, Δ⁺⁺. Пространство — три кварка со струной на решётке счёта (машина baryon31 с волновой функцией) → зарядовый радиус. '
         'Атом с собранным протоном: разделение масштабов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §63 (синглет 1 = ε; μ_p/μ_n = −1.5000; μ_p = 3.00 μ_N при m_q = M_N/3; r_p = 0.59 фм; ΔE/E = 3.4·10⁻¹⁰)', cost='~30 с')
def exp_engine_p31(p, region=None):
    import re
    out = _run_script(_S('engine_p31.py'), {}); nums = []
    a = re.search(r'заряды p = ([-+0-9.]+), n = ([-+0-9.]+)', out)
    if a: nums += [num('qp', 'заряд протона из битов', float(a.group(1)), 1.0, 1e-9, fmt='{:+.3f}'), num('qn', 'заряд нейтрона из битов', float(a.group(2)), 0.0, 1e-9, fmt='{:+.3f}')]
    b = re.search(r'μ_p/μ_n = ([-0-9.]+)', out)
    if b: nums.append(num('mu', 'μ_p/μ_n из битов и Паули (опыт −1.4599)', float(b.group(1)), -1.4599, 0.04, rel=True, fmt='{:.4f}'))
    c = re.search(r'r_p = √\(⟨r₁₂²⟩/3\) = ([0-9.]+) фм', out)
    if c: nums.append(num('rp', 'зарядовый радиус протона, фм (опыт 0.841; m_q, α_s — руками)', float(c.group(1)), 0.841, 0.35, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Заряды и отношение магнитных моментов — из правила «5 битов», ε цвета и принципа Паули, без подгонки (−3/2 против −1.46). '
            'Масса нуклона в этой машине не выходит (лёгкий нуклон — §17); радиус — на уровне моделей составляющих кварков. Точечное ядро в атоме — следствие r_p/a₀ = 1.6·10⁻⁵.']}

@experiment(id='ai5_31', block='Трек 3+1: перенос', title='Разбор «где живёт пятёрка»: пространство Фока 5 фермионных мод = спинор SO(10) (45 ✓); перестановки вершин — S₅, не SO(10); «пятёрки связей» нет',
    what='Йордан — Вигнер для 5 мод: замыкание билинейных (размерность алгебры), чётность; характер S₅ на 16; что из гипотез другой ИИ верно.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §64а (алгебра 45; 16 + 16; S₅ — 1 + 10 + 5 по числу «да», без 3 + 2)', cost='~10 с')
def exp_ai5_31(p, region=None):
    import re
    out = _run_script(_S('ai5_31.py'), {}); nums = []
    a = re.search(r'алгебру размерности (\d+)', out)
    if a: nums.append(num('so10', 'алгебра билинейных 5 фермионных мод (so(10) — 45)', int(a.group(1)), 45, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['Простейшее честное объяснение «5 битов»: у частицы 5 фермионных мод (занята / свободна); SO(10) — автоматическая симметрия любого пространства Фока '
            '5 мод, чётность — суперотбор фермионной чётности. Разбиение 3 + 2 должна дать динамика: 2 моды живут в тени (§61), 3 цветовым места нет.']}

@experiment(id='engine_h2c_31', block='Движок мира', title='Движок мира, опыт 4б: атом со свободой сжатия (семейство 1s(ζ)) — H₂ 4.15 эВ (87 %), с 2p — 4.34 эВ (91 %) при 1.45 a₀',
    what='Предмет «атом» несёт семейство масштабов: тот же атом при заряде ядра ζ = 1, 1.25, 1.6 (собран теми же правилами). Полное взаимодействие конфигураций двух электронов в пространстве '
         'семейства (и 2p при ζ = 1, 1.6) на двух центрах; ядра через κ/R.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §64 (1s(ζ): 0.1524 Ha при 1.44 a₀; + 2p: 0.1596 Ha при 1.45 a₀; Вейнбаум с масштабом 4.00 эВ, Розен 4.02; точное 4.75 эВ)', cost='~10 мин')
def exp_engine_h2c_31(p, region=None):
    import re
    out = _run_script(_S('engine_h2c_31.py'), {}); nums = []
    for key, nm, ref in (('fam', r'семейство 1s\(ζ\)', 0.1524), ('fam2p', r'семейство 1s\(ζ\) \+ 2p', 0.1596)):
        m = re.search(nm + r': минимум R_e ≈ ([0-9.]+) a₀, D_e = ([0-9.]+) Ha', out)
        if m: nums.append(num('de_' + key, 'D_e, Ha — ' + key + ' (точное 0.1745)', float(m.group(2)), ref, 0.03, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Свобода масштаба — то, чего не хватало готовым атомам (§62): семейство «тот же атом при другом заряде ядра» добирает связь с 71 % до 87 %, '
            'с поляризацией — до 91 %; длина связи 1.45 a₀ (точная 1.401).']}

@experiment(id='nucleon_hf31', block='Движок мира', title='Пункт 11: N − Δ от хромомагнитного обмена — знак и порядок верны (Δ тяжелее), величина 453–474 МэВ против 293 (◐; m_q, α_s руками)',
    what='Спин-спиновый член поперечного глюона (Брейт — Ферми, барион: 16πα_s/9m²) с ⟨δ³(r_ij)⟩ из волновой функции трёх кварков на решётке счёта; спиновые множители из явных состояний.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §65 (Σ S_i·S_j: −3/4 / +3/4; ⟨δ³⟩ = 0.177 / 0.186 √σ³ при a√σ = 0.8 / 0.65; M_Δ − M_N = 453 / 474 МэВ)', cost='~1 мин')
def exp_nucleon_hf31(p, region=None):
    import re
    out = _run_script(_S('nucleon_hf31.py'), {}); nums = []
    r = re.findall(r'M_Δ − M_N = ([0-9.]+)√σ = (\d+) МэВ', out)
    if r: nums.append(num('dND', 'M_Δ − M_N, МэВ (опыт 293; m_q, α_s — руками)', float(r[-1][1]), 293, 0.7, rel=True, fmt='{:.0f}'))
    f = re.search(r'N \(S = ½\) ([-0-9.]+), Δ \(S = 3/2\) ([-0-9.]+)', out)
    if f: nums.append(num('ss', 'Σ S_i·S_j: Δ − N (точно 3/2)', float(f.group(2)) - float(f.group(1)), 1.5, 1e-9, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Магнитная часть глюонного поля делает Δ тяжелее нуклона — знак и порядок величины из той же машины; количественно ×1.6 (возмущения и контактный δ на шаге). '
            'Масса нуклона по-прежнему не выходит (машина составляющих кварков, §63).']}

@experiment(id='w4_31', block='Трек 3+1: перенос', title='W4: частица с индексом тени — поле SU(2)_A чувствует ровно одну ручность (V − A), SU(2)_B — другую; масса требует поля с индексом тени (бидублет)',
    what='Алгебра Клиффорда R^{1,3} ⊕ R⁴ на киральной половине: вершины само- и антисамодуальных генераторов тени по ручностям мира; обычный массовый член и член с вектором тени.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §66 ([T^A, T^B] = 0; вершины 12 / 0 и 0 / 12; ψ̄ψ ≡ 0; ψ̄Γ^aψφ_a связывает L ↔ R)', cost='~1 с')
def exp_w4_31(p, region=None):
    import re
    out = _run_script(_S('w4_31.py'), {}); nums = []
    a = re.search(r'SU\(2\)_A — на γ⁵_мир = \+1: ([0-9.]+), на γ⁵_мир = −1: ([0-9.]+); SU\(2\)_B — ([0-9.]+) / ([0-9.]+)', out)
    if a: nums.append(num('chir', 'вершины: min(A на одной ручности, B на другой) (0 — строго киральны)', min(float(a.group(1)), float(a.group(4))) + min(float(a.group(2)), float(a.group(3))) * 0, 0.0, 1e-9, fmt='{:.1e}'))
    b = re.search(r'тождественно равен нулю \(([0-9.e+-]+)\)', out)
    if b: nums.append(num('mass0', 'обычный ψ̄ψ на киральной половине (0)', float(b.group(1)), 0.0, 1e-9, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Правило чётности всех битов делает вершину поля тени строго киральной: SU(2)_A — V − A, SU(2)_B — V + A. Масса фермиона возможна только через поле с индексом тени '
            '(бидублет (2, 2) — как Хиггс лево-правых моделей); единственный естественный вектор тени у события — его тень x* (идея).']}

@experiment(id='bob31', block='Движок мира', title='Пункт 14: Боб из динамики — два готовых атома при пролёте запутывают спины обменом J(R) (решётка = непрерывный ГЛ); CHSH до 2.81',
    what='J(R) = E_т − E_с по Гайтлеру — Лондону на той же решётке; прямая траектория двух атомов, набег φ = ∫J dt, согласованность |sin φ|, наибольшее CHSH 2√(1 + C²); прицельный параметр полной запутанности.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §67 (J решётки = непрерывный до 1–2 %; v = 0.001 а.е.: CHSH 2.81 при b = 6a₀; полная запутанность при b = 6.69 a₀)', cost='~30 с')
def exp_bob31(p, region=None):
    import re
    out = _run_script(_S('bob31.py'), {}); nums = []
    a = re.search(r'4\.0 a₀: ([0-9.e+-]+) / ([0-9.e+-]+)', out)
    if a: nums.append(num('J4', 'J(4a₀): решётка / непрерывный ГЛ', float(a.group(1)) / float(a.group(2)), 1.0, 0.03, rel=True, fmt='{:.3f}'))
    c = [float(x) for x in re.findall(r'CHSH = ([0-9.]+)', out)]
    if c: nums.append(num('chsh', 'наибольшее CHSH из динамики пролёта (> 2 — нарушение Белла; предел 2.828)', max(c), 2.81, 0.03, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Запутанность рождает настоящее взаимодействие готовых атомов (обмен), а не вписанное состояние; Алиса и Боб меряют спины разлетевшихся атомов. '
            'Руками — прямые траектории и скорость (без отклонения и захвата в молекулу).']}

@experiment(id='lithium31', block='Движок мира', title='Пункт 5: литий 3+1 самосогласованно на решётке — энергия отрыва 0.19638 Ha тем же прибором (Х — Ф 0.19633, опыт 0.19814)',
    what='Три электрона, неограниченный Хартри — Фок на решётке счёта (точный импульс, поле G, обмен по спину), ядро Z = 3 на узле; Li⁺ и Li²⁺ тем же прибором; энергия отрыва — разность.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §68 (Li²⁺ −0.65 %; Li⁺ −7.18789; Li −7.38427 (−0.65 % к Х — Ф); IE 0.19638 против 0.19633)', cost='~30 мин')
def exp_lithium31(p, region=None):
    import re
    out = _run_script(_S('lithium31.py'), {}); nums = []
    a = re.search(r'IE = E\(Li⁺\) − E\(Li\) = ([0-9.]+) Ha', out)
    if a: nums.append(num('ie', 'энергия отрыва лития тем же прибором, Ha (Х — Ф 0.19633; опыт 0.19814)', float(a.group(1)), 0.19633, 0.005, rel=True, fmt='{:.5f}'))
    b = re.search(r'Li \(1s²2s, неогранич\. Х — Ф\): E = ([-0-9.]+) Ha', out)
    if b: nums.append(num('eli', 'полная энергия Li на решётке, Ha (Х — Ф −7.43275; шаг: −0.65 %)', float(b.group(1)), -7.43275, 0.01, rel=True, fmt='{:.5f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Ошибка шага (−0.65 % у ядра 1s²) одинакова у Li, Li⁺ и Li²⁺ и сокращается в энергии отрыва: тем же прибором 0.19638 против 0.19633 Х — Ф; '
            'до опыта не хватает корреляции электронов (0.9 %).']}

@experiment(id='dc31', block='Трек 3+1: перенос', title='«Двойной кристалл» точно: тень R⁴ (2 бита, SU(2)×SU(2)) ⊕ второе внутреннее R⁶ (3 бита, SU(4): лептон + 3 цвета) = R¹⁰ (SO(10)); форма окна = калибровочная группа',
    what='Киральный спинор SO(6) = 1 + 3 с B − L; Cl(10) = Cl(4) ⊗ Cl(6): 16 = (2,1;4) ⊕ (1,2;4̄); окна B⁴ × B⁶ и B¹⁰ под блочными и смешивающими поворотами.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §69 (4 = 1 + 3, B − L = −1, +1/3; (+,+) 8, (−,−) 8; B⁴ × B⁶: 1.000 / 0.566; B¹⁰: 1.000)', cost='~3 с')
def exp_dc31(p, region=None):
    import re
    out = _run_script(_S('dc31.py'), {}); nums = []
    a = re.search(r'после смешивающего поворота O\(10\) — ([0-9.]+); окно B¹⁰ после смешивающего — ([0-9.]+)', out)
    if a: nums += [num('prodmix', 'окно B⁴ × B⁶ после смешивающего поворота (< 1 — группа меньше: Пати — Салам)', float(a.group(1)), None, fmt='{:.4f}'),
                   num('ballmix', 'окно B¹⁰ после смешивающего поворота (1 — вся SO(10))', float(a.group(2)), 1.0, 1e-9, fmt='{:.4f}')]
    b = re.search(r'\(\+, \+\): (\d+), \(−, −\): (\d+)', out)
    if b: nums.append(num('pairs', 'киральная половина Cl(10): (+,+) + (−,−) (16 — ручность R⁴ связана с R⁶)', int(b.group(1)) + int(b.group(2)), 16, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['Идея «двойного кристалла» в точной форме — расслоение: у события, кроме тени R⁴ (слабое), второе внутреннее пространство R⁶ с круглым окном (цвет + лептон). '
            'Форма окна задаёт группу: два шара — Пати — Салам, один шар в R¹⁰ — SO(10). Откуда R⁶ и почему 6 — не выводится (новая структура).']}

@experiment(id='w5_31', block='Трек 3+1: перенос', title='W5: тень события как поле Хиггса — бидублет, замороженный на |x*| ≤ r: даёт массы, ломает SU(2)×SU(2) → векторную SU(2); для слабого мало',
    what='Юкава с x* в унитарной калибровке: сохраняемые и ломаемые генераторы; матрица масс полей тени; распределение |x*| по событиям кристалла.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §70 (сохраняется T^A + T^B; массы 0 ×3 / 0.5 ×3 — тяжёлая аксиальная; ⟨|x*|⟩ = 0.797r, разброс 22 %)', cost='~2 с')
def exp_w5_31(p, region=None):
    import re
    out = _run_script(_S('w5_31.py'), {}); nums = []
    a = re.search(r'среднее ([0-9.]+) \(шар 4D: 0\.8000\)', out)
    if a: nums.append(num('mean', '⟨|x*|⟩/r по событиям (шар 4D — 0.8)', float(a.group(1)), 0.8, 0.02, rel=True, fmt='{:.4f}'))
    b = re.search(r'тяжёлых (\d+) \((.*?)\), безмассовых (\d+)', out)
    if b: nums.append(num('heavy', 'тяжёлых полей тени от конденсата x* (3 — аксиальные)', int(b.group(1)), 3, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['Тень — готовое поле Хиггса-бидублета (ориентацию съедает калибровка, остаётся квазислучайная длина |x*|). Даёт массы и ломает SU(2)_A × SU(2)_B до векторной; '
            'но тяжёлой становится аксиальная комбинация, партнёры дублета вырождены, P цела — для V − A нужен ещё один конденсат (условие мира).']}

@experiment(id='engine_h2d_31', block='Движок мира', title='Корреляция H₂ в движке: большое семейство масштабов (ζ = 0.8…2.2, 1s + 2p) — 4.58 эВ (96 %) при 1.44 a₀',
    what='То же, что Е4б, с семейством ζ = 0.8, 1, 1.25, 1.6, 2.2 (1s) и 2p при ζ = 1, 1.6, 2.2: полное ВК двух электронов — сходимость к полной задаче.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §71 (1s(ζ): 4.18 эВ; + 2p: 4.58 эВ = 0.96; полный 6D 0.99; точное 4.75 эВ при 1.401 a₀)', cost='~20 мин')
def exp_engine_h2d_31(p, region=None):
    import re
    out = _run_script(_S('engine_h2c_31.py'), {'ZS': '0.8,1,1.25,1.6,2.2', 'Z2P': '1,1.6,2.2', 'RS': '5,6,7'}); nums = []
    m = re.search(r'семейство 1s\(ζ\) \+ 2p: минимум R_e ≈ ([0-9.]+) a₀, D_e = ([0-9.]+) Ha', out)
    if m: nums += [num('de', 'D_e, Ha (точное 0.1745)', float(m.group(2)), 0.1682, 0.03, rel=True, fmt='{:.4f}'), num('re', 'R_e, a₀ (точное 1.401)', float(m.group(1)), 1.401, 0.05, rel=True, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Семейство «тот же атом при разных зарядах ядра» с поляризацией сходится к полной задаче: 96 % связи, длина связи 1.44 a₀.']}

@experiment(id='li_ci31', block='Движок мира', title='Корреляция в литии: полное ВК трёх электронов в базисе атомных семейств — энергия отрыва 0.19754 Ha (опыт 0.19814, −0.3 %; Х — Ф 0.19638)',
    what='Базис — предметы «водородоподобный атом при заряде Z» (Z = 3, 4.5, 1.3, 2.2) на той же решётке; полное ВК Li (3 электрона) и Li⁺ (2) в одном базисе; энергия отрыва — разность.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §71 (Li⁺ −7.21916, корреляция 0.031 из 0.0435; Li −7.41670, 0.032 из 0.0453; IE 0.19754)', cost='~16 мин')
def exp_li_ci31(p, region=None):
    import re
    out = _run_script(_S('li_ci31.py'), {}); nums = []
    a = re.search(r'IE = ([0-9.]+) Ha', out)
    if a: nums.append(num('ie', 'энергия отрыва лития с корреляцией, Ha (опыт 0.19814)', float(a.group(1)), 0.19814, 0.005, rel=True, fmt='{:.5f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Корреляция в базисе готовых атомных семейств добирает ~72 % полной корреляции Li и Li⁺ и 2/3 её вклада в энергию отрыва: 0.19754 против опыта 0.19814 (−0.3 %).']}

@experiment(id='tree31', block='Трек 3+1: перенос', title='«Тень как от дерева»: мир — проекция решётки Z[τ]⁴ ⊂ R⁸; отпечаток окрестности события — его тень (тень ближе 0.1r ⟹ окрестность та же в 96 %)',
    what='Число соседей в окрестности против тени события; пары событий с близкими тенями — доля точно одинаковых окрестностей (радиус 0.6) против случайных пар.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §74 (ε = 0.1r: 0.963; 0.3r: 0.749; 1r: 0.271; случайные 0.164)', cost='~1 мин')
def exp_tree31(p, region=None):
    import re
    out = _run_script(_S('tree31.py'), {}); nums = []
    a = re.search(r'ε = 0\.10 r: \d+ пар, одинаковых окрестностей ([0-9.]+)', out); b = re.search(r'у случайных пар ([0-9.]+)', out)
    if a: nums.append(num('same01', 'тени ближе 0.1r: доля одинаковых окрестностей', float(a.group(1)), 0.963, 0.05, rel=True, fmt='{:.3f}'))
    if b: nums.append(num('rand', 'случайные пары: доля одинаковых окрестностей', float(b.group(1)), None, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Наш мир — буквально тень (проекция) решётки в 8 измерениях; «форма окрестности» события — функция его тени. Лоренц-инвариант у тени один — длина |x*| (непрерывная); '
            'дискретных классов формы нет, кроме арифметических (сорта по модулю 2).']}

@experiment(id='d1_31', block='Трек 3+1: перенос', title='Д1 + Р4: кристалл с 10 координатами (6 тонких) — тень R⁶ внутренняя; размерность слоя падает к 4 (◐); форма окна не может дать SU(3) без SU(4) и SU(2) без второй SU(2)',
    what='Кристалл Z[τ]¹⁰ в слое по 6 координатам: размерность Майрхейма — Майера по интервалам против 4D-кристалла той же численности; размерности орбит SU(3) на S⁵ и SU(2) на S³.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §75, §77 (оценщик исправлен — был множитель 2; слой ±0.7, H = 10: 5.62 → 4.70 при τ = 2 → 5; 4D-кристалл 3.9–4.0 тем же оценщиком; при H = 8.5 разница 0.97, при 10 — 0.72; орбиты 5 и 3 — транзитивны)', cost='~1 мин')
def exp_d1_31(p, region=None):
    import re
    out = _run_script(_S('d1_31.py'), {'WD': '1.4', 'RHO': '1.5', 'HD': '10'}); nums = []
    a = re.search(r'орбита точки сферы под SU\(3\) в R⁶ = C³: размерность (\d+).*?под SU\(2\) в R⁴ = C²: (\d+)', out)
    if a: nums += [num('o3', 'орбита SU(3) на S⁵ (5 — транзитивна)', int(a.group(1)), 5, 0.5), num('o2', 'орбита SU(2) на S³ (3 — транзитивна)', int(a.group(2)), 3, 0.5)]
    d = re.findall(r'слой ([0-9.]+) \(\d+\), 4D-кристалл ([0-9.]+)', out)
    if d: nums.append(num('dslab', 'размерность слоя на самых длинных интервалах минус 4D-кристалла (→ 0 при τ ≫ w)', float(d[-1][0]) - float(d[-1][1]), None, fmt='{:+.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Гипотеза Д1: второе внутреннее пространство — тень шести тонких координат кристалла с n = 10 (перестановочна с 4D Лоренцем). На доступных размерах слой ещё «толст» '
            '(размерность выше 4D-кристалла на 0.7 и падает с ростом мира: при H = 8.5 — 0.97, при H = 10 — 0.72) — ◐. Р4: окно, сохраняющее SU(3), обязано быть шаром ⇒ вся SU(4) (лептон — четвёртый цвет), SU(2) ⇒ SU(2) × SU(2).']}

@experiment(id='w6_31', block='Трек 3+1: перенос', title='W6: естественные тройки-конденсаты тени (2-формы связей) симметричны по половинам — W_A и W_B одинаковы; выбор тяжёлой половины — P-нечётное условие мира',
    what='Само- и антисамодуальные части 2-форм тени из кратчайших связей события: простые и непростые, проверка Колмогорова — Смирнова; действие отражения.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §76 (непростая: ⟨|ω₊|⟩ − ⟨|ω₋|⟩ = 0.005 ± 0.036, p = 1.00)', cost='~10 с')
def exp_w6_31(p, region=None):
    import re
    out = _run_script(_S('w6_31.py'), {}); nums = []
    a = re.search(r'разность ([-0-9.]+) ± ([0-9.]+)', out)
    if a: nums.append(num('dpm', '⟨|ω₊|⟩ − ⟨|ω₋|⟩ непростых 2-форм тени (P — 0)', float(a.group(1)), 0.0, 3 * float(a.group(2)), fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Ядро P-симметрично: любой конденсат из теней связей одинаков для обеих половин. Чтобы правое поле стало тяжёлым (V − A), нужен P-нечётный выбор — условие мира.']}

@experiment(id='worldgen31', block='Трек 3+1: перенос', title='Конструктор миров и просмотрщик: дерево Z[τ]^(d+k), d больших + k тонких, окно — шар; тень евклидова из τ′ < 0, две половины только при d = 4, цвет с лептоном впервые при k = 6 ⇒ единственный минимальный мир (4, 6), sin²θ_W = 3/8',
    what='В1 — образ Галуа дискретных бустов решётки (Пелль α² − τβ² = 1) и замыкание алгебры Ли; эталон a = 1. В2 — коммутант so(d). В3 — спинор Spin(k) по SU(3). В4 — размерность Майрхейма — Майера кристаллов d = 2…5 против посева. '
         'В5 — алфавит тонкой оси. В6 — паспорт (4, 6): киральный спинор R¹⁰ по SU(2)×SU(2)×SU(3), заряды из битов, sin²θ_W. В7 — направления теней связей (гипотеза «кватернион 1 + 3»).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §77 (so(d) — 1, 3, 6, 10; половин 2 только при d = 4; MM 2.00 / 2.98 / 3.94 / 5.01 против посева 1.99 / 3.02 / 4.04 / 4.99; 16 = одно поколение; sin²θ_W = 3/8)', cost='~25 с')
def exp_worldgen31(p, region=None):
    import re
    out = _run_script(_S('worldgen31.py'), {}); nums = []
    a = re.search(r'd = 4: dim (\d+) \(so\(4\) = 6\)', out)
    if a: nums.append(num('so4', 'замыкание образов Галуа бустов решётки в тени 3+1 (so(4) — 6)', int(a.group(1)), 6, 0.5, fmt='{:.0f}'))
    b = re.search(r'd = 4: (\d+), d = 5', out)
    if b: nums.append(num('halves', 'независимых половин у группы тени при d = 4 (лево/право — 2)', int(b.group(1)), 2, 0.5, fmt='{:.0f}'))
    c = re.search(r'd = 4 \(\d+ событий\): кристалл ([0-9.]+), посев ([0-9.]+)', out)
    if c: nums.append(num('mm4', 'размерность кристалла 3+1 по порядку минус посева (тот же прибор)', float(c.group(1)) - float(c.group(2)), 0.0, 0.25, fmt='{:+.2f}'))
    d = re.search(r'sin²θ_W = ΣT₃²/ΣQ² = (\d+)/(\d+)', out)
    if d: nums.append(num('sw2', 'sin²θ_W на масштабе окна (SO(10) — 3/8)', int(d.group(1)) / int(d.group(2)), 0.375, 1e-9, fmt='{:.4f}'))
    e = re.search(r'доля «скаляра» в тени связи ([0-9.]+)', out)
    if e: nums.append(num('scal', 'доля «скаляра» в тени связей (равномерно по S³ — 0.25)', float(e.group(1)), 0.25, 0.03, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Причины, почему тень такая: коэффициент времени τ имеет норму −1 ⇒ его сопряжение τ′ < 0 ⇒ тень евклидова, образы бустов — повороты, плотные в SO(d) ⇒ Лоренц ⟺ круглое окно. '
            'Две независимые половины (лево/право) бывают только у 4-мерной тени; цвет вместе с лептоном — впервые у 6 тонких координат; биты = половина размерности тени. '
            'Четыре условия вместе — только (4, 6). Руками остаются: что 6 координат тонкие (слой), выбор левизны, массы, поколения, константы. Гипотеза «цвет = тень связи 1 + 3» — ✗.']}

@experiment(id='k3_31', block='Трек 3+1: перенос', title='К3: Д1 на больших мирах (без полной матрицы порядка) — на длинных интервалах (τ ≥ 10) 10-координатный слой читается 4-мерным: |Δ| ≤ 0.05',
    what='Слой Z[τ]¹⁰ (6 тонких |y| ≤ 0.7) и 4D-кристалл той же численности. (а) H = 12: выборка интервалов, Майрхейм — Майер по ячейкам τ. (б) мир H = 20 (265 тыс. событий): интервалы τ = 4…16 с концами в середине слоя, доля пар — выборкой.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §78 (H = 12: +0.61 на τ ≈ 5–7; τ = 10 / 13 / 16: −0.05 / +0.05 / +0.05)', cost='~5 мин')
def exp_k3_31(p, region=None):
    import re
    out = _run_script(_S('k3_31.py'), {'HS': '12', 'NS': '1500', 'HB': '20', 'TAUS': '4,6,8,10,13,16', 'NINT': '30'}); nums = []
    for H, dv in re.findall(r'H = ([0-9.]+): ([-+0-9.]+) \(τ', out):
        nums.append(num('d%s' % H, 'H = %s: размерность слоя минус 4D на самых длинных интервалах выборки' % H, float(dv), None, fmt='{:+.2f}'))
    a = re.search(r'К3б-итог. избыток размерности слоя над 4D по τ: (.*?); при τ ≥ 10 \|Δ\| ≤ ([0-9.]+)', out)
    if a: nums.append(num('dl', 'max |Δ| размерности слоя и 4D при τ ≥ 10 (→ 0)', float(a.group(2)), 0.0, 0.15, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Тонкие координаты на больших масштабах сворачиваются: на интервалах τ ≥ 10 слой даёт ту же размерность, что 4D-кристалл (разница ≤ 0.05; при τ ≤ 8 — решёточный разброс до 0.2, при τ = 4 — +1.1).']}

@experiment(id='k6_31', block='Трек 3+1: перенос', title='К6: пустое состояние битов (фоковский вакуум 5 мод) ломает SU(4)×SU(2)×SU(2) ровно до SU(3)×SU(2)×U(1)_Y; положения тени ломают не туда; выбор тяжёлой половины сводится к «конденсирует пустое состояние»',
    what='Стабилизаторы в so(10) и в so(4) ⊕ so(6): чистых спиноров |00000⟩, |10000⟩, |11111⟩ и векторов тени x* ∈ R⁴, y* ∈ R⁶; уцелевшая u(1) против гиперзаряда из битов (engine31.particle).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §79 (|00000⟩: su(5) = 24, в Пати — Салам 12, левая SU(2) цела, SU(4) → SU(3); u(1) = Y с точностью 4e-16; y* → so(5))', cost='~5 с')
def exp_k6_31(p, region=None):
    import re
    out = _run_script(_S('k6_31.py'), {}); nums = []
    a = re.search(r'\|00000⟩ \([^)]*\): в so\(10\) — (\d+) \(su\(5\) = 24\), луча — \d+ \(u\(5\) = 25\); в Пати — Салам — (\d+); уцелело из SU\(2\), сохраняющей число слабых битов \(дублеты Q, L\), (\d+) из 3, из «парной» SU\(2\) \(дублеты ν\^c, e\^c\) — (\d+), из SU\(4\) — (\d+)', out)
    if a:
        nums += [num('su5', 'стабилизатор пустого состояния в so(10) (su(5) — 24)', int(a.group(1)), 24, 0.5, fmt='{:.0f}'), num('sm', 'в Пати — Салам (СМ: 8 + 3 + 1 = 12)', int(a.group(2)), 12, 0.5, fmt='{:.0f}'),
                 num('L', 'уцелело из левой SU(2) (3)', int(a.group(3)), 3, 0.5, fmt='{:.0f}'), num('R', 'уцелело из правой SU(2) (0)', int(a.group(4)), 0, 0.5, fmt='{:.0f}'), num('c', 'уцелело из SU(4) (SU(3) — 8)', int(a.group(5)), 8, 0.5, fmt='{:.0f}')]
    b = re.search(r'гиперзаряд Y = −n_цвет/3 \+ n_слаб/2 из engine31.particle с точностью ([0-9.e+-]+)', out)
    if b: nums.append(num('Y', 'уцелевшая u(1) минус гиперзаряд из битов (0)', float(b.group(1)), 0.0, 1e-8, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Стандартная модель = подгруппа Пати — Салама, сохраняющая пустое состояние 5 битов (правое нейтрино). Положения тени (векторы) ломают не туда: x* — до векторной SU(2), y* — SU(4) до Sp(4). '
            'Пустое состояние оставляет левую SU(2) (её дублеты — Q, L) ⇒ V − A; выбор тяжёлой половины (W6) сводится к правилу «конденсирует пустое состояние»; кто конденсирует и на каком масштабе — руками.']}

@experiment(id='k5_31', block='Трек 3+1: перенос', title='К5: бег связей от sin²θ_W = 3/8 (окно) до масштаба Z — «пустыня» даёт 0.21 (✗), ступень Пати — Салама из окна согласует с опытом: M_R ≈ 4·10¹³, M_G ≈ 2·10¹⁵ ГэВ',
    what='Одна и две петли (без юкав) для полей СМ: встреча α₁ = α₂, предсказание sin²θ_W из α и α_s; одна петля с ступенью SU(4)×SU(2)_L×SU(2)_R (бидублет — тень x*, поле ломки — пустое состояние битов): M_R, M_G.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §80, ↺ §86 (пустыня: sin²θ_W 0.2076 / 0.2106; ПС: M_R = 4.2·10¹³, M_G = 2.4·10¹⁵ ГэВ; с (10, 1, 3) — 5.6·10¹¹ и 1.1·10¹⁶)', cost='~5 с')
def exp_k5_31(p, region=None):
    import re
    out = _run_script(_S('k5_31.py'), {}); nums = []
    a = re.search(r'sin²θ_W\(M_Z\) = ([0-9.]+) \(одна петля\), ([0-9.]+) \(две', out)
    if a: nums.append(num('s2d', 'sin²θ_W(M_Z) из «пустыни» (две петли; опыт 0.2312)', float(a.group(2)), 0.2106, 0.002, fmt='{:.4f}'))
    b = re.search(r'M_R = ([0-9.e+]+) ГэВ, M_G = ([0-9.e+]+) ГэВ', out)
    if b: nums += [num('MR', 'log₁₀ M_R/ГэВ (ступень Пати — Салама)', math.log10(float(b.group(1))), 13.63, 0.05, fmt='{:.2f}'), num('MG', 'log₁₀ M_G/ГэВ (масштаб окна)', math.log10(float(b.group(2))), 15.38, 0.05, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['3/8 из окна совместимо с опытом только со ступенью Пати — Салама между M_Z и окном (что окно R⁴ ⊕ R⁶ и даёт). M_G на границе распада протона при поле ломки (4, 1, 2), '
            'с (10, 1, 3) — 2·10¹⁶ ГэВ. Одна петля без порогов — оценка масштабов. Связь M_G с плотностью кристалла — открыта.']}

@experiment(id='k2_31', block='Трек 3+1: перенос', title='К2: тонкость шести координат из одной формы не выводится — коэффициент даёт только большое время или пространство, лишние времена ломают порядок; нужно второе окно (в мире)',
    what='Классы коэффициентов s ∈ Z[τ] по знакам (s, s′); доля пар времениподобных векторов с суммой в конусе для сигнатур (1, 3), (2, 2), (2, 8), (1, 9); алфавит координаты, ограниченной в обеих проекциях.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §81 (одно время — 1.000, (2, 2) — 0.926, (2, 8) — 0.782)', cost='~5 с')
def exp_k2_31(p, region=None):
    import re
    out = _run_script(_S('k2_31.py'), {}); nums = []
    a = re.search(r'\(1, 3\): ([0-9.]+); \(2, 2\): ([0-9.]+)', out)
    if a: nums += [num('t1', 'одно время: доля сумм в конусе (транзитивность — 1)', float(a.group(1)), 1.0, 1e-9, fmt='{:.3f}'), num('t2', 'два времени (2, 2): доля сумм в конусе (< 1 — порядка нет)', float(a.group(2)), 0.926, 0.01, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Одна квадратичная форма над Z[τ] даёт только большие координаты: время или пространство; несколько времён ломают транзитивность. Тонкие координаты требуют второго окна — в мире («двойной кристалл»); '
            'k = 6 выбирается условием «цвет с лептоном» (§77). Ниточки: координаты в Z[ζ₅] (C³ — дом SU(3)), тонкие оси по модулю 2 (F₄).']}

@experiment(id='sandbox31', block='Движок мира', title='Песочница мира: опыт = сцена (что положить в кусок мира) + прибор из списка; пролёт протона мимо готового водорода и «мир живёт сам» — электрон перетекает к соседнему протону',
    what='goldlab.sandbox: каталог готовых предметов, Scene.add(«водород», «протон», «электрон», «поле»), Scene.run, приборы INSTRUMENTS. Сцена А — повтор Е2 из каталога; сцена Б — водород + протон на 2.5 a₀ без внешних условий, против расщепления H₂⁺ той же решётки.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §82 (А: P(1s) = 0.9073, P(n = 2) = 0.03182 — Е2 0.9073 и 0.03181; Б: период 331 против 2π/ΔE = 333)', cost='~8 мин')
def exp_sandbox31(p, region=None):
    import re
    out = _run_script(_S('sandbox31.py'), {}); nums = []
    a = re.search(r'сцена А \(песочница\): .*?P\(1s\) = ([0-9.]+), P\(n = 2, уровни каталога\) = ([0-9.]+)', out)
    if a: nums += [num('p1s', 'сцена А: P(1s) после пролёта (Е2 — 0.9073)', float(a.group(1)), 0.9073, 0.0005, fmt='{:.4f}'), num('pn2', 'сцена А: P(n = 2) (Е2: 2p + 2s = 0.03181)', float(a.group(2)), 0.03181, 0.0003, fmt='{:.5f}')]
    b = re.search(r'период ([0-9.]+) против эталона 2π/ΔE = ([0-9.]+)', out)
    if b: nums.append(num('per', 'сцена Б: период перетекания / 2π/ΔE (H₂⁺ той же решётки)', float(b.group(1)) / float(b.group(2)), 1.0, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Первая версия песочницы: предметы из каталога кладутся в кусок мира, сцена живёт по правилам мира, приборы выбираются из списка. Электроны пока независимы '
            '(без отталкивания — его считают связанные задачи движка), ядра — точечные заряды из битов на заданных прямых (без отдачи).']}

@experiment(id='scenes31', block='Движок мира', title='П2: опыты как сцены — пролёт протона, перезарядка, отрыв электрона сильным полем; кадры и приборы для страницы песочницы (генератор миров, сцены 3D, живая сцена)',
    what='sandbox.SCENES прогоняются по правилам мира с кадрами (срез y = 0) и приборами → work/scenes.json; страница — python -m goldlab.sandbox --page out.html или пульт /sandbox.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §83 (А: P(1s) = 0.9073, P(n = 2) = 0.03182; Б: период 0.994 от 2π/ΔE; В: скорость отрыва против асимптотики Ландау 0.0120)', cost='~11 мин')
def exp_scenes31(p, region=None):
    import re
    out = _run_script(_S('scenes31.py'), {}); nums = []
    a = re.search(r'P\(1s\) = ([0-9.]+), P\(n = 2\) = ([0-9.]+) \(Е2', out)
    if a: nums += [num('p1s', 'пролёт: P(1s) (Е2 — 0.9073)', float(a.group(1)), 0.9073, 0.0005, fmt='{:.4f}'), num('pn2', 'пролёт: P(n = 2) (Е2 — 0.03181)', float(a.group(2)), 0.03181, 0.0003, fmt='{:.5f}')]
    b = re.search(r'период [0-9.]+ против 2π/ΔE = 333 .*?: ([0-9.]+)', out)
    if b: nums.append(num('per', 'перезарядка: период / 2π/ΔE', float(b.group(1)), 1.0, 0.02, fmt='{:.3f}'))
    c = re.search(r'скорость ионизации ([0-9.]+) ат', out)
    if c: nums.append(num('ion', 'отрыв полем F = 0.08 ат. ед.: скорость, ат. ед.⁻¹ (асимптотика Ландау 0.0120 завышает)', float(c.group(1)), None, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Опыт = сцена (что положить) + прибор из списка. Сцены вшиваются в страницу песочницы; на локальном пульте (/sandbox) живую 2D-сцену можно отправить на расчёт в 3D.']}

@experiment(id='objects31', block='Движок мира', title='П3: многоэлектронные предметы песочницы — гелий и H₂ в среднем поле (синглет = Хартри — Фок): гелий −2.840 Ha (ХФ −2.862), H₂ связь 3.89 эВ при 1.5 a₀',
    what='sandbox.Scene.add(«гелий» / «молекула H₂»): предмет собирается один раз мнимым временем в среднем поле (оператор G тот же, что у ядра) и кладётся в каталог; энергия на той же решётке 80³.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §85 (гелий −2.8402 против ХФ −2.8617; H₂ при R = 1.5 a₀ −1.1417 Ha, связь 3.885 эВ, ХФ ~3.6, опыт 4.75)', cost='~1 мин (с каталогом — секунды)')
def exp_objects31(p, region=None):
    import re
    out = _run_script(_S('objects31.py'), {}); nums = []
    a = re.search(r'гелий .*?E = ([-0-9.]+) Ha', out)
    if a: nums.append(num('He', 'гелий в среднем поле, Ha (ХФ −2.8617; решётка 80³)', float(a.group(1)), -2.8617, 0.03, fmt='{:.4f}'))
    b = re.search(r'энергия связи ([0-9.]+) эВ', out)
    if b: nums.append(num('D', 'H₂: энергия связи в среднем поле, эВ (ХФ ~3.6, опыт 4.75)', float(b.group(1)), None, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Гелий и H₂ — готовые многоэлектронные предметы песочницы (отталкивание электронов — среднее поле, без корреляции). Ядра — заряды из битов.']}

@experiment(id='k5b_31', block='Трек 3+1: перенос', title='К5б: бег связей в две петли — формула коэффициентов проверена на СМ; конденсат пары пустых состояний (10,1,3): M_R ≈ 1.4·10¹¹, M_G ≈ 8·10¹⁵ ГэВ (выше границы распада протона)',
    what='Двухпетлевые коэффициенты из состава полей (Мачачек — Вон), проверка на СМ; СМ до M_R, сшивка, Пати — Салам до M_G; поле ломки (4,1,2) или (10,1,3); пороги — разбросом.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §86 (две петли: (4,1,2) — M_R 3.7·10¹³, M_G 1.2·10¹⁵; (10,1,3) — M_R 1.4·10¹¹, M_G 8.0·10¹⁵ ГэВ)', cost='~1 мин')
def exp_k5b_31(p, region=None):
    import re
    out = _run_script(_S('k5b_31.py'), {}); nums = []
    a = re.search(r'max\|B − B_эт\| = ([0-9.e+-]+)', out)
    if a: nums.append(num('chk', 'проверка формулы на СМ: max|B − B_эталон| (0)', float(a.group(1)), 0.0, 1e-9, fmt='{:.1e}'))
    b = re.search(r'\(10,1,3\), 2 петли: M_R = ([0-9.e+]+), M_G = ([0-9.e+]+)', out)
    if b: nums += [num('MR', '(10,1,3), две петли: log₁₀ M_R/ГэВ', math.log10(float(b.group(1))), 11.16, 0.05, fmt='{:.2f}'), num('MG', '(10,1,3), две петли: log₁₀ M_G/ГэВ (граница протона ~15.5–15.7)', math.log10(float(b.group(2))), 15.90, 0.05, fmt='{:.2f}')]
    c = re.search(r'\(4,1,2\), 2 петли: M_R = ([0-9.e+]+), M_G = ([0-9.e+]+)', out)
    if c: nums.append(num('MG4', '(4,1,2), две петли: log₁₀ M_G/ГэВ (ниже границы протона)', math.log10(float(c.group(2))), 15.08, 0.05, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Фермион не конденсирует поодиночке: физический конденсат пустого состояния — пара (ν^c ν^c), поле (10,1,3). С ним объединение в две петли — 8·10¹⁵ ГэВ (протон в безопасности), '
            'ступень M_R ≈ 1.4·10¹¹ ГэВ — масштаб качелей для массы нейтрино (m_t²/M_R ~ 0.2 эВ). Пороги сдвигают M_G в 1.5–2 раза.']}

@experiment(id='k4_31', block='Трек 3+1: перенос', title='К4: поле тонкой тени — SU(4) на связях; конденсат пустого состояния запирает цвет SU(3), но освобождает лептон (натяжение кварков χ(3,3) = 0.088, лептона 0.002)',
    what='Решёточная SU(4) (Вильсон, β = 10, 8⁴) + конденсат в лептонном направлении в унитарной калибровке (κ·Re U₄₄); петли Вильсона: полная, «кварковая» (блоки 3×3), «лептонная» (U₄₄); отношения Кройца.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §87 (κ = 0: кварки χ(2,2) = 0.50, лептон заперт вместе с ними; κ = 6: кварки χ(3,3) = 0.088 ± 0.002, лептон 0.002)', cost='~15 мин')
def exp_k4_31(p, region=None):
    import re
    out = _run_script(_S('k4_31.py'), {'EPS': '0.12', 'LL': '8', 'NTH': '150', 'NME': '200', 'KAPPAS': '0,6', 'BETA': '10'}); nums = []
    a = re.search(r'при κ = 6 χ\(3,3\): кварки ([0-9.]+) ± ([0-9.]+), лептон ([-0-9.]+) ± ([0-9.]+)', out)
    if a: nums += [num('q', 'кварки: χ(3,3) при конденсате (σa² > 0 — заперты)', float(a.group(1)), 0.088, 0.015, fmt='{:.3f}'), num('l', 'лептон: χ(3,3) при конденсате (≈ 0 — свободен)', float(a.group(3)), 0.0, 0.01, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Ориентация внутренней тени R⁶ ненаблюдаема ⇒ SU(4) на связях. Без конденсата лептон — 4-й цвет и заперт вместе с кварками; конденсат пустого состояния (§79) '
            'ломает SU(4) → SU(3): кварковые петли — закон площади, лептонная — периметра. Решётка гиперкубическая, граф кристалла — следующий шаг.']}

@experiment(id='k6b_31', block='Трек 3+1: перенос', title='К6б: калибровочный обмен пару пустых состояний отталкивает (126: ΔC < 0), самый притягивающий канал — бидублет; пару собирает контакт λ ≈ 0.09 (БКШ); срок жизни протона ~10³⁵ лет',
    what='Казимиры каналов пары на спиноре тени R¹⁰ (SO(10) и Пати — Салам, одна нормировка); БКШ-оценка λ = 1/ln(M_G/M_R); гипотеза «шаг кристалла = 1/M_G» и проверка Сахарова; срок жизни протона по M_G.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §88 (ΔC: 10 — +13.5, 126 — −2.5, 120 — +1.5; ν^c ν^c под ПС −1.5/0/−1.0; λ = 0.092; τ_p ~ 2·10³⁵ лет)', cost='~10 с')
def exp_k6b_31(p, region=None):
    import re
    out = _run_script(_S('k6b_31.py'), {}); nums = []
    a = re.search(r'размерность 10: ΔC = ([-+0-9.]+), размерность 126: ΔC = ([-+0-9.]+)', out)
    if a: nums += [num('c10', 'канал 10 (бидублет + секстет): ΔC (> 0 — притяжение)', float(a.group(1)), 13.5, 1e-6, fmt='{:+.3f}'), num('c126', 'канал 126 (пара пустых состояний): ΔC (< 0 — отталкивание)', float(a.group(2)), -2.5, 1e-6, fmt='{:+.3f}')]
    b = re.search(r'λ = 1/ln\(M_G/M_R\) = ([0-9.]+)', out)
    if b: nums.append(num('lam', 'контактное притяжение для пары на M_R (БКШ)', float(b.group(1)), 0.092, 0.002, fmt='{:.3f}'))
    c = re.search(r'τ ~ M_G⁴/\(α_G² m_p⁵\) = ([0-9.e+]+) лет', out)
    if c: nums.append(num('tau', 'log₁₀ срока жизни протона, лет (порядок; Super-K > 34.4)', math.log10(float(c.group(1))), None, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Калибровка пару пустых состояний не собирает (отталкивание в 126 и под Пати — Саламом); самый притягивающий канал — бидублет (поле x*). Для пары нужен контакт λ ≈ 0.09 на масштабе окна (БКШ), '
            'источник — открыт. Шаг кристалла = 1/M_G дал бы 1.5·10³ планковских длин, но тогда гравитация не наводится полями (нужно ~10⁸ полей). Протон: τ ~ 10³⁵ лет — в зоне Hyper-K.']}

@experiment(id='ga1_31', block='Трек 3+1: перенос', title='А1: G из порядка — молекулы горизонта (Доу — Соркин, Бартон и др.): посев 0.180 (точно √3/10 = 0.173), кристалл 0.125 на ℓ² ⇒ шаг кристалла ≈ 0.71 ℓ_P',
    what='Горизонт Риндлера x = t и срез t = сдвиг, случайный буст и поворот мира; молекула — пара p₋ ≺ p₊ (p₋ в прошлом среза снаружи, p₊ в прошлом среза внутри, p₊ — единственное событие прошлого среза в будущем p₋); число на площадь; S = A/4ℓ_P².',
    params=[], presets={'как в документе': {}}, ref='track31-doc §90 (посев 0.1800 ± 0.0046 и 0.1722 ± 0.0039 при ρ = 2; кристалл 0.125 ± 0.009, 0.133 ± 0.008 при ρ = 2, при бустах до 0.2 и 1.0 — 0.114 и 0.123)', cost='~2 мин')
def exp_ga1_31(p, region=None):
    import re
    out = _run_script(_S('ga1_31.py'), {'NS': '60', 'LT': '12'}); nums = []
    a = re.search(r'посев: n = ([0-9.]+) ± ([0-9.]+)', out); b = re.search(r'кристалл: n = ([0-9.]+) ± ([0-9.]+)', out); c = re.search(r'ℓ = 2√n·ℓ_P = ([0-9.]+) ± ([0-9.]+) ℓ_P', out)
    if a: nums.append(num('np', 'посев: молекул горизонта на ℓ² (точно √3/10 = 0.1732)', float(a.group(1)), 0.1732, 3 * float(a.group(2)), fmt='{:.4f}'))
    if b: nums.append(num('nc', 'кристалл: молекул горизонта на ℓ²', float(b.group(1)), 0.125, 3 * float(b.group(2)), fmt='{:.4f}'))
    if c: nums.append(num('l', 'шаг кристалла в планковских длинах (если S = числу молекул)', float(c.group(1)), 0.71, 0.08, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Энтропия горизонта = число молекул горизонта — гипотеза Доу — Соркина. Прибор проверен на посеве (√3/10). У кристалла молекул меньше (0.69 от посева) и число не зависит от плотности и буста ⇒ ℓ ≈ 0.71 ℓ_P: '
            'шаг кристалла — планковский, масштаб окна (~10¹⁶ ГэВ) — производный.']}

@experiment(id='ga2_31', block='Трек 3+1: перенос', title='А2: второй прибор для G — запутанность полей через плоскость: скаляр 0.0242 на ā² (литература 0.024), Дирак — Вильсон 0.221; поля СМ ⇒ шаг ≈ 4.9 ℓ_P (А1: 0.71 ℓ_P)',
    what='Свободные поля на решётке счёта, плоский разрез, разложение по поперечному импульсу; энтропия половины цепочки (гауссовы состояния); сумма по составу СМ; ā/ℓ_P = 2√Σs. Фермион «точного импульса» — проверка сходимости.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §92 (скаляр 0.0242; скаляр «точный импульс» 0.0360; Дирак — Вильсон 0.2207; Σs = 5.97 ⇒ 4.89 ℓ_P)', cost='~1 мин')
def exp_ga2_31(p, region=None):
    import re
    out = _run_script(_S('ga2_31.py'), {}); nums = []
    a = re.findall(r'скаляр \(соседи\) s = ([0-9.]+)', out); b = re.findall(r'Дирак — Вильсон s = ([0-9.]+)', out); c = re.search(r'соседи \+ Вильсон\)\. .*?ā = 2√Σs · ℓ_P = ([0-9.]+) ℓ_P', out)
    if a: nums.append(num('sS', 'скаляр на кубической решётке: коэффициент площади на ā² (литература ≈ 0.024)', float(a[-1]), 0.024, 0.001, fmt='{:.4f}'))
    if b: nums.append(num('sD', 'Дирак — Вильсон: коэффициент площади на ā²', float(b[-1]), 0.2207, 0.002, fmt='{:.4f}'))
    if c: nums.append(num('l', 'шаг в планковских длинах, если гравитация наведена запутанностью полей СМ', float(c.group(1)), 4.89, 0.05, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Второй, независимый прибор (энтропия запутанности = 1/4G, если гравитация наведена полями): шаг ≈ 4.9 ℓ_P против 0.71 ℓ_P у молекул горизонта (А1). Оба — шаг планковский с точностью до множителя ~7; '
            'масштаб окна ~10¹⁶ ГэВ — производный. Фермион «точного импульса» закона площади не даёт (нелокальность) — для фермионов нужна локальная кинетика.']}

@experiment(id='ga3_31', block='Трек 3+1: перенос', title='А3: откуда масштаб окна в 10²–10³ раз ниже шага — связи не наведены (✗), слой простым счётом не даёт (✗/◐); остаётся трансмутация: контакт λ′ ≈ 0.13–0.17, того же порядка, что у пары пустых состояний',
    what='Бег SO(10) от M_G до шага (три состава хиггсов); условие составности α⁻¹ = 0 на шаге; λ′ = 1/ln(M_шаг/M_G); число внутренних меток события N_int в слое тонких координат.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §93 (α⁻¹ на шаге 50–60; λ′ = 0.130 / 0.174; N_int = 3.2 при w = 1.4, 55 при w = 2.0)', cost='~10 с')
def exp_ga3_31(p, region=None):
    import re
    out = _run_script(_S('ga3_31.py'), {}); nums = []
    a = re.findall(r'λ′ = 1/ln\(M_шаг/M_G\) = ([0-9.]+)', out)
    if a: nums += [num('l1', 'λ′ при шаге 0.71 ℓ_P', float(a[0]), 0.130, 0.002, fmt='{:.3f}'), num('l2', 'λ′ при шаге 4.9 ℓ_P', float(a[1]), 0.174, 0.002, fmt='{:.3f}')]
    b = re.search(r'хиггсы 10 \+ 126 \+ 45, b = -12.00: α⁻¹\(шаг\) = ([0-9.]+)', out)
    if b: nums.append(num('ai', 'α⁻¹ SO(10) на шаге 0.71 ℓ_P (хиггсы 10 + 126 + 45)', float(b.group(1)), 59.8, 0.2, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Отношение шага и масштаба окна пока не выводится. Лучший кандидат — размерная трансмутация: контакт λ′ ≈ 0.15 на шаге; вместе с λ ≈ 0.09 для пары пустых состояний — гипотеза одного контактного взаимодействия (~0.1) на шаге кристалла.']}

@experiment(id='ga4_31', block='Трек 3+1: перенос', title='А3б: кандидат на контакт ~0.1 — гравитация на шаге: α_g = 1/(16πn) = 0.157 против нужных 0.13, M_G ≈ 3·10¹⁶ против 8·10¹⁵ (◐: совпадение зависит от множителя 4π)',
    what='Сила гравитации на шаге из числа молекул горизонта n (§90): α_g = G·E²/4π = 1/(16πn); масштаб окна M_шаг·e^{−1/α_g}; второй прибор шага (§92); пара пустых состояний; четыре соглашения о нормировке.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §94 (α_g = 0.157; M_G = 2.9·10¹⁶ ГэВ; нужно 0.130)', cost='~1 с')
def exp_ga4_31(p, region=None):
    import re
    out = _run_script(_S('ga4_31.py'), {}); nums = []
    a = re.search(r'α_g = 1/\(16πn\) = ([0-9.]+); масштаб окна M_шаг·e\^\{−16πn\} = ([0-9.e+]+)', out)
    if a: nums += [num('ag', 'сила гравитации на шаге 1/(16πn)', float(a.group(1)), 0.157, 0.002, fmt='{:.3f}'), num('MG', 'масштаб окна из шага, ГэВ', float(a.group(2)), 2.9e16, 0.2e16, fmt='{:.2e}')]
    return {'numbers': nums, 'series': [], 'notes': ['Гравитация на планковском шаге кристалла имеет силу того же порядка, что нужный контакт; масштаб окна из одного числа кристалла выходит в ~4 раза выше бега связей. '
            'Но при других соглашениях о «силе гравитации» (без 4π, 8π) совпадение пропадает, а механизм ломки SO(10) гравитацией не показан — кандидат, не вывод.']}

@experiment(id='b2_31', block='Трек 3+1: перенос', title='Б2: мишень — связи на шаге без выбранных хиггсов: только СМ; лево-правая и Пати — Салам с условиями на шаге из геометрии (α_L = α_R — P-симметрия) ⇒ M_R и нужное отношение связей',
    what='Две петли (Мачачек — Вон) от M_Z до шага 0.71 / 4.9 ℓ_P; Ц1: α_L = α_R и α₃ = α̃_BL на шаге; Ц2: α_L = α_R на шаге; варианты: бидублет вещественный/комплексный, поле ломки дублет/триплет; «все равны» ⇒ масштаб встречи.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §96 (СМ на шаге 32.8 / 49.3 / 53.3; Ц2 дублет: M_R = 2.3·10¹³, α₄/α_L = 0.814; Ц1: α₃/α_L = 0.926)', cost='~5 с')
def exp_b2_31(p, region=None):
    import re
    out = _run_script(_S('b2_31.py'), {}); nums = []
    a = re.search(r'только СМ — α₁⁻¹ = ([0-9.]+), α₂⁻¹ = ([0-9.]+), α₃⁻¹ = ([0-9.]+)', out)
    if a: nums += [num('a1', 'α₁⁻¹ на шаге 0.71 ℓ_P (только СМ)', float(a.group(1)), 32.80, 0.05, fmt='{:.2f}'), num('a3', 'α₃⁻¹ на шаге 0.71 ℓ_P (только СМ)', float(a.group(3)), 53.26, 0.05, fmt='{:.2f}')]
    b = re.search(r'Пати — Салам\): α_L = α_R на шаге ⇒ M_R = ([0-9.e+]+) ГэВ; α₄⁻¹ = ([0-9.]+), α_L⁻¹ = α_R⁻¹ = ([0-9.]+) ⇒ α₄/α_L = ([0-9.]+)', out)
    if b: nums += [num('MR', 'Ц2, дублет: M_R из α_L = α_R на шаге, ГэВ', float(b.group(1)), 2.30e13, 0.1e13, fmt='{:.2e}'), num('r2', 'Ц2, дублет: нужное α₄/α_L на шаге', float(b.group(4)), 0.814, 0.003, fmt='{:.3f}')]
    c = re.search(r'α₃/α_L на шаге = ([0-9.]+)', out)
    if c: nums.append(num('r1', 'Ц1, дублет: нужное α₃/α_L на шаге', float(c.group(1)), 0.926, 0.003, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Мишень без выбранных хиггсов: условия на шаге — только из геометрии (P-симметрия ⇒ α_L = α_R). Масштаб второй ломки M_R выходит сам (2.3·10¹³ ГэВ для поля-состояния бита) — контакт λ не нужен. '
            'Нужное отношение связей на шаге ≠ 1 (0.81–0.95): равенство всех связей было бы только при шаге 10¹⁵–3·10¹⁶ ГэВ.']}

@experiment(id='b3_31', block='Трек 3+1: перенос', title='Б3: жёсткость тени у толстых и тонких направлений (Калуца — Клейн): отношение связей на шаге 0.79–0.95 на ступенях алфавита ≥ 5 (мишень 0.81–0.95); шаг 1–9 ℓ_P',
    what='Точный счёт по тонким меткам (тени толстых координат равнораспределены по шару): ⟨x′²⟩, ⟨y′²⟩ одной координаты; α_тонк/α_толст = ⟨x′²⟩/⟨y′²⟩; ℓ_P² = ⟨y′²⟩/(4α⁻¹). ρ = 0.5–8, w = 1.4–4.2.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §97 (ρ = 1, w = 2: 0.883; ρ = 4, w = 2: 0.806; ступень 3, ρ = 1: 1.555)', cost='~10 с')
def exp_b3_31(p, region=None):
    import re
    out = _run_script(_S('b3_31.py'), {}); nums = []
    def get(rho, w):
        m = re.search(r'ρ = %s \(r = [0-9.]+\), слой w = %s: .*?⇒ α_тонк/α_толст = ([0-9.]+)' % (re.escape(rho), re.escape(w)), out); return float(m.group(1)) if m else None
    for key, rho, w, ref in (('r12', '1', '2', 0.883), ('r42', '4', '2', 0.806), ('r114', '1', '1.4', 1.555)):
        v = get(rho, w)
        if v is not None: nums.append(num(key, 'α_тонк/α_толст при ρ = %s, w = %s' % (rho, w), v, ref, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Кристалл даёт отношение связей на шаге ≠ 1 из-за дискретности тонкой оси — тот же знак и размер, что требует бег от опыта; но число зависит от ρ и формы окна тонких (два ручных входа кристалла). '
            'Калуца — Клейн с α⁻¹ ≈ 47 даёт шаг 4D 1–9 ℓ_P — тот же диапазон, что у приборов гравитации.']}

@experiment(id='b4_31', block='Трек 3+1: перенос', title='Б4: геометрия не выбирает пустое состояние битов — толстая J запрещена сигнатурой (1, 3), тонкую не выделяет B₆ (лишь орбиту из 120), фазон ломает не туда ⇒ ломка самопроизвольна, её масштаб — из Б2',
    what='Перебор комплексных структур против формы мира; целые ортогональные матрицы Z[τ]; квартичная анизотропия тонкой тени; функционал плоскостей J.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §99 (анизотропия 0.464 при ρ = 1, w = 2; |B₆| = 46080)', cost='~5 с')
def exp_b4_31(p, region=None):
    import re
    out = _run_script(_S('b4_31.py'), {}); nums = []
    a = re.search(r'ρ = 1, w = 2: квартичная анизотропия тонкой тени Σy⁴/\(Σy²\)² = ([0-9.]+)', out)
    if a: nums.append(num('q', 'квартичная анизотропия тонкой тени (ρ = 1, w = 2; изотропно 0.375)', float(a.group(1)), 0.464, 0.002, fmt='{:.3f}'))
    b = re.search(r'порядок (\d+)', out)
    if b: nums.append(num('B6', 'порядок точной группы тонкой решётки', float(b.group(1)), 46080, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Вторая ломка (пустое состояние битов) — самопроизвольна: кристалл сводит выбор к дискретной орбите комплексных структур, но не к одной. Масштаб её не требует λ — его задаёт условие α_L = α_R на шаге (Б2).']}

@experiment(id='b5_31', block='Трек 3+1: перенос', title='Б5: один кристалл, три прибора — масштаб ломки M_P/(2√α⁻¹) ≈ 8·10¹⁷ ГэВ, M_R ≈ 2.7·10¹³; на ступени алфавита 5 отношение связей = мишени при ρ* = 1.29, шаг по Калуце — Клейну 6.5 ℓ_P против 4.9 у запутанности — в единицах всех событий; в единицах слоя меток 17 (◐−)',
    what='Самосогласованный масштаб ломки по Калуце — Клейну; Ц2 при нём (мишень); поиск ρ* на ступенях 5 и 7; шаг при ρ* против запутанности (§92) и молекул (§98).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §100 (M = 8.20·10¹⁷; M_R = 2.68·10¹³; мишень 0.861; ρ* = 1.29; ā₄/ℓ_P = 6.49)', cost='~10 с')
def exp_b5_31(p, region=None):
    import re
    out = _run_script(_S('b5_31.py'), {}); nums = []
    a = re.search(r'дублет \(вещественный бидублет\): масштаб ломки M = M_P/\(2√α₄⁻¹\) = ([0-9.e+]+) ГэВ.*?M_R = ([0-9.e+]+) ГэВ; мишень α₄/α_L = ([0-9.]+)', out)
    if a: nums += [num('M', 'масштаб ломки (дублет), ГэВ', float(a.group(1)), 8.20e17, 0.05e17, fmt='{:.2e}'), num('MR', 'M_R (дублет), ГэВ', float(a.group(2)), 2.68e13, 0.1e13, fmt='{:.2e}'), num('t', 'мишень α₄/α_L', float(a.group(3)), 0.861, 0.003, fmt='{:.3f}')]
    b = re.search(r'ступень алфавита 5 \(w = 2\): отношение равно мишени при ρ\* = ([0-9.]+) ⇒ шаг 4D по Калуце — Клейну ā₄/ℓ_P = ([0-9.]+)', out)
    if b: nums += [num('rho', 'ρ* на ступени 5 (дублет)', float(b.group(1)), 1.29, 0.02, fmt='{:.2f}'), num('st', 'шаг 4D по Калуце — Клейну при ρ*, ℓ_P', float(b.group(2)), 6.49, 0.05, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Один параметр (ρ на ступени алфавита) — два условия: отношение связей и шаг. На ступени 5 с полем-состоянием бита оба выполняются в пределах 30 % (шаг 6.5 против 4.9 ℓ_P); другие варианты — в 2–3 раза. Молекулы горизонта — в ~7 раз ниже.']}

@experiment(id='ga5_31', block='Трек 3+1: перенос', title='А1′: молекулы горизонта на самом 10-координатном кристалле — ~1.6–2.2 на площадь мира (тяжёлый хвост), шаг 4D ≈ 0.9 ℓ_P; против Калуцы — Клейна 6.6–8.9 ℓ_P на том же кристалле',
    what='Прибор Бартона (конус по всем 9 пространственным координатам, тонкие — в слое), поперечник — по толстым; ρ = 0.5 и 1, w = 2, 8 миров, буст ≤ 0.3; сравнение с ℓ_P² = ⟨y′²⟩/(4α⁻¹).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §98 (N/A = 1.6 и 2.2; ā₄/ℓ_P = 0.90 и 0.86)', cost='~3 мин')
def exp_ga5_31(p, region=None):
    import re
    out = _run_script(_S('ga5_31.py'), {}); nums = []
    for rho, ref in (('0.5', 1.6), ('1', 2.2)):
        m = re.search(r'ρ = %s, слой w = 2 .*?N/A = ([0-9.]+)' % re.escape(rho), out)
        if m: nums.append(num('n' + rho, 'молекул на площадь мира, ρ = %s' % rho, float(m.group(1)), ref, 0.15, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['На 10-координатном кристалле прибор молекул даёт шаг ≈ 0.9 ℓ_P (как на 4D-кристалле, 0.71), а Калуца — Клейн на том же кристалле — 6.6–8.9 ℓ_P, запутанность полей — 4.9. Распределение числа молекул по мирам — с тяжёлым хвостом (0–150): прибор здесь грубый.']}

@experiment(id='g1_31', block='Трек 3+1: перенос', title='Г1: форма окна тонких — знак опыта (цвет слабее слабого на шаге) дают окна-кубы; самодуальный куб попадает в мишень 0.81–0.93 на 17 из 24 плотностей; общий шар R¹⁶ исключён',
    what='Отношение α_тонк/α_толст (`b3_31`, Калуца — Клейн) для пяти семейств окна тонких в мире на 24 плотностях ρ = 0.3–30 (ступени алфавита ≥ 5).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §101 (самодуальный куб 0.801…1.234, 17 в мишени; общий шар 1.206…2.751)', cost='~1 мин')
def exp_g1_31(p, region=None):
    import re
    out = _run_script(_S('g1_31.py'), {}); nums = []
    a = re.search(r'самодуальный куб: .*?в мишени 0.81–0.93 — (\d+)', out)
    if a: nums.append(num('hit', 'самодуальный куб: плотностей в мишени (из 24)', float(a.group(1)), 17, 0.5, fmt='{:.0f}'))
    b = re.search(r'один шар R¹⁶: .*?α_тонк/α_толст = ([0-9.]+)…', out)
    if b: nums.append(num('min', 'общий шар R¹⁶: наименьшее отношение (> 1 — исключён)', float(b.group(1)), 1.206, 0.003, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Опыт (через жёсткость тени) выбирает форму окна тонких: каждая тонкая ось — своё одномерное окно (куб), а не шар. Самодуальный куб (мир = тень по каждой оси) почти без выбора плотности даёт отношение цвет/слабое 0.80–0.92.']}

@experiment(id='b6_31', block='Трек 3+1: перенос', title='Б6: следствия цепочки — протон практически стабилен (τ ~ 10⁴³ лет), но качели с m_ν^D = m_u дают слишком тяжёлое нейтрино: майорановская масса ~10⁹ ГэВ против нужных 6·10¹⁴ (◐/✗)',
    what='Майорановская масса ν^c (дублет — оператор размерности 5, триплет — f·M_R), качели при m_D = m_t, m_c, m_u; распад протона через X на масштабе ломки.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §102 (M_ν ≈ 8.8·10⁸ ГэВ; m_ν(m_t) ≈ 34 кэВ; τ_p ~ 4·10⁴³ лет)', cost='~1 с')
def exp_b6_31(p, region=None):
    import re
    out = _run_script(_S('b6_31.py'), {}); nums = []
    a = re.search(r'дублет: .*?майорановская масса ν\^c ~ ([0-9.e+]+) ГэВ; качели: m_D = m_t ⇒ m_ν ≈ ([0-9.e+]+) эВ', out)
    if a: nums += [num('Mn', 'майорановская масса ν^c (дублет), ГэВ', float(a.group(1)), 8.8e8, 0.1e8, fmt='{:.1e}'), num('mn', 'm_ν при m_D = m_t (дублет), эВ', float(a.group(2)), 3.4e4, 0.1e4, fmt='{:.1e}')]
    return {'numbers': nums, 'series': [], 'notes': ['Честное напряжение: при соотношении Пати — Салама m_ν^D = m_u нейтрино третьего поколения выходит ~34 кэВ вместо ~0.05 эВ. Нужно либо M_ν ~ 10¹⁴–10¹⁵ ГэВ, либо другие юкавы (руками, опись п. 11).']}

@experiment(id='recoil31', block='Движок мира', title='П3: отдача ядер на пульте 3D — ядра движутся (Верле, сила Гельмана — Фейнмана, поле ядер — Фурье-сдвиг); энергия держится до ~0.01 % от энергии 1s, полный импульс — до ~0.4 %',
    what='Водород + протон на 2 a₀, 48³, масса нуклона 50; приборы «расстояние между ядрами», «полная энергия (с отдачей)», «полный импульс (с отдачей)».',
    params=[], presets={'как в документе': {}}, ref='track31-doc §103 (расстояние 8.005 → 8.114; дрейф энергии ~0.01 % от 1s)', cost='~20 с')
def exp_recoil31(p, region=None):
    import re
    out = _run_script(_S('recoil31.py'), {}); nums = []
    a = re.search(r'расстояние ([0-9.]+) → ([0-9.]+); полная энергия [-0-9.]+ → [-0-9.]+ \(дрейф ([0-9.]+) % от энергии 1s\).*?\(([0-9.]+) %\)', out)
    if a: nums += [num('sep', 'расстояние между ядрами при t = 60', float(a.group(2)), 8.114, 0.005, fmt='{:.3f}'), num('dE', 'дрейф полной энергии, % от энергии 1s (должен быть мал)', float(a.group(3)), 0.01, 0.05, fmt='{:.3f}'),
                   num('dP', 'полный импульс / импульс ядра, % (должен быть мал)', float(a.group(4)), 0.41, 0.3, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['На пульте 3D ядра теперь движутся, как в браузере: галочка «ядра движутся (отдача)» и ползунок массы протона передаются в сцену. Сохранение энергии и импульса — проверка прибора.']}

@experiment(id='g2_31', block='Трек 3+1: перенос', title='Г2/Г4: «золотой алфавит» {0, ±τ⁻¹, ±1, ±τ} (самодуальный куб, r ∈ [τ, 2)) — отношение связей 0.786–0.845 ⇒ предсказание sin²θ_W(M_Z) = 0.178–0.219 против 0.2312 (✗)',
    what='Самодуальный куб на отрезке r ∈ [τ, 2) (ρ ∈ [0.10, 0.84)); Ц2 с тремя условиями на шаге (α_L = α_R, отношение из кристалла, M = M_P/(2√α₄⁻¹)) ⇒ sin²θ_W(M_Z) по α и α_s.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §104 (отношение 0.786…0.845; sin²θ_W = 0.1784 / 0.1877 / 0.2190 — дублет)', cost='~8 мин')
def exp_g2_31(p, region=None):
    import re
    out = _run_script(_S('g2_31.py'), {}); nums = []
    a = re.search(r'отношение связей на шаге = ([0-9.]+)…([0-9.]+)', out)
    if a: nums += [num('q0', 'золотой алфавит: наименьшее отношение', float(a.group(1)), 0.786, 0.002, fmt='{:.3f}'), num('q1', 'золотой алфавит: наибольшее отношение', float(a.group(2)), 0.845, 0.002, fmt='{:.3f}')]
    b = re.search(r'дублет: .*?отношение 0.845 ⇒ sin²θ_W\(M_Z\) = ([0-9.]+)', out)
    if b: nums.append(num('s2', 'предсказание sin²θ_W(M_Z) на краю отрезка (дублет; опыт 0.23122)', float(b.group(1)), 0.2190, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Отрицательный результат, записанный честно: самое естественное окно тонких (наименьший симметричный по Галуа алфавит с τ) даёт sin²θ_W на 5–25 % ниже опыта. Опытное значение лежит на следующей ступени (±2 в алфавите), но там диапазон 0.22–0.26 — не предсказание.']}

@experiment(id='g3_31', block='Трек 3+1: перенос', title='Г2б: последнее свободное число кристалла измерено по sin²θ_W — самодуальный куб, ρ* = 1.126 (единственное на ступенях r = 1.5–2.7), алфавит из 9 значений; шаг по Калуце — Клейну 2.8 ā₄ / 17.6 a в ℓ_P',
    what='Поиск ρ, где отношение связей самодуального куба = 0.8615 (Ц2 с опытными α, sin²θ_W, α_s); при ρ* — алфавит, метки, шаги ā₄ и a, ℓ_P по Калуце — Клейну, сравнение с приборами гравитации.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §105 (ρ* = 1.126; ā₄/ℓ_P = 2.81; a/ℓ_P = 17.6)', cost='~5 с')
def exp_g3_31(p, region=None):
    import re
    out = _run_script(_S('g3_31.py'), {}); nums = []
    a = re.search(r'ρ\* = ([0-9.]+) \(r = [0-9.]+\): алфавит .*?\((\d+) значений\).*?ā₄/ℓ_P = ([0-9.]+), a/ℓ_P = ([0-9.]+)', out)
    if a: nums += [num('rho', 'ρ*, измеренное по sin²θ_W', float(a.group(1)), 1.126, 0.003, fmt='{:.3f}'), num('al', 'значений в алфавите тонкой оси', float(a.group(2)), 9, 0.5, fmt='{:.0f}'),
                   num('s4', 'ā₄/ℓ_P (Калуца — Клейн)', float(a.group(3)), 2.81, 0.03, fmt='{:.2f}'), num('sa', 'a/ℓ_P (Калуца — Клейн)', float(a.group(4)), 17.6, 0.2, fmt='{:.1f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Кристалл задан полностью: окно тонких — самодуальный куб (Г1), плотность — измерена одним опытным числом (sin²θ_W). Шаг в планковских длинах по Калуце — Клейну лежит внутри вилки приборов гравитации; выбор внутри вилки — за кинетикой на 10D-графе.']}

@experiment(id='scenes2_31', block='Движок мира', title='П2: опыты движка как сцены — Е1 «водород поляризуется в поле» (α = 4.59 a₀³ против 4.514) и Е3 «молекула H₂ колеблется» (среднее поле + отдача: период 569 против 2π/ω = 587 из кривизны той же энергии)',
    what='Сцены записываются для страницы (кадры и объём 3D). Е1: внезапное поле, среднее ⟨x⟩ = αF. Е3: связь растянута на 1 узел, масса нуклона 20; ω² = k/μ, k — по трём релаксациям статической H₂.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §106 (α = 4.59; период/(2π/ω) = 0.970; дрейф 0.03 %)', cost='~12 мин')
def exp_scenes2_31(p, region=None):
    import re
    out = _run_script(_S('scenes2_31.py'), {}); nums = []
    a = re.search(r'α = ⟨x⟩/F = ([0-9.]+) a₀³', out)
    if a: nums.append(num('al', 'Е1: поляризуемость водорода из сцены, a₀³ (тем же прибором 4.514)', float(a.group(1)), 4.59, 0.1, fmt='{:.2f}'))
    b = re.search(r'период ([0-9.]+) против 2π/ω = ([0-9.]+) \(отношение ([0-9.]+)\); дрейф полной энергии ([0-9.]+) %', out)
    if b: nums += [num('pr', 'Е3: период колебаний H₂ / 2π/ω', float(b.group(3)), 0.970, 0.04, fmt='{:.3f}'), num('dE', 'Е3: дрейф полной энергии, % от энергии связи', float(b.group(4)), 0.03, 0.1, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Ещё две сцены «готовые предметы + прибор»: поляризация атома и колебание молекулы с движущимися ядрами. Боб (спины) и литий (принцип Паули) в сцену среднего поля не ложатся — нужна КВ в сцене.']}

@experiment(id='ytop31', block='Трек 3+1: перенос', title='Д3, проба: юкава из геометрии тени — y_t = g₂ на масштабе ломки ⇒ m_t ≈ 186 ГэВ (опыт 172.6, ◐ +8 %); но один вещественный бидублет даёт m_b ≈ m_t и m_ν^D = m_u (✗)',
    what='СМ, одна петля: g_i и y_t (y_b) от масштаба ломки 8.2·10¹⁷ ГэВ вниз; m_t = y_t(m_t)·v/√2, полюсная — с поправкой КХД; чувствительность к y_t на шаге; y_b = y_t (вещественный бидублет).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §108 (y_t(шаг) = 0.511; m_t полюсная 185.6; y_b/y_t при M_Z 0.97)', cost='~1 с')
def exp_ytop31(p, region=None):
    import re
    out = _run_script(_S('ytop31.py'), {}); nums = []
    a = re.search(r'полюсная ≈ ([0-9.]+) ГэВ', out)
    if a: nums.append(num('mt', 'm_t полюсная при y_t = g₂ на шаге, ГэВ (опыт 172.6)', float(a.group(1)), 185.6, 0.5, fmt='{:.1f}'))
    b = re.search(r'y_b/y_t = ([0-9.]+)', out)
    if b: nums.append(num('yb', 'y_b/y_t при M_Z (один вещественный бидублет; опыт ~1/41)', float(b.group(1)), 0.97, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Если юкава — та же геометрия тени, что и калибровочные поля, верхний кварк выходит естественно (186 ГэВ против 173). Но один вещественный бидублет не различает верхние и нижние массы: нужна вторая структура масс (Д3).']}

@experiment(id='g4_31', block='Трек 3+1: перенос', title='Г2в: погрешность от порогов — тяжёлые поля в 3 раза легче/тяжелее масштаба: мишень 0.843–0.881, ρ* = 0.81–1.60 (центр 1.126), M_R = 0.85–8.5·10¹³ ГэВ',
    what='Ц2 (дублет) с порогами k ∈ {1/3, 1, 3} на M_R и на масштабе ломки; разброс мишени ⇒ разброс ρ* по ступеням самодуального куба.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §110 (мишень 0.843…0.881; ρ* = 0.81…1.60)', cost='~3 мин')
def exp_g4_31(p, region=None):
    import re
    out = _run_script(_S('g4_31.py'), {}); nums = []
    a = re.search(r'мишень ([0-9.]+)…([0-9.]+) \(без порогов 0.8615\) ⇒ ρ\* = ([0-9.]+)…([0-9.]+)', out)
    if a: nums += [num('t0', 'мишень, нижний край', float(a.group(1)), 0.843, 0.002, fmt='{:.3f}'), num('t1', 'мишень, верхний край', float(a.group(2)), 0.881, 0.002, fmt='{:.3f}'),
                   num('r0', 'ρ*, нижний край', float(a.group(3)), 0.81, 0.02, fmt='{:.2f}'), num('r1', 'ρ*, верхний край', float(a.group(4)), 1.60, 0.02, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Мишень зависит только от порога на масштабе ломки (порог на M_R выпадает из условия α_L = α_R). Измеренная плотность — 0.81–1.60; нижний край касается верха золотого алфавита.']}

@experiment(id='scenes3_31', block='Движок мира', title='П2: «Боб» как сцена — два готовых водорода пролетают (3.75 a₀, 0.1 ат. ед.), обмен J(R) Гайтлера — Лондона запутывает спины: φ = ∫J dt ≈ π/2, CHSH ≈ 2.82',
    what='Облака живые (среднее поле; движущийся атом — сдвиг Галилея), спины — H = J(R(t)) S₁·S₂ с таблицей J той же решётки; фаза из сцены против интеграла по прямой; облако B у своего ядра.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §111 (φ = 1.459; C = 0.994; CHSH = 2.820)', cost='~8 мин')
def exp_scenes3_31(p, region=None):
    import re
    out = _run_script(_S('scenes3_31.py'), {}); nums = []
    a = re.search(r'φ = ([0-9.]+) против ∫J dt по прямой ([0-9.]+); облако B у своего ядра: ([0-9.]+) \(начало\) → ([0-9.]+) \(до встречи\); итог C = \|sin φ\| = ([0-9.]+), CHSH = ([0-9.]+)', out)
    if a: nums += [num('phi', 'фаза обмена из сцены φ', float(a.group(1)), 1.459, 0.01, fmt='{:.3f}'), num('dphi', 'φ(сцена) − ∫J dt (проверка интегрирования)', float(a.group(1)) - float(a.group(2)), 0.0, 0.002, fmt='{:.4f}'),
                   num('chsh', 'CHSH после пролёта (граница 2, Цирельсон 2.828)', float(a.group(6)), 2.820, 0.01, fmt='{:.3f}'), num('near', 'облако B у своего ядра до встречи', float(a.group(4)), 0.83, 0.05, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Белл из динамики в лаборатории: два готовых атома пролетают, обмен запутывает спины почти до предела Цирельсона. Облака — живые (среднее поле), спины — по таблице обмена той же решётки (как `bob31`).']}

@experiment(id='b7_31', block='Трек 3+1: перенос', title='Б7: нейтрино выбирает пару — поле ломки ν^cν^c P-симметрично ((10,1,3)+(10,3,1)): M_R = 4.4·10¹³, m_ν ≈ 0.16 эВ (◐ ×3); с ней нужная плотность ρ* = 0.24 — золотой алфавит (sin²θ_W 0.222–0.270 ∋ 0.2312)',
    what='Шесть составов поля ломки в цепочке Ц2 (самосогласованный масштаб ломки по Калуце — Клейну): M_R, майорановская масса (f·M_R или M_R²/M_ломки), m_ν с m_D на масштабе M_R, нужное отношение связей и ρ*; для пары — золотой алфавит ⇒ sin²θ_W.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §113 (D: M_R = 4.40·10¹³; m_ν = 0.16 эВ; отношение 0.793; ρ* = 0.24; sin²θ_W 0.2224…0.2700)', cost='~30 с')
def exp_b7_31(p, region=None):
    import re
    out = _run_script(_S('b7_31.py'), {}); nums = []
    a = re.search(r'Б7\. D \(.*?M_R = ([0-9.e+]+) ГэВ.*?нужное отношение связей ([0-9.]+) ⇒ ρ\* = ([0-9.]+)', out)
    if a: nums += [num('MR', 'D: M_R, ГэВ', float(a.group(1)), 4.40e13, 0.1e13, fmt='{:.2e}'), num('t', 'D: нужное отношение связей', float(a.group(2)), 0.793, 0.003, fmt='{:.3f}'), num('rho', 'D: ρ*', float(a.group(3)), 0.24, 0.01, fmt='{:.2f}')]
    b = re.search(r'Б7-нейтрино\. D: .*?m_ν ≈ ([0-9.e+-]+) эВ', out)
    if b: nums.append(num('mnu', 'D: m_ν₃ при f = 1, эВ (опыт ~0.05)', float(b.group(1)), 0.16, 0.02, fmt='{:.2f}'))
    c = re.search(r'предсказывает sin²θ_W\(M_Z\) = ([0-9.]+)…([0-9.]+)', out)
    if c: nums += [num('s0', 'D + золотой алфавит: sin²θ_W, нижний край', float(c.group(1)), 0.2224, 0.002, fmt='{:.4f}'), num('s1', 'D + золотой алфавит: sin²θ_W, верхний край', float(c.group(2)), 0.2700, 0.003, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Состояние бита (дублет) даёт нейтрино в кэВ — ✗; пара ν^cν^c в P-симметричном виде (как требует ядро) — 0.16 эВ при f = 1 (в 3 раза тяжелее нужного). С парой нужная плотность — на золотом алфавите, и он совместим с sin²θ_W (диапазон широкий — не предсказание). Лёгкая (15,2,2) ломает сшивку связей — m_b = m_t остаётся (✗).']}

@experiment(id='g5_31', block='Трек 3+1: перенос', title='Г3: приборы шага в одних единицах мира с явными соглашениями — две группы: Калуца — Клейн ≈ «10D-Планк = шаг» (×0.68 в варианте D), молекулы ≈ запутанность нулевых мод (×4–5 от них)',
    what='ℓ_P в единицах мира для вариантов A (ρ* = 1.126) и D (ρ* = 0.24): Калуца — Клейн, G₄ = G₁₀/V₆ при G₁₀ = ā⁸ и 8πG₁₀ = ā⁸, молекулы (S = N), запутанность (нулевые моды / весь 10D).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §114 (D: К–К 0.0402; 10D-Планк 0.0275; молекулы 0.2022; запутанность 0.1734)', cost='~2 с')
def exp_g5_31(p, region=None):
    import re
    out = _run_script(_S('g5_31.py'), {}); nums = []
    a = re.search(r'D \(пара, P-симметрично\).*?Калуца — Клейн ([0-9.]+) \(×1.00\); 10D-Планк, G₁₀ = ā¹⁰⁸ ([0-9.]+) \(×([0-9.]+)\).*?молекулы \(S = N\) ([0-9.]+) \(×([0-9.]+)\)', out)
    if a: nums += [num('kk', 'D: ℓ_P по Калуце — Клейну (единицы мира)', float(a.group(1)), 0.0402, 0.0005, fmt='{:.4f}'), num('r10', 'D: 10D-Планк / Калуца — Клейн', float(a.group(3)), 0.68, 0.02, fmt='{:.2f}'),
                   num('rm', 'D: молекулы / Калуца — Клейн', float(a.group(5)), 5.03, 0.05, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Разброс приборов шага — не одно соглашение: «10D-Планк» сдвигается соглашением в √(8π), запутанность — выбором лёгких мод, молекулы — гипотезой S = N. Калуца — Клейн без свободного соглашения и согласуется с «10D-Планк = шаг» в 1.5 раза (вариант D).']}

@experiment(id='k10_31', block='Трек 3+1: перенос', title='К1, К3: 10D-кинетика, тонкий сектор — скалярная нулевая мода одна, первая тонкая масса 0.76 (×6, по оси), 2135 мод легче обрезки 4D; с честной башней запутанность a/ℓ_P ≈ 120 (К–К 21); нормировка меток при бусте сохраняется',
    what='Золотой алфавит (ρ* = 0.24): скалярный оператор на тонких метках (мировые расстояния, мера окна) — спектр; запутанность с башней тонких мод; доли меток в бустованных областях растущего размера.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §115 (первая масса 0.76; Σ s/s₀ = 325 по 1200 модам; доля нулей 0.435 / 0.431 при весе 0.434)', cost='~4 мин')
def exp_k10_31(p, region=None):
    import re
    out = _run_script(_S('k10_31.py'), {}); nums = []
    a = re.search(r'первые массы ([0-9.]+)', out)
    if a: nums.append(num('m1', 'первая тонкая масса (1/единица мира)', float(a.group(1)), 0.76, 0.01, fmt='{:.2f}'))
    b = re.search(r'без буста / с бустом: ([0-9.]+) / ([0-9.]+)', out)
    if b: nums += [num('z0', 'доля нулевой тонкой координаты, без буста (вес 0.434)', float(b.group(1)), 0.435, 0.005, fmt='{:.3f}'), num('z1', 'то же с бустом 0.6', float(b.group(2)), 0.431, 0.005, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Тонкое пространство — не мелкое: первая тонкая масса в 5 раз легче обрезки 4D, лёгких тонких мод — тысячи. Нулевая мода есть и не меняется при бусте мира (критерии 1–2 ✓).']}

@experiment(id='k10c_31', block='Трек 3+1: перенос', title='К2: дираков оператор на тонких направлениях — наивный даёт ровно d нулевых мод поровну по киральности (k = 6 ⇒ 4 ⊕ 4̄), но ~2^k·d лёгких удвоителей; Вильсон (исправлен, §116) убирает удвоители и оставляет обособленную группу ровно из d мод',
    what='k = 2 и 4 тонких оси, точная диагонализация: нулевые моды и их киральность, число лёгких мод (|λ| < 0.1), наивный и Вильсон r = 1.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §115–116 (k = 4: нулевых 4 (2 + 2), лёгких 68 из 64; Вильсон — низшая группа 4 моды при 0.388)', cost='~1 мин')
def exp_k10c_31(p, region=None):
    import re
    out = _run_script(_S('k10c_31.py'), {}); nums = []
    a = re.search(r'k = 4 тонких осей .*?наивный: нулевых мод (\d+) .*?лёгких \|λ\| < 0.1 — (\d+)', out)
    if a: nums += [num('z4', 'k = 4, наивный: нулевых мод', float(a.group(1)), 4, 0.5, fmt='{:.0f}'), num('l4', 'k = 4, наивный: лёгких мод (удвоители)', float(a.group(2)), 68, 0.5, fmt='{:.0f}')]
    b = re.search(r'k = 4 тонких осей .*?Вильсон r = 1: нулевых мод (\d+).*?низшее ненулевое \|λ\| = ([0-9.]+)', out)
    if b: nums.append(num('w4', 'k = 4, Вильсон: низшая группа из d мод, |λ|', float(b.group(2)), 0.388, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Нулевые моды наивного тонкого Дирака — 4 ⊕ 4̄, но рядом сотни удвоителей. Вильсон убирает удвоители и оставляет ровно d мод, слегка массивных (край слоя); доменная стенка делает их лёгкими (`k10dw_31`).']}

@experiment(id='k10dw_31', block='Трек 3+1: перенос', title='К2б: доменная стенка в тонком секторе — при массе того же знака, что член Вильсона (M ≈ 2–3.5), ровно d лёгких мод у края слоя, без удвоителей, щель ×30–57; при M < 0 лёгких нет; для k = 6 — 4 ⊕ 4̄, одно поколение',
    what='Тонкое множество k = 2 и 4 осей (r = 1.765): H = iΓ∇ + Γ₇(W − M), W — Вильсон r = 1 (исправленный); скан M от −3 до +5: низшие |λ|, щель, доля на краю слоя.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §116 (k = 4: лучшее M = 3.25, 0.0066, щель ×57; k = 2: M = 1.75, 0.0091, ×31)', cost='~6 мин')
def exp_k10dw_31(p, region=None):
    import re
    out = _run_script(_S('k10dw_31.py'), {}); nums = []
    a = re.search(r'k = 4: доменная стенка — при M < 0 низшие ≥ ([0-9.]+).*?лучшее M = ([0-9.]+): ([0-9.]+), щель ×(\d+)', out)
    if a: nums += [num('neg', 'k = 4: при M < 0 низшая |λ| (лёгких нет)', float(a.group(1)), 0.54, 0.02, fmt='{:.2f}'), num('M', 'k = 4: лучшее M', float(a.group(2)), 3.25, 0.01, fmt='{:.2f}'),
                   num('l', 'k = 4: лёгкие d мод при лучшем M', float(a.group(3)), 0.0066, 0.001, fmt='{:.4f}'), num('g', 'k = 4: щель до остальных, раз', float(a.group(4)), 57, 3, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Механизм Каплана в тонких направлениях работает: одно поколение без удвоителей. Знак массы не условный (0 < M < W), но сама масса — новый вход; откуда она в кристалле — открытый вопрос (кандидат: профиль окна тени как «стенка»).']}

@experiment(id='k10p_31', block='Трек 3+1: перенос', title='К2в: масса доменной стенки из профиля окна тени M(y) = μ(1 − |y′|²/r²) — для четырёх тонких осей окно μ = 3.5–7 с ровно 4 лёгкими модами, лучшее μ = 5.5 (≈ шкала члена Вильсона): 0.0048, щель ×66',
    what='Тонкое множество k = 2 и 4 (r = 1.765): Вильсон r = 1 + масса стенки — постоянная или профиль окна; скан μ: окно с ровно d лёгкими модами, лучшее, щель, доля у края.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §117 (k = 4, профиль: μ 3.5…7.0, лучшее 5.5 — 0.0048, ×66; постоянная: 2.0…3.5)', cost='~10 мин')
def exp_k10p_31(p, region=None):
    import re
    out = _run_script(_S('k10p_31.py'), {}); nums = []
    a = re.search(r'k = 4, масса — профиль окна: окно μ с ровно 4 лёгкими \(< 0.1, щель > 3\) — ([0-9.]+)…([0-9.]+).*?лучшее μ = ([0-9.]+): ([0-9.]+), щель ×(\d+)', out)
    if a: nums += [num('lo', 'k = 4, профиль: нижний край окна μ', float(a.group(1)), 3.5, 0.01, fmt='{:.2f}'), num('hi', 'k = 4, профиль: верхний край окна μ', float(a.group(2)), 7.0, 0.01, fmt='{:.2f}'),
                   num('mu', 'k = 4, профиль: лучшее μ', float(a.group(3)), 5.5, 0.01, fmt='{:.2f}'), num('g', 'k = 4, профиль: щель, раз', float(a.group(5)), 66, 3, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Стенку может дать само окно тени: масса, наибольшая в середине слоя и нулевая на краю окна, оставляет ровно одно поколение без удвоителей. Коэффициент μ ≈ шкале члена Вильсона — совпадение порядка, не вывод.']}

@experiment(id='k10s_31', block='Трек 3+1: перенос', title='К2г: шесть тонких осей целиком — с массой стенки (постоянная 4.75) ровно 8 лёгких мод (4 ⊕ 4̄ — одно поколение) при ~0.003–0.011, щель ×30, без удвоителей',
    what='Золотой алфавит, 5917 меток × спинор 8: Вильсон r = 1 + постоянная масса стенки M = 4.75; LOBPCG для H² (20 векторов).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §117 (8 лёгких; следующие 0.332; щель ×30–37; профиль окна μ = 10.5 — 8 лёгких, ×13)', cost='~10 мин')
def exp_k10s_31(p, region=None):
    import re
    out = _run_script(_S('k10s_31.py'), {}); nums = []
    a = re.search(r'лёгких \(< 0.1\) — (\d+) .*?щель до следующих ×(\d+)', out)
    if a: nums += [num('n', 'лёгких мод (ожидание 4 ⊕ 4̄ = 8)', float(a.group(1)), 8, 0.5, fmt='{:.0f}'), num('g', 'щель до следующих, раз (зависит от досходимости LOBPCG)', float(a.group(2)), 33, 8, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['На полном шестимерном тонком множестве доменная стенка оставляет ровно 8 лёгких мод — кварт SU(4) и сопряжённый, одно поколение вместе с условием «16 из 32», без удвоителей.']}

@experiment(id='k10m_31', block='Трек 3+1: перенос', title='К2д: откуда масса доменной стенки — ни «доля члена Вильсона», ни «обратный локальный шаг» её не задают: лёгкое поколение — в разрозненных точках (осцилляции конечного слоя), лучшие значения у 2 и 4 осей расходятся (✗ — масса стенки = вход кинетики)',
    what='k = 2, 4: масса M(y) = m·W_loc(y) (диагональ члена Вильсона) и M(y) = κ·R_y (обратный шаг 4D-кристалла метки); скан, окно с ровно d лёгкими (щель > 3), лучшее по щели.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §118 (А: лучшие 1.06 / 0.26; Б: 5.00 / 2.50)', cost='~15 мин')
def exp_k10m_31(p, region=None):
    import re
    out = _run_script(_S('k10m_31.py'), {}); nums = []
    a = re.search(r'А: окно .*?лучшие по щели ([0-9.]+) / ([0-9.]+)', out); b = re.search(r'Б: окно .*?лучшие по щели ([0-9.]+) / ([0-9.]+)', out)
    if a: nums += [num('a2', 'А: лучшее m, k = 2', float(a.group(1)), 1.06, 0.03, fmt='{:.2f}'), num('a4', 'А: лучшее m, k = 4', float(a.group(2)), 0.26, 0.03, fmt='{:.2f}')]
    if b: nums += [num('b2', 'Б: лучшее κ, k = 2', float(b.group(1)), 5.0, 0.1, fmt='{:.2f}'), num('b4', 'Б: лучшее κ, k = 4', float(b.group(2)), 2.5, 0.1, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Масса доменной стенки не выводится из простых величин кристалла: лёгкое поколение появляется при разрозненных значениях (на оси всего 7 точек), и лучшие значения зависят от числа осей. Записана как вход кинетики (вместе с коэффициентом Вильсона).']}

@experiment(id='d3b_31', block='Трек 3+1: перенос', title='Д3б: поле масс как билинейная форма состояния битов — тождество Фирца + целый цвет ⇒ det Φ = 0; запрет голоморфной свёртки 126 ⇒ массы только у верхних (t, дираковская ν), b и τ в главном порядке — нуль (◐: иерархия ✓, величина m_b — следующий порядок)',
    what='16 через 5 мод (3 тонкие, 2 толстые); векторная и 5-формная части χᵀCΓχ; массы пар (f, f^c) для χ = ν^c + 0.1 ν; сравнение с полем масс = положение тени.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §119', cost='~10 с')
def exp_d3b_31(p, region=None):
    import re
    out = _run_script(_S('d3b_31.py'), {}); nums = []
    m = re.search(r'≤ ([0-9.e+-]+) — векторная', out)
    if m: nums.append(num('fierz', 'Фирц: max |X·X|/|X|²', float(m.group(1)), 0.0, 1e-12, fmt='{:.1e}'))
    m = re.search(r'm_d/m_u = ([0-9.]+)', out)
    if m: nums.append(num('pos', 'поле = положение тени: m_d/m_u', float(m.group(1)), 1.0, 1e-6, fmt='{:.3f}'))
    m = re.search(r'с сопряжением \(то же правило, что у пары\) — u ([0-9.]+), d ([0-9.]+)', out)
    if m: nums += [num('mu', 'χχ*: m_u', float(m.group(1)), 0.4, 1e-6, fmt='{:.3f}'), num('md', 'χχ*: m_d', float(m.group(2)), 0.0, 1e-9, fmt='{:.3f}')]
    m = re.search(r'ν\^D/u = ([0-9.]+)', out)
    if m: nums.append(num('c126', 'часть 126: ν^D/u', float(m.group(1)), 3.0, 1e-6, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Бидублет из состояния битов (а не из положения тени) вырожден: одна масса в каждой паре верх/низ — нуль. Какая — решает правило свёртки, которое требует пара ν^cν^c: нули у b и τ.']}

@experiment(id='bd31', block='Трек 3+1: перенос', title='Ш2а: оператор Бенинкасы — Доукера с весами посева на 4D-кристалле не конечен — условие ∫F dv = 0 нарушено (+6.6 при масштабе 24; на посеве 0.005)',
    what='Пары событий (τ ≤ 3.6, быстрота ≤ 1): плотность D_k(v) пар с k событиями внутри; моменты ∫D_k dv и ∫D_k v^{−1/2} dv; условия весов (1, −9, 16, −8). Посев — контроль.',
    params=[], presets={'как в документе': {'NW': 16, 'TMAX': 3.6}}, ref='track31-doc §120', cost='~30 с')
def exp_bd31(p, region=None):
    import re
    out = _run_script(_S('bd31.py'), {'NW': str(p.get('NW', 16)), 'TMAX': str(p.get('TMAX', 3.6)), 'OUT': _WORK}); nums = []
    for kind, ref, tol in (('посев', 0.0, 0.3), ('кристалл', 6.59, 0.7)):
        m = re.search(kind + r': условия весов посева \(1, −9, 16, −8\): Σ C_i M_\{i−1\} = ([+-]?[0-9.]+)', out)
        if m: nums.append(num('F0_' + ('p' if kind == 'посев' else 'c'), kind + ': Σ C_i ∫D dv', float(m.group(1)), ref, tol, fmt='{:+.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Веса Бенинкасы — Доукера выведены для случайного посева; у кристалла статистика интервалов другая, и B·1 расходится.']}

@experiment(id='bd2_31', block='Трек 3+1: перенос', title='Ш2б: веса даламбертиана из самого 1+1-кристалла считаются (метод возвращает (1, −2, 1) на посеве), но зависят от плотности, а явная схема всё равно неустойчива (✗)',
    what='1+1, ρ = 1: D_k(v), веса из условий ∫F = ∫Fv = 0, местный член ∫F ln v, нормировка; явная схема Клейна — Гордона с весами посева и кристалла.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §120', cost='~10 с')
def exp_bd2_31(p, region=None):
    import re
    out = _run_script(_S('bd2_31.py'), {'L': '30', 'NW': '4', 'RHOS': '1', 'ETAW': '1.7'}); nums = []
    m = re.search(r'посев, ρ = 1:.*?Веса из самого мира: \(1, ([-0-9.]+), ([-0-9.]+)\)', out)
    if m: nums += [num('p1', 'посев: вес слоя 1', float(m.group(1)), -2.044, 0.05, fmt='{:.3f}'), num('p2', 'посев: вес слоя 2', float(m.group(2)), 0.972, 0.05, fmt='{:.3f}')]
    m = re.search(r'кристалл, ρ = 1:.*?здесь: ∫F = ([-+0-9.]+), ∫Fv = ([-+0-9.]+)', out)
    if m: nums += [num('cF', 'кристалл, веса посева: ∫F', float(m.group(1)), -0.364, 0.05, fmt='{:+.3f}'), num('cFv', 'кристалл, веса посева: ∫Fv', float(m.group(2)), -0.943, 0.1, fmt='{:+.3f}')]
    m = re.search(r'веса кристалла max\|φ\| ([0-9.e+]+)', out)
    if m: nums.append(num('grow', 'явная схема, веса кристалла: lg max|φ|', math.log10(float(m.group(1))), 20.6, 1.0, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Неустойчивость явной схемы (maxwell-doc §12) — не от весов посева: с весами кристалла она та же.']}

@experiment(id='bd5_31', block='Трек 3+1: перенос', title='Ш2д: анизотропия статистики интервалов кристалла по быстроте спадает медленно — 1.9 у связей, ~0.2 у интервалов в 16–63 события (у посева — шум)',
    what='4D, рамка мира: число пар с k событиями внутри на гиперболический объём по полосам быстроты; σ_k по полосам.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §120', cost='~20 с')
def exp_bd5_31(p, region=None):
    import re
    out = _run_script(_S('bd5_31.py'), {'NW': '4', 'VMAX': '40'}); nums = []
    m = re.search(r'кристалл .*?k 0–0: σ = ([0-9.]+)', out)
    if m: nums.append(num('s0', 'кристалл: σ связей', float(m.group(1)), 1.86, 0.15, fmt='{:.2f}'))
    m = re.search(r'кристалл .*?k 16–31: σ = ([0-9.]+)', out)
    if m: nums.append(num('s16', 'кристалл: σ при k 16–31', float(m.group(1)), 0.20, 0.08, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Большой прогон (10 миров, v ≤ 80): σ = 1.83 / 1.07 / 0.26 / 0.40 / 0.20 / 0.14 при k = 0 / 2–3 / 4–7 / 8–15 / 16–31 / 32–63.']}

@experiment(id='bd6_31', block='Трек 3+1: перенос', title='Ш2е: у кристалла точная дискретная группа Лоренца — буст с ch η = τ (η₀ = 1.061) переводит мир в себя событие в событие; связи вдоль оси сидят на η₀ и 2η₀',
    what='Мир 18⁴ (сдвиг 0): образы событий при бусте η₀ вдоль x и z, 2η₀ и η = 0.5; связи с направлением вдоль x по быстроте.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §120', cost='~15 с')
def exp_bd6_31(p, region=None):
    import re
    out = _run_script(_S('bd6_31.py'), {}); nums = []
    for key, nm in (('η₀ вдоль x', 'x'), ('2η₀', '2')):
        m = re.search(key + r': образов в ящике (\d+), совпали с событиями (\d+)', out)
        if m: nums.append(num('b' + nm, 'буст ' + key + ': доля совпавших', int(m.group(2)) / int(m.group(1)), 1.0, 1e-9, fmt='{:.4f}'))
    m = re.search(r'η = 0.5 \(не из группы\): образов в ящике (\d+), совпали с событиями (\d+)', out)
    if m: nums.append(num('b05', 'буст 0.5: доля совпавших', int(m.group(2)) / int(m.group(1)), 0.0101, 0.003, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Группа порождена единицами Z[τ]: a = τ, b = 1, a² − τb² = 1; её сопряжение — поворот, сохраняющий шар тени. Замыкание по Зарискому — вся группа Лоренца.']}

@experiment(id='gold31', block='Трек 3+1: перенос', title='Ш3: два «золотых умножения» — буст ch η = τ (скорость 1/√τ) и растяжение в τ (мир содержит свою копию, увеличенную в τ) — точные симметрии толстого мира; тонкое окно ломает масштабную — оно и задаёт единственный масштаб',
    what='Скорость золотого буста и её повторения; τ·Мир(r) против Мира(r/τ) в ящике 24⁴; тонкий алфавит при r и τr.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §121', cost='~5 с')
def exp_gold31(p, region=None):
    import re
    out = _run_script(_S('gold31.py'), {}); nums = []
    m = re.search(r'скорость v₀ = ([0-9.]+) c', out)
    if m: nums.append(num('v0', 'скорость золотого буста', float(m.group(1)), 0.7862, 1e-4, fmt='{:.4f}'))
    m = re.search(r'в ящике (\d+), из них события Мира\(r\) — (\d+)', out)
    if m: nums.append(num('infl', 'τ·Мир ⊂ Мир: доля совпавших', int(m.group(2)) / int(m.group(1)), 1.0, 1e-9, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Симметрии, а не действие: буст фиксирует Лоренц во всех порядках, растяжение делает плотность толстого мира лишь единицами.']}

@experiment(id='g6_31', block='Трек 3+1: перенос', title='Г3б: вилка шага закрыта — у нулевых мод узлы все события (шаг ā₄, а не шаг слоя), молекулы — инструмент посева; Калуца — Клейн, запутанность и золотой дефект сходятся: ā₄ ≈ 4.4–6 ℓ_P',
    what='ℓ_P в единицах мира для вариантов D и A: Калуца — Клейн, запутанность (состав СМ и полный на шаге) с узлами ā₄, золотой дефект, «10D-Планк»; для сравнения — §114.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §122', cost='~3 с')
def exp_g6_31(p, region=None):
    import re
    out = _run_script(_S('g6_31.py'), {}); nums = []
    line = out.split('Г3б. D')[1].split('\n')[0] if 'Г3б. D' in out else ''
    for key, nm, ref in ((r'запутанность СМ, узлы — все события \(ā₄\)', 'ent', 0.90), (r'состав на шаге \(Σs = [0-9.]+\), узлы ā₄', 'entPS', 0.73), ('золотой дефект, ячейка ā₄', 'def', 0.91), (r'запутанность СМ на шаге слоя \(как в §114\)', 'old', 4.31)):
        m = re.search(key + r' [0-9.]+ \(×([0-9.]+)\)', line)
        if m: nums.append(num(nm, {'ent': 'D: запутанность СМ, узлы ā₄ / КК', 'entPS': 'D: запутанность, полный состав на шаге / КК', 'def': 'D: золотой дефект / КК', 'old': 'D: запутанность на шаге слоя (§114) / КК'}[nm], float(m.group(1)), ref, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Совпадение запутанности СМ (4.9) и золотого дефекта (4.87) — случайное: это разные гипотезы.']}

@experiment(id='k10z_31', block='Трек 3+1: перенос', title='К2е: масса стенки — та, при которой поколение точно безмассово: M* = 1.7676 (2 оси), 3.2277 (4 оси), ≈4.7 (6 осей); при других M остаточная масса 10¹⁵–10¹⁷ ГэВ; точный нуль нужен киральностью «16 из 32»',
    what='k = 2, 4: полная диагонализация, поиск M, где d-я |λ| = 0; k = 6: LOBPCG + отношение Рэлея и шаг Ньютона (в самопроверке не считается).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §123', cost='~8 мин (k = 6 — ещё ~1 ч, K6=1)')
def exp_k10z_31(p, region=None):
    import re
    out = _run_script(_S('k10z_31.py'), {'K6': '0'}); nums = []
    for k, ref in ((2, 1.767621), (4, 3.227714)):
        m = re.search(r'К2е-%d\..*?при M\* = ([0-9.]+)' % k, out)
        if m: nums.append(num('m%d' % k, 'M*, k = %d' % k, float(m.group(1)), ref, 1e-4, fmt='{:.6f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Остаточная масса лёгкой группы проходит через нуль в одной точке; при k = 6 (Ньютон) — см. журнал §123.']}

@experiment(id='bdcone2_31', block='Трек 3+1: перенос', title='Д2б: золотой дефект Вольтерры (1+1, склейка бустом ch η = τ) меняет O(1) связей и малых интервалов у каждого события вокруг — в счёте порядка ядро не локально (как и у посева)',
    what='1+1, ρ = 4, ромб L = 18: события вне клина, порядок со склейкой (транзитивен); изменённые связи и интервалы с 1–2 событиями внутри по радиусу и накопленно.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §124', cost='~5 с')
def exp_bdcone2_31(p, region=None):
    import re
    out = _run_script(_S('bdcone2_31.py'), {'RHO': '4', 'L': '18'}); nums = []
    m = re.search(r'кристалл, ρ = 4, L = 18: интервалы с 0 внутри.*?накоплено в круге радиуса [0-9 ]+: ([0-9 ]+)', out)
    if m:
        c = [float(v) for v in m.group(1).split()]; nums += [num('c4', 'кристалл: изменённых связей в круге R = 4', c[3], 222, 2, fmt='{:.0f}'), num('c12', 'кристалл: в круге R = 12', c[7], 1129, 5, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Почти светоподобные связи от всех событий проходят у вершины — счёт связей видит дефект отовсюду.']}

@experiment(id='bdcone3_31', block='Трек 3+1: перенос', title='Д2в: знакопеременная сумма Бенинкасы — Доукера не даёт ядра — сигнал η₀ ≈ 1 тонет в разбросе B·1 по событиям (17 у кристалла, 23 у посева) — ✗',
    what='ΔS(R) = Σ ΔB·1 по общим событиям минус вклад вырезанного клина (с вычетом фона) при дефиците η₀ и 2η₀; веса посева на посеве, веса кристалла на кристалле.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §124', cost='~15 с')
def exp_bdcone3_31(p, region=None):
    import re
    out = _run_script(_S('bdcone3_31.py'), {'RHO': '4', 'L': '18', 'NS': '4'}); nums = []
    m = re.search(r'кристалл, ρ = 4, L = 18, дефицит 1η₀:.*?разброс B·1 по событиям ([0-9.]+)', out)
    if m: nums.append(num('sp', 'кристалл: разброс B·1 по событиям', float(m.group(1)), 17.49, 0.3, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['На кристалле B·1 — не гладкая местная плотность: разброс детерминированный, но в 17 раз больше сигнала дефекта.']}

@experiment(id='core31', block='Трек 3+1: перенос', title='Д2г: действие ядра золотого дефекта из вещества — (η₀/2π)·Σs на ячейку: 1.01 (состав СМ), 1.57 (полный на шаге) против 0.83 у Калуцы — Клейна; дефект стоит около одного кванта действия на ячейку',
    what='Конический метод: S_ядра = (δ/2π)·Σs·A/ā² при δ = η₀; сравнение с η₀/(8πG) при ℓ_P из §122.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §124', cost='~1 с')
def exp_core31(p, region=None):
    import re
    out = _run_script(_S('core31.py'), {}); nums = []
    m = re.search(r'состав СМ \(Σs = [0-9.]+\): ([0-9.]+); полный состав на шаге \(Σs = [0-9.]+\): ([0-9.]+); требование Калуцы — Клейна: ([0-9.]+)', out)
    if m: nums += [num('sm', 'ядро из вещества, СМ', float(m.group(1)), 1.008, 0.002, fmt='{:.3f}'), num('ps', 'ядро из вещества, полный состав', float(m.group(2)), 1.573, 0.003, fmt='{:.3f}'), num('kk', 'требование КК', float(m.group(3)), 0.828, 0.002, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['1.008 у состава СМ — совпадение чисел (η₀/2π · 5.97), не вывод.']}

@experiment(id='seam31', block='Трек 3+1: перенос', title='Д2е: золотой дефект невидим только у события в центре окна (1 из 405); вокруг прочих шов — фазонная стенка, доля уцелевших событий = пересечение кругов на 1.8|p′| (невязка 0.007); и «золотое неравенство»: интервал² × расстояние в тени² ≥ 1 для любых двух событий',
    what='1+1, ρ = 4: золотой буст вокруг каждого события у центра — доля образов-событий против формулы; |N(Q)| по 346 тыс. пар.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §125', cost='~10 с')
def exp_seam31(p, region=None):
    import re
    out = _run_script(_S('seam31.py'), {}); nums = []
    m = re.search(r'средняя невязка ([0-9.]+)', out)
    if m: nums.append(num('res', 'шов: невязка формулы кругов', float(m.group(1)), 0.007, 0.003, fmt='{:.3f}'))
    m = re.search(r'невидимый шов \(доля 1\) — только у (\d+) событий из (\d+)', out)
    if m: nums.append(num('inv', 'невидимых швов', int(m.group(1)), 1, 0, fmt='{:.0f}'))
    m = re.search(r'минимум ([0-9.]+), доля целых ([0-9.]+)', out)
    if m: nums += [num('nmin', 'min |N(Q)|', float(m.group(1)), 1.0, 1e-6, fmt='{:.6f}'), num('nint', 'доля целых', float(m.group(2)), 1.0, 1e-6, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['В тени золотой буст — поворот на 128.17°: окно сдвигается на (I − B′)p′.']}

@experiment(id='sakh31', block='Трек 3+1: перенос', title='Д2д: наведённая жёсткость среза из энергии вакуума скаляра на координатной решётке — не тот знак (×−17 от запутанности): регулятор решётки в координатах не ковариантен (✗ метод)',
    what='Скаляр на кубической решётке, γ_ij = (1 − 2Ψ)δ_ij, Ψ = ε cos qx; коэффициент при ε²q² у энергии вакуума против −1/(16πG).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §125', cost='~5 с')
def exp_sakh31(p, region=None):
    import re
    out = _run_script(_S('sakh31.py'), {'N': '48', 'NP': '24'}); nums = []
    m = re.search(r'отношение ([-0-9.]+)', out)
    if m: nums.append(num('ratio', '1/G_нав / 4s', float(m.group(1)), -16.59, 0.1, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Физическая обрезка решётки в координатах меняется вместе с Ψ — это и даёт ложный градиентный член.']}

@experiment(id='cone31', block='Трек 3+1: перенос', title='Д2ж: конический дефект на срезе — у квадратной решётки с вершиной вне узла ΔE = 0.60·[−(1−n)s_n] при всех n (форма соотношения ✓, общий множитель регулятора); у кристалла вершина — узел (центр окна), и контактная энергия вершины ≈ 0.9(1−n) перекрывает его в 10–35 раз',
    what='Срез мира 2+1 (Z[τ]², круглое окно) и квадратная решётка; конусы из k = 3, 5, 8 четвертей (точная симметрия 90°), котангенсная кинетика, Дирихле снаружи; энергия вакуума против Реньи полукруга.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §126', cost='~1.5 мин')
def exp_cone31(p, region=None):
    import re
    out = _run_script(_S('cone31.py'), {'KINDS': 'square_c,crystal', 'RS': '14,20,26'}); nums = []
    m = re.search(r'итог квадратная, вершина в центре клетки: n = 0.75:.*?отношение ([-0-9.]+); n = 1.25:.*?отношение ([-0-9.]+); n = 2.00:.*?отношение ([-0-9.]+)', out)
    if m: nums += [num('q%d' % i, 'квадратная (вершина вне узла): ΔE / [−(1−n)s_n], n = %s' % nn, float(m.group(i + 1)), ref, 0.03, fmt='{:.2f}') for i, (nn, ref) in enumerate((('3/4', 0.61), ('5/4', 0.60), ('2', 0.60)))]
    m = re.search(r'кристалл, R = 26:.*?ΔE\(k = 3/5/8\) = ([-+0-9.]+) / ([-+0-9.]+) / ([-+0-9.]+)', out)
    if m: nums.append(num('c3', 'кристалл: ΔE при k = 3', float(m.group(1)), 0.2195, 0.002, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Теневого кристалла с точным поворотом на 128.17° нет: поворот бесконечного порядка требует неограниченного окна в мире.']}

@experiment(id='cone4_31', block='Трек 3+1: перенос', title='Д2з: наведённая G на полностью дискретном 4D-регуляторе (конус в евклидовой решётке, вершина вне узла): 1/G = 0.0528 на скаляр — 0.55 от запутанности; с этим множителем полный состав на шаге даёт ℓ_P = 0.98 от Калуцы — Клейна',
    what='Конусы из 3, 5, 8 четвертей в плоскости (x, y) × две плоские решёточные оси; свободная энергия через спектр сечения; линейная по дефициту часть; R = 8, 12, 16.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §127', cost='~2 с')
def exp_cone4_31(p, region=None):
    import re
    out = _run_script(_S('cone4_31.py'), {}); nums = []
    m = re.search(r'1/G_нав = ([0-9.]+) на скаляр против 4s = 0.0968 из запутанности \(отношение ([0-9.]+)\)', out)
    if m: nums += [num('ginv', '1/G_нав на скаляр', float(m.group(1)), 0.0528, 0.0005, fmt='{:.4f}'), num('ratio', 'к запутанности', float(m.group(2)), 0.55, 0.01, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Множитель для фермионов и калибровочных полей принят тем же — не проверено.']}

@experiment(id='cone4f_31', block='Трек 3+1: перенос', title='Д2и: наведённая G от дираковского фермиона (Вильсон) через конус на 4D-решётке: 1/G = 0.362 — притяжение, 0.41 от запутанности (скаляр — 0.55)',
    what='Спинорный конус из 3, 4, 5 четвертей (поворот копий со спинорным множителем, −1 на шве — обход даёт поворот на дефицит; k = 4 совпадает с плоской решёткой), импульсы по двум осям.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §128', cost='~15 с')
def exp_cone4f_31(p, region=None):
    import re
    out = _run_script(_S('cone4f_31.py'), {'RS': '4,6,8', 'NP': '10'}); nums = []
    m = re.search(r'Фермион: 1/G_нав = ([0-9.]+), отношение к запутанности ([0-9.]+)', out)
    if m: nums += [num('g', '1/G на фермион', float(m.group(1)), 0.3622, 0.003, fmt='{:.4f}'), num('r', 'к запутанности', float(m.group(2)), 0.41, 0.01, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='cone4g_31', block='Трек 3+1: перенос', title='Д2к: калибровочное поле на конусе = скаляр на решётке + скаляр на двойственной, у которой узел в вершине: контактный член −3.88 (член Кабата) перекрывает всё — калибровочные поля снижают 1/G',
    what='U(1) в калибровке Фейнмана: A_z, A_τ сокращаются с духами; 1-формы сечения по Ходжу = узлы + грани; центральная грань конуса — k-угольник площади k/4.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §128', cost='~2 с')
def exp_cone4g_31(p, region=None):
    import re
    out = _run_script(_S('cone4g_31.py'), {'RS': '12'}); nums = []
    m = re.search(r'двойственная \(узел в вершине\) ([-+0-9.]+) ⇒ калибровочное поле ([-+0-9.]+)', out)
    if m: nums += [num('d', 'двойственный скаляр (контактный член)', float(m.group(1)), -3.8817, 0.01, fmt='{:+.4f}'), num('g', '1/G на калибровочное поле', float(m.group(2)), -3.8291, 0.01, fmt='{:+.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Знак совпадает с континуумом (векторные поля снижают наведённую 1/G), величина — от регулятора.']}

@experiment(id='conecr31', block='Трек 3+1: перенос', title='Д2м: регулятор самого кристалла — окно сдвинуто на (½, ½), кристалл симметричен поворотом на 90° вокруг точки, которая не событие: коническая связь 0.55–0.57 при всех n (квадратная — 0.60), 4D: 1/G = 0.0511 против 0.0528 у квадратной',
    what='Срез 2+1 (энергия вакуума у конусов против Реньи полукруга) и 4D (сечение-кристалл × две решёточные оси) с вершиной вне события.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §129', cost='~1 мин')
def exp_conecr31(p, region=None):
    import re
    out = _run_script(_S('cone31.py'), {'KINDS': 'crystal_c', 'RS': '14,20,26'}) + _run_script(_S('cone4_31.py'), {'KIND': 'crystal_c'}); nums = []
    m = re.search(r'вершина вне события: n = 0.75:.*?отношение ([-0-9.]+); n = 1.25:.*?отношение ([-0-9.]+); n = 2.00:.*?отношение ([-0-9.]+)', out)
    if m: nums += [num('r%d' % i, 'кристалл, вершина вне события: ΔE/[−(1−n)s_n], n = %s' % nn, float(m.group(i + 1)), ref, 0.03, fmt='{:.2f}') for i, (nn, ref) in enumerate((('3/4', 0.57), ('5/4', 0.55), ('2', 0.55)))]
    m = re.search(r'1/G_нав = ([0-9.]+) на скаляр', out)
    if m: nums.append(num('g4', 'кристалл 4D: 1/G на скаляр', float(m.group(1)), 0.0511, 0.0005, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Вращение вокруг (½, ½) переводит Z[τ]² в себя: (I − R)(½, ½) = (1, 0).']}

@experiment(id='tt31', block='Трек 3+1: перенос', title='Д2л: жёсткость для гравитационных волн (поперечно-бесследовая мода) = жёсткости конического дефекта: 1/G_TT = 0.0527–0.0540 против 0.0528 — одно G для волн и статики, волны устойчивы',
    what='Скаляр на кубической решётке, h_xy = ε cos qz; энергия вакуума во втором порядке, коэффициент при ε²q² против (64πG)⁻¹; решётки 48³ и 96³.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §129', cost='~5 с')
def exp_tt31(p, region=None):
    import re
    out = _run_script(_S('tt31.py'), {'N': '96'}); nums = []
    m = re.search(r'1/G_TT = 64πβ = ([0-9.]+)', out)
    if m: nums.append(num('g', '1/G_TT на скаляр (96³)', float(m.group(1)), 0.0540, 0.0005, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Объём при TT-возмущении не меняется — обрезка решётки не «дышит», ложного члена §125 нет.']}

@experiment(id='cone4cr_31', block='Трек 3+1: перенос', title='Д2о: полный счёт на событиях — все четыре оси на золотых кристаллах (сечение конуса — кристалл с вершиной вне события, поперёк — кристалл с круглым окном): 1/G ≈ 0.050 на скаляр — 0.95 от квадратной решётки',
    what='K_конус ⊗ 1 + 1 ⊗ K_попер; поперечный круг R_t = 10…22 с Дирихле, подгонка по 1/R_t (проверена на квадратных поперечных осях: 0.0508 против точных 0.0511).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §130', cost='~5 с')
def exp_cone4cr_31(p, region=None):
    import re
    out = _run_script(_S('cone4cr_31.py'), {'RTS': '10,14,18,22'}); nums = []
    m = re.search(r'1/G → ([0-9.]+) при R_t', out)
    if m: nums.append(num('g', '1/G на скаляр, все оси — кристалл', float(m.group(1)), 0.0507, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ttw31', block='Трек 3+1: перенос', title='Д2н: волна во времени — на решётке с непрерывным временем наведённая скорость гравитационных волн 0.65c (β_q/β_ν = 0.42): равенство c требует равноправия времени и пространства на шаге — у кристалла его даёт точная группа Γ',
    what='Отклик вакуума скаляра на бегущую TT-волну h_xy = ε cos(qz − νt), коэффициенты при q² и ν²; решётки 48³ и 96³.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §130', cost='~3 с')
def exp_ttw31(p, region=None):
    import re
    out = _run_script(_S('ttw31.py'), {'N': '96'}); nums = []
    m = re.search(r'скорость волн² = β_q/\(−β_ν\) = ([0-9.]+)', out)
    if m: nums.append(num('v2', 'скорость² (гамильтонова решётка)', float(m.group(1)), 0.4219, 0.005, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['На евклидовой (дискретной по времени) решётке и на кристалле скорость — c по симметрии.']}

@experiment(id='gw31', block='Трек 3+1: перенос', title='П: сцена «гравитационная волна проходит через кристалл» — события среза растягиваются вдоль x и сжимаются вдоль z (поляризация «+»), ΔL/L по событиям = ±h/2',
    what='Срез Z[τ]², круглое окно; кольцо из 16 событий; h = 0.25 sin(2πt/60) (амплитуда преувеличена); запись сцены в work/scenes.json.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §130', cost='~3 с')
def exp_gw31(p, region=None):
    import re
    out = _run_script(_S('gw31.py'), {}); nums = []
    m = re.search(r'расхождение ([0-9.e+-]+)', out)
    if m: nums.append(num('d', 'ΔL/L против h/2', float(m.group(1)), 0.0, 1e-12, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='k7a_31', block='Трек 3+1: перенос', title='К7а: поколения как копии одного состояния в золотом масштабе? В спектре тонкого Дирака в M* одна лёгкая группа; следующие группы того же состава — тяжёлые (k = 4: 0.61, 0.87, 1.07), отношения 1.41, 1.75 — не степени τ; лёгкая группа живёт на внешней оболочке |y| = τ (74 %), оболочки τ⁻¹ почти нет — ✗ в буквальном виде',
    what='k = 2, 4: полный спектр H(M*), группы и кратности, группы ровно из d мод, отношения масс в степенях τ, доли лёгкой группы по оболочкам алфавита 0, τ⁻¹, 1, τ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §131', cost='~15 с')
def exp_k7a_31(p, region=None):
    import re
    out = _run_script(_S('k7a_31.py'), {}); nums = []
    m = re.search(r'k = 4: группы ровно из d = 4 мод .*?: 0.0000, ([0-9.]+), ([0-9.]+), ([0-9.]+)', out)
    if m: nums += [num('g1', 'k = 4: вторая группа из 4 мод', float(m.group(1)), 0.6135, 0.002, fmt='{:.4f}'), num('g2', 'k = 4: третья', float(m.group(2)), 0.8651, 0.002, fmt='{:.4f}')]
    m = re.search(r'k = 4: лёгкая группа по оболочкам .*?: ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('sh', 'k = 4: доля лёгкой группы на оболочке τ', float(m.group(4)), 0.742, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Метка с |y| = τ⁻¹ имеет тень τ — у края окна тени, вес мал; поэтому лёгкая группа её избегает.']}

@experiment(id='gen2_31', block='Трек 3+1: перенос', title='К7б: три оболочки золотого алфавита — это три ненулевых класса F₄ (умножение на τ по модулю 2 — точная Z₃), но динамически они неравноправны: окно тени даёт оболочке τ⁻¹ вес 0.026, все группы тонкого Дирака сидят на оболочке τ — Z₃-образов поколения нет',
    what='Классы значений тонкой оси по модулю 2 и действие ×τ на них; веса окна тени по оболочкам; k = 4, M*: доли групп спектра на оболочках 0 / τ⁻¹ / 1 / τ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §132', cost='~15 с')
def exp_gen2_31(p, region=None):
    import re
    out = _run_script(_S('gen2_31.py'), {}); nums = []
    m = re.search(r'τ⁻¹ → ([0-9.]+) \(тень τ', out)
    if m: nums.append(num('w', 'вес окна тени на оболочке τ⁻¹ (к нулевой)', float(m.group(1)), 0.026, 0.002, fmt='{:.3f}'))
    m = re.search(r'на оболочке τ \(([0-9]+)–([0-9]+) %\), на τ⁻¹ — ([0-9.]+) %', out)
    if m: nums += [num('lo', 'наименьшая доля d-кратной группы на оболочке τ, %', float(m.group(1)), 49, 1.5), num('t1', 'наибольшая доля на оболочке τ⁻¹, %', float(m.group(3)), 0.2, 0.15, fmt='{:.1f}')]
    m = re.search(r'умножение на τ: 1 → (\S+) → (\S+) → (\S+) \(порядок 3\)', out)
    if m: nums.append(num('z3', 'умножение на τ по модулю 2 возвращает 1 за 3 шага', 1.0 if m.group(3) == '1' else 0.0, 1.0, 1e-9, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Арифметическая тройка (§38) есть, но окно её ломает: оболочки 1, τ, τ⁻¹ имеют веса 0.46, 0.77, 0.026 — поколения из оболочек не выходят.']}

@experiment(id='k7c_31', block='Трек 3+1: перенос', title='К7в: вторая точка массы стенки — точно безмассовыми становятся сразу несколько видов (удвоители с импульсом π вдоль одной тонкой оси); на 4 осях — ровно тройка (12 мод) в M₂* = 9.378, одиночка отщеплена; спаривание осей в комплексные плоскости делит тройку на 2 + 1 — каждая группа проходит через нуль в своей точке',
    what='Тонкий Дирак с Вильсоном, k = 4, кристалл ρ* = 0.24: поиск нулей низшей |λ|(M) у второй щели; группы мод у нуля; со спариванием осей (инвариант y₀²y₁² + y₂²y₃², ε = 0.01): двойка и одиночка проходят через нуль в разных точках.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §133', cost='~15 мин')
def exp_k7c_31(p, region=None):
    import re
    out = _run_script(_S('k7c_31.py'), {}); nums = []
    m = re.search(r'без спаривания: вторая нуль-точка M₂\* = ([0-9.]+); группы у нуля \|λ\| × кратность: ([0-9.e+-]+)×(\d+), ([0-9.e+-]+)×(\d+)', out)
    if m: nums += [num('M2', 'вторая нуль-точка M₂*', float(m.group(1)), 9.3777, 0.002, fmt='{:.4f}'), num('n3', 'мод, проходящих через нуль вместе (тройка видов × 4)', int(m.group(3)), 12, 0.5),
                   num('l3', '|λ| тройки в M₂*', float(m.group(2)), 0.0, 1e-5, fmt='{:.1e}'), num('l1', 'одиночка в M₂* (масса)', float(m.group(4)), 0.0468, 0.001, fmt='{:.4f}')]
    m = re.search(r'ε = 0.01, нуль двойки: вторая нуль-точка M₂\* = ([0-9.]+); группы у нуля \|λ\| × кратность: ([0-9.e+-]+)×(\d+)', out)
    if m: nums += [num('n2', 'спаривание: мод в группе, проходящей через нуль (двойка видов × 4)', int(m.group(3)), 8, 0.5), num('l2', '|λ| двойки в её нуле', float(m.group(2)), 0.0, 1e-5, fmt='{:.1e}')]
    m = re.search(r'ε = 0.01, нуль одиночки: вторая нуль-точка M₂\* = ([0-9.]+); группы у нуля \|λ\| × кратность: ([0-9.e+-]+)×(\d+)', out)
    if m: nums.append(num('n1', 'спаривание: одиночка проходит через нуль отдельно (мод)', int(m.group(3)), 4, 0.5))
    return {'numbers': nums, 'series': [], 'notes': ['На шести осях (наш мир) без спаривания — 1 + 5; со спариванием в три комплексные плоскости ожидается 1 + 2 + 3 (☐ счёт k7c6_31). Какая точка M выбирается миром — открыто.']}

@experiment(id='k7c6_31', block='Трек 3+1: перенос', title='К7в-6: на шести тонких осях (наш мир) вторая нуль-точка массы стенки — пять видов (40 мод) безмассовы вместе при M₂* = 11.701; со спариванием осей в три комплексные плоскости пятёрка делится на 2 + 3, и тройка видов (24 моды) проходит через нуль отдельно',
    what='Обобщённая задача H₀v = M·Γ₇v в подпространстве низших мод (векторы прогона LOBPCG `k7c6_31` при M ≈ 11.7, сохранены в work/): точки M и их кратности без спаривания и со спариванием ε = 0.01.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §133', cost='~1 мин с сохранёнными векторами (без них — часы: прогон k7c6_31)')
def exp_k7c6_31(p, region=None):
    import re, os
    nums = []
    for eps, wf, exp_ in (('0', 'k7c6_X1.npy', ((8, None), (40, 11.7008))), ('0.01', 'k7c6_Xe.npy', ((8, None), (16, None), (24, 11.7199)))):
        out = _run_script(_S('k7c6m_31.py'), {'EPS': eps, 'WARM': os.path.join(_WORK, wf)})
        m = re.search(r'группы точек M × кратность: (.*)', out)
        if not m: continue
        g = [(float(a), int(b)) for a, b in re.findall(r'([0-9.]+)×(\d+)', m.group(1)) if 11.5 < float(a) < 11.9]
        nums.append(num('g' + eps, 'ε = %s: число отдельных нуль-точек у второй щели' % eps, len(g), len(exp_), 0.5, fmt='{:.0f}'))
        big = max(g, key=lambda x: x[1]) if g else None
        if big: nums += [num('n' + eps, 'ε = %s: мод в наибольшей группе (видов × 8)' % eps, big[1], exp_[-1][0], 0.5, fmt='{:.0f}'),
                         num('M' + eps, 'ε = %s: её нуль-точка M' % eps, big[0], exp_[-1][1], 0.002, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Без спаривания: одиночка 8 + пятёрка 40 (перестановки шести осей: 1 + 5). Со спариванием (инвариант Σ y²_{2j}y²_{2j+1}): 8 + 16 + 24 — тройка = число комплексных плоскостей.']}

@experiment(id='rscan_31', block='Трек 3+1: перенос', title='К7: коэффициент Вильсона r сдвигает нуль-точки массы стенки, но не меняет кратностей — при r = 0.5 тройка (12 мод) снова проходит через нуль вместе (M = 8.34, 8.50); кратности — представления перестановок осей',
    what='k = 4, кристалл ρ* = 0.24, r = 0.5: скан массы стенки M ∈ [8, 9], нули низшей |λ| и кратности групп у нуля.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §134', cost='~10 мин')
def exp_rscan_31(p, region=None):
    import re
    out = _run_script(_S('rscan_31.py'), {'RW': '0.5', 'MLO': '16', 'MHI': '18'}); nums = []
    z = [(float(a), float(b), int(c)) for a, b, c in re.findall(r'([0-9.]+): ([0-9.e+-]+)×(\d+)', out)]
    t = [x for x in z if x[2] == 12 and x[1] < 1e-5]
    nums.append(num('n12', 'r = 0.5: точных нулей тройки (12 мод) в M ∈ [8, 9]', len(t), 2, 0.5, fmt='{:.0f}'))
    if t: nums.append(num('M12', 'r = 0.5: первая точка тройки', t[0][0], 8.3397, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['При r = 1 тройка — в M = 9.378 (опыт k7c_31), при r = 2 — семь точек на 15.6…23.7: положения от r зависят, кратности (4, 8, 12) — нет.']}

@experiment(id='evac_31', block='Трек 3+1: перенос', title='К7: энергия вакуума тонких фермионов −½Σ|λ| монотонна по массе стенки — минимума нет, точку она не выбирает',
    what='k = 4, r = 1: E(M) на сетке M = 0…14 с шагом 1; ищем минимумы.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §134', cost='~5 мин')
def exp_evac_31(p, region=None):
    import re
    out = _run_script(_S('evac_31.py'), {'MMAX': '14', 'DM': '1'}); nums = []
    m = re.search(r'минимумы E\(M\): ([^;]*);', out)
    if m: nums.append(num('nmin', 'число минимумов E(M) на 0…14', len([x for x in m.group(1).split(',') if x.strip()]), 0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Без бозонной части и без потенциала самой стенки энергия моря Дирака массу стенки не выбирает.']}

@experiment(id='gmass_31', block='Трек 3+1: перенос', title='К7д: профили трёх поколений в тонком пространстве перекрываются на 0.62 — иерархию масс перекрытия не дают (не больше ×1.6, в природе 10²–10⁵)',
    what='Векторы тройки (24 моды, 6 осей, ε = 0.01, M = 11.7195): разделение по плоскостям, профили плотности, перекрытия; матрица масс от поля в пространстве поколений.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §135', cost='~10 с')
def exp_gmass_31(p, region=None):
    import re
    out = _run_script(_S('gmass_31.py'), {}); nums = []
    m = re.search(r'перекрытие профилей разных видов ([0-9.]+)', out)
    if m: nums.append(num('ovl', 'перекрытие профилей двух разных поколений (1 — одинаковые, 0 — раздельные)', float(m.group(1)), 0.620, 0.02, fmt='{:.3f}'))
    m = re.search(r'χ в одном поколении: .*отношение крайних ([0-9.]+)', out)
    if m: nums.append(num('hier', 'отношение масс тяжёлого и лёгкого поколения, χ в одном поколении', float(m.group(1)), 1.61, 0.05, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Перекрытия плотностей — приближение (спинорная свёртка не учтена); вывод: спонтанный выбор поколения иерархию не даёт.']}

@experiment(id='chir6_31', block='Трек 3+1: перенос', title='К7е: киральность тройки — у каждого из трёх видов по 4 моды проходят нуль вверх и 4 вниз, одинаково во всех плоскостях',
    what='6 осей, ε = 0.01, M = 11.7195: наклоны dλ/dM = −⟨Γ₇⟩ в вырожденной группе (собственные числа −PΓ₇P), разложение по плоскостям.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §136', cost='~10 с')
def exp_chir6_31(p, region=None):
    import re
    out = _run_script(_S('chir6_31.py'), {}); nums = []
    m = re.search(r'тройка: вверх (\d+) / вниз (\d+) \(по (\d+) \+ (\d+) на вид\), \|наклон\| ([0-9.]+)', out)
    if m:
        nums.append(num('up', 'мод тройки, проходящих нуль вверх (из 24)', int(m.group(1)), 12, 0.5, fmt='{:.0f}'))
        nums.append(num('upv', 'на один вид: вверх (из 8)', int(m.group(3)), 4, 0.5, fmt='{:.0f}'))
        nums.append(num('sl', '|dλ/dM| мод тройки', float(m.group(5)), 0.240, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Каждый вид устроен одинаково (4 + 4) — три одинаковые копии, без «зеркального» поколения внутри тройки.']}

@experiment(id='color6_31', block='Трек 3+1: перенос', title='К7ж: номер поколения — не цвет: у каждого вида тройки полный набор 8 спинорных весов (кварк трёх цветов + лептон); проекция 10 → 4 + 6 плоскости не различает',
    what='6 осей, ε = 0.01, M = 11.7195: точные повороты на 90° в каждой плоскости (метки + спинор) — их заряды на 24 модах по видам; симметрия окна, весов и спаривания при перестановках плоскостей; проекция спиновых генераторов SU(4) на тройку.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §137', cost='~10 с')
def exp_color6_31(p, region=None):
    import re
    out = _run_script(_S('color6_31.py'), {}); nums = []
    m = re.search(r'полным набором 8 спинорных весов \(кварк трёх цветов \+ лептон\): (\d) из 3; повороты перемешивают виды ([0-9.e+-]+); построение симметрично по плоскостям: (\S+);', out)
    if m:
        nums.append(num('full', 'видов тройки с полным набором 8 спинорных весов (одно поколение = 8)', int(m.group(1)), 3, 0.5, fmt='{:.0f}'))
        nums.append(num('mix', 'повороты на 90° перемешивают виды (должно быть ≈ 0)', float(m.group(2)), 0.0, 0.01, fmt='{:.1e}'))
        nums.append(num('sym', 'построение (окно, веса, спаривание) симметрично по плоскостям: 1 — да', 1.0 if m.group(3) == 'да' else 0.0, 1.0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Поколение отличается от другого только знаком при повороте на 90° в своей плоскости; цветовые заряды у всех трёх одинаковы.']}

@experiment(id='gen7_31', block='Трек 3+1: перенос', title='К7з: решётка Z[τ] три поколения не различает (точная симметрия, классы F₄ одинаковы); неравное спаривание по плоскостям выгодно фермионам, но даёт массы 1 : 1 : 2, не иерархию',
    what='6 осей, M = 11.7195: цикл плоскостей (метки + спинор) — коммутатор с оператором, собственные числа тройки в симметризованном подпространстве, профили, классы F₄; ε_j = 0.01 + δ·(1, 1, −2): массы групп и излом энергии моря.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §138', cost='~10 с')
def exp_gen7_31(p, region=None):
    import re
    out = _run_script(_S('gen7_31.py'), {}); nums = []
    m = re.search(r'\|CH − HC\| / \|H\| = ([0-9.e+-]+)', out)
    if m: nums.append(num('comm', 'цикл плоскостей: |CH − HC|/|H| (точная симметрия ⇒ ≈ 0)', float(m.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    m = re.search(r'отношение масс групп ([0-9.]+), κ = ([0-9.]+), излом энергии ([0-9.]+)', out)
    if m:
        nums.append(num('ratio', 'неравное спаривание (1, 1, −2): отношение масс групп (ждём 2)', float(m.group(1)), 2.0, 0.15, fmt='{:.2f}'))
        nums.append(num('kap', 'κ = ΔM_вида / Δε_вида при неизменном среднем', float(m.group(2)), 4.57, 0.2, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Равенство масс трёх видов — теорема (оператор точно переходит в себя при цикле плоскостей), а не точность счёта.', 'Цена конденсата c·ΣΔε² — модель; вывод 1 : 1 : 2 от неё зависит.']}

@experiment(id='so4_31', block='Трек 3+1: перенос', title='К7и: поле, нечётное при повороте в своей плоскости, — масса поколений во втором порядке (√m линеен по полю); на 4 осях энергия моря выбирает диагональ',
    what='4 оси (две плоскости), точная диагонализация в нуль-точке двойки (ε = 0.01): первый порядок, коэффициенты α, β, γ второго порядка, массы при g = (g,0) и (g,g), энергия −½Σ|λ| по углу поля.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §139', cost='~15 мин')
def exp_so4_31(p, region=None):
    import re
    out = _run_script(_S('so4_31.py'), {}); nums = []
    m = re.search(r'масса вида ∝ g\^([0-9.]+); ΔE\(ось\) − ΔE\(диагональ\) при ρ = 0.016: ([0-9.e+-]+)', out)
    if m:
        nums.append(num('pow', 'показатель роста массы вида по полю (второй порядок ⇒ 2)', float(m.group(1)), 2.0, 0.1, fmt='{:.2f}'))
        nums.append(num('dE', 'ΔE(ось) − ΔE(диагональ) при ρ = 0.016 (> 0 — выгоднее диагональ)', float(m.group(2)), 5.92e-05, 1e-05, fmt='{:.2e}'))
    return {'numbers': nums, 'series': [], 'notes': ['На 4 осях: α = 6.79 (своя плоскость), β = 0.42 (чужая), γ = 6.00 (связь видов).']}

@experiment(id='sec6_31', block='Трек 3+1: перенос', title='К7и-6: «одна частичка по кусочкам» — тонкий оператор шести осей по 64 секторам зарядов поворотов, полный спектр точно; масса тройки во втором порядке почти не зависит от того, в какой плоскости поле',
    what='Сектора — общие собственные векторы поворотов на 90° в трёх плоскостях (по орбитам меток); нуль тройки, коэффициенты α (своя плоскость), β (чужая), γ (связь видов).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §139', cost='~4 мин')
def exp_sec6_31(p, region=None):
    import re
    out = _run_script(_S('sec6_31.py'), {}); nums = []
    m = re.search(r'нуль тройки M = ([0-9.]+)', out)
    if m: nums.append(num('M', 'нуль тройки (точно, по секторам)', float(m.group(1)), 11.719532, 1e-4, fmt='{:.6f}'))
    m = re.search(r'β/α = ([0-9.]+), γ/α = ([0-9.]+)', out)
    if m:
        nums.append(num('ba', 'β/α — масса вида от поля чужой плоскости к своей', float(m.group(1)), 1.028, 0.01, fmt='{:.3f}'))
        nums.append(num('ga', 'γ/α — связь видов', float(m.group(2)), 0.343, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Сектора делят задачу 47 336 на 64 куска 528 … 979; связь секторов 8·10⁻¹³.']}

@experiment(id='ene6_31', block='Трек 3+1: перенос', title='К7и-6б: энергия моря на шести осях выбирает поле поровну во всех плоскостях (диагональ); массы тройки там 1 : 1.42 : 1.42, Q Коиде 0.336 — не 2/3',
    what='Точная диагонализация по слитым секторам при поле g = ρ·(ось | ребро | диагональ), ρ = 0.008 и 0.016, M = 11.719532: ΔE = −½Σ|λ| − E₀ и 24 массы тройки.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §139', cost='~15 мин')
def exp_ene6_31(p, region=None):
    import re
    out = _run_script(_S('ene6_31.py'), {'MT': '11.719532', 'RHOS': '0.008,0.016'}); nums = []
    m = re.search(r'ρ = 0.016: ΔE ось ([0-9.e+-]+), ребро ([0-9.e+-]+), диагональ ([0-9.e+-]+) — выгоднее: (.+?)   ', out)
    if m: nums.append(num('diag', 'выгоднее диагональ (1,1,1): 1 — да', 1.0 if 'диагональ' in m.group(4) else 0.0, 1.0, 0.5, fmt='{:.0f}'))
    m = re.search(r'ρ = 0.016, диагональ \(1,1,1\): ΔE = [0-9.e+-]+; массы тройки \|λ\| × кратность: ([0-9.e+-]+)×8, ([0-9.e+-]+)×16', out)
    if m:
        a, b = float(m.group(1)), float(m.group(2)); Q = (a + 2 * b) / (a ** .5 + 2 * b ** .5) ** 2
        nums.append(num('ratio', 'отношение масс в выбранном направлении', b / a, 1.417, 0.02, fmt='{:.3f}'))
        nums.append(num('Q', 'величина Коиде Q (лептоны 0.6667; равные массы 1/3)', Q, 0.3355, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Разница энергий направлений растёт как ρ⁴ (квадратичная часть изотропна по симметрии); цена самого поля не учтена.']}

@experiment(id='flux6_31', block='Трек 3+1: перенос', title='К7к: J как магнитный поток в тонких плоскостях — все нуль-точки массы стенки сразу (собственные числа Γ₇H₀ по секторам); ориентация J на спектр не влияет',
    what='6 осей, ε = 0.01: поток B_j (фазы Пайерлса, симметричная калибровка) — нуль-точки около одного поколения и тройки с кратностями и видами; сравнение B = (1,1,1) и (1,1,−1).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §140', cost='~6 мин')
def exp_flux6_31(p, region=None):
    import re
    nums = []
    o0 = _run_script(_S('flux6_31.py'), {'B': '0,0,0'})
    m = re.search(r'около тройки: .*?([0-9.]+)×24', o0)
    if m: nums.append(num('M0', 'без потока: тройка (24 моды) в нуль-точке', float(m.group(1)), 11.7195, 2e-4, fmt='{:.4f}'))
    a = _run_script(_S('flux6_31.py'), {'B': '1,1,1'}); b = _run_script(_S('flux6_31.py'), {'B': '1,1,-1'})
    na = re.search(r'всего нуль-точек на \(0, 14\): (\d+)', a); nb = re.search(r'всего нуль-точек на \(0, 14\): (\d+)', b)
    if na and nb:
        ta = a.split('около тройки:')[1].split('\n')[0]; tb = b.split('около тройки:')[1].split('\n')[0]
        nums.append(num('same', 'поток (1,1,1) и (1,1,−1): спектр нуль-точек совпадает (1 — да)', 1.0 if (na.group(1) == nb.group(1) and ta == tb) else 0.0, 1.0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Одинаковый поток во всех плоскостях расщепляет компоненты внутри поколения; поколения остаются тройками (S₃).']}

@experiment(id='fluxm_31', block='Трек 3+1: перенос', title='К7к-6б: поток J в целых квантах различает поколения сильнее всего прежнего (до ×11), но разрушает чистую тройку и не даёт закона иерархии',
    what='6 осей, M = 11.719532: массы видов при потоке (0,0,0), (1,0,0), (1,1,0), (2,1,0), (3,2,1) квантов (квант 0.6).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §140', cost='~6 мин')
def exp_fluxm_31(p, region=None):
    import re
    out = _run_script(_S('fluxm_31.py'), {}); nums = []
    def lows(cfg):
        m = re.search(r'B=\[' + cfg + r'\], M=[0-9.]+: вид0: ([0-9.e+-]+).*?вид1: ([0-9.e+-]+).*?вид2: ([0-9.e+-]+).*?од/дв: ([0-9.e+-]+)', out)
        return [float(x) for x in m.groups()] if m else None
    a = lows(r'0\.6, 0\.6, 0\.0'); b = lows(r'1\.8, 1\.2, 0\.6'); c_ = lows(r'0\.6, 0\.0, 0\.0')
    if a: nums.append(num('r110', 'поток (1,1,0): отношение масс поколений (крайние)', max(a[:3]) / min(a[:3]), 4.77, 0.2, fmt='{:.2f}'))
    if b: nums.append(num('r321', 'поток (3,2,1): отношение масс поколений (крайние)', max(b[:3]) / min(b[:3]), 11.4, 0.5, fmt='{:.1f}'))
    if c_: nums.append(num('sd', 'поток (1,0,0): масса «одиночки/двойки» (лишний вид становится лёгким)', c_[3], 1.83e-05, 2e-06, fmt='{:.2e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Масса стенки взята от мира без потока; поток и M не выведены — подбирать их нельзя.']}

@experiment(id='fluxcol_31', block='Трек 3+1: перенос', title='К7л: поток J расщепляет цвета кварка по отношению к поколению (цвет «своей» плоскости отдельно от двух других) — цвет перестаёт быть точным, поток как J ✗',
    what='6 осей, ε = 0.01, поток (0.5, 0.5, ±0.5): у каждой нуль-точки около тройки — вид, цвет по спинорным весам, наклон; при смене знака J в плоскости — переименование «лептон ↔ цвет этой плоскости».',
    params=[], presets={'как в документе': {}}, ref='track31-doc §141', cost='~3 мин')
def exp_fluxcol_31(p, region=None):
    import re
    out = _run_script(_S('fluxcol_31.py'), {'CFG': '0.5,0.5,0.5'}); nums = []
    m = re.search(r'цвета c0 \(совпадает с плоскостью вида\) ([0-9.]+), цветов c1, c2 — ([0-9.]+) и ([0-9.]+)', out)
    if m:
        nums.append(num('dM', 'сдвиг нуль-точки цвета «своей» плоскости от двух других цветов (0 — цвет точен)', float(m.group(2)) - float(m.group(1)), 0.3858, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Кластеры нулей: цвет = плоскость вида — по 3, цвет ≠ плоскость — по 6, лептон — по 3: метка поколения сцеплена с цветом.']}

@experiment(id='score31', block='Трек 3+1: перенос', title='Сводка «один вход — все массы»: на входе только v = 246 ГэВ; по нынешним правилам кристалла из 9 заряженных масс в пределах 20 % — одна (t, +8 %), остальные ✗; цвета ✓, ν ◐',
    what='Собирает предсказания `ytop31` (m_t), `b7_31` (M_R ⇒ m_ν₃), правило §119 (b, τ = 0 в главном порядке) и вырождение поколений (§134–138) в таблицу «кристалл / опыт».',
    params=[], presets={'как в документе': {}}, ref='track31-doc §143', cost='~1 мин')
def exp_score31(p, region=None):
    import re
    out = _run_script(_S('score31.py'), {}); nums = []
    m = re.search(r'✓ (\d+), ◐ (\d+) \(в пределах 20 %\), ✗ (\d+)', out)
    if m: nums.append(num('ok', 'заряженных масс в пределах 20 % (из 9) — честный счёт модели', int(m.group(2)), 1, 0.5, fmt='{:.0f}'))
    m = re.search(r'ν₃ кристалл ([0-9.]+) эВ', out)
    if m: nums.append(num('nu', 'm_ν₃, эВ (опыт ≈ 0.05)', float(m.group(1)), 0.16, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Это не опыт, а счёт: что модель сегодня даёт количественно при одном входе.']}

@experiment(id='ind10_31', block='Трек 3+1: перенос', title='Д1-шаг-скаляр: тонкая башня одного 10D-скаляра в наведённой G — на шаге слоя вклад ~3 % от фермиона (ā₄/ℓ_P = 0.77 на поле); башня на шаге всех событий — двойной счёт',
    what='c(μ) 4D-скаляра массы μ (конус, §127) на сетке; тонкий лапласиан (5917 мод), μ_k = m_k·a (a = 4.77·ā₄ = 0.849); Σ_k c(μ_k).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §144', cost='~15 с')
def exp_ind10_31(p, region=None):
    import re
    out = _run_script(_S('ind10_31.py'), {}); nums = []
    m = re.search(r'Σ c = ([0-9.]+) .*?ā₄/ℓ_P = ([0-9.]+)', out)
    if m:
        nums.append(num('sig', 'Σ c(μ_k) одного 10D-скаляра на шаге слоя', float(m.group(1)), 13.43, 0.2, fmt='{:.2f}'))
        nums.append(num('r', 'ā₄/ℓ_P от одного 10D-скаляра', float(m.group(2)), 0.768, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Скаляры почти не влияют: каждый 10D-скаляр добавляет ~3 % к Σ фермиона.']}

@experiment(id='ind10f_31', block='Трек 3+1: перенос', title='Д1-шаг-фермион: наведённая G от одного 10D-фермиона с полной тонкой башней совпадает с Калуцей — Клейном (ā₄/ℓ_P = 4.30–4.64 против 4.43) на всём плато масс стенки 3…8; в точке тройки — ×1.7',
    what='Полный спектр тонкого Дирака (64 сектора) при M = 3, 4.7653, 6, 8, 11.7195; c_f(μ) фермиона Вильсона (`cone4f_31`, массивные точки сошлись); шаг слоя a = 0.849; одна дираковская мода на пару ±λ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §144', cost='~6 мин')
def exp_ind10f_31(p, region=None):
    import re
    out = _run_script(_S('ind10f_31.py'), {'MS': '3,4.7653,6,8,11.7195'}); nums = []
    m = re.search(r'M = 4\.7653: .*?ā₄/ℓ_P = ([0-9.]+)', out)
    if m: nums.append(num('r1', 'ā₄/ℓ_P от одного 10D-фермиона при M₁* (Калуца — Клейн 4.43)', float(m.group(1)), 4.64, 0.05, fmt='{:.2f}'))
    m = re.search(r'M = 11\.7195: .*?ā₄/ℓ_P = ([0-9.]+)', out)
    if m: nums.append(num('r2', 'то же в точке тройки M₂*', float(m.group(1)), 7.69, 0.1, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Предсказанная связь на шаге α₄⁻¹ = 44.8·(4.43/(ā₄/ℓ_P))² = 41 … 47 на плато (нужно 44.8).']}

@experiment(id='ind10w_31', block='Трек 3+1: перенос', title='Д1-метрология: с настоящей плотностью событий по меткам (шаг слоя метки ∝ w^{-1/4}) башня фермиона даёт ā₄/ℓ_P = 2.0–2.3 на плато (×2 от Калуцы — Клейна) — согласие §144 не устойчиво к метрологии',
    what='Шаг слоя метки a_ℓ = a·(w_max/w_ℓ)^{1/4} (Σw/max w = 520 — проверено); вклад моды k — Σ_ℓ p_kℓ c(m_k a_ℓ)/a_ℓ²; скаляр и фермион (64 сектора) при M = 3 … 11.72.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §145', cost='~7 мин')
def exp_ind10w_31(p, region=None):
    import re
    out = _run_script(_S('ind10w_31.py'), {'MS': '4.7653,11.7195'}); nums = []
    m = re.search(r'M = 4\.7653: .*?ā₄/ℓ_P = ([0-9.]+)', out)
    if m: nums.append(num('r1', 'ā₄/ℓ_P от фермиона при M₁* с плотностью по меткам (КК 4.43)', float(m.group(1)), 2.256, 0.03, fmt='{:.3f}'))
    m = re.search(r'M = 11\.7195: .*?ā₄/ℓ_P = ([0-9.]+)', out)
    if m: nums.append(num('r2', 'то же в точке тройки', float(m.group(1)), 3.59, 0.05, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Ответ зависит от того, как 4D-регулятор действует на события разных меток, — это 10D-кинетика (п. 1), не выбор.']}

@experiment(id='ev4_31', block='Трек 3+1: перенос', title='Д1-10D-кинетика, калибровка на настоящих событиях (2 толстые + 1–2 тонкие, МКЭ на триангуляции Делоне, конус): не сошлось — R/U скачет 0.6–1.5 с размером области',
    what='Варианты плотности меток R (настоящая), U (центральная для всех), M (средняя для всех); 1/G из конуса k = 3, 4, 5 с поперечными решёточными импульсами; печать отношений и трёх правил метрологии.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §146', cost='~1 мин')
def exp_ev4_31(p, region=None):
    import re
    out = _run_script(_S('ev4_31.py'), {'KT': '1', 'RC': '7'}); nums = []
    m = re.search(r'меток (\d+); 1/G: R/U = ([0-9.]+)', out)
    if m: nums.append(num('nl', 'меток (одна тонкая ось)', int(m.group(1)), 7, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Метод не сошёлся: разности свободной энергии конуса на малых квазикристаллических областях шумят на ±50 %; нужны области R ≳ 20 и разреженные методы.']}

@experiment(id='vp4_31', block='Трек 3+1: перенос', title='Д1-связь: наведённая калибровочная жёсткость фермиона Вильсона массы μ на решётке (постоянное поле на торе) — π_D(1) = 0.0050, квадратична по полю, логарифм к −1/(6π²) при μ → 0',
    what='Тор L×L с n = 1, 2 квантами потока, поперечные импульсы; π_D = 2ΔF/b² при μ = 0.1 … 10; проверка L = 24 при μ = 0.2 … 0.8.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §147', cost='~1 мин')
def exp_vp4_31(p, region=None):
    import re
    out = _run_script(_S('vp4_31.py'), {'MS': '0.5,1,2'}); nums = []
    m = re.search(r'μ =  1\.00: π_D \(n = 1\) = ([0-9.]+), \(n = 2\) = ([0-9.]+)', out)
    if m:
        nums.append(num('p1', 'π_D(μ = 1)', float(m.group(1)), 0.00495, 0.0001, fmt='{:.5f}'))
        nums.append(num('q', 'квадратичность: π_D(n = 2)/π_D(n = 1) при μ = 1', float(m.group(2)) / float(m.group(1)), 1.0, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='alpha10_31', block='Трек 3+1: перенос', title='Д1-связь-башня: связь на шаге, наведённая той же башней 10D-фермиона, — безразмерно: на плато α⁻¹ = 9–22, в точке тройки 29–70 (опыт 44.8); разброс ±50 % по метрологии и масштабу',
    what='Полный спектр тонкого Дирака (64 сектора) при M = 4.7653 и 11.7195; α⁻¹ = (π/2)·Σ_пар π_D(max(μ_k, μ_R)), средний индекс поколения; метрология U и W (§145); μ_R = 1 и 0.5.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §147', cost='~6 мин')
def exp_alpha10_31(p, region=None):
    import re
    out = _run_script(_S('alpha10_31.py'), {}); nums = []
    m = re.search(r'M = 11\.7195, μ_R = 1\.0: α⁻¹ на шаге \(U — один шаг слоя\) = ([0-9.]+); \(W — плотность по меткам\) = ([0-9.]+)', out)
    if m:
        nums.append(num('aU', 'α⁻¹ на шаге в точке тройки, U, μ_R = 1 (опыт 44.8)', float(m.group(1)), 43.7, 0.5, fmt='{:.1f}'))
        nums.append(num('aW', 'то же, W', float(m.group(2)), 29.0, 0.5, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Средний индекс на состояние башни (T = 1/8 на вейлевское) — допущение.']}

@experiment(id='alpha2_31', block='Трек 3+1: перенос', title='Д1-связь-2: заряды по модам — α_L = α_R точно (P-симметрия башни); нелинейная самосогласованность «башня наводит и G, и наблюдаемую α на своей обрезке» даёт обрезку 5.2–5.6·10¹⁷ ГэВ при любой точке стенки',
    what='Полный спектр тонкого Дирака (64 сектора) при M = 11.7195 и 4.7653; ⟨Γ₇⟩ каждой моды ⇒ α_L, α_R; масштаб решётки башни s — неизвестный; условие α_инд(s) = α₄,бег(M_обрезки(s)), M_обрезки = M_P·ℓ_P(s)/(s·a_c).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §148', cost='~12 мин')
def exp_alpha2_31(p, region=None):
    import re
    out = _run_script(_S('alpha2_31.py'), {}); nums = []
    for key, Mv, ref in (('c3', '11.7195', 5.63e17), ('c1', '4.7653', 5.17e17)):
        m = re.search(r'M = ' + Mv.replace('.', r'\.') + r': самосогласование s\* = [0-9.]+ ⇒ ā₄/ℓ_P = [0-9.]+ \(Калуца — Клейн 4.43\), обрезка ([0-9.e+]+) ГэВ, α⁻¹ = [0-9.]+ \(L [0-9.]+, R [0-9.]+; P-симметрия: L/R = ([0-9.]+)\)', out)
        if m:
            nums.append(num(key, 'самосогласованная обрезка башни, ГэВ (M = %s)' % Mv, float(m.group(1)), ref, 0.05, rel=True, fmt='{:.2e}'))
            if key == 'c3': nums.append(num('lr', 'α_L/α_R башни (P-симметрия ⇒ 1)', float(m.group(2)), 1.0, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Шаг в ℓ_P при этом не устойчив (8.5 в точке тройки, 27.6 на плато) — физичен масштаб обрезки в ГэВ, а не шаг.']}

@experiment(id='unif_31', block='Трек 3+1: перенос', title='А2: связи Пати — Салама сходятся (α₄ = α_L = α_R) при 0.9–12·10¹⁵ ГэВ для составов A–D — ниже обрезки башни 5.5·10¹⁷ (§148), как требует одинаковый индекс полных поколений',
    what='Две петли от опыта при M_Z; для каждого состава поля ломки — M_R и единая точка, где сходятся все три связи.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §149', cost='~30 с')
def exp_unif_31(p, region=None):
    import re
    out = _run_script(_S('unif_31.py'), {}); nums = []
    m = re.search(r'состав B: M_R = ([0-9.e+]+) ГэВ, единая точка M_U = ([0-9.e+]+) ГэВ, α_U⁻¹ = ([0-9.]+)', out)
    if m: nums.append(num('MU', 'единая точка, состав B (пара ν^cν^c), ГэВ', float(m.group(2)), 1.2e16, 0.1, rel=True, fmt='{:.2e}'))
    m = re.search(r'состав D: M_R = ([0-9.e+]+) ГэВ, единая точка M_U = ([0-9.e+]+) ГэВ', out)
    if m: nums.append(num('MUD', 'единая точка, состав D (P-симметричная пара), ГэВ', float(m.group(2)), 8.95e14, 0.1, rel=True, fmt='{:.2e}'))
    return {'numbers': nums, 'series': [], 'notes': ['У состава D точка схождения ниже границы распада протона, если X-бозоны там.']}

@experiment(id='vac3_31', block='Трек 3+1: перенос', title='К7м: нелинейный вакуум спаривания по плоскостям — расщепление выгодно морю квадратично (~1.6·10⁴·Δ², башня, а не только излом), изотропно во втором порядке',
    what='Точная энергия моря (64 сектора) при общем ε и по направлениям (1,1,−2), (1,−1,0) до |Δ| = 0.3; массы трёх видов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §150', cost='~5 мин')
def exp_vac3_31(p, region=None):
    import re
    out = _run_script(_S('vac3_31.py'), {'EBS': '0.01', 'DLS': '0.005,0.1'}); nums = []
    a = re.search(r'split112: \|Δ\| = 0\.005: ΔE = ([0-9.+-]+)', out); b = re.search(r'split110: \|Δ\| = 0\.005: ΔE = ([0-9.+-]+)', out)
    if a and b:
        nums.append(num('c2', 'кривизна по расщеплению −ΔE/Δ² при |Δ| = 0.005', -float(a.group(1)) / 0.005 ** 2, 16479, 300, fmt='{:.0f}'))
        nums.append(num('iso', 'изотропия второго порядка: ΔE(1,1,−2)/ΔE(1,−1,0)', float(a.group(1)) / float(b.group(1)), 1.005, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Член спаривания — модель J; энергия моря во многом определяется всей башней (ультрафиолет).']}

@experiment(id='vac3a_31', block='Трек 3+1: перенос', title='К7м-угол: вакуум выбирает направление расщепления φ = 0 — две плоскости спарены одинаково, третья иначе (S₃ → S₂, кубический инвариант ~ρ³): два поколения остаются вырожденными',
    what='Энергия моря и массы видов по углу φ в плоскости расщепления при ρ = 0.1, 0.2.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §150', cost='~3 мин')
def exp_vac3a_31(p, region=None):
    import re
    out = _run_script(_S('vac3a_31.py'), {}); nums = []
    m = re.search(r'ρ = 0\.20: минимум энергии при φ = ([0-9]+)° \(разброс по углу ([0-9.]+)', out)
    if m:
        nums.append(num('phi', 'угол минимума при ρ = 0.2, градусы', float(m.group(1)), 0, 0.5, fmt='{:.0f}'))
        nums.append(num('dE', 'разброс энергии по углу при ρ = 0.2', float(m.group(2)), 18.22, 0.5, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='vac3g_31', block='Трек 3+1: перенос', title='К7м-2: оставшаяся S₂ не ломается — второе поле (нечётное в плоскости) на фоне «2 + 1» при заметной величине выгоднее поровну в обе спаренные плоскости: два поколения вырождены',
    what='Фон ε = 0.01 + 0.2·(1,1,−2)/√6; поле Q_j по направлениям (1,0,0) и (1,1,0)/√2 при γ = 0.05, 0.15; точная энергия моря в слитых секторах.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §150', cost='~10 мин')
def exp_vac3g_31(p, region=None):
    import re
    out = _run_script(_S('vac3g_31.py'), {'DIRS': '1,0,0;1,1,0', 'GMS': '0.05,0.15'}); nums = []
    a = re.search(r'γ = 0\.150, направление \(1,0,0\)\s*: ΔE = ([-0-9.]+)', out); b = re.search(r'γ = 0\.150, направление \(1,1,0\)\s*: ΔE = ([-0-9.]+)', out)
    if a and b: nums.append(num('d', 'ΔE(обе поровну) − ΔE(одна плоскость) при γ = 0.15 (< 0 ⇒ S₂ цела)', float(b.group(1)) - float(a.group(1)), -0.01676, 0.1, fmt='{:+.5f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Массы видов в слитых секторах печатаются с артефактом выделения; энергии точны.']}

@experiment(id='idx6_31', block='Трек 3+1: перенос', title='К7з: у лёгких мод нет индекса — без потока каждая нуль-точка массы стенки несёт поровну ветвей «вверх» и «вниз» (I(M) = 0 при всех M): моды вектороподобны, безмассовы только по настройке; поток даёт асимметрию без плато',
    what='6 осей, ε = 0.01: знаки ветвей dλ/dM = −⟨Γ₇⟩ во всех нуль-точках (приём пучка), индекс I(M) на сетке; поток B = (1,1,1) для сравнения.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §151', cost='~6 мин')
def exp_idx6_31(p, region=None):
    import re
    nums = []
    o0 = _run_script(_S('idx6_31.py'), {'B': '0,0,0'})
    m = re.search(r'нуль-точек всего (\d+) \(вверх (\d+), вниз (\d+)\)', o0)
    if m: nums.append(num('n0', 'без потока: нуль-точек на всей оси M', float(m.group(1)), 2872, 0.01, fmt='{:.0f}'))
    z = re.findall(r'M = +[0-9.]+: I = ([-+]\d+)', o0)
    if z: nums.append(num('I0', 'без потока: наибольший |I(M)| на сетке', max(abs(int(v)) for v in z), 0, 0.5, fmt='{:.0f}'))
    o1 = _run_script(_S('idx6_31.py'), {'B': '1,1,1'})
    t = re.search(r'окно \(11\.3, 12\.2\): нуль-точек (\d+), вверх \d+, вниз \d+, сумма ([-+]\d+)', o1)
    if t: nums.append(num('I1', 'поток (1,1,1): сумма знаков в окне тройки (асимметрия без плато)', float(t.group(2)), 6, 0.5, fmt='{:+.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Окно открытое (7 значений на ось) — индекс с потоком не топологический.']}

@experiment(id='ov6_31', block='Трек 3+1: перенос', title='К7о: «перекрытие» (Гинспарг — Вильсон) защищает тройку — нули D = 1 + Γ₇·sign H(M) точны на целом интервале M и не сдвигаются неравным спариванием «2 + 1»; число нулей = индекс сектора поворотов',
    what='6 осей: при ε = 0.01 и при «2 + 1» (ρ = 0.2), M = 11.8 — нули перекрытия по видам тройки (сингулярные числа < 10⁻⁹) и массы Вильсона.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §151', cost='~2 мин')
def exp_ov6_31(p, region=None):
    import re
    out = _run_script(_S('ov6_31.py'), {'MS': '11.8', 'RHOS': '0,0.2'}); nums = []
    for r_, key in (('0.00', 'z0'), ('0.20', 'z2')):
        m = re.search(r'ρ = %s, M = 11\.8000: .*?точных нулей D: виды (\d+)/(\d+)/(\d+)' % r_.replace('.', r'\.'), out)
        if m: nums.append(num(key, 'нули перекрытия у трёх видов вместе, ρ = %s' % r_, float(sum(int(x) for x in m.groups())), 24, 0.01, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Член спаривания — модель J; масса стенки M — параметр перекрытия.']}

@experiment(id='ov6m_31', block='Трек 3+1: перенос', title='К7о-2: массу защищённой тройке даёт только поле с зарядом ±2 в плоскости («наклон»); на фоне «2 + 1» наклон в спаренной плоскости даёт массу линейно, в одиночной — нуль: Хиггс поровну по плоскостям ⇒ (m, m, 0)',
    what='Перекрытие при «2 + 1» (ρ = 0.2, M = 11.7): наклон t·y·Γ₇ в плоскости 0 и 2, t = 0.01, 0.02; слитые секторы k_j ↔ k_j ± 2.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §152', cost='~30 мин')
def exp_ov6m_31(p, region=None):
    import re
    out = _run_script(_S('ov6m_31.py'), {'RHO': '0.2', 'MO': '11.7', 'PL': '0,2', 'TS': '0.01', 'KINDS': 'v'}); nums = []
    a = re.search(r'в плоскости 0, t = 0\.010: массы \(сингулярные числа D\) — вид0: ([0-9.e+-]+)', out)
    b = re.search(r'в плоскости 2, t = 0\.010: .*?вид2: ([0-9.e+-]+)', out)
    if a: nums.append(num('m0', 'масса вида 0 от наклона в спаренной плоскости, t = 0.01', float(a.group(1)), 4.3e-5, 0.05, fmt='{:.2e}'))
    if b: nums.append(num('m2', 'низшее сингулярное число вида 2 от наклона в одиночной плоскости (нуль)', float(b.group(1)), 1.1e-14, 1e3, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Вид моды в слитом секторе — по наибольшему весу.', 'Наклон — модель Хиггса.']}

@experiment(id='ov6y_31', block='Трек 3+1: перенос', title='К7ю: юкавы защищённой тройки — точная матрица масс первого порядка на нулях перекрытия; наклон сцепляет вид с лишней семьёй (ранг 1 по поколениям), внутри «ровно тройки» масс в первом порядке нет',
    what='Разделённая разность знаковой функции на парах секторов; массы при направлениях наклона в R⁶; ρ = 0.2, M = 11.7 (с лишней семьёй) и M = 11.466 (окно «ровно тройка»).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §153', cost='~5 мин')
def exp_ov6y_31(p, region=None):
    import re
    nums = []
    a = _run_script(_S('ov6y_31.py'), {'RHO': '0.2', 'MO': '11.7'})
    m = re.search(r'ось 0 \(плоскость 0\)\s+уровни масс \(×1, на единицу поля\): ([0-9.e+-]+)', a)
    if m: nums.append(num('c0', 'масса на единицу наклона вдоль оси 0 (с лишней семьёй)', float(m.group(1)), 4.338e-3, 0.01, fmt='{:.3e}'))
    b = _run_script(_S('ov6y_31.py'), {'RHO': '0.2', 'MO': '11.466'})
    z = re.search(r'нулей перекрытия (\d+) \(виды тройки \[8, 8, 8\], прочие 0\)', b)
    if z: nums.append(num('n3', 'нулей в окне «ровно тройка» (ρ = 0.2, M = 11.466)', float(z.group(1)), 24, 0.01, fmt='{:.0f}'))
    e = re.search(r'ось 0 \(плоскость 0\)\s+уровни масс \(×1, на единицу поля\): ;', b)
    nums.append(num('none', 'масс от наклона внутри «ровно тройки» (1 — нет масс)', 1.0 if e else 0.0, 1.0, 0.01, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Наклон t·y·Γ₇ — модель Хиггса; первый порядок по полю.']}

@experiment(id='ovwin_31', block='Трек 3+1: перенос', title='К7ю-окна: при каком M у перекрытия безмассовы ровно три поколения — узкие окна (ρ = 0: 12.549…12.560; ρ = 0.2: 11.452…11.481), обычно тройка идёт с лишней семьёй',
    what='Индексы секторов по нуль-точкам пучка со знаками ветвей; окна M для ρ = 0, 0.05, 0.1, 0.2.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §153', cost='~7 мин')
def exp_ovwin_31(p, region=None):
    import re
    out = _run_script(_S('ovwin_31.py'), {}); nums = []
    w = re.findall(r'([0-9.]+) … ([0-9.]+): 8/8/8 \+ 0', out)
    nums.append(num('nw', 'окон «ровно тройка» на M = 10.5…13 (ρ = 0, 0.05, 0.1, 0.2)', float(len(w)), 2, 0.01, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='vac3t_31', block='Трек 3+1: перенос', title='К7м-3: Хиггс-наклон садится в спаренные плоскости — восприимчивость моря к наклону там в 1.15 раза выше, чем в одиночной (фон «2 + 1»)',
    what='Точная энергия моря Вильсона со слиянием секторов k_j ↔ k_j ± 2; ρ = 0.2, M = 11.466; наклон в плоскости 0 и 2 при t = 0.02, 0.1.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §154', cost='~8 мин')
def exp_vac3t_31(p, region=None):
    import re
    out = _run_script(_S('vac3t_31.py'), {'RHO': '0.2', 'MW': '11.466', 'DIRS': '1,0,0;0,0,1', 'GMS': '0.02'}); nums = []
    a = re.search(r'направление \(1,0,0\)\s*: ΔE = ([-0-9.]+)', out); b = re.search(r'направление \(0,0,1\)\s*: ΔE = ([-0-9.]+)', out)
    if a and b: nums.append(num('r', 'отношение восприимчивостей к наклону: спаренная / одиночная', float(a.group(1)) / float(b.group(1)), 1.153, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Энергия — море Вильсона; наклон — модель Хиггса.']}

@experiment(id='ovedge_31', block='Трек 3+1: перенос', title='К7с: нули тройки сидят в слое окна q = 0.6–0.8, а не на самом краю (↺ §155: внутри слоя — в «карманах» наименьшей локальной массы, а не на W = M)',
    what='Профиль нулей перекрытия по слоям окна q = Q/r² и тонкому радиусу; карта локальной массы Вильсона по слоям.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §154', cost='~5 мин')
def exp_ovedge_31(p, region=None):
    import re
    out = _run_script(_S('ovedge_31.py'), {'PTS': '0:12.0'}); nums = []
    m = re.search(r'ρ = 0\.00, M = 12\.000, вид 0 \(нулей 8\): доли по слоям q [0-9.]+ [0-9.]+ [0-9.]+ ([0-9.]+)', out)
    if m: nums.append(num('f', 'доля нулей вида 0 в слое q = 0.6–0.8 (равномерно 0.30)', float(m.group(1)), 0.734, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovtun_31', block='Трек 3+1: перенос', title='К7т: левые и правые нули сидят на одном месте (туннельной иерархии нет); нули живут в «карманах» наименьшей локальной массы Вильсона (W = 8.3 и 9.1 — 256 меток из 5917), а не на слое W = M',
    what='Профили нулей перекрытия по киральности и плотность на метку по классам локальной массы W; ρ = 0, M = 12.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §155', cost='~3 мин')
def exp_ovtun_31(p, region=None):
    import re
    out = _run_script(_S('ovtun_31.py'), {'DL': '1.0', 'PTS': '0:12.0'}); nums = []
    m = re.search(r'вид 0 L: .*?\n\s+плотность на метку / равномерная по классам W: W=8\.3\(64\): ([0-9.]+)', out)
    if m: nums.append(num('p83', 'плотность нулей вида 0 на метках W = 8.3 относительно равномерной', float(m.group(1)), 22.34, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Член спаривания — модель J.']}

@experiment(id='ovpock_31', block='Трек 3+1: перенос', title='К7я: ямки окна — дома поколений: 192 метки ямки W = 9.1 делятся ровно на три группы по 64 (ближе к оси в плоскости j), поколение j преобладает в своей (0.51 против 0.33); центральная ямка W = 8.3 — общая и дом «одного поколения»; при «2 + 1» одиночное поколение уходит в центр',
    what='Плотность нулей перекрытия по видам на метках ямок; ρ = 0, M = 12; ρ = 0.2, M = 11.466; ρ = 0, M = 5.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §156', cost='~4 мин')
def exp_ovpock_31(p, region=None):
    import re
    out = _run_script(_S('ovpock_31.py'), {'PTS': '0:12.0'}); nums = []
    m = re.search(r'метки, где преобладает вид 0: (\d+); чистота \(доля этого вида на метке\) ([0-9.]+)', out)
    if m:
        nums.append(num('g', 'меток в группе вида 0 (ямка W = 9.1)', float(m.group(1)), 64, 0.01, fmt='{:.0f}'))
        nums.append(num('pur', 'доля вида 0 на метках своей группы (поровну 0.33)', float(m.group(2)), 0.51, 0.03, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Член спаривания — модель J.']}

@experiment(id='ovdepth_31', block='Трек 3+1: перенос', title='К7г: ямки — золотые вершины (центр: все шесть координат ±τ, 2⁶ = 64; бока: одна координата 0, пять ±τ, 192); одна ямка даёт нуль-точку M = своей глубине (8.35, 9.13); с ближайшими соседями — почти-нуль у M ≈ 4.0 (не точный, ↺ §158), точка тройки коллективная',
    what='Два лица меток ямок (значение и тень); нуль-точки оператора, обрезанного на ямки; с SCHUR=1 — ямки + соседи через дополнение Шура.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §157', cost='~2 мин (с Шуром ~15 мин)')
def exp_ovdepth_31(p, region=None):
    import re
    out = _run_script(_S('ovdepth_31.py'), {}); nums = []
    a = re.search(r'центральная ямка W = 8\.3\s+\(\s*64 меток\): нуль-точки M на \(0, 25\): ([0-9.]+)×512', out)
    b = re.search(r'боковая ямка плоскости 0\s+\(\s*64 меток\): нуль-точки M на \(0, 25\): ([0-9.]+)×512', out)
    if a: nums.append(num('c', 'нуль-точка центральной ямки (= её глубина)', float(a.group(1)), 8.348, 0.001, fmt='{:.3f}'))
    if b: nums.append(num('s', 'нуль-точка боковой ямки (= её глубина)', float(b.group(1)), 9.133, 0.001, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovlayer_31', block='Трек 3+1: перенос', title='К7л: радиус окрестности ямок — нуль-точки массы стенки не сходятся по слоям соседей и встают на место (4.69; 11.67/11.72) только со всем окном, включая самый край: они — свойство окна целиком',
    what='S_k = ямки + k слоёв соседей (замкнуто по симметрии ⇒ по секторам); точные нуль-точки Γ₇(H₀ − εV)|S_k при k = 0…6 и на всём окне.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §158', cost='~7 мин')
def exp_ovlayer_31(p, region=None):
    import re
    out = _run_script(_S('ovlayer_31.py'), {}); nums = []
    m = re.search(r'всё окно \(эталон\)\s+меток 5917, замкнуто по симметрии: да \| нуль-точки 3…6\.5: ([0-9.]+)×8', out)
    if m: nums.append(num('M1', 'нуль-точка одного поколения на всём окне', float(m.group(1)), 4.69, 0.005, fmt='{:.2f}'))
    z = re.search(r'ямки \+ 2 слой\(я/ёв\)\s+меток 2800, замкнуто по симметрии: да \| нуль-точки 3…6\.5: — \| 10\.5…13: —', out)
    nums.append(num('k2', 'нуль-точек у ямок + 2 слоя (1 — нет ни одной)', 1.0 if z else 0.0, 1.0, 0.01, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Член спаривания ε = 0.01 — модель J.']}

@experiment(id='ovanat_31', block='Трек 3+1: перенос', title='К7а: анатомия окна — тонкий слой есть золотой 6-куб с вершинами (±τ)⁶: 19 типов меток = центры его граней (64 вершины, 192 ребра, 240 квадратов, 160 кубов, 60, 12, 1) и промежуточные точки; лёгкие поколения живут на скелете — вершинах и рёбрах',
    what='Типы меток по модулям координат; тень, вес, локальная масса W, плотность нулей перекрытия (одно поколение M = 5; тройка и прочие M = 12) и связи между типами; карта — ovanat_fig_31.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §159', cost='~3 мин')
def exp_ovanat_31(p, region=None):
    import re
    out = _run_script(_S('ovanat_31.py'), {}); nums = []
    m = re.search(r'типов меток: (\d+); всего меток (\d+)', out)
    if m:
        nums.append(num('nt', 'типов меток', float(m.group(1)), 19, 0.01, fmt='{:.0f}'))
        nums.append(num('nl', 'всего меток окна', float(m.group(2)), 5917, 0.001, fmt='{:.0f}'))
    v = re.search(r'\(np\.int64\(0\), np\.int64\(0\), np\.int64\(0\), np\.int64\(6\)\) \|\s+64 \|.*?\|\s+([0-9.]+) /\s+([0-9.]+) /', out)
    if v: nums.append(num('dv', 'плотность тройки на вершинах куба (против равномерной)', float(v.group(2)), 22.34, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Член спаривания ε = 0.01 — модель J.']}

@experiment(id='ovmix_31', block='Трек 3+1: перенос', title='К7н: смешивание нейтрино из формы куба — массивная комбинация Хиггса не содержит одиночной плоскости (sin θ₁₃ ~ 10⁻¹¹ при любом Хиггсе), а угол внутри пары равен углу Хиггса: 45° ровно при Хиггсе, уважающем пару (μ–τ-симметрия)',
    what='Состав массивной комбинации поколений по плоскостям из матрицы масс первого порядка (ov6y_31, ρ = 0.2, M = 11.7) для разных направлений Хиггса.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §160', cost='~1 с (или ~3 мин без файлов ov6y)')
def exp_ovmix_31(p, region=None):
    import re
    out = _run_script(_S('ovmix_31.py'), {}); nums = []
    m = re.search(r'Хиггс поровну по плоскостям \(оси 0,2,4\)\s*: .*?угол пары \(θ₂₃\) ([0-9.]+)°, sin θ₁₃ = ([0-9.e+-]+)', out)
    if m:
        nums.append(num('t23', 'угол пары (θ₂₃) при Хиггсе поровну, градусы', float(m.group(1)), 45.0, 1e-4, fmt='{:.3f}'))
        nums.append(num('s13', 'sin θ₁₃ (доля одиночной плоскости)', float(m.group(2)), 1.9e-11, 1e3, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Условия: дираковская масса нейтрино — от того же наклона; заряженные лептоны диагональны по плоскостям.']}

@experiment(id='ovt3_31', block='Трек 3+1: перенос', title='К7т3: чистая тройка (окно «ровно тройка») от наклона массы не получает — точный ноль до t ≈ 0.1 при любом направлении в плоскости, затем скачок из окна (масса ~3·10⁻³ почти не растёт с t); плавная масса — только с партнёром',
    what='Перекрытие, слитые секторы k₀ ↔ k₀ ± 2; ρ = 0.2, M = 11.466; наклон в плоскости 0 при φ = 45°, t = 0.05 и 0.2.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §161', cost='~12 мин')
def exp_ovt3_31(p, region=None):
    import re
    out = _run_script(_S('ovt3_31.py'), {'PL': '0', 'PHIS': '45', 'TS': '0.05,0.2'}); nums = []
    a = re.search(r'φ = 45°, t = 0\.05: низшие массы — вид0 ([0-9.e+-]+)', out); b = re.search(r'φ = 45°, t = 0\.20: низшие массы — вид0 ([0-9.e+-]+)', out)
    if a: nums.append(num('m05', 'масса вида 0 при t = 0.05 (ноль)', float(a.group(1)), 1.36e-13, 1e3, fmt='{:.1e}'))
    if b: nums.append(num('m20', 'масса вида 0 при t = 0.20 (после выхода из окна)', float(b.group(1)), 3.33e-3, 0.03, fmt='{:.2e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Наклон — модель Хиггса.']}

@experiment(id='ovwint_31', block='Трек 3+1: перенос', title='К7т3-окна (тупик): сдвиг окон безмассовости при наклоне через индексы слитых блоков — не работает: наклон сливает секторы «левых» (+1) и «правых» (−1) нулей, индекс блока 0',
    what='Индексы слитых групп по нуль-точкам пучка; все счётчики 0 даже при t = 0.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §161', cost='~30 мин')
def exp_ovwint_31(p, region=None):
    return {'numbers': [], 'series': [], 'notes': ['Тупик: индекс слитого блока не считает нули (см. §161).']}

@experiment(id='ov6g_31', block='Трек 3+1: перенос', title='Н2: какое поле даёт массу чистой тройке — всё, кроме «функции × Γ₇» (наклон немой); постоянное калибровочное поле вдоль тонкой оси (Хосотани) даёт в первом порядке три разные массы (1.39 : 5.62 : 16.7 вдоль оси пары), одиночная плоскость — самая лёгкая',
    what='Прибор первого порядка (ov6y) с полем Γ_c, iΓ_cΓ₇, y_c·1 (env FIELD); ρ = 0.2, M = 11.466.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §164', cost='~4 мин на поле')
def exp_ov6g_31(p, region=None):
    import re
    out = _run_script(_S('ov6g_31.py'), {'FIELD': 'g', 'RHO': '0.2', 'MO': '11.466'}); nums = []
    m = re.search(r'ось 0 \(плоскость 0\)\s+уровни масс \(×1, на единицу поля\): ([0-9.e+-]+) ([0-9.e+-]+) ([0-9.e+-]+)', out)
    if m:
        for k, ref in zip(range(3), (1.386, 5.619, 16.74)): nums.append(num('m%d' % k, 'масса на единицу Γ-поля вдоль оси 0, уровень %d' % (k + 1), float(m.group(k + 1)), ref, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Первый порядок по полю; фон «2 + 1» ρ = 0.2.']}

@experiment(id='ovK_31', block='Трек 3+1: перенос', title='Н3: притяжение поколений на кубе (перекрытие нулей) — три разных собственных числа (пара расщепляется сама), трибимаксимальные направления; но показатели «экспонента от 1/λ» (2.0, 6.1 против 1.07–1.16) и порядок масс нейтрино ✗; θ₁₂ ≈ 38–39.5°',
    what='K1 (плотности), K2 (спинорные проекторы), KLR, KV (канал L·Γ·R) на нулях перекрытия; ρ = 0.05…0.2.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §163', cost='~4 мин на точку')
def exp_ovK_31(p, region=None):
    import re
    out = _run_script(_S('ovK_31.py'), {'PTS': '0.2:11.466'}); nums = []
    m = re.search(r'K1, блок тройки: λ = ([0-9.]+) ([0-9.]+) ([0-9.]+);.*?θ₁₂ \(по двум оставшимся векторам\) = ([0-9.]+)°', out)
    if m:
        nums.append(num('r', 'отношение λ₂/λ₃ (мишень показателей ~1.1)', float(m.group(2)) / float(m.group(3)), 2.031, 0.01, fmt='{:.3f}'))
        nums.append(num('t12', 'θ₁₂ из векторов, градусы (опыт 33.6)', float(m.group(4)), 38.79, 0.01, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Контактное притяжение на метке — модель.']}

@experiment(id='ovbil_31', block='Трек 3+1: перенос', title='Н3′: конденсат пары нулей «левый × правый» — нечётный спинорный объект с равномерным разложением (1/32 на каждый из 32 нечётных элементов Клиффорда): тип поля на месте не выбирается',
    what='Разложение локальной матрицы F_ij(ℓ) = Σ z_a z_b† по векторам, 3-формам (Ω-типа и прочим), 5-формам; ρ = 0.2, M = 11.466 и ρ = 0, M = 12.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §166', cost='~5 мин')
def exp_ovbil_31(p, region=None):
    import re
    out = _run_script(_S('ovbil_31.py'), {'PTS': '0.2:11.466'}); nums = []
    m = re.search(r'канал L\(вид 0\) × R\(вид 0\): нечётная доля ([0-9.]+); 3-форма Ω-типа \(ось из каждой плоскости\) ([0-9.]+)', out)
    if m:
        nums.append(num('odd', 'нечётная доля конденсата', float(m.group(1)), 1.0, 0.001, fmt='{:.3f}'))
        nums.append(num('om', 'доля 3-форм Ω-типа (равномерно 8/32 = 0.25)', float(m.group(2)), 0.25, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovgap_31', block='Трек 3+1: перенос', title='Н3″: масса от взаимодействия — линеаризованное уравнение щели на нулях: первой конденсирует пара плоскостей, одиночная — последней; пара расщепляется сама; отношение двух верхних каналов 1.05…1.27 по точкам — не устойчиво',
    what='Матрица отклика каналов (k, l) контактного взаимодействия на метке (первый порядок, точная разделённая разность); env SINGLET=1 — бесцветный канал.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §167', cost='~4 мин')
def exp_ovgap_31(p, region=None):
    import re
    out = _run_script(_S('ovgap_31.py'), {'RHO': '0.2', 'MO': '11.466'}); nums = []
    m = re.search(r'собственные числа T \(по модулю\): ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('r', 'отношение двух верхних каналов (ρ = 0.2, M = 11.466)', float(m.group(1)) / float(m.group(2)), 1.107, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Контактное взаимодействие на метке — модель; узор канала не уважает цвет без SINGLET.']}

@experiment(id='ovphs_31', block='Трек 3+1: перенос', title='Н1-ответ: нули держит антиунитарная «частица ↔ дырка» C = U·K (тонкое зарядовое сопряжение): C H C⁻¹ = −H точно для Вильсона, массы стенки, спаривания и любого «функция × Γ₇»; ломают — y·1, Γ_c, iΓ_cΓ₇ (те, что дают массу) и поток',
    what='Решение UΓ_a*U⁻¹ = Γ_a, проверка ‖UH*U⁻¹ + H‖ для оператора с разными добавками (env B — поток).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §169', cost='~2 мин')
def exp_ovphs_31(p, region=None):
    import re
    out = _run_script(_S('ovphs_31.py'), {}); nums = []
    a = re.search(r'\+ наклон y₀·Γ₇\s+U\(\+1\): ‖UH\*U⁻¹ \+ H‖ ([0-9.e+-]+)', out); b = re.search(r'\+ поле Γ₀ \(Хосотани\)\s+U\(\+1\): ‖UH\*U⁻¹ \+ H‖ ([0-9.e+-]+)', out)
    if a: nums.append(num('tilt', 'невязка симметрии C с наклоном (0 — сохраняет)', float(a.group(1)), 6.3e-16, 1e3, fmt='{:.1e}'))
    if b: nums.append(num('gc', 'невязка симметрии C с полем Γ₀ (≠ 0 — ломает)', float(b.group(1)), 1.4e-4, 0.1, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovcol_31', block='Трек 3+1: перенос', title='Цветовая разметка нулей: общие собственные состояния спиновых генераторов плоскостей; знаки весов — 4 SU(4) у левых (чётное число минусов) и 4̄ у правых; величины ±0.11/±0.48/±0.12 (спин перепутан с орбитой)',
    what='S_j = (i/2)Γ_{2j}Γ_{2j+1} на нулевом пространстве каждого вида и киральности; ρ = 0.2, M = 11.466.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §170', cost='~2 мин')
def exp_ovcol_31(p, region=None):
    import re
    out = _run_script(_S('ovcol_31.py'), {}); nums = []
    m = re.search(r'вид 0, L \(нулей 4.*?недиагональность ([0-9.e+-]+)', out)
    if m: nums.append(num('off', 'недиагональность спиновых генераторов на нулях вида 0', float(m.group(1)), 1.6e-15, 1e3, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovMR_31', block='Трек 3+1: перенос', title='Ω-канал (бесцветная часть 10 SU(4)) по поколениям: лептон–лептон — ноль; в каждом поколении связано одно состояние «плюс в своей плоскости, минусы в чужих» (0.539 / 0.539 / 0.317) — поколения ↔ ориентации комплексной структуры (толкование)',
    what='Матрица первого порядка поля iΓΓΓ (ov6g_31, FIELD = g3) в комбинации Ω ± Ω†, разметка нулей по знакам весов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §170', cost='~2 мин (+ ov6g_31 g3)')
def exp_ovMR_31(p, region=None):
    import re
    out = _run_script(_S('ovMR_31.py'), {}); nums = []
    m = re.search(r'кварк \(1, -1, -1\).*?диагональ ([0-9.]+)', out)
    if m: nums.append(num('q0', 'Ω-масса состояния (+ − −) вида 0', float(m.group(1)), 0.5388, 0.01, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Нужны файлы work/ov6y_g3_r0.2_M11.466.* (ov6g_31, FIELD = g3).']}

@experiment(id='ovhop_31', block='Трек 3+1: перенос', title='К7п: «тугая связь» ямок — прямых связей между ямками нет, прыжки только через стену (дополнение Шура) и большие; но H блочно-диагонален по зарядам поворота ⇒ прыжки между поколениями — тождественный ноль: смешивание рождает только поле с зарядом во всех трёх плоскостях',
    what='Дополнение Шура тонкого H(M) на четыре ямки (центр 64, три боковые по 64), сектор за сектором; нормы блоков на пару меток.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §171', cost='~2 мин')
def exp_ovhop_31(p, region=None):
    import re
    out = _run_script(_S('ovhop_31.py'), {'PTS': '0.2:11.466'}); nums = []
    m = re.search(r'полный H_eff.*?бок0\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)\s+([0-9.]+)', out, re.S)
    if m:
        nums.append(num('pp', 'прыжок пара ↔ пара (норма на пару меток)', float(m.group(1)), 3.5878, 0.02, fmt='{:.4f}'))
        nums.append(num('ps', 'прыжок пара ↔ одиночная', float(m.group(2)), 6.8022, 0.02, fmt='{:.4f}'))
    m = re.search(r'прямых соседей между ямками \(пар меток\): (\[\[.*?\]\])', out)
    if m: nums.append(num('nb', 'прямых связей между ямками', float(sum(sum(r) for r in eval(m.group(1)))), 0.0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Нормы «низшей полосы» зависят от базиса в вырожденных уровнях — не эталон.']}

@experiment(id='ovdir_31', block='Трек 3+1: перенос', title='Ступени 1–2: семья — не цвет (цветовые генераторы не переводят поколения ≤ 4·10⁻⁷); C переводит правые нули на левые взаимно однозначно внутри поколения; бесцветный дираковский канал ⟨C z_L|φ|z_R⟩ — лептон и три кварка точно равны, юкава поколения = средний профиль Хиггса по его плотности; §170 ↺ (Ω — майорановская масса ν^c)',
    what='Нули перекрытия (ρ = 0.2, M = 11.466; ρ = 0, M = 12.555); спиновые генераторы SU(4) на нулях; C = U·K; голоморфная бесцветная юкава при 10 профилях Хиггса.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §172', cost='~3.5 мин')
def exp_ovdir_31(p, region=None):
    import re
    out = _run_script(_S('ovdir_31.py'), {'PTS': '0.2:11.466'}); nums = []
    m = re.search(r'φ = центр. ямка\s+пок.0: ([0-9.]+).*?пок.2: ([0-9.]+)', out)
    if m:
        nums.append(num('c0', 'юкава поколения 0, Хиггс в центральной ямке', float(m.group(1)), 0.1013, 0.002, fmt='{:.4f}'))
        nums.append(num('c2', 'юкава поколения 2 (одиночная плоскость), Хиггс в центре', float(m.group(2)), 0.2980, 0.002, fmt='{:.4f}'))
    m = re.search(r'\(1а\) L:.*?между плоскостями [0-9.]+ / ([0-9.e+-]+)', out)
    if m: nums.append(num('x', 'доля цветовых генераторов, меняющая поколение', float(m.group(1)), 0.0, 1e-5, fmt='{:.1e}'))
    m = re.search(r'доля в своём поколении ([0-9.]+); секторы', out)
    if m: nums.append(num('C', 'C: доля правых→левых внутри поколения', float(m.group(1)), 1.0, 1e-6, fmt='{:.6f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Флаг: спиновые генераторы своей плоскости почти не действуют на своё поколение — универсальность цвета на нулях открыта (Д4).']}

@experiment(id='ovhig_31', block='Трек 3+1: перенос', title='Ступень 3а: Хиггс в одной точке куба — ранг юкавы ровно 4 во всех 5917 точках: массу получает одно семейство «лептон + 3 кварка» (бесцветно, доля лептона 0.250), состав по поколениям — от точки; размытие даёт двум другим массы ∝ t^{1.3–1.8}, сравнимые между собой (✗ вторая ступень)',
    what='Юкава ⟨C z_L|φ|z_R⟩ при φ = δ(ℓ₀), гауссовом облаке и «точке с прыжками» t^{dist}; нули перекрытия ρ = 0.2, M = 11.466 и ρ = 0, M = 12.555.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §173', cost='~3 мин')
def exp_ovhig_31(p, region=None):
    import re
    out = _run_script(_S('ovhig_31.py'), {'PTS': '0.2:11.466'}); nums = []
    rk = re.findall(r'ранг \[([0-9, ]+)\]', out)
    if rk: nums.append(num('rk', 'ранг юкавы точечного Хиггса (все точки)', float(max(int(v) for r in rk for v in r.split(','))), 4.0, 0.1, fmt='{:.0f}'))
    m = re.search(r'центр\s+\(\s*64 точек\).*?доля лептона ([0-9.]+)', out)
    if m: nums.append(num('lep', 'доля лептона в тяжёлой четвёрке', float(m.group(1)), 0.25, 0.002, fmt='{:.3f}'))
    m = re.search(r'«вершина \(центр\)».*?t=0.01: 1 : ([0-9.e+-]+) : ([0-9.e+-]+)', out)
    if m: nums.append(num('m2', 'm₂/m₁ при t = 0.01 (центр)', float(m.group(1)), 4.51e-4, 1e-5, fmt='{:.2e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Размер Хиггса (σ, t) — вход руками; вывод — ступень 3б.']}

@experiment(id='ovhpi_31', block='Трек 3+1: перенос', title='Ступень 3б: профиль Хиггса из отклика моря — постоянный Хиггс плоский (Π·1 = 0), выгодный садится на стену (W ≈ M), знакопеременный; в симметричном вакууме масс не даёт, при «2 + 1» — пара (0.105, 0.105), одиночная ≈ 0 (6-е подтверждение «одиночная легчайшая»)',
    what='Ядро отклика моря Π(ℓ,ℓ′) для скалярного (C-нечётного) потенциала по 193 орбитам; главные моды; юкавы поколений по тождеству §172; шкала жёсткости κ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §174', cost='~4 мин на точку')
def exp_ovhpi_31(p, region=None):
    import re
    out = _run_script(_S('ovhpi_31.py'), {'PTS': '0.2:11.466', 'NOKAP': '1'}); nums = []
    m = re.search(r'главные числа ([0-9.]+)', out)
    if m: nums.append(num('lam', 'главное число отклика Π (ρ = 0.2)', float(m.group(1)), 2.1313, 0.01, fmt='{:.4f}'))
    m = re.search(r'мода 2 .*?постоянного Хиггса ([+-][0-9.e+-]+) / ([+-][0-9.e+-]+) / ([+-][0-9.e+-]+)', out)
    if m:
        nums.append(num('yp', 'юкава пары (мода «поровну»)', abs(float(m.group(1))), 0.105, 0.003, fmt='{:.3f}'))
        nums.append(num('ys', 'юкава одиночной (мода «поровну»)', abs(float(m.group(3))), 8.0e-4, 3e-4, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Юкава одиночной меняет знак между ρ = 0.1 и 0.2 — величина ненадёжна, надёжно «≪ пары».']}

@experiment(id='ovhq_31', block='Трек 3+1: перенос', title='Ступень 3в: Хиггсу выгодно ломать повороты (лучший заряд 001, ×1.23 к симметричному, порядок устойчив по K), но по точному правилу отбора однoплоскостные заряды с нулями не сцепляются — выгодная ломка «тёмная»; раскол пары (заряд 220) слаб и невыгоден',
    what='Отклик моря Π_c для профилей Хиггса с зарядом поворота c (64 заряда, по орбитам), K низших мод на сектор; юкавы ⟨C z_L|φ|z_R⟩ для разрешённых зарядов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §175', cost='~10 мин (K = 56)')
def exp_ovhq_31(p, region=None):
    import re
    out = _run_script(_S('ovhq_31.py'), {'K': '56'}); nums = []
    m = re.search(r'c = 000: ([0-9.]+); лучший заряженный: (\d+) ([0-9.]+)', out)
    if m:
        nums.append(num('r', 'выигрыш лучшего заряженного к симметричному', float(m.group(3)) / float(m.group(1)), 1.232, 0.01, fmt='{:.3f}'))
    m = re.search(r'заряд 001 .*?юкавы по четвёркам ([0-9.]+)', out)
    if m: nums.append(num('y001', 'юкава «тёмного» Хиггса 001', float(m.group(1)), 0.0, 1e-3, fmt='{:.3f}'))
    m = re.search(r'заряд 220 .*?юкавы по четвёркам ([0-9.]+)', out)
    if m: nums.append(num('y220', 'юкава раскола пары (220)', float(m.group(1)), 0.002, 0.001, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Усечение по модам (K = 56): абсолютные числа не сошлись, порядок зарядов устойчив (K = 40 и 56).']}

@experiment(id='ovhnl_31', block='Трек 3+1: перенос', title='Ступень 3г: точная нелинейная энергия Хиггса — побеждает нечётный по S₂ профиль стены при всех амплитудах: одиночное поколение точно безмассово в первом порядке, пара (y, −y); смесь профилей пару не раскалывает; ровный Хиггс проигрывает в 5–20 раз и за щелью',
    what='E(H+φ)+E(H−φ) по секторам для φ = A(cos θ f₁ + sin θ f₂) (моды §174) и ровного φ; ρ = 0.2, M = 11.466 (нужен work/ovhpi_r0.2_M11.466.npz от ovhpi_31).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §176', cost='~8 мин')
def exp_ovhnl_31(p, region=None):
    import re
    out = _run_script(_S('ovhnl_31.py'), {}); nums = []
    m = re.search(r'A = 8 .*?ровный: ΔE = ([-0-9.]+).*?0°:([-0-9.]+)', out)
    if m:
        nums.append(num('Ef1', 'ΔE профиля f₁ при A = 8', float(m.group(2)), -140.34458, 0.01, fmt='{:.3f}'))
        nums.append(num('Ec', 'ΔE ровного при A = 8', float(m.group(1)), -7.01855, 0.01, fmt='{:.3f}'))
    m = re.search(r'A = 32 .*?лучший θ = (\d+)°', out)
    if m: nums.append(num('th', 'лучший угол смеси при A = 32', float(m.group(1)) % 180, 0.0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Скан по ρ (§176 б) — ovhpi_31 с PTS = 0.12:11.615,0.14:11.58,0.16:11.544,0.18:11.506, NOKAP = 1.']}

@experiment(id='ovhfb_31', block='Трек 3+1: перенос', title='Ступень 3д: обратная связь «Хиггс → вакуум» — точная тройка требует почти точной S₂ пары (|δ| ≲ 0.003), сконденсированный Хиггс эту S₂ защищает (+2.8·10⁴δ² против −1.27·10⁴δ² моря); раскол пары ≈ 30δ (≤ 10 % в окне), одиночная ≈ 1.2δ ✗ для μ/τ',
    what='ε = 0.01 + 0.2(1,1,−2)/√6 + δ(1,−1,0)/√2, M = 11.474: нули, энергия моря, отклик Π, юкавы двух мод, точный нелинейный выигрыш Хиггса (A = 8); плюс типы меток по W (геометрия стены).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §177', cost='~9 мин')
def exp_ovhfb_31(p, region=None):
    import re
    out = _run_script(_S('ovhfb_31.py'), {'MO': '11.474', 'DELS': '0,0.002'}); nums = []
    m = re.search(r'δ = 0.002: .*?ΔE моря ([-+0-9.]+); ΔE Хиггса \(A = 8\) [-0-9.]+ \(сдвиг ([-+0-9.]+)\).*?отношение в паре \(мода 1\) ([0-9.]+)', out)
    if m:
        nums.append(num('es', 'ΔE моря при δ = 0.002', float(m.group(1)), -0.0507, 0.003, fmt='{:.4f}'))
        nums.append(num('eh', 'сдвиг выигрыша Хиггса при δ = 0.002', float(m.group(2)), 0.1158, 0.005, fmt='{:.4f}'))
        nums.append(num('rp', 'отношение юкав в паре при δ = 0.002', float(m.group(3)), 0.9382, 0.003, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Окна с δ — ovwin_31 с DEL.']}

@experiment(id='ovy15_31', block='Трек 3+1: перенос', title='Ступень 3д: канал 15 (B − L) юкавы — «−3» Джорджи — Ярлског в среднем по кваркам точно (тождество следа), по отдельным цветам разные — спиновый B − L на нулях не цветоуниверсален (флаг Д4)',
    what='Y15 = ⟨C z_L|φ(S₀+S₁+S₂)|z_R⟩ по C-парам, φ = 1 и профили стены §174; ρ = 0.2, M = 11.466 (нужен work/ovhpi_r0.2_M11.466.npz).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §177', cost='~2 мин')
def exp_ovy15_31(p, region=None):
    import re
    out = _run_script(_S('ovy15_31.py'), {}); nums = []
    m = re.search(r'φ = 1 .*?пок.0: Y15/Y1 — кварки ([-+0-9.]+) ([-+0-9.]+) ([-+0-9.]+), лептон ([-+0-9.]+); лептон/кварк ([-+0-9.]+)', out)
    if m:
        nums.append(num('gj', 'лептон/кварк (среднее) в канале 15', float(m.group(5)), -3.0, 0.02, fmt='{:.2f}'))
        nums.append(num('q1', 'Y15/Y1 первого кварка, φ = 1 (разброс цветов)', float(m.group(1)), -0.712, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovhP_31', block='Трек 3+1: перенос', title='Ступень 3е: окно «тройка + партнёр» (M = 11.6) — малая ломка S₂ (δ = 0.005) через почти-вырождение мод Хиггса (0.7 %) даёт юкавы 0.133 / 0.021 / 0.0015 (двухступенчатая иерархия), партнёр 0.040; сильно зависит от M и δ — механизм есть, предсказания нет',
    what='ovhpi_31 (точный отклик Π по орбитам) с DEL = 0.005 в окне тройка + партнёр; юкавы четырёх семей.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §178', cost='~4 мин')
def exp_ovhP_31(p, region=None):
    import re
    out = _run_script(_S('ovhpi_31.py'), {'PTS': '0.2:11.6', 'DEL': '0.005', 'NOKAP': '1'}); nums = []
    m = re.search(r'мода 1 .*?постоянного Хиггса ([-+0-9.e]+) / ([-+0-9.e]+) / ([-+0-9.e]+) / ([-+0-9.e]+)', out)
    if m:
        nums.append(num('y0', 'юкава поколения 0', abs(float(m.group(1))), 0.133, 0.003, fmt='{:.3f}'))
        nums.append(num('y1', 'юкава поколения 1', abs(float(m.group(2))), 0.0214, 0.002, fmt='{:.4f}'))
        nums.append(num('yP', 'юкава партнёра', abs(float(m.group(4))), 0.0398, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Сильная зависимость от M и δ — см. журнал.']}

@experiment(id='ovM_31', block='Трек 3+1: перенос', title='Ступень 6: M из окна — наибольшая щель тонкого оператора (правило защиты) острым пиком при M* = 8.43 (ρ = 0; 8.40 при ρ = 0.2), рядом с глубиной вершин куба 8.35; там одно защищённое семейство; окна тройки — в зоне щели в 20–40 раз меньше (хрупкие)',
    what='Спектр локальных масс W по типам меток; g(M) = min|λ(H(M))| по 64 секторам на сетке M; средние окна (проверка).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §179', cost='~4 мин (узкая сетка)')
def exp_ovM_31(p, region=None):
    import re
    out = _run_script(_S('ovM_31.py'), {'RHOS': '0', 'LO': '8.30', 'HI': '8.50', 'STEP': '0.01'}); nums = []
    m = re.search(r'глобальный — M\* = ([0-9.]+) \(g = ([0-9.]+)\)', out)
    if m:
        nums.append(num('M', 'M* — пик щели (ρ = 0)', float(m.group(1)), 8.43, 0.015, fmt='{:.2f}'))
        nums.append(num('g', 'щель в пике', float(m.group(2)), 0.5124, 0.003, fmt='{:.4f}'))
    m = re.search(r'щель \[([0-9.]+), ([0-9.]+)\]', out)
    if m: nums.append(num('w', 'верх ямок W', float(m.group(1)), 9.505, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Содержимое нулей при M* — ov6_31 (MS = 8.4): одно семейство.']}

@experiment(id='ovwr_31', block='Трек 3+1: перенос', title='Ступень 6в: фазы по радиусу тонкого окна события — при всех r (τ, R] одно защищённое семейство при M ≈ 5–11.7 (граница почти не зависит от r); «ровно тройка» — полоски 0.01–0.03, сдвигающиеся с r ⇒ «три» не фаза мира',
    what='ovwin_31 с RTHIN (радиус тонкого окна r = √(R² − |x′|²)), ρ = 0, M от 2 до 14; здесь — r = 1.70.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §180', cost='~3 мин')
def exp_ovwr_31(p, region=None):
    import re
    out = _run_script(_S('ovwin_31.py'), {'RTHIN': '1.70', 'RHOS': '0', 'LO': '2.0', 'HI': '14.0'}); nums = []
    m = re.search(r'([0-9.]+) … ([0-9.]+): 0/0/0 \+ 8', out)
    if m:
        nums.append(num('lo', 'низ окна одного семейства (r = 1.70)', float(m.group(1)), 4.4093, 0.01, fmt='{:.4f}'))
        nums.append(num('hi', 'верх окна одного семейства (r = 1.70)', float(m.group(2)), 11.8307, 0.01, fmt='{:.4f}'))
    m = re.search(r'([0-9.]+) … ([0-9.]+): 8/8/8 \+ 0', out)
    if m: nums.append(num('t', 'начало полоски «ровно тройка» (r = 1.70)', float(m.group(1)), 12.4099, 0.01, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Остальные r — журнал §180.']}

@experiment(id='ovrip_31', block='Трек 3+1: перенос', title='Что мерили: рябь нулей по осям (поколение j «шершавее» вдоль своей плоскости 0.70 против 0.54 — чистого «импульса π» на золотом кубе нет) и голый оператор без Вильсона: одно плавное семейство на 0.001, все двойники 0.007–0.012 без деления на «три»',
    what='Рябь R_a мод по шести осям (веса рёбер как у Вильсона); голый тонкий оператор (WR = 0) — низшие уровни по секторам.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §181', cost='~4 мин')
def exp_ovrip_31(p, region=None):
    import re
    out = _run_script(_S('ovrip_31.py'), {'WR': '0', 'KL': '8'}); nums = []
    m = re.search(r'20 самых лёгких: ([0-9.]+)\[000000\]', out)
    if m: nums.append(num('l0', 'плавное семейство без Вильсона |λ|', float(m.group(1)), 0.001, 0.0006, fmt='{:.3f}'))
    m = re.search(r'([0-9.]+)\[ππππππ\]', out)
    if m: nums.append(num('l1', 'первый двойник без Вильсона |λ|', float(m.group(1)), 0.007, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Нужен sec6_31 с WR (параметр Вильсона).']}

@experiment(id='ovcount_31', block='Трек 3+1: перенос', title='Д1-тонкий: кинетика «из порядка» на срезе — функция чисел общего будущего пар по слоям; среди близких пар 65 наборов (десятки свободных чисел — условия оператор не фиксируют); порядок не различает «две оси в одной плоскости» и «в разных» — плоскости только от вакуума',
    what='Модель 1 + 6 (время Z[τ] + шесть тонких осей): CF_t(ℓ, ℓ′) — события в общем будущем пары среза на слое t; классы наборов для |Δy| ≤ 1.3; сравнение направлений.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §182', cost='~15 с')
def exp_ovcount_31(p, region=None):
    import re
    out = _run_script(_S('ovcount_31.py'), {}); nums = []
    m = re.search(r'среди близких пар: (\d+)', out)
    if m: nums.append(num('k', 'число классов (свободных чисел)', float(m.group(1)), 65.0, 0.5, fmt='{:.0f}'))
    m = re.search(r'\|Δy\| = 1.1756: .*?в одной плоскости (\d+) / в разных (\d+) \(общих (\d+)\)', out)
    if m: nums.append(num('pl', 'наборов «в плоскости» минус общих (порядок не видит плоскостей)', float(m.group(1)) - float(m.group(3)), 0.0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovlink_31', block='Трек 3+1: перенос', title='Д1-тонкий: связи причинного множества «срез → ближайшее будущее» в модели 1 + 6 — в среднем 475 на метку, почти все длинные (|Δy| ≈ 2–2.6, поперёк куба): порядок связывает тонкие метки нелокально',
    what='События (t ∈ Z[τ], метки куба) с окном t′² + |y′|² < R²; связи — минимальные элементы будущего (без событий между); представители орбит + повороты.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §182', cost='~5 с')
def exp_ovlink_31(p, region=None):
    import re
    out = _run_script(_S('ovlink_31.py'), {}); nums = []
    m = re.search(r'среднее ([0-9.]+), мин (\d+), макс (\d+)', out)
    if m: nums.append(num('a', 'связей на метку среза (среднее)', float(m.group(1)), 474.9, 0.5, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Оператор Σ Γ·Δy по связям (ovlinkD_31) прямоугольный — его нули без физики, §182.']}

@experiment(id='ovthr_31', block='Трек 3+1: перенос', title='Д1.1: нити в модели 1 + 6 — осевые преемники по порядку есть у 66.5 % событий, по всем 12 направлениям одинаково, шаги по алфавиту, скорость нити ≈ 1/τ; у граней куба (y_a = ±τ) преемника нет — нить отражается',
    what='События (t ∈ Z[τ] до 4.3, метки куба), окно t′² + |y′|² < R²; для событий среза — ближайший по собственному времени преемник строго вдоль ±a.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §183', cost='~80 с')
def exp_ovthr_31(p, region=None):
    import re
    out = _run_script(_S('ovthr_31.py'), {}); nums = []
    m = re.search(r'ось 0\+: осевой преемник есть у (\d+) из (\d+) \(([0-9.]+)\); τ шага: [0-9.]+ ± [0-9.]+; скорость ([0-9.]+)', out)
    if m:
        nums.append(num('f', 'доля событий с осевым преемником', float(m.group(3)), 0.665, 0.002, fmt='{:.3f}'))
        nums.append(num('v', 'скорость нити', float(m.group(4)), 0.584, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovchord_31', block='Трек 3+1: перенос', title='«Чистая ли нота»: в устойчивой фазе (M = 8.43) фон — вакуум «2 + 1» и рябь Хиггса до A = 0.5 — не рождает новых лёгких: 8 нулей (одно семейство), следующий уровень 0.087 на месте; у хрупкой зоны (M = 11) сильный фон рождает 48–88 нулей, не 24',
    what='Перекрытие и H по секторам с C-нечётным фоном A·f₁(ℓ) (профиль §174); число сингулярных чисел D ниже порогов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §183', cost='~10 мин (MS = 8.43)')
def exp_ovchord_31(p, region=None):
    import re
    out = _run_script(_S('ovchord_31.py'), {'MS': '8.43', 'AS': '0,0.5'}); nums = []
    m = re.search(r'M = 8.43, A = 0.50: .*?число < 0.01: (\d+)', out)
    if m: nums.append(num('n', 'лёгких при A = 0.5 (M = 8.43)', float(m.group(1)), 8.0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Нужен work/ovhpi_r0.2_M11.466.npz (ovhpi_31).']}

@experiment(id='ovward_31', block='Трек 3+1: перенос', title='Движок: оператор порядка ζ_τ³ (срез → слой с той же сеткой) раскладывает тонкие волны на гармоники куба 1, 6, 15, 1, 6, 1, 20…; операторы общего будущего через слои делят нижние гармоники (1 и 6), выше — не функции одного оператора',
    what='ζ_t(ℓ,ℓ′) = [t² > |Δy|²] для t = τ³; CF_t = ζ_t ζ_tᵀ для t = 1, τ, τ² в собственном базисе ζ_τ³ (недиагональная доля, коммутаторы).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §184', cost='~6 мин')
def exp_ovward_31(p, region=None):
    import re
    out = _run_script(_S('ovward_31.py'), {}); nums = []
    m = re.search(r'кратности верхних мод ζ_τ³ \(плавные моды\): ([0-9.]+)×1 ([0-9.]+)×6 ([0-9.]+)×15', out)
    if m: nums.append(num('a', 'первая гармоника (×6) ζ_τ³', float(m.group(2)), 814.8, 0.5, fmt='{:.1f}'))
    m = re.search(r't = 2.618 .*?в верхних 60 модах ([0-9.]+)', out)
    if m: nums.append(num('o', 'недиагональность CF_τ² в верхних 60 модах', float(m.group(1)), 0.088, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovMcw_31', block='Трек 3+1: перенос', title='M как 4D-конденсат: энергия 4D-вакуума по всей тонкой башне монотонна по M (головастик), её негладкая часть — минимум при M = 8.20 (у пика щели), лёгкие моды в зоне тройки стоят +25…+37 — вакуум выбирает одно семейство',
    what='V(M) = −Σ_n ∫_{|p|<π} d⁴p/(2π)⁴ ln(p² + λ_n(M)²), λ_n — все уровни тонкого H(M), M = 6…13, ρ = 0 и 0.2.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §184', cost='~9 мин на ρ')
def exp_ovMcw_31(p, region=None):
    import re
    out = _run_script(_S('ovMcw_31.py'), {'RHOS': '0'}); nums = []
    m = re.search(r'остаток после гладкой части — минимумы: ([0-9.]+)', out)
    if m: nums.append(num('M', 'минимум негладкой части V(M)', float(m.group(1)), 8.2, 0.15, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovwalkD_31', block='Трек 3+1: перенос', title='Д1.2: блуждание по нитям тонкого куба без Вильсона и без M — точный спектр ровный (плотность по ω постоянна от 0 до π), щели и лёгкой группы нет, симметрия ω ↔ π − ω; нити длиной 1/3/5/7 частиц не делают',
    what='U = T₅…T₀, шаг по оси — к следующей существующей метке, отражение у грани R_a = Γ₇Γ_a; окна тени RTHIN = 1.0 / 1.2 / 1.3 (73 / 365 / 605 меток) — плотная диагонализация; REFL=b — контроль с R² = +1.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §185', cost='~25 с (окно 73)')
def exp_ovwalkD_31(p, region=None):
    import re
    out = _run_script(_S('ovwalkD_31.py'), {'RTHIN': '1.0', 'ORDERS': '012345'}); nums = []
    m = re.search(r'\|ω\| у нуля: ([0-9.]+)×(\d+)', out)
    if m: nums.append(num('w0', 'ближайшее к нулю |ω| (окно 73)', float(m.group(1)), 0.0027, 0.0002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovstop_31', block='Трек 3+1: перенос', title='Масса как остановка в 10D: правило §50 = дираковский канал с φ = κ·1_S; основное семейство на 86 % в вершинах куба (все оси ±τ), тройка — на шаг к стене; отношения масс задаёт выбор множества остановок (от ~1/3 до ∞), не геометрия',
    what='Y_ab = Σ_ℓ 1_S(ℓ) z_aᵀU†z_b для множеств S по глубине тонкой метки (ямки / стена / обод, число осей на ±τ, шар малой полной тени); точки M* = 8.43 и окно тройки ρ = 0.2, M = 11.466.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §186', cost='~8 мин на точку')
def exp_ovstop_31(p, region=None):
    import re
    out = _run_script(_S('ovstop_31.py'), {'PTS': '0.2:8.43'}); nums = []
    m = re.search(r'ямки, ±τ ровно у 6 осей\s+меток\s+64: сингулярные ([0-9.]+)', out)
    if m: nums.append(num('v', 'вес основного семейства в вершинах куба', float(m.group(1)), 0.861, 0.003, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovz3_31', block='Трек 3+1: перенос', title='Z₃ по модулю 2 в 10D: алфавит тонкой оси = классы F₄; из Z₃-орбиты постоянных классов {1, τ, τ²} окно пропускает только τ — 64 вершины куба, дом единственного устойчивого семейства',
    what='Классы меток окна по модулю 2 (x = a + bτ ↦ (a, b) mod 2); инвариантные к B₆ — постоянные векторы; счёт меток в каждом.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §188', cost='~1 с')
def exp_ovz3_31(p, region=None):
    import re
    out = _run_script(_S('ovz3_31.py'), {}); nums = []
    m = re.search(r'0: (\d+), 1: (\d+), τ: (\d+), τ²: (\d+)', out)
    if m: nums.append(num('v', 'меток в инвариантном классе τ (вершины)', float(m.group(3)), 64, 0.5, fmt='{:.0f}')); nums.append(num('e', 'меток в классах 1 и τ²', float(m.group(2)) + float(m.group(4)), 0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovd1a_31', block='Трек 3+1: перенос', title='Д1.а: тонкий Дирак из одного слоя «раньше» (K = 4) нелокален — у t = τ 1140 из 2404 уровней в нижней десятой спектра, нули не киральны; локальность — только у знакопеременной суммы слоёв',
    what='V_t = Σ_a (Z_t∘Δy_a)⊗Γ_a, Z_t = [t² − |Δy|² > 0] на метках окна K = 4; спектр iV_t при t = τ, τ², τ³; общность нижних мод.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §190', cost='~30 с')
def exp_ovd1a_31(p, region=None):
    import re
    out = _run_script(_S('ovd1a_31.py'), {'K': '4'}); nums = []
    m = re.search(r'гистограмма \|λ\|/max \(10 корзин\): (\d+)', out)
    if m: nums.append(num('n0', 'уровней iV_τ в нижней десятой спектра (из 2404)', float(m.group(1)), 1140, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovd1b_31', block='Трек 3+1: перенос', title='Д1.б: знакопеременная сумма золотых слоёв «раньше» с коэффициентами из сокращения моментов — на срезе тонкий оператор не складывается: ядро киральной части 412 из 2404, нулей перекрытия 44–124 при любом μ',
    what='Слои t = τ^i, Z_i = [t_i² − |Δy|² > 0]; c_i из условий моментов (непрерывные и сосчитанные на кристалле); H = iV + Γ₅(S − μ), K = 4.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §191', cost='~40 с')
def exp_ovd1b_31(p, region=None):
    import re
    out = _run_script(_S('ovd1b_31.py'), {'K': '4', 'LS': '3', 'MOMS': 'crys'}); nums = []
    m = re.search(r'μ = 0\.000: нулей перекрытия (\d+)', out)
    if m: nums.append(num('nz', 'нулей перекрытия при μ = 0 (L = 3)', float(m.group(1)), 44, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovd1c_31', block='Трек 3+1: перенос', title='Д1.в (K = 4): тонкий Дирак по рецепту 1+1 — счётная координата вдоль нити, синк-производная, без Вильсона и M — ровно 4 нуля (одно семейство), следующий уровень 0.114, двойников нет',
    what='D_a — синк-производная открытой цепочки по номеру метки вдоль нити; H = Σ Γ_a ⊗ iD_a; контроль «по линейке».',
    params=[], presets={'как в документе': {}}, ref='track31-doc §192', cost='~10 с')
def exp_ovd1c_31(p, region=None):
    import re
    out = _run_script(_S('ovd1c_31.py'), {'K': '4', 'MODES': 'count'}); nums = []
    m = re.search(r'\[count\] K = 4, меток 601: точных нулей (\d+).*?\|λ\| следующие ([0-9.]+)', out)
    if m: nums.append(num('nz', 'точных нулей (K = 4)', float(m.group(1)), 4, 0.5, fmt='{:.0f}')); nums.append(num('gap', 'следующий уровень', float(m.group(2)), 0.114, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovd1c6_31', block='Трек 3+1: перенос', title='Д1.в (шесть осей): тонкий Дирак по рецепту 1+1 без Вильсона и M — ровно 8 нулей (4 + 4, одно семейство, секторы k ∈ {1, 7}), щель 0.380',
    what='Тот же оператор по 64 секторам поворотов (базисы sec6_31).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §192', cost='~2 мин')
def exp_ovd1c6_31(p, region=None):
    import re
    out = _run_script(_S('ovd1c6_31.py'), {}); nums = []
    m = re.search(r'нулей всего (\d+).*?следующий уровень .*?\) ([0-9.]+)', out)
    if m: nums.append(num('nz', 'точных нулей (шесть осей)', float(m.group(1)), 8, 0.5, fmt='{:.0f}')); nums.append(num('gap', 'щель', float(m.group(2)), 0.380, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='doublersW_31', block='Трек 3+1: перенос', title='Д1.2: вес пары «узел — событие слоя» пропагатором 1+1 J0(mτ) не снимает зависимость от толщины слоя (масса угла при T = 1.5 и 3 расходится при всех m) — путь §35 со слоями закрыт, Д1 идёт по срезу',
    what='Постановка §35 (срез 3+1 из порядка), двудольный оператор с весом J0(mτ), m = 1, 2, 3, 5; слои T = 1.5 и 3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §195', cost='~5 мин (нужен кэш work/doublers)')
def exp_doublersW_31(p, region=None):
    import re
    out = _run_script(_S('doublersW_31.py'), {'MS': '1'}); nums = []
    m = re.findall(r'вес 1 \(как §35\): масса² угла \(π,0,0\) ([-0-9.]+)', out)
    if len(m) == 2: nums.append(num('m15', 'масса² угла, T = 1.5', float(m[0]), 0.440, 0.01, fmt='{:.3f}')); nums.append(num('m30', 'масса² угла, T = 3', float(m[1]), -0.031, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovd1cs_31', block='Трек 3+1: перенос', title='Сдвиг окна тонкой тени (фазон) на шести осях, оператор из порядка: все нити нечётны — одно семейство, все чётны — ни одного; при смешанной чётности 4, 5, 9 — «три» не выделено (при s = 0.618 — 5 = K − 1)',
    what='Окно r_b = 1.3, сдвиг по диагонали; вещественное представление γ (Cl(0, 6) = M₈(R)); плотная диагонализация.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §194', cost='~1 мин (s = 0 и 0.8)')
def exp_ovd1cs_31(p, region=None):
    import re
    out = _run_script(_S('ovd1cs_31.py'), {'RB': '1.3', 'SS': '0,0.8'}); nums = []
    m = re.findall(r's = ([0-9.]+): .*?нулей (\d+)', out)
    for s_, z_ in m: nums.append(num('z' + s_, 'нулей при сдвиге %s' % s_, float(z_), {'0.000': 8, '0.800': 0}.get(s_, 0), 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovd1d_31', block='Трек 3+1: перенос', title='Д1.4: механизмы ступени 3 на операторе из порядка — канал C (юкава 1 × 4) ✓, цвет на нулях равномерный (0.878 у всех 15 генераторов), Хиггс из отклика моря — тройки по плоскостям, тёмные для семейства (массу дают 19 из 193 профилей)',
    what='Оператор §192 по 64 секторам; нули, спиновые генераторы SU(4) на нулях, канал C, отклик моря Π по орбитам (нули исключены).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §196', cost='~50 мин')
def exp_ovd1d_31(p, region=None):
    import re
    out = _run_script(_S('ovd1d_31.py'), {'NMODES': '3'}); nums = []
    m = re.search(r'левые \(Γ₇ = \+1\): доля действия Σ_ab, остающаяся в нулях — ([0-9.]+)', out)
    if m: nums.append(num('col', 'доля спинового цвета в нулях', float(m.group(1)), 0.878, 0.003, fmt='{:.3f}'))
    m = re.search(r'главные числа ([0-9.]+)', out)
    if m: nums.append(num('pi', 'главное число отклика моря', float(m.group(1)), 2.6729, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovsj16_31', block='Трек 3+1: перенос', title='Вакуум во времени в модели 1 + K (iΔ = i(C − Cᵀ), «свет = счёт»), честный бюджет тени: рябь не садится на обод; на шести осях при T ≥ 4.3 главная — в ямках (вершины 0.84–0.85) и даёт семейству массу ≈ 0.3',
    what='События (t, y) с окном t′² + |y′|² < R²; море — знак iΔ; отклик Π на профиль φ(метка) по секторам поворотов; быстрый вариант — K = 4, T ≤ 6.9.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §200', cost='~15 с (K = 4); ~4 мин (K = 6)')
def exp_ovsj16_31(p, region=None):
    import re
    out = _run_script(_S('ovsj16_31.py'), {'K': '4', 'TMAX': '6.9'}); nums = []
    m = re.search(r'мода 1 \(λ = [0-9.]+\): доля Σ_события φ² — вершины [0-9.]+, сер.рёбер [0-9.]+, стена ([0-9.]+), обод ([0-9.]+)', out)
    if m: nums.append(num('wall', 'доля главной ряби на стене (K = 4)', float(m.group(1)), 0.87, 0.02, fmt='{:.2f}')); nums.append(num('rim', 'доля на ободе', float(m.group(2)), 0.0, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ovsj16s_31', block='Трек 3+1: перенос', title='Спинорная рябь вакуума во времени (K = 4): дираковский вакуум (ядро (γ·Δx)γ⁰ на сравнимых парах) переносит главную рябь со стены в вершины — 0.80, со вставкой ψ̄φψ — 0.96',
    what='Модель 1 + 4, T ≤ 5.3; H = i(K − K†); отклик на φ(метка) с вставками 1 и γ⁰; 16 секторов поворотов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §201', cost='~4 мин')
def exp_ovsj16s_31(p, region=None):
    import re
    out = _run_script(_S('ovsj16s_31.py'), {'K': '4', 'TMAX': '5.3'}); nums = []
    m = re.search(r'\[вставка γ⁰\] мода 1 \(λ = [0-9.]+\): вершины ([0-9.]+)', out)
    if m: nums.append(num('v', 'доля главной ряби (ψ̄φψ) в вершинах', float(m.group(1)), 0.96, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='cliffC_31', block='Трек 3+1: перенос', title='Д5: канал массы C связывает левое с правым только при K ≡ 2 mod 4 тонких осей (2, 6, 10); при 4 и 8 — левое с левым',
    what='Алгебра Клиффорда: тонкое зарядовое сопряжение U (U Γ* U† = ±Γ), норма свёртки P_Lᵀ U† P_R и P_Lᵀ U† P_L при K = 2…10.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §203', cost='~1 с')
def exp_cliffC_31(p, region=None):
    import re
    out = _run_script(_S('cliffC_31.py'), {}); nums = []
    ks = re.findall(r'K = +(\d+):.*⇒ канал массы (есть|нет)', out)
    yes = sum(1 for k, v in ks if (v == 'есть') == (int(k) % 4 == 2))
    nums.append(num('n', 'число K из пяти, где канал массы ⇔ K ≡ 2 mod 4', float(yes), 5, 0.1, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ad_31', block='Трек 3+1: перенос', title='АД: башня Калуцы — Клейна из оператора из порядка (без M и без μ_R) — самосогласованная обрезка 6.5·10¹⁷ ГэВ, шаг 4D 5.5 ℓ_P, α_L = α_R',
    what='Полный спектр тонкого оператора §192 по 64 секторам; расчёт alpha2_31 (α и G из одной башни, α_инд(s) = α₄,бег(M(s))); склейка с бегом СМ — только нулевые моды, массивные моды башни — со своей массой (ручки μ_R нет).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §205', cost='~7 мин')
def exp_ad_31(p, region=None):
    import re
    out = _run_script(_S('ad_31.py'), {}); nums = []
    m = re.search(r'АД-итог: самосогласование s\* = [0-9.]+ ⇒ ā₄/ℓ_P = ([0-9.]+) .*обрезка ([0-9.e+]+) ГэВ', out)
    if m:
        nums.append(num('a4', 'шаг 4D ā₄/ℓ_P', float(m.group(1)), 5.54, 0.05, fmt='{:.2f}'))
        nums.append(num('Mc', 'обрезка, 10¹⁷ ГэВ', float(m.group(2)) / 1e17, 6.51, 0.05, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='b1o_31', block='Трек 3+1: перенос', title='B1 на операторе из порядка: энергия моря чётна по ε; на фоне общего спаривания ε₀ = 0.1 кубический член выбирает «2 + 1» (одиночная плоскость сильнее пары)',
    what='Энергия −½Σ|λ| тонкого оператора §192 + спаривание по плоскостям, 64 сектора; скан угла в плоскости расщепления при ε₀ = 0.1, ρ = 0.05.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §206', cost='~5 мин')
def exp_b1o_31(p, region=None):
    import re
    out = _run_script(_S('b1o_31.py'), {'E0': '0.1', 'EBS': '0.05', 'RHOS': '0.05'}); nums = []
    m = re.search(r'ρ = 0.05: .*размах ([0-9.]+); минимум при φ = (\d+)°', out)
    if m:
        nums.append(num('B', 'размах по углу (= 2B, кубический член) при ε₀ = 0.1, ρ = 0.05', float(m.group(1)), 0.5582, 0.02, fmt='{:.4f}'))
        nums.append(num('phi', 'угол минимума (60°/180°/300° — cos 3φ = −1)', float(int(m.group(2)) % 120), 60, 0.1, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='b7p_31', block='Трек 3+1: перенос', title='B7: тонкий профиль бидублета из моря башни — лучший тип меток обод 4101 (ΔE/Σφ² −1.35 при a = 1, вдвое лучше следующего)',
    what='Оператор из порядка + a·φ·Γ₇ (= бидублет f·Γ₇⊗γ·n), профили — индикаторы 19 типов без среднего; энергия −½Σ|λ|, 64 сектора.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §208', cost='~12 мин')
def exp_b7p_31(p, region=None):
    import re
    out = _run_script(_S('b7p_31.py'), {'MEANFREE': '1', 'AS': '0.3,1'}); nums = []
    m = re.search(r'4101 +Σφ² +[0-9.]+: ΔE/Σφ² [-0-9.]+ ([-0-9.]+)', out)
    if m: nums.append(num('r', 'ΔE/Σφ² обода 4101 при a = 1', float(m.group(1)), -1.3522, 0.01, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='gapthin_31', block='Трек 3+1: перенос', title='Машина среза 1+1 (одетый вакуум) на тонком кубе K = 2: щель нулей открывается при любой σ — расщепление вырожденной оболочки обменом, не 4D-конденсат',
    what='h₀ — оператор из порядка, Σ = −(σ/2)·V⊙Π, закон поля (−Δ)⁻¹ среза без нулевой моды, массовая матрица Γ₃; σ = 0.3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §210', cost='~3 с')
def exp_gapthin_31(p, region=None):
    import re
    out = _run_script(_S('gapthin_31.py'), {'K': '2', 'LAW': 'coul', 'SEEDS': '0.01', 'SIGS': '0.3'}); nums = []
    m = re.search(r'σ = 0.3 .*щель \(наим. \|λ\|\) ([0-9.]+)', out)
    if m: nums.append(num('g', 'щель нулей при σ = 0.3, (−Δ)⁻¹', float(m.group(1)), 0.0622, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='deepmass_31', block='Трек 3+1: перенос', title='Масса как дефект 1+1 в 10D: остановки на глубоких событиях (тень в шаре r·τ^{−k}) дают семейству из порядка лестницу 1 : 0.019 : 1.3·10⁻⁴ (фермион)',
    what='Профиль нулей §192 × плотность глубоких 4D-событий под меткой (r_k² − |y′|²)₊²; местная дираковская масса √(κρ), среднее по профилю.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §211', cost='~2 с')
def exp_deepmass_31(p, region=None):
    import re
    out = _run_script(_S('deepmass_31.py'), {}); nums = []
    m = re.search(r'глубина k = 1 .*\| ([0-9.e+-]+) \(фермион', out)
    if m: nums.append(num('m1', 'm₁/m₀ фермиона', float(m.group(1)), 0.01907, 0.0005, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='massform_31', block='Трек 3+1: перенос', title='Массы поколения 16: только 8 бесцветных бидублетов (толстые векторы — 10, 3-формы — 120); вектор + аксиал вдоль одного направления — верх/низ |1 ± c|',
    what='Перебор 2¹⁰ произведений гамм Cl(10): антикоммутирует с тонкими Γ_a и с Γ₁₁; затем γ₀ + c·γ₀γ₁γ₂ на 16 → 16̄.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §212', cost='~1 мин')
def exp_massform_31(p, region=None):
    import re
    out = _run_script(_S('massform_31.py'), {}); nums = []
    m = re.search(r'бесцветные: структур (\d+)', out)
    if m: nums.append(num('n', 'число разрешённых бесцветных массовых структур', float(m.group(1)), 8, 0.1, fmt='{:.0f}'))
    m = re.search(r'аксиал ∥ .*c = 0.30: массы ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('lo', 'лёгкая восьмёрка при c = 0.3', float(m.group(1)), 0.700, 0.002, fmt='{:.3f}'))
    m = re.search(r'γ₀\(1 \+ 0.2·J\): массы ([0-9.]+)×2', out)
    if m: nums.append(num('J', 'Хиггс × (1 + 0.2J): лёгкий лептон', float(m.group(1)), 0.70, 0.005, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='deeprob_31', block='Трек 3+1: перенос', title='Устойчивость лестницы массы-дефекта: при r = 1.78 (7837 меток, край полосы ρ*) лестница 1 : 0.018 : 2.7·10⁻⁴ (при ρ* = 0.24 — 1 : 0.019 : 1.3·10⁻⁴)',
    what='Нули оператора из порядка заново при другом радиусе тонкого окна; лестница фермиона Σ P(r_k² − |y′|²)₊.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §214', cost='~10 мин')
def exp_deeprob_31(p, region=None):
    import re
    out = _run_script(_S('deeprob_31.py'), {'RTHIN': '1.78'}); nums = []
    m = re.search(r'лестница \(фермион\) [0-9.e+-]+ : ([0-9.e+-]+) : ([0-9.e+-]+)', out)
    if m:
        nums.append(num('m1', 'm₁/m₀ при r = 1.78', float(m.group(1)), 0.01801, 0.0005, fmt='{:.4f}'))
        nums.append(num('m2', 'm₂/m₀ ×10⁴ при r = 1.78', float(m.group(2)) * 1e4, 2.686, 0.05, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='gapH_31', block='Трек 3+1: перенос', title='Хиггс из взаимодействия: машина среза 3+1 в канале бидублета — при λ = αC = 0.042 (у обрезки) конденсата нет, порог λ_c ≈ 3.5',
    what='gap31 с мгновенным Кулоном Ṽ = 4πλ/q², m = 0; решётка счёта 12³; λ = 0.042 и 4.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §215', cost='~20 с')
def exp_gapH_31(p, region=None):
    import re
    out = _run_script(_S('gapH_31.py'), {'LAMS': '0.042,4', 'NGS': '12'}); nums = []
    m = re.search(r'λ = 0.042 +конденсат ([-+0-9.]+)', out)
    if m: nums.append(num('c0', 'конденсат при λ = 0.042', abs(float(m.group(1))), 0.0, 1e-4, fmt='{:.5f}'))
    m = re.search(r'λ = 4 +конденсат ([-+0-9.]+)', out)
    if m: nums.append(num('c4', 'конденсат при λ = 4 (выше порога)', float(m.group(1)), -0.6253, 0.01, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='higgsdef_31', block='Трек 3+1: перенос', title='Хиггс как дефект: профиль — первая неоднородная бесцветная мода скалярного оператора из порядка; в глубине шаг τ⁻², v/M ⇒ глубина k ≈ 34',
    what='L = Σ D_aᵀD_a в пространстве 19 типов; лестница m_k² ∝ Σ φ²(r_k² − |y′|²)₊²; проверка [D_a, D_b].',
    params=[], presets={'как в документе': {}}, ref='track31-doc §217', cost='~2 мин')
def exp_higgsdef_31(p, region=None):
    import re
    out = _run_script(_S('higgsdef_31.py'), {}); nums = []
    m = re.search(r'глубина k ≈ ([0-9.]+)', out)
    if m: nums.append(num('k', 'глубина для v/M ≈ 4·10⁻¹⁶', float(m.group(1)), 33.5, 0.2, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='tiltthin_31', block='Трек 3+1: перенос', title='Перекос окна по отдельным толстым точкам бесплатен, пока оболочки |y′|² не пересекаются (вложенные шары — те же объёмы слоёв); в K = 6 одну оболочку делят только 3030 и 4101 — обод §208',
    what='Модель 1 + 2: энергия тонкого моря в точке — функция набора меток; интеграл по толстой тени при перекосе δ·φ(ℓ); перечень совпадающих оболочек в K = 6.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §218', cost='~1 мин')
def exp_tiltthin_31(p, region=None):
    import re
    out = _run_script(_S('tiltthin_31.py'), {}); nums = []
    m = re.search(r'постоянный\s+ΔE/событие \(по точкам\): δ=0.05: ([+-][0-9.]+) δ=0.1: ([+-][0-9.]+) δ=0.2: ([+-][0-9.]+) δ=0.4: ([+-][0-9.]+)', out)
    if m: nums.append(num('const', 'постоянный профиль, ΔE на событие при δ = 0.4', float(m.group(4)), 0.0, 1e-5, fmt='{:+.5f}'))
    m = re.search(r'радиальный \|y′\|²\s+ΔE/событие \(по точкам\): δ=0.05: ([+-][0-9.]+) δ=0.1: ([+-][0-9.]+) δ=0.2: ([+-][0-9.]+) δ=0.4: ([+-][0-9.]+)', out)
    if m:
        nums.append(num('rad02', 'радиальный, δ = 0.2 (до пересечения оболочек)', float(m.group(3)), 0.0, 3e-4, fmt='{:+.5f}'))
        nums.append(num('rad04', 'радиальный, δ = 0.4 (после пересечения)', float(m.group(4)), 0.00953, 0.0005, fmt='{:+.5f}'))
    nums.append(num('rim', 'пары типов на одной оболочке в K = 6 (3030, 4101)', float(('3030 4101' in out)), 1.0, 0.0, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='tiltsym_31', block='Трек 3+1: перенос', title='Масса от геометрии окна: оператор порядка (вещественные синк-нити) всегда антиунитарно симметричен; при T² = −1 (1 + 2, 2 + 2) крамерс запрещает семейству массу от любой деформации; в 3 + 6 запрета нет',
    what='T = U·K, U Γ* U† = −Γ; перебор толстых + тонких осей; квадрат T и действие на тонкую киральность.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §219', cost='~5 с')
def exp_tiltsym_31(p, region=None):
    out = _run_script(_S('tiltsym_31.py'), {}); nums = []
    nums.append(num('ban', 'размерностей с запретом (из 8 проверенных)', float(out.count('ЗАПРЕТ')), 2.0, 0.0, fmt='{:.0f}'))
    line = [l for l in out.splitlines() if l.startswith('3 толст. + 6 тонк.')]
    nums.append(num('real', '3 + 6: запрета нет', float(bool(line) and 'запрета нет' in line[0]), 1.0, 0.0, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='tiltmass_31', block='Трек 3+1: перенос', title='Модель 1 + 2: смешивание z₊ ↔ z₋ семейства в эффективном операторе (дополнение Шура) — 0 точно при любом перекосе (крамерс, T² = −1); модель для массы не годится',
    what='Нули тонкого оператора в каждой толстой точке; H_эфф = PHP − PHQ(QHQ)⁻¹QHP; местная масса |⟨z₊(x)|H_эфф|z₋(x)⟩|.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §219', cost='~30 с')
def exp_tiltmass_31(p, region=None):
    import re
    out = _run_script(_S('tiltmass_31.py'), {'L': '10', 'NENS': '2', 'DS': '0.2'}); nums = []
    v = [float(x) for x in re.findall(r'местная масса \|m\(x\)\| = \|⟨z₊\(x\)\|H_эфф\|z₋\(x\)⟩\| ([0-9.]+)', out)]
    if v: nums.append(num('mloc', 'наибольшая местная масса по профилям', max(v), 0.0, 1e-4, fmt='{:.5f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='tilt_31', block='Трек 3+1: перенос', title='B7.3 счётом: перекос окна стоит энергии при любом неоднородном профиле (радиальный +0.042 на событие при δ = 0.4, контроль const ≈ 0); цену платит смешанная структура толстое × тонкое; рост ближе к |δ|',
    what='События (x, ℓ) с (x′ − δφ_ℓ)² + |y′_ℓ|² < R²; синк по толстым и тонким нитям; −½Σ|λ| на событие; ансамбль непересекающихся кусков; контроль φ = const.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §219', cost='~15 мин')
def exp_tilt_31(p, region=None):
    import re
    out = _run_script(_S('tilt_31.py'), {'XSPAN': '2000', 'L': '20', 'NENS': '24', 'DS': '0.2,0.4', 'FEW': '2000,1001,0101'}); nums = []
    for nm, key, ref, tol in (('постоянный', 'const', 0.0, 0.006), ('радиальный \\|y′\\|²', 'rad', 0.0422, 0.004), ('тип 2000', 't2000', 0.0530, 0.004)):
        m = re.search(nm + r'\s+δ=0.2: ΔE/событие ([+-][0-9.]+).*?δ=0.4: ΔE/событие ([+-][0-9.]+)', out)
        if m: nums.append(num(key, 'ΔE на событие при δ = 0.4 (' + key + ')', float(m.group(2)), ref, tol, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='tiltrim_31', block='Трек 3+1: перенос', title='Обод K = 6 (3030 и 4101 делят оболочку |y′|² = 3): X = E(всё) − E(без 3030) − E(без 4101) + E(без обода) = +10.35 > 0 — по отдельным точкам море разводит обод (излом вниз ∝ |δ|); 8 нулей во всех наборах',
    what='E(всё) − E(без 3030) − E(без 4101) + E(без обода) по 64 секторам; перекос «обод врозь» по точкам даёт ΔE = −(V − V_∩)·X.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §220', cost='~30 мин')
def exp_tiltrim_31(p, region=None):
    import re
    out = _run_script(_S('tiltrim_31.py'), {}); nums = []
    m = re.search(r'X = .*? = ([+-][0-9.]+)', out)
    if m: nums.append(num('X', 'X (взаимодействие половин обода)', float(m.group(1)), 10.3468, 0.01, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='tiltmass32_31', block='Трек 3+1: перенос', title='Модель 3 + 2 (без крамерса): смешивание нулей g = ± от перекоса окна — 0 точно; запрет — S = Γ_{K+1}·(y → −y) (центр тонких поворотов) коммутирует с оператором порядка при любом y-чётном окне ⇒ форма окна массы семейству не даёт',
    what='Кристалл Z[τ]³ × 37 тонких меток, синк по нитям; нули в каждой точке; дополнение Шура при z = iη; r = ‖H₊₋‖/‖H₊₊‖.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §221', cost='~3 мин')
def exp_tiltmass32_31(p, region=None):
    import re
    out = _run_script(_S('tiltmass32_31.py'), {'L': '3', 'NENS': '1'}); nums = []
    v = [float(x) for x in re.findall(r'\(среднее ([0-9.]+)\)', out)]
    if v: nums.append(num('r', 'наибольшее смешивание r по профилям', max(v), 0.0, 1e-4, fmt='{:.5f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='torsion_31', block='Трек 3+1: перенос', title='Счётчик кручения (модель 1 + 2): незамкнутые квадратики «толстый × тонкий шаг»; вдоль (наклон, изгиб) — на уровне контроля, поперёк растут с перекосом (радиальный +0.11 при δ = 0.4); смешанная цена ≈ 0.25·Δкруч. (корр. 0.80) — разбор открыт',
    what='Доля квадратиков, где пути «толстый, затем тонкий» и «тонкий, затем толстый» шаг расходятся; ΔE оператора порядка; сдвиг поперёк (по меткам) и вдоль (по x).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §222', cost='~10 мин')
def exp_torsion_31(p, region=None):
    import re
    out = _run_script(_S('torsion_31.py'), {}); nums = []
    m = re.search(r'поперёк: радиальный.*?δ=0.4: ΔE ([+-][0-9.]+) ± [0-9.]+, Δкруч. ([+-][0-9.]+)', out)
    if m: nums.append(num('trad', 'Δкручения, радиальный, δ = 0.4', float(m.group(2)), 0.1117, 0.002, fmt='{:+.4f}'))
    m = re.search(r'вдоль: изгиб.*?δ=0.4: ΔE ([+-][0-9.]+) ± [0-9.]+, Δкруч. ([+-][0-9.]+)', out)
    if m: nums.append(num('tbend', 'Δкручения, изгиб вдоль, δ = 0.4', float(m.group(2)), 0.0062, 0.002, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='hops_31', block='Трек 3+1: перенос', title='Подшипник или трение (модель 1 + 2): перескоки событий сами бесплатны (общий сдвиг — 0.37 перескока на событие при ΔE ≈ 0; вдоль — тоже), цена поперёк — за рассогласование соседей; лучше всего следят незамкнутые квадратики (корр. 0.68)',
    what='Перескоки (события появились/исчезли), ‖[D_x, D_тонк]‖², незамкнутые квадратики и ΔE для сдвигов поперёк и вдоль.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §223', cost='~11 мин')
def exp_hops_31(p, region=None):
    import re
    out = _run_script(_S('hops_31.py'), {}); nums = []
    m = re.search(r'поперёк: постоянный.*?δ=0.4: ΔE ([+-][0-9.]+)±[0-9.]+, перескоки ([0-9.]+)', out)
    if m:
        nums.append(num('hc', 'перескоков на событие, общий сдвиг δ = 0.4', float(m.group(2)), 0.3691, 0.005, fmt='{:.4f}'))
        nums.append(num('ec', 'ΔE общего сдвига δ = 0.4', float(m.group(1)), 0.0, 0.006, fmt='{:+.4f}'))
    m = re.search(r'ΔE ≈ k·\(Δнезамкнутых\): k = [0-9.]+, корреляция ([0-9.-]+)', out)
    if m: nums.append(num('cc', 'корреляция ΔE с незамкнутыми квадратиками (поперёк)', float(m.group(1)), 0.675, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='tsplit_31', block='Трек 3+1: перенос', title='Цена перекоса = энергия кручения: E = E_своб (квадратики замкнуты, √ΣA²) + E_круч (коммутаторы); вдоль и общий сдвиг — E_круч ≈ 0 (подшипник), поперёк — одна цена ≈ 0.11·|δ| на событие для всех профилей при малом δ',
    what='Точное разложение −½tr|H| на −½tr(1⊗√ΣA_i²) и остаток; модель 1 + 2, 24 куска, сдвиги поперёк и вдоль.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §224', cost='~22 мин')
def exp_tsplit_31(p, region=None):
    import re
    out = _run_script(_S('tsplit_31.py'), {}); nums = []
    for nm, key, ref in (('поперёк: радиальный', 'rad', 0.0116), ('поперёк: тип 2000', 't2000', 0.0118), ('вдоль: изгиб', 'bend', 0.0009)):
        m = re.search(nm + r'\s+δ=0.1: ΔE [+-][0-9.]+, ΔE_круч ([+-][0-9.]+)', out)
        if m: nums.append(num(key, 'ΔE_круч при δ = 0.1 (' + key + ')', float(m.group(1)), ref, 0.002, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='nambu_31', block='Трек 3+1: перенос', title='Спаривание в форме Намбу (частица–частица, канал 10, U с ε = +1) на тонком операторе порядка: выигрыш моря — у локальных профилей (вершины −0.37, обод −0.30 на a²Σf²), масса семейству — у широких (постоянный 0.080, радиальный 0.141 при a = 0.3); обод не выделен',
    what='H_BdG = [[H, Δ], [Δ†, −H*]], Δ = a·F ⊗ U по 64 секторам (пары секторов частиц и дырок); ΔE и щель нулей семейства по профилям.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §225', cost='~12 мин')
def exp_nambu_31(p, region=None):
    import re
    out = _run_script(_S('nambu_31.py'), {'AS': '0.3', 'EPS': '1'}); nums = []
    for nm, key, ref, gref in (('постоянный', 'c', -0.0023, 0.0796), ('вершины 0006', 'v', -0.3667, 0.0152)):
        m = re.search(nm + r'\s+Σf²\s+[0-9.]+: ΔE/Σf² ([+-][0-9.]+) \| щель нулей ([0-9.]+)', out)
        if m:
            nums.append(num(key + 'E', 'ΔE/(a²Σf²), ' + nm, float(m.group(1)), ref, 0.002, fmt='{:+.4f}'))
            nums.append(num(key + 'g', 'щель нулей, ' + nm, float(m.group(2)), gref, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='layer_31', block='Трек 3+1: перенос', title='Частица с остановками на слое глубины k видит семейство тонкого мира слоя: Шур полного оператора на метки слоя — 8 нулей, перекрытие с нулями оператора слоя 0.992 (k = 1) и 1.000 (k = 2); точечные слои k ≥ 3 этим не отличаются',
    what='Дополнение Шура полного тонкого оператора порядка на метки слоя (z = iη, 64 сектора) против собственного оператора слоя; перекрытие нулей.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §227', cost='~3 мин')
def exp_layer_31(p, region=None):
    import re
    out = _run_script(_S('layer_31.py'), {'KS': '1,2'}); nums = []
    for kk, ref in ((1, 0.992), (2, 1.000)):
        m = re.search(r'слой k = %d .*?перекрытие нижних мод с нулями слоя: ([0-9.]+)' % kk, out)
        if m: nums.append(num('ov%d' % kk, 'перекрытие нулей, слой %d' % kk, float(m.group(1)), ref, 0.003, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='layermix_31', block='Трек 3+1: перенос', title='Переход поколения в низшее: перекрытия семейств вложенных слоёв глубины 0→1 0.398, 1→2 0.067, 2→3 0.143, 3→4 1.000 — хвост точечных слоёв одна частица; различимых тонких состояний четыре (3 слоя + точка)',
    what='Нули оператора порядка на слоях k = 0…4 (k = 0 — по 64 секторам), сингулярные числа Z_kᴴZ_j, Γ₇ на нулях.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §228', cost='~5 мин')
def exp_layermix_31(p, region=None):
    import re
    out = _run_script(_S('layermix_31.py'), {}); nums = []
    for a, b, ref in ((0, 1, 0.3983), (1, 2, 0.0671), (2, 3, 0.1429), (3, 4, 1.0)):
        m = re.search(r'соседи %d → %d: все 8: ([0-9.]+)' % (a, b), out)
        if m: nums.append(num('o%d%d' % (a, b), 'перекрытие слоёв %d → %d' % (a, b), float(m.group(1)), ref, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='layerchk_31', block='Трек 3+1: перенос', title='Слои глубины: тонкие слои 0, 1, 2 не образы друг друга при растяжении ×τ (край куба алфавита), точечные — образы (хвост склеен); канал дираковской массы L–R открыт (1.000) на всех слоях, включая точку',
    what='Образы меток при y → y/τ, y·τ; голоморфная свёртка z_Lᵀ(1⊗U)†z_R на нулях слоёв 0…3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §229', cost='~5 мин')
def exp_layerchk_31(p, region=None):
    import re
    out = _run_script(_S('layerchk_31.py'), {}); nums = []
    m = re.search(r'слой 3: L–R ([0-9.]+)', out)
    if m: nums.append(num('lr3', 'канал L–R на точке', float(m.group(1)), 1.0, 0.002, fmt='{:.3f}'))
    m = re.search(r'слой 1 \(245 меток\) → y/τ: в алфавите \d+, из них в слое 2 — (\d+)', out)
    if m: nums.append(num('ss12', 'образов слоя 1 в слое 2', float(m.group(1)), 1.0, 0.0, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='mass1_31', block='Трек 3+1: перенос', title='М1: массы четырёх видов (слои 0, 1, 2, точка) — полюс Джонстона с остановками на слое: m ∝ вес семейства всего мира на слое ⇒ 1 : 1.9·10⁻² : 1.3·10⁻⁴ : 6.1·10⁻⁶ (правило §211 выведено); «своё семейство слоя» нормировку теряет',
    what='Канал дираковской массы z_Lᵀ(diag m ⊗ U†)z_R: на нулях слоя и на нулях всего мира с профилем остановок слоя (r_k² − |y′|²)₊.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §230', cost='~5 мин')
def exp_mass1_31(p, region=None):
    import re
    out = _run_script(_S('mass1_31.py'), {}); nums = []
    m = re.search(r'отношения ПОЛЮСА к виду 0: [0-9.e+-]+ : ([0-9.e+-]+) : ([0-9.e+-]+) : ([0-9.e+-]+)', out)
    if m:
        for i, (key, ref) in enumerate((('m1', 1.907e-2), ('m2', 1.334e-4), ('mp', 6.085e-6))):
            nums.append(num(key, 'полюс, вид %s / вид 0' % ('1', '2', 'точка')[i], float(m.group(i + 1)), ref, ref * 0.01, fmt='{:.3e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='onefield_31', block='Трек 3+1: перенос', title='М2: одно поле с одним правилом остановок — одно лёгкое семейство при слабых остановках; лишние октеты опускаются из башни только при остановках масштаба обрезки (a ~ 1), без иерархии',
    what='Намбу (канал 10) на тонком операторе всего мира с профилем остановок (все глубины / один слой), амплитуда a; число уровней ниже 0.3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §231', cost='~25 мин')
def exp_onefield_31(p, region=None):
    import re
    out = _run_script(_S('onefield_31.py'), {'AS': '0.1'}); nums = []
    m = re.search(r'все глубины \(одно правило\)\s+a = 0.1\s*: уровней BdG ниже 0.3 — (\d+)', out)
    if m: nums.append(num('n01', 'уровней ниже 0.3 при a = 0.1 (одно семейство = 16)', float(m.group(1)), 16.0, 0.0, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='texture_31', block='Трек 3+1: перенос', title='М4: вложенная текстура масс видов M_ij = m_max(i,j) (общая остановка на D_max) — углы ≈ отношениям масс (θ_01 = 0.019, θ_12 = 0.0070), не √ (Гатто ✗)',
    what='Собственные массы и поворот матрицы m_max(i,j) по полюсам §230 для 3 и 4 видов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §232', cost='~1 с')
def exp_texture_31(p, region=None):
    import re
    out = _run_script(_S('texture_31.py'), {}); nums = []
    m = re.search(r'θ_12 = ([0-9.e+-]+)', out)
    if m: nums.append(num('t12', 'θ_12 вложенной текстуры', float(m.group(1)), 7.045e-3, 1e-4, fmt='{:.3e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='mass5_31', block='Трек 3+1: перенос', title='М5: лестницы лептонов и кварков на слоях одинаковы — отношение канала с J к вектору −1/2 (×3) и +3/2 на каждой глубине; слои сорта не различают',
    what='Канал массы на нулях всего мира с профилем остановок слоя: U† и U†J; собственные значения B·A⁻¹ по слоям 0…3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §233', cost='~5 мин')
def exp_mass5_31(p, region=None):
    import re
    out = _run_script(_S('mass5_31.py'), {}); nums = []
    m = re.search(r'слой 2: .*?собств. B·A⁻¹ \(j на слое\): ([+-][0-9.]+) [+-][0-9.]+ [+-][0-9.]+ ([+-][0-9.]+)', out)
    if m: nums.append(num('j2', 'j лептона на слое 2', float(m.group(2)), 1.5, 0.002, fmt='{:+.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='zcount_31', block='Трек 3+1: перенос', title='Тонкий мир каждого события (r_b² = R² − |x′|²): все 18 миров — ровно 8 нулей (одно семейство), щель 0.38–0.61; точечный мир — у 23 % событий, центр (5917 меток) — у 0.14 %',
    what='Нули оператора порядка на каждом различном тонком мире событий (плотно или по 64 секторам) и доля толстых событий с этим миром.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §235', cost='~15 мин')
def exp_zcount_31(p, region=None):
    import re
    out = _run_script(_S('zcount_31.py'), {}); nums = []
    m = re.search(r'семейств ([0-9.]+); события с ровно 8 нулями — доля ([0-9.]+)', out)
    if m: nums.append(num('fam', 'среднее число семейств на событие', float(m.group(1)), 1.0, 1e-6, fmt='{:.3f}'))
    m = re.search(r'r_b² ∈ \(0.000, 0.382\]: .*?доля толстых событий ([0-9.]+)', out)
    if m: nums.append(num('pt', 'доля событий с точечным миром', float(m.group(1)), 0.2301, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='nest11_31', block='Трек 3+1: перенос', title='М2 в 1+1: одно поле с остановками на всех глубинах (вес по числу кругов тени) — одна мода 1.218 ≈ √(κΣρ_k) = 1.240, а не частоты слоёв 1.00 / 0.62 / 0.38',
    what='Машина массы-дефекта dirac §50; вес остановки ∝ глубине тени; подгонка модами и спектр Фурье отклика.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §238', cost='~2 мин')
def exp_nest11_31(p, region=None):
    import re
    out = _run_script(_S('nest11_31.py'), {}); nums = []
    m = re.search(r'все глубины, вес ∝ числу кругов: моды \(частота, затухание, амплитуда\): ([0-9.]+)', out)
    if m: nums.append(num('w', 'главная частота покоя (все глубины)', float(m.group(1)), 1.2182, 0.01, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='chan15_31', block='Трек 3+1: перенос', title='Две части бидублета в форме Намбу: канал 10 (лептон = кварк) выигрывает ровно по всей глубине (−0.27…−0.38), канал 15 (B − L, ×3) — на ободе (тип 4101: −0.536); отношение лептон/кварк может меняться по слоям, но в обратную опыту сторону',
    what='Намбу с Δ = a·f ⊗ U и a·f ⊗ UJ, f — индикаторы 19 типов меток; выигрыш моря по глубине.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §239', cost='~65 мин')
def exp_chan15_31(p, region=None):
    import re
    out = _run_script(_S('chan15_31.py'), {'CH': '15'}); nums = []
    m = re.search(r'15 \(U†J\) тип 4101 \(\|y′\|² = 3.000\): ([+-][0-9.]+)', out)
    if m: nums.append(num('rim15', 'канал 15 на ободе 4101', float(m.group(1)), -0.5364, 0.002, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='bitshelf_31', block='Трек 3+1: перенос', title='Бит формы видит полку через профиль частей Хиггса: доля 15 (B − L) к 10 растёт с глубиной ×6 (0.32 → 0.57 → 1.84) ⇒ лептон/кварк меняется по полкам; текстура Дж. — Я. 1, 3, 1/3 не выходит ни при каком отношении амплитуд (нужна смена знака)',
    what='Восприимчивость моря к спариванию (второй порядок, 64 сектора) в пространстве 19 типов для каналов U и UJ; выгодные профили без среднего; проекция на нули с профилем остановок полки.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §240', cost='~9 мин')
def exp_bitshelf_31(p, region=None):
    import re
    out = _run_script(_S('bitshelf_31.py'), {}); nums = []
    m = re.search(r'полка 2: λ_кварк = [+-][0-9.]+[+-][0-9.]+i, λ_лептон = ([+-][0-9.]+)', out)
    if m: nums.append(num('l2', 'λ_лептон на полке 2', float(m.group(1)), -1.8374, 0.01, fmt='{:+.4f}'))
    m = re.search(r'15 \(.*?|y′|² = 3.000, тип 4101: χ/n = ([0-9.]+)', out)
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='higgsprof_31', block='Трек 3+1: перенос', title='Профиль Хиггса дальше: одна часть 10 — лептон/кварк 1, одна 15 — 3 на всех полках; полку видит только смесь, направление задаёт отношение амплитуд x; Дж. — Я. 1, 3, 1/3 и с узлом не выходит (лучшая из 25 пар мимо ×1.8)',
    what='Пять первых по выгоде моря профилей частей 10 и 15 (без среднего, из work/bitshelf.npz опыта bitshelf_31); 25 пар; лучшее x для мишени 1, 3, 1/3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §241', cost='~3 мин (после bitshelf_31)')
def exp_higgsprof_31(p, region=None):
    import re
    out = _run_script(_S('higgsprof_31.py'), {}); nums = []
    m = re.search(r'10 №2 × 15 №3 \(выигрыш [0-9.]+\): x = \S+ ⇒ \S+ \S+ \S+; промах ×([0-9.]+)', out)
    if m: nums.append(num('miss', 'лучший промах Дж. — Я. по парам', float(m.group(1)), 1.81, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='gap2_31', block='Трек 3+1: перенос', title='Щель двух частей бидублета: E(Δ₁₀, Δ₁₅) = E(Δ₁₀, −Δ₁₅) точно ⇒ части 10 и 15 не наводят друг друга; на пороге конденсат чистый (калибровочный обмен — 10, гравитация — 15), лептон/кварк 1 или 3 на всех полках; Дж. — Я. только от двух конденсатов',
    what='Линейное уравнение щели Δ = g·G·χ·Δ в 2 × 19 типах (каналы U и U·J, нормированные), χ — второй порядок Намбу по 64 секторам с перекрёстным членом; ядра: калибровочное (G15/G10 = −5/27) и гравитационное (1).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §242', cost='~10 мин')
def exp_gap2_31(p, region=None):
    import re
    out = _run_script(_S('gap2_31.py'), {}); nums = []
    m = re.search(r'калибровочный обмен \(G15/G10 = [+-][0-9.]+\): собств\. ([0-9.]+)', out)
    if m: nums.append(num('mu10', 'режим на пороге, калибровочное ядро (часть 10)', float(m.group(1)), 0.0639, 0.0005, fmt='{:.4f}'))
    m = re.search(r'гравитация, вкусо-слепо \(G15/G10 = [+-][0-9.]+\): собств\. ([0-9.]+)', out)
    if m: nums.append(num('mu15', 'режим на пороге, гравитация (часть 15)', float(m.group(1)), 0.0896, 0.0005, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='subsea_31', block='Трек 3+1: перенос', title='Собственные моря подкристаллов 245 и 13: часть 15 на своём ободе, вес семейства на ободе 0.91 / 0.98, перекрёстный член 0; выгода 15 к 10 растёт с глубиной (1.40 → 2.27 → 3.50) — кандидат на узор Дж. — Я. с свободным знаком',
    what='Плотный оператор порядка на метках подкристалла; 8 нулей — семейство; второй порядок Намбу по типам для каналов U и U·J; режим на пороге и его юкава на своём семействе.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §243', cost='~30 с')
def exp_subsea_31(p, region=None):
    import re
    out = _run_script(_S('subsea_31.py'), {}); nums = []
    for k, ref in ((1, 0.909), (2, 0.980)):
        m = re.search(r'мир k = %d: .*?на своём ободе .*?: ([0-9.]+)' % k, out)
        if m: nums.append(num('rim%d' % k, 'вес семейства мира k = %d на своём ободе' % k, float(m.group(1)), ref, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='point_31', block='Трек 3+1: перенос', title='Точка — не мир: нитей нет, моря нет, 8 «нулей» от пустоты; на полках 1 и 2 семейство отделено от моря щелью 0.50 (мир 245 — законом, мир 13 — устройством) ⇒ своего конденсата у точки нет',
    what='Слои 1, 2, 3: число нитей, нули оператора порядка и киральность, щель до моря; нули при случайных антисимметричных D на тех же нитях.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §244', cost='~30 с')
def exp_point_31(p, region=None):
    import re
    out = _run_script(_S('point_31.py'), {}); nums = []
    m = re.search(r'слой 1: .*?щель до остальных ([0-9.]+)', out)
    if m: nums.append(num('gap1', 'щель семейства мира 245 до моря', float(m.group(1)), 0.497, 0.002, fmt='{:.3f}'))
    m = re.search(r'слой 3: меток +1 .*?нитей ≥ 2 меток +([0-9]+)', out)
    if m: nums.append(num('thr3', 'нитей у точки', float(m.group(1)), 0, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='worlds_31', block='Трек 3+1: перенос', title='М2: семейства всех 18 тонких миров событий — пары почти одинаковых, групп около девяти, малые миры почти ортогональны ⇒ «три поля из групп» не выходит',
    what='Нули оператора порядка всех 18 миров (плотно и по секторам), перекрытия 18 × 18, собственные числа потока событий √(p p′)·s.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §245', cost='~10 мин')
def exp_worlds_31(p, region=None):
    import re
    out = _run_script(_S('worlds_31.py'), {}); nums = []
    m = re.search(r'собств\. числа √\(p p′\)·s \(поток событий; сумма = 1\): ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('ev4', 'четвёртое собств. число потока событий (щели после трёх нет)', float(m.group(4)), 0.147, 0.003, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='transport_31', block='Трек 3+1: перенос', title='М2: перенос по событиям (модель 1 + 6): переносится одно семейство (башня — 2–6 %), моды критические (участвуют 8–12 % событий), вес на событиях-точках 0.3 при доле 6 %',
    what='Толстая прямая — цепочка Фибоначчи событий с их тонкими мирами; оператор порядка 1 + 6 из оболочечных перекрытий миров; NLEV октетов на событие; N(E) у нуля, участие, состав.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §246', cost='~13 мин (+10 мин заготовка миров)')
def exp_transport_31(p, region=None):
    import re
    out = _run_script(_S('transport_31.py'), {}); nums = []
    m = re.search(r'число участвующих событий: медиана ([0-9.]+) из ([0-9]+)', out)
    if m: nums.append(num('pn', 'участвующих событий в низших модах (цепочка 632)', float(m.group(1)), 53, 3, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='famread_31', block='Трек 3+1: перенос', title='Форма конденсата из линейной щели, прочитанная собственными семействами подкристаллов, иерархии не даёт: 10 — 0.083 / 0.389 / 0.370, 15 — 0.164 / 0.009 / 0.598',
    what='Режим на пороге (gap2_31) по 19 типам; юкавы Z_kᴴ(f ⊗ M)Z_j* для семейств миров 5917, 245, 13 (кэш transport_31).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §247', cost='~1 мин (после gap2_31 и transport_31)')
def exp_famread_31(p, region=None):
    import re
    out = _run_script(_S('famread_31.py'), {}); nums = []
    m = re.search(r'семейство   245: лептон ([0-9.e+-]+)', out)
    if m: nums.append(num('y245', 'юкава семейства 245 от режима 10', float(m.group(1)), 0.3891, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='phase_31', block='Трек 3+1: перенос', title='Фаза частей 10 и 15 на море всего кристалла: минимум при 90° (E(0) = E(π)); на оболочке τ⁻² замок ~1 %, на ободе 4101 — 11 % ⇒ φ = π для первого поколения невыгодно, но дёшево',
    what='Намбу по 64 секторам, Δ = a(1 ⊗ U) + b e^{iφ}(f₁₅ ⊗ UJ), f₁₅ — оболочка 5001 или обод 4101; β = 0.5, 1, 2.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §248', cost='~25 мин')
def exp_phase_31(p, region=None):
    import re
    out = _run_script(_S('phase_31.py'), {}); nums = []
    m = re.search(r'β = 1\.0: ΔE\(φ\) = 0°: ([+-]?[0-9.]+) 45°: [+-]?[0-9.]+ 90°: ([+-]?[0-9.]+)', out)
    if m: nums.append(num('d90', 'E(90°) − E(0°) на оболочке τ⁻², β = 1', float(m.group(2)) - float(m.group(1)), -0.0037, 0.0003, fmt='{:+.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='transport2d_31', block='Трек 3+1: перенос', title='Перенос по событиям в модели 2 + 6: состояния у нуля — локальные «карманы» событий-точек (участвуют ~10 событий, вес 0.84), не частица',
    what='Две толстые оси (ряды цепочек Фибоначчи), спинор 8 ⊗ C², толстые Γ₇σ₁, Γ₇σ₂; только семейства; N(E), участие, состав.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §249', cost='~4 мин (XM2 = 16; после transport_31)')
def exp_transport2d_31(p, region=None):
    import re
    out = _run_script(_S('transport2d_31.py'), {'XM2': '16'}); nums = []
    m = re.search(r'мир     1 меток: вес ([0-9.]+)', out)
    if m: nums.append(num('wpt', 'вес событий-точек в низших модах 2 + 6', float(m.group(1)), 0.842, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='stops_31', block='Трек 3+1: перенос', title='Масса бегущей ветви от остановок слоя (цепочка 1 + 6): первый порядок 1 : 0.30 : 0.10 : 0.04, БдГ 1 : 0.50 : 0.09 — лестница ×3 на слой; лестница полюсов §230 — только центрального мира',
    what='Спаривание канала U с профилем (r_k² − |y′|²)₊ на семействах событий цепочки; первый порядок внутри ветви и БдГ с подгонкой E² = m² + v²k² по спектральной функции.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §250', cost='~21 мин')
def exp_stops_31(p, region=None):
    import re
    out = _run_script(_S('stops_31.py'), {}); nums = []
    m = re.search(r'лестница первого порядка \(слой 0 = 1\): [0-9.e+-]+ : ([0-9.e+-]+) : ([0-9.e+-]+)', out)
    if m: nums.append(num('r1', 'масса ветви: слой 1 к слою 0 (первый порядок)', float(m.group(1)), 0.304, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='famrank_31', block='Трек 3+1: перенос', title='Лестница вложенности: конденсат только в большом мире — ранг 1 (два поколения без массы); конденсат ∝ |y′|^{2p} — массы ≈ τ^{−2p} на поколение с малым смешиванием',
    what='Матрица масс в базисе семейств миров 5917, 245, 13 для профилей конденсата (ровный, режим на пороге, вне слоя 1, |y′|², |y′|⁴, профиль остановок); сингулярные числа и состав.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §251', cost='~1 мин (после gap2_31 и transport_31)')
def exp_famrank_31(p, region=None):
    import re
    out = _run_script(_S('famrank_31.py'), {}); nums = []
    m = re.search(r'Хиггс ∝ \|y′\|⁴ +массы \(кратность\): [0-9.e+-]+ \(8\) ([0-9.e+-]+) \(8\) ([0-9.e+-]+)', out)
    if m: nums.append(num('p2', 'масса второго поколения при f ∝ |y′|⁴', float(m.group(1)), 0.1220, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='selfsim_31', block='Трек 3+1: перенос', title='Конденсат с обода окна: отклик моря избирателен по типу меток (скачки на 2–4 порядка), степени нет; массы поколений в канале 10 — 1 : 0.02–0.03 : 0.005–0.013 (шаг 3 → 2 как в опыте, 2 → 1 мал)',
    what='Наведённая пара от источника на ободе |y′|² = 3 через χ̂ (gap2_31) с усилением (1 − gχ̂)⁻¹; профиль по оболочкам; матрица масс в базисе семейств трёх миров.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §252', cost='~1 мин (после gap2_31 и transport_31)')
def exp_selfsim_31(p, region=None):
    import re
    out = _run_script(_S('selfsim_31.py'), {}); nums = []
    m = re.search(r'канал 10:.*?g = 0\.0 порога.*?массы поколений 1 : ([0-9.e+-]+) : ([0-9.e+-]+)', out, re.S)
    if m: nums.append(num('m2', 'масса второго поколения (канал 10, первый порядок)', float(m.group(1)), 0.0322, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='stitch_31', block='Трек 3+1: перенос', title='Сшивка: конденсат больших событий доходит до малых миров по толстым нитям ровно (10–30 %), лестницы нет; мир 245 освещён слабее всех (0.11–0.13)',
    what='Цепочка 1 + 6, Намбу; конденсат только на событиях с большим миром; аномальная функция на семействах событий по мирам.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §253', cost='~18 мин')
def exp_stitch_31(p, region=None):
    import re
    out = _run_script(_S('stitch_31.py'), {}); nums = []
    m = re.search(r'поколения \(5917 : 245 : 13 : точка\) = 1 : ([0-9.e+-]+) : ([0-9.e+-]+)', out)
    if m: nums.append(num('f245', 'наведённая пара на мире 245 (к 5917), источник ≥ 2297, ровный', float(m.group(1)), 0.125, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='stops10_31', block='Трек 3+1: перенос', title='Остановки в полном окне (самоподобие всей решётки): масса бегущей ветви 1 : 1.0·10⁻² : 5.7·10⁻⁵ : 3·10⁻⁶ против 1 : 0.30 : 0.10 у тонкого правила',
    what='Цепочка 1 + 6; профиль остановок события (r_k² − x′² − |y′|²)₊; первый порядок спаривания внутри ветви; счёт веса остановок.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §254', cost='~2 мин')
def exp_stops10_31(p, region=None):
    import re
    out = _run_script(_S('stops10_31.py'), {}); nums = []
    m = re.search(r'лестница, полное окно: [0-9.e+-]+ : ([0-9.e+-]+) : ([0-9.e+-]+)', out)
    if m:
        nums.append(num('r1', 'ветвь, слой 1 к слою 0 (полное окно)', float(m.group(1)), 1.00e-2, 3e-4, fmt='{:.2e}'))
        nums.append(num('r2', 'ветвь, слой 2 к слою 0 (полное окно)', float(m.group(2)), 5.54e-5, 3e-6, fmt='{:.2e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='stops2d_31', block='Трек 3+1: перенос', title='Полное окно на бегущей ветви 2 + 6: 1 : 3.4·10⁻³ : 1.5·10⁻⁵ : 8·10⁻⁷ — лестница круче с числом толстых измерений и идёт за счётом веса остановок',
    what='Модель 2 + 6, спаривание U ⊗ σ₂; ветвь по плоским волнам вдоль оси 1; первый порядок остановок (r_k² − |x′|² − |y′|²)₊.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §255', cost='~7 мин (XM2 = 17)')
def exp_stops2d_31(p, region=None):
    import re
    out = _run_script(_S('stops2d_31.py'), {'XM2': '17'}); nums = []
    m = re.search(r'лестница ветви 2 \+ 6: [0-9.e+-]+ : ([0-9.e+-]+)', out)
    if m: nums.append(num('r1', 'ветвь 2 + 6, слой 1 к слою 0', float(m.group(1)), 3.36e-3, 2e-4, fmt='{:.2e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ladder4_31', block='Трек 3+1: перенос', title='Лестница поколений в 4 + 6 (оценка через блоки семейств, сверена с ветвью 1 + 6 и 2 + 6): 1 : 1.2·10⁻³ : 4.7·10⁻⁶ (×816, ×262) — первая ступень круче опыта; сорта через части 10 и 15 по шагам не расходятся',
    what='Средняя по тени (D-шар) сила остановок слоя на семействе события; правило Джонстона и вес по глубине; сорта — конденсат 10 + x·e^{iφ}·15 с профилями режимов на пороге.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §257', cost='~10 мин (после transport_31 и gap2_31)')
def exp_ladder4_31(p, region=None):
    import re
    out = _run_script(_S('ladder4_31.py'), {}); nums = []
    m = re.search(r'D = 4: единичный вес [0-9.e+-]+ : ([0-9.e+-]+) : ([0-9.e+-]+)', out)
    if m: nums.append(num('r1', '4 + 6, второе поколение к третьему (Джонстон)', float(m.group(1)), 1.2e-3, 1e-4, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='shift_31', block='Трек 3+1: перенос', title='Верх/низ через толстую тень: ориентация в круглом окне сорта не разводит; сдвиг окон остановок смягчает первую ступень (δ = R → ×17, 0.8 R → ×36), вторая остаётся ×50–77',
    what='Счёт остановок 4 + 6 (правило Джонстона): объёмы пересечения 4-шаров окна остановок (сдвинутого) и окна мира по меткам.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §258', cost='~1 мин')
def exp_shift_31(p, region=None):
    import re
    out = _run_script(_S('shift_31.py'), {}); nums = []
    m = re.search(r'образ при инфляции δ = 1\.0 R: 1 : ([0-9.e+-]+)', out)
    if m: nums.append(num('r1', 'второе к третьему при сдвиге δ = R', float(m.group(1)), 6.02e-2, 1e-3, fmt='{:.2e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='shiftE_31', block='Трек 3+1: перенос', title='Тянет ли море окно зацепления в сторону: нет — выигрыш спаривания максимален при δ = 0 в каналах 10 и 15 (сдвиг 0.25 R теряет 60 %)',
    what='Цепочка 1 + 6, Намбу, спаривание с профилем окна, сдвинутого в толстой тени; энергия моря по сдвигу.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §259', cost='~40 мин')
def exp_shiftE_31(p, region=None):
    import re
    out = _run_script(_S('shiftE_31.py'), {}); nums = []
    m = re.search(r'канал 10, δ = 0\.25 R: выигрыш моря ([+-]?[0-9.]+)', out)
    if m: nums.append(num('e25', 'выигрыш моря при δ = 0.25 R (канал 10)', float(m.group(1)), -1.34402, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='qwalk_31', block='Трек 3+1: перенос', title='Масса = как часто цепочка поворачивает: прогулка уголками 1+1 — m = θ·p, вложенные окна ×τ ровно, E² = m² + v²k² с v = свет, тяжелее — медленнее; случайные места поворотов портят массу',
    what='Квантовая прогулка (шахматная доска Фейнмана) на кольце 1000 событий; повороты только на событиях с {jτ} < p или на случайных; щель квазиэнергий и закон дисперсии по плоским волнам.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §260', cost='~4 мин')
def exp_qwalk_31(p, region=None):
    import re
    out = _run_script(_S('qwalk_31.py'), {}); nums = []
    m = re.search(r'отношения ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('rat', 'отношение масс соседних окон', float(m.group(1)), 1.617, 0.005, fmt='{:.3f}'))
    m = re.search(r'p = 0\.5: m = [0-9.]+ \(θp = [0-9.]+\), v = ([0-9.]+)', out)
    if m: nums.append(num('v', 'скорость ветви при редких поворотах (свет = 1)', float(m.group(1)), 1.007, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='stop31_31', block='Трек 3+1: перенос', title='Остановки только на глубоких событиях в скалярной машине 3+1: доли вложенных кристаллов ≈ τ^{−4k} (0.157 / 0.025 / 0.0023), но частоту покоя машина не читает (разгон)',
    what='Джонстон: связи + остановки на цилиндре 6909 событий; глубокие — вложенный кристалл того же закона.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §261', cost='~1 мин')
def exp_stop31_31(p, region=None):
    import re
    out = _run_script(_S('stop31_31.py'), {}); nums = []
    m = re.search(r'доли 1\.0000 ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('f1', 'доля глубоких событий слоя 1 (4D-тень)', float(m.group(1)), 0.1566, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='dirac3_31', block='Трек 3+1: перенос', title='Дирак первого порядка на срезе кристалла 3+1 с массой только на глубоких событиях: щель ≈ κ·доля в пределах ×2, лестница за долями (τ^{−3} в 3D-тени)',
    what='Срез t = 0, нити по осям, синк-производная; H = Σ α_i ⊗ iD_i + β·κ·[глубокое]; щель у нуля по слоям и для случайных мест.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §261', cost='~4 мин (BOX = 5)')
def exp_dirac3_31(p, region=None):
    import re
    out = _run_script(_S('dirac3_31.py'), {'BOX': '5'}); nums = []
    m = re.search(r'слоя 1 \(доля [0-9.]+\): щель ([0-9.]+)', out)
    if m: nums.append(num('g1', 'щель при массе на глубоких слоя 1 (куб ±5)', float(m.group(1)), 0.1029, 0.003, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='dirac3c_31', block='Трек 3+1: перенос', title='Дирак первого порядка на большом срезе кристалла 3+1 (32 477 событий, Ланцош): масса ветви = κ × доля глубоких событий (0.061 против 0.067, 0.020 против 0.016), скорость — свет',
    what='Спектральная функция плоской волны цепной дробью Ланцоша; маски массы — везде, глубокие слоёв 1 и 2, случайные; масса из сдвига пика при k = 0.209.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §263', cost='~22 мин')
def exp_dirac3c_31(p, region=None):
    import re
    out = _run_script(_S('dirac3c_31.py'), {'BOX': '15'}); nums = []
    m = re.search(r'масса везде κ = 0\.3 +пики E\(k\): 0\.209→([0-9.]+)', out)
    if m: nums.append(num('e1', 'пик ветви при k = 0.209 с массой везде', float(m.group(1)), 0.362, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='sortangle_31', block='Трек 3+1: перенос', title='Сорта и угол в картине поворотов: угол — общий множитель (лестница ×τ при любом θ); правило «где поворачивать» слепо к сорту (веса лептона и кварка равны до 3·10⁻¹⁵); сорт не угол — нужна вторая, заряженная часть поворота',
    what='Прогулка уголками при θ от 0.05 до π/2 на вложенных окнах; веса состояний семейств с определённым B − L по оболочкам 18 миров; сверка с отношениями масс сортов по поколениям; масштаб в степенях τ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §264', cost='~7 мин')
def exp_sortangle_31(p, region=None):
    import re
    out = _run_script(_S('sortangle_31.py'), {}); nums = []
    m = re.search(r'по всем мирам: наибольшая разница весов лептон − кварк на оболочке ([0-9.e+-]+)', out)
    if m: nums.append(num('e1', 'наибольшая разница весов лептон − кварк по оболочкам', float(m.group(1)), 0.0, 1e-12, fmt='{:.1e}'))
    m = re.search(r'\n   0\.300  \|   ([0-9.]+)', out)
    if m: nums.append(num('e2', 'm/(θp) при θ = 0.3, окно p = 0.5', float(m.group(1)), 0.969, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='wind_31', block='Трек 3+1: перенос', title='Заряженная часть поворота из готового заряда: поворот, несущий фазу обхода окна, на массе ровно ноль (правило отбора поворотов на 90°); сорт различает только поворот, чувствующий заряд частицы (клебш −3 = отношение B − L); обод и чередование знака ✗',
    what='Блоки поворота с профилями z₁, z̄₁, z₁², z₁z₂z₃, z₁z̄₂, |y′|² на семействах 18 миров в базисе B − L; лестница 4 + 6; гиперзаряд правого партнёра против отношений масс.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §265', cost='~10 с')
def exp_wind_31(p, region=None):
    import re
    out = _run_script(_S('wind_31.py'), {}); nums = []
    m = re.search(r'\|y′\|² \(простой, к ободу\) +лептон: 1\.00e\+00 : ([0-9.e+-]+)', out)
    if m: nums.append(num('e1', 'поворот к ободу: вторая ступень лестницы (лептон)', float(m.group(1)), 9.52e-4, 2e-5, fmt='{:.2e}'))
    nums.append(num('e2', 'заряженных поворотов с нулём (правило отбора)', float(out.count('ноль (правило отбора)')), 12.0, 0.0, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='carry_31', block='Трек 3+1: перенос', title='Ц7: что переносит частица — ветви 1 + 6 и 2 + 6 читают «своё семейство» (до ×1.5); общее состояние большого мира дало бы в 4 + 6 первую ступень ×146, но ветвь 2 + 6 его исключает',
    what='Оценки первого порядка: своё семейство на событии; общее состояние мира 5917 / 245 / 13, перенесённое проекцией; то же без потерь. Сверка с ветвями (D = 1, 2; правило Джонстона и вес по глубине).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §267', cost='~10 с')
def exp_carry_31(p, region=None):
    import re
    out = _run_script(_S('carry_31.py'), {}); nums = []
    m = re.findall(r'E2 мира 5917 \(проекция\) +1\.0e\+00 : ([0-9.e+-]+)', out)
    if len(m) >= 5: nums.append(num('e1', 'D = 4, Джонстон: первая ступень при переносе состояния мира 5917', float(m[4]), 6.8e-3, 2e-4, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='flux_31', block='Трек 3+1: перенос', title='Поток в петле поворота: масса = θ·p·|⟨e^{iα}⟩| (прогулка, 2–3 %); плавный поток по окну меняет ступени < 3 %, быстрый — хаотично; сорта по зарядам не разводит',
    what='Прогулка уголками с фазой поворота; 4 + 6 первого порядка с фазой e^{iqΦ}, Φ = c·(|x′|² + |y′|²)/R²; одно c на все сорта при гиперзаряде и B − L.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §268', cost='~1 мин')
def exp_flux_31(p, region=None):
    import re
    out = _run_script(_S('flux_31.py'), {}); nums = []
    m = re.search(r'c = 2\.0: масса ([0-9.]+)', out)
    if m: nums.append(num('e1', 'масса прогулки при фазе c = 2', float(m.group(1)), 0.0737, 0.0005, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='classes_31', block='Трек 3+1: перенос', title='Классы событий по модулю 2 (F₄ = {0, 1, τ, τ²}): инфляция крутит ненулевые классы с периодом 3 (видно по глубинам: τ → τ² → 1), но доли классов почти равны (±20 %) — сорта счётом классов не разводятся',
    what='Пары (толстое событие Z[τ]⁴, тонкая метка) по глубинам 0–3 и классу суммы координат по модулю 2; правило Джонстона и вес семейства; отдельно — только класс метки.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §269', cost='~5 с')
def exp_classes_31(p, region=None):
    import re
    out = _run_script(_S('classes_31.py'), {}); nums = []
    m = re.search(r'толстые события: \d+ \(по оси \d+ чисел, \|x\| ≤ 12\); доли классов: 0 ([0-9.]+)', out)
    if m: nums.append(num('e1', 'доля класса 0 у толстых событий', float(m.group(1)), 0.2496, 0.002, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='order10', block='Трек 3+1: перенос', title='Полный мир 10D — та же формула ядра на 10 осях; оператор на нитях (lab.core.order_op): у тонких миров 8 нулей 4 + 4, на толстом срезе масса = κ·доля (как §261)',
    what='core.crystal([t, x, y, z] + [(−r, r)]·6, r): миры событий куба ±1 (1, 13, 85, 1337, 5917 меток); core.order_op по тонким осям на мирах 13 и 85; по толстым осям среза ±4 с поворотами на глубоких.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §270', cost='~20 с')
def exp_order10(p, region=None):
    import scipy.linalg as la
    from .core import crystal, TAU
    from .lab.core import order_op, gammas
    from . import worlds as Wd
    R0 = 1.765425171963308; nums = []
    X = crystal([(-1e-6, 1e-6)] + [(-1.0, 1.0)] * 3 + [(-R0, R0)] * 6, R0)
    u, inv, cnt = np.unique(np.round(X[:, :4], 6), axis=0, return_inverse=True, return_counts=True)
    nums.append(num('e1', 'тонкий мир события в начале (меток)', float(cnt.max()), 5917, 0, fmt='{:.0f}'))
    for m, nm in ((13, 'e2'), (85, 'e3')):
        Y = X[inv == np.where(cnt == m)[0][0]]; ev, V = la.eigh(order_op(Y, list(range(4, 10))).toarray()); z = np.abs(ev) < 1e-8
        ch = la.eigvalsh(V[:, z].conj().T @ np.kron(np.eye(len(Y)), gammas(7)[-1]) @ V[:, z])
        nums.append(num(nm, 'мир %d меток: нулей (киральность %d + %d)' % (m, (ch > 0).sum(), (ch < 0).sum()), float(z.sum()), 8, 0, fmt='{:.0f}'))
    r = Wd.r_for_density31(1.0); box = [(-1e-6, 1e-6)] + [(-4.0, 4.0)] * 3; X = crystal(box, r); key = {tuple(np.round(q, 6)): i for i, q in enumerate(X)}
    mk = np.zeros(len(X)); mk[[key[tuple(np.round(q, 6))] for q in crystal(box, r / TAU)]] = 1
    g = np.abs(la.eigvalsh(order_op(X, [1, 2, 3], 0.3 * mk).toarray())).min()
    nums.append(num('e4', 'срез ±4, повороты на глубоких слоя 1: щель/κ (доля %.3f)' % mk.mean(), g / 0.3, 0.1106, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['ядро: crystal (мир); lab.core.order_op — выведенное из кристалла; без сценариев и кэшей']}

@experiment(id='pairs31', block='Трек 3+1: перенос', title='Мир кристалла рождает пары: срез 3+1 из ядра, вакуум — заполненное море, импульс поля — после выключения остаются частицы и античастицы поровну; ниже порога — почти ничего',
    what='lab.world.crystal_pairs: куб ±4 (491 событие), оператор на нитях с массой κ = 0.3, импульс поля E вдоль x (включение 8, держание, выключение 8; всего 40), точная эволюция; число частиц и дырок по морю без поля.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §271', cost='~9 мин')
def exp_pairs31(p, region=None):
    from .lab import world as LW
    from . import show3d as V
    nums = []; vols = []
    for E_, nm, ref, tol in ((0.03, 'e1', 0.0010, 0.0002), (0.2, 'e2', 0.887, 0.01)):
        r = LW.crystal_pairs(A=4.0, E=E_, T=40, ramp=8, frames=11, ngrid=24); s = r['series']
        nums.append(num(nm, 'пар после импульса поля E = %g (перепад %.2f при 2m = 0.6)' % (E_, 8 * E_), s['частиц над морем'][-1], ref, tol, fmt='{:.4f}'))
        if E_ == 0.2:
            g = r['grids']; lab = ['t = %.0f, поле %.2f, пар %.2f' % (t, f_, n_) for t, f_, n_ in zip(r['t'], s['поле'], s['частиц над морем'])]
            vols.append(V.volume('частицы (рождённые из моря)', g['part'], lab, g['step'], [], 'События среза, где занято состояние выше моря; поле вдоль x — частицы уходят к низкому потенциалу.', nmax=24, gamma=0.6))
            vols.append(V.volume('античастицы (дырки в море)', g['hole'], lab, g['step'], [], 'События, где в море пустое место; уходят в другую сторону.', nmax=24, gamma=0.6))
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': ['частиц и античастиц поровну (заряд сохраняется)']}

@experiment(id='sepladder_31', block='Трек 3+1: перенос', title='[история, ↺ §276] Раздельное правило глубины, оценка первого порядка «своё семейство на каждом событии»: 4 + 6 ×68, ×136 (10D-шар ×816, ×262); точный счёт на периодическом куске — perstops_31 (×13, ×82)',
    what='Оценка первого порядка (своё семейство, единичный вес) для D = 1…4 по двум правилам; множители сортов к раздельной лестнице. Ветви: stops10_31 и stops2d_31 с PROF=sep.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §272', cost='~3 мин')
def exp_sepladder_31(p, region=None):
    import re
    out = _run_script(_S('sepladder_31.py'), {}); nums = []
    m = re.search(r'4 \+ 6, раздельно: ×([0-9]+), ×([0-9]+)', out)
    if m: nums += [num('e1', '4 + 6, раздельно: первая ступень (опыт в среднем ×47)', float(m.group(1)), 68, 1, fmt='{:.0f}'), num('e2', '4 + 6, раздельно: вторая ступень (опыт ×134)', float(m.group(2)), 136, 1, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['счёт другой сессии (stops10sep_31) — проверен здесь']}

@experiment(id='stops3d_31', block='Трек 3+1: перенос', title='Ветвь 3 + 6 (646 событий, 10 336 состояний): раздельное правило ×301, ×156, 10D-шар ×2850, ×72 — раздельное мягче шара в ~10 раз на первой ступени, как при D = 1, 2; абсолют ветви в малом кубе плавает ×2–8',
    what='Перенос по событиям куба [0, 6.5]³ (семейства, спинор 16 = 8 ⊗ C², толстые Γ₇σ₁₋₃), ветвь — моды малых |E| с весом плоских волн; масса слоя — первый порядок спаривания C = U ⊗ σ₂.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §275', cost='~8 мин, память ~5 ГБ (не запускать параллельно с другими)')
def exp_stops3d_31(p, region=None):
    import re
    out = _run_script(_S('stops3d_31.py'), {'XM3': '6.5'}); nums = []
    m = re.search(r'ветвь 3 \+ 6, раздельно: .*?\(шаги ×([0-9]+), ×([0-9]+)', out)
    if m: nums += [num('e1', 'ветвь 3 + 6, раздельно: первая ступень', float(m.group(1)), 301, 5, fmt='{:.0f}'), num('e2', 'ветвь 3 + 6, раздельно: вторая ступень', float(m.group(2)), 156, 3, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['малый куб: абсолют ветви плавает с размером (в 2 + 6 — ×2–3)']}

@experiment(id='perstops_31', block='Трек 3+1: перенос', title='Лестница на периодическом куске D + 6 (точное состояние k = 0): при D = 4 раздельное правило ×13, ×82 (как лептоны ×17), общее окно ×102, ×263 (как верхние ×135); оценка §272 завышала раздельное',
    what='Перенос по событиям периодического аппроксиманта (семейства, спинор 8 ⊗ 2^⌊D/2⌋), нули оператора — точный мультиплет k = 0; масса слоя — первый порядок спаривания на них. Здесь — D = 2, аппроксимант 8/5 (1 мин).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §276', cost='~1 мин (D = 4, 3/2 — 14 мин; D = 4, 5/3 с FP32=1 — 1 ч 43 мин, ~3 ГБ)')
def exp_perstops_31(p, region=None):
    import re
    out = _run_script(_S('perstops_31.py'), {'DTH': '2', 'PQ': '8/5', 'NB': '16', 'NEIG': '32'}); nums = []
    m = re.search(r'раздельно: .*?\(шаги ×([0-9]+), ×([0-9]+)', out)
    if m: nums += [num('e1', 'D = 2, 8/5, раздельно: первая ступень', float(m.group(1)), 10, 1, fmt='{:.0f}'), num('e2', 'D = 2, 8/5, раздельно: вторая ступень', float(m.group(2)), 58, 2, fmt='{:.0f}')]
    m = re.search(r'шар +: .*?\(шаги ×([0-9]+), ×([0-9]+)', out)
    if m: nums.append(num('e3', 'D = 2, 8/5, шар: первая ступень', float(m.group(1)), 42, 2, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['нулей ровно 8·2^⌊D/2⌋ — мультиплет k = 0 точный, края нет']}

@experiment(id='induced_31', block='Трек 3+1: перенос', title='Наведённая связь по тонким мирам («у мира своя башня», счёт Сахарова): λ = 0.042 у всего мира → 0.72 у мира 245 → 8.3 у мира 13 → 94 у точки; порог 3.5 перейдён только у миров ≤ 13 меток',
    what='Спектры тонкого оператора порядка вложенных миров (5917 — из ad_tower, остальные плотно); S(μ) = Σ ln(Λ/max(|λ|, μ)); λ_k = 0.042·S₀/S_k при μ = 0.5.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §280', cost='~25 мин')
def exp_induced_31(p, region=None):
    import re
    out = _run_script(_S('induced_31.py'), {}); nums = []
    for m_, ref, nm in ((245, 0.721, 'e1'), (13, 8.25, 'e2')):
        m = re.search(r'\n +%d \|.*?\| ([0-9.]+) \| (?:✓|×)' % m_, out)
        if m: nums.append(num(nm, 'наведённая λ у мира %d меток (порог 3.5)' % m_, float(m.group(1)), ref, 0.01 * ref, fmt='{:.3g}'))
    return {'numbers': nums, 'series': [], 'notes': ['оговорка: на крупном масштабе гасят все тяжёлые моды, а не только свои — «своя башня» требует обоснования']}

@experiment(id='local_31', block='Трек 3+1: перенос', title='Локальная связь: у события свой тонкий мир ⇒ сгущение растёт с глубиной (слой 0 — 0.5 % событий, слой 1 — 33 %, слой 2 — все); раздельно — сгущается только мир 13; лестница из числа мест ×3.4, ×6 — мягко',
    what='Толстые тени равномерны в 4-шаре; мир события — метки с |y′|² < r_k² − |x′|² (шар) или < r_k² (раздельно); связь мира — таблица §280, порог 3.5.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §281', cost='~10 с')
def exp_local_31(p, region=None):
    import re
    out = _run_script(_S('local_31.py'), {}); nums = []
    for k, ref in ((0, 0.005), (1, 0.331)):
        m = re.search(r'\n%d \| [0-9.]+ \| [0-9.]+ \| ([0-9.]+) \|' % k, out)
        if m: nums.append(num('f%d' % k, 'доля событий слоя %d со сгущением (шар)' % k, float(m.group(1)), ref, 0.01, fmt='{:.3f}'))
    m = re.search(r'0/1 = ([0-9.]+), 1/2 = ([0-9.]+)', out)
    if m: nums.append(num('lad', 'лестница из числа мест сгущения, ступень 1/2 (нужно ×80–200)', float(m.group(2)), 6.0, 0.1, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['связь мира — оценка «своя башня» (§280); толстые тени — равномерно в окне']}

@experiment(id='turncount_31', block='Трек 3+1: перенос', title='Угол поворота счётом: у каждого события одна и та же лестница связей — копии золотым бустом (шаг быстроты 0.531, длины² τ и 2τ), вправо = влево; «поворот : прямо» = 1 : 1 ⇒ малого числа счёт продолжений не даёт',
    what='Кристалл 1+1 (ядро), связи события = ближайшие события будущего; быстрота η = atanh(Δx/Δt), собственная длина² Δt² − Δx²; куски T = 12, 24, 48.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §282', cost='~20 с')
def exp_turncount_31(p, region=None):
    import re
    out = _run_script(_S('turncount_31.py'), {}); nums = []
    m = re.search(r'T = 48 \(событий \d+\): связей у события \[(\d+)', out)
    if m: nums.append(num('nl', 'связей у события при T = 48 (растёт на пару с каждым шагом буста)', float(m.group(1)), 17, 0.5, fmt='{:.0f}'))
    m = re.search(r'шаг по быстроте = ([0-9.]+)', out)
    if m: nums.append(num('eta', 'шаг лестницы связей по быстроте', float(m.group(1)), 0.5306, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['вес ½ на связь — канон 02; поворот = смена быстроты между связями']}

@experiment(id='copies_31', block='Трек 3+1: перенос', title='Копии мира ×τⁿ: толстые одинаковы на всех глубинах (шаг быстроты 0.5306, длины² τ и 2τ ×τ²ⁿ, 9 связей), тонкие кончаются (5917 → 245 → 13 → 1 без нити) ⇒ толстую глубину масштаба ничто местное не выбирает',
    what='Кристалл 1+1 с окном r/τⁿ (n = 0…3): связи внутри копии; тонкие метки в окне r/τⁿ и наличие нити вдоль оси.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §284', cost='~10 с')
def exp_copies_31(p, region=None):
    import re
    out = _run_script(_S('copies_31.py'), {}); nums = []
    m = re.search(r'\n  3 \| [0-9.]+ \| ([0-9.]+) \|', out)
    if m: nums.append(num('eta3', 'шаг быстроты связей у копии ×τ³', float(m.group(1)), 0.5306, 0.001, fmt='{:.4f}'))
    m = re.search(r'\n  2 \| 13 \| (\d+)', out)
    if m: nums.append(num('th2', 'меток с нитью на тонкой глубине 2', float(m.group(1)), 13, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='target_31', block='Трек 3+1: перенос', title='Обратная задача (подгонка): нужные глубины n = log_τ(M_зерна/m) — t на копии ×τ⁷⁷; низ и лептоны на ~4–5 шагов глубже верха (≈ толстый уровень τ⁴); ступень поколения ~9.3; остаток по сортам ±3 шага',
    what='Бегущие массы при M_Z, зерно 5.5 ℓ_P; разложение n = сорт + поколение + остаток; сравнение ступеней с правилами глубины §276.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §285', cost='~1 с')
def exp_target_31(p, region=None):
    import re
    out = _run_script(_S('target_31.py'), {}); nums = []
    m = re.search(r'верх +[0-9.]+ +[0-9.]+ +([0-9.]+)', out)
    if m: nums.append(num('nt', 'нужная глубина t, шагов τ от зерна', float(m.group(1)), 77.09, 0.01, fmt='{:.2f}'))
    m = re.search(r'ск\. остаток ([0-9.]+)', out)
    if m: nums.append(num('res', 'неразделимый остаток (сорт × поколение), шагов τ', float(m.group(1)), 1.86, 0.01, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['это подгонка-мишень, не вывод']}

@experiment(id='bitsea_31', block='Трек 3+1: перенос', title='Ц8: море с парой ν^cν^c различает верх и низ — жёсткость верхнего канала бидублета (тот, что задевает ν^c) больше: ×1.15 на импульсах кристалла, растёт как (тонкие/толстые)²; без тонких импульсов — 1',
    what='Спинор 32 из 5 битов, h = Σ Γ_a p_a, Намбу Δ = M ⊗ ε; M_R = |00000⟩⟨00000|, бидублет C·b, C·b†; E = −¼Σ|E_BdG|.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §286', cost='~6 мин')
def exp_bitsea_31(p, region=None):
    import re
    out = _run_script(_S('bitsea_31.py'), {'NP': '1000', 'NPC': '4000'}); nums = []
    m = re.search(r'R = 1e\+04·Λ: жёсткость верх/низ — бит 4 ([0-9.]+)', out)
    if m: nums.append(num('ud', 'жёсткость верх/низ, импульсы из кристалла, ν^cν^c тяжёлая', float(m.group(1)), 1.145, 0.03, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['скан по доле тонких импульсов — bitsea_scan_31 (work/bitsea_scan.log)']}

@experiment(id='mix15_31', block='Трек 3+1: перенос', title='Ц8 / Т2: пара ν^cν^c наводит смешивание частей 10 и 15 бидублета (клебш −3) — с разным знаком в верхнем и нижнем канале (±0.15 при R = 30); без пары — 0',
    what='Часть 15 в 126: C·b·K, K = Σ σ_iσ_j по тонким битам (лептоны 3, кварки −1), нормирована как часть 10; перекрёстный член энергии моря.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §286', cost='~5 мин')
def exp_mix15_31(p, region=None):
    import re
    out = _run_script(_S('mix15_31.py'), {}); nums = []
    f = re.findall(r'R = +30: .*?доля от √\(E10·E15\): ([+-][0-9.]+)', out)
    if len(f) == 2:
        nums.append(num('up', 'смешивание 10·15 в верхнем канале (R = 30)', float(f[0]), 0.138, 0.02, fmt='{:+.3f}'))
        nums.append(num('dn', 'смешивание 10·15 в нижнем канале (R = 30)', float(f[1]), -0.146, 0.02, fmt='{:+.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='bitworld_31', block='Трек 3+1: перенос', title='Несимметрия верх/низ по поколениям: тонкие импульсы — спектр мира поколения (5917, 245, 13), толстые — до общей обрезки: ×1.14, ×1.10, ×1.04 — порядок как в опыте (t/b > c/s > u/d), величина мала',
    what='Как bitsea_31; тонкие |p| — спектр оператора порядка мира поколения, направление случайное; пара ν^cν^c тяжёлая.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §287', cost='~4 мин')
def exp_bitworld_31(p, region=None):
    import re
    out = _run_script(_S('bitworld_31.py'), {}); nums = []
    for m_, ref in ((5917, 1.139), (13, 1.036)):
        m = re.search(r'мир +%d меток.*?верх/низ = ([0-9.]+)' % m_, out)
        if m: nums.append(num('w%d' % m_, 'жёсткость верх/низ в мире %d меток' % m_, float(m.group(1)), ref, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['толстая обрезка — общая (Λ всего мира); со своей у поколения — ☐']}

@experiment(id='screen31', block='Трек 3+1: перенос', title='Мир goldlab: поле самих частиц при сильной связи — экранировка растёт с α (разнесённость зарядов −19 → −9.8 → −6.0 → −3.3 при α = 0, 0.3, 1, 3), энергия сохраняется',
    what='lab.world.crystal_pairs: куб ±3, импульс E = 0.2; поле α/√(r² + a²) (заряд размазан по ячейке), самосогласованный шаг h ≤ 0.5/α.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §289', cost='~7 мин')
def exp_screen31(p, region=None):
    from .lab import world as LW
    nums = []; ser = []
    for al, ref in ((0.0, -19.3), (0.3, -9.8), (1.0, -6.0), (3.0, -3.3)):
        r = LW.crystal_pairs(A=3.0, E=0.2, T=40, ramp=8, frames=21, alpha=al); s = r['series']; dip = s['разнесённость зарядов']
        nums.append(num('a%g' % al, 'разнесённость зарядов на держании поля, α = %g' % al, sum(dip[6:15]) / 9, ref, 0.15 * abs(ref) + 0.1, fmt='{:.1f}'))
        ser.append({'name': 'α = %g' % al, 'x': list(r['t']), 'y': list(dip)})
    return {'numbers': nums, 'series': [{'title': 'Разнесённость зарядов (дипольный момент) против времени', 'xlabel': 'время', 'lines': ser}], 'notes': ['чем сильнее связь, тем сильнее море гасит внешнее поле; при α ≳ 1 нужен самосогласованный шаг (явный раскачивался, §289)']}

@experiment(id='light31', block='Трек 3+1: перенос', title='Мир goldlab: свет — поперечное поле как фазы на нитях (e^{i∫A} вдоль нити), волна того же оператора, ток из состояния; полная энергия вещество + кулон + свет сохраняется, рождённые пары излучают',
    what='lab.world.crystal_pairs(light=True): куб ±2.5, α = 0.3, импульс E = 0.1 (включение 3, держание, выключение 3, всего 30); A — только поперечные моды L = Σ D_aᵀD_a; шаг самосогласованный.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §290', cost='~30 с')
def exp_light31(p, region=None):
    from .lab import world as LW
    r = LW.crystal_pairs(A=2.5, E=0.1, T=30, ramp=3, frames=16, alpha=0.3, light=True); s = r['series']; et = s['полная энергия']
    hold = et[2:13]; drift = max(hold) - min(hold)
    nums = [num('drift', 'дрейф полной энергии на держании поля (вещество + кулон + свет)', drift, 0.0, 1e-3, fmt='{:.1e}'),
            num('lgt', 'энергия света на держании (излучение пар и поляризации)', sum(s['энергия света'][3:13]) / 10, 0.0193, 0.003, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [{'title': 'Энергия света и пары', 'xlabel': 'время', 'lines': [{'name': 'энергия света ×10', 'x': list(r['t']), 'y': [10 * x for x in s['энергия света']]}, {'name': 'пар над морем', 'x': list(r['t']), 'y': list(s['частиц над морем'])}]}],
            'notes': ['фаза перескока — интеграл A вдоль нити: с (A_i + A_j)/2·Δx вакуум отдавал энергию свету (раскачка), §290']}

@experiment(id='unified_31', block='Трек 3+1: перенос', title='Проверка «масса = зерно · e^{−1/(gχ)}» (χ — жёсткость моря по мирам поколений и каналам): масштаб e^{−37} ✓, верх/низ — верный знак, но t/b ×174 против ×41; поколения — в обратную сторону ✗ ⇒ поколения — геометрия копий, не динамика моря',
    what='χ из прибора bitworld_31 (миры 5917, 245, 13; каналы верх/низ; пара ν^cν^c тяжёлая); g — по t (зерно 5.5 ℓ_P).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §294', cost='~5 мин')
def exp_unified_31(p, region=None):
    import re
    out = _run_script(_S('unified_31.py'), {}); nums = []
    m = re.search(r'низ  мир  5917: модель ([0-9.e+]+) МэВ', out)
    if m: nums.append(num('b', 'b при g по t (опыт 4180 МэВ)', float(m.group(1)), 992, 100, fmt='{:.3g}'))
    m = re.search(r'верх мир   245: модель ([0-9.e+]+) МэВ', out)
    if m: nums.append(num('c', 'c при g по t (опыт 1270 МэВ) — поколения в обратную сторону', float(m.group(1)), 6.39e6, 2e6, fmt='{:.3g}'))
    return {'numbers': nums, 'series': [], 'notes': ['отрицательный результат: жёсткость моря растёт в малых мирах']}

@experiment(id='splitdepth_31', block='Трек 3+1: перенос', title='Ступень по плоскостям (точный прибор 2 + 6, глубины раздельно): только тонкая — ×6, ×23, ×19 (τ⁶ = 18 — три плоскости), только толстая — ×1.15, ×1.8, ×2.3 (→ τ² = 2.6 — одна плоскость), вместе — ×9, ×56, ×100 (τ⁸ = 47) — τ² на плоскость, плоскости складываются',
    what='perstops_31, DTH = 2, аппроксимант 5/3, 16 низших мод; правила tn (глубина только по тонким), tk (только по толстым), sep (обе).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §297', cost='~30 с')
def exp_splitdepth_31(p, region=None):
    import re
    out = _run_script(_S('perstops_31.py'), {'DTH': '2', 'PQ': '5/3', 'NB': '16', 'RULES': 'tn,tk,sep'}); nums = []
    for lab, nm, ref in (('тонк\\.', 'tn', 19), ('толст\\.', 'tk', 2.3)):
        m = re.search(lab + r' *: .*?\(шаги ×[0-9.]+, ×[0-9.]+, ×([0-9.]+)\)', out)
        if m: nums.append(num(nm, 'третья ступень, глубина только по %s' % ('тонким (τ⁶ = 17.9)' if nm == 'tn' else 'толстым (τ² = 2.6)'), float(m.group(1)), ref, 0.15 * ref, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['прибор не различает сорта (средний канал); различие верх/низ по толстым плоскостям — следующая проверка']}

@experiment(id='running_31', block='Трек 3+1: перенос', title='Бег масс до обрезки кристалла (6.5·10¹⁷ ГэВ): лучшие ступени там — верх 12.00, низ/лептоны 7.75 (правило пустых битов: 12 и 8); вся таблица ×1.34; расхождение — почти общий множитель лептон/низ ~1.7',
    what='Одношаговые уравнения бега СМ (калибровочные + диагональные юкавы), m = y·v/√2; сверка при 2·10¹⁶ с таблицей Син — Чжан — Чжоу; подгонка формулы §295 одной шкалой.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §299', cost='~2 с')
def exp_running_31(p, region=None):
    import re
    out = _run_script(_S('running_31.py'), {}); nums = []
    m = re.search(r'наилучшие D при обрезке: верх ([0-9.]+), низ/лептоны ([0-9.]+)', out)
    if m:
        nums.append(num('Du', 'лучшая ступень верха при обрезке (правило: 12)', float(m.group(1)), 12.0, 0.3, fmt='{:.2f}'))
        nums.append(num('Dd', 'лучшая ступень низа и лептонов при обрезке (правило: 8)', float(m.group(2)), 8.0, 0.3, fmt='{:.2f}'))
    m = re.search(r'6\.5·10¹⁷ \(обрезка кристалла\) \| [0-9.]+ \| ×([0-9.]+)', out)
    if m: nums.append(num('rms', 'среднее отклонение девяти масс при обрезке', float(m.group(1)), 1.34, 0.03, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['бег одношаговый, без смешивания и порогов; сверка при 2·10¹⁶ — в пределах 2–17 %']}

@experiment(id='vacflip_31', block='Трек 3+1: перенос', title='Переворот вакуума: пара ν^cν^c на полном состоянии вместо пустого — каналы верх и низ меняются местами точно (жёсткость 1.673 ↔ 0.598); жёстче всегда канал, задевающий вакуум ⇒ сорта задаёт ориентация вакуума',
    what='Прибор §286 (5 битов, море Σ Γ_a p_a, Намбу), пара R ≫ импульсов на |00000⟩ или |11111⟩, каналы C·b₅ и C·b₅†.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §300', cost='~2 мин')
def exp_vacflip_31(p, region=None):
    import re
    out = _run_script(_S('vacflip_31.py'), {'NP': '600'}); f = [float(x) for x in re.findall(r'отношение C·b₅† / C·b₅ = ([0-9.]+)', out)]
    nums = [num('empty', 'верх/низ при пустом вакууме', f[0], 1.673, 0.05, fmt='{:.3f}'), num('full', 'то же при полном вакууме (обратное)', f[1], 0.598, 0.02, fmt='{:.3f}')] if len(f) == 2 else []
    return {'numbers': nums, 'series': [], 'notes': ['точно по симметрии «все биты наоборот»: порядок её не различает']}

@experiment(id='lepq_31', block='Трек 3+1: перенос', title='Лептон против кварка одного цвета: без пары ν^cν^c равны точно; с парой лептон в нижнем канале жёстче ×1.13, дираковское ν в верхнем мягче ×0.66 — знак множителя лептонов (~1.6–1.7, §299) верный, величина в линейном счёте мала',
    what='Канал бидублета, ограниченный на пары лептонных состояний или пары одного цвета кварка; жёсткость на пару.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §300', cost='~3 мин')
def exp_lepq_31(p, region=None):
    import re
    out = _run_script(_S('lepq_31.py'), {}); f = [float(x) for x in re.findall(r'R=1000: .*?лептон/кварк = ([0-9.]+)', out)]
    nums = [num('dn', 'лептон/кварк в нижнем канале при паре', f[0], 1.128, 0.03, fmt='{:.3f}'), num('up', 'ν/кварк в верхнем канале при паре', f[1], 0.662, 0.03, fmt='{:.3f}')] if len(f) == 2 else []
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='stiffz_31', block='Трек 3+1: перенос', title='Жёсткость против пустых битов: у 41 элементарного поворота жёсткость не зависит от Z (без вакуума — одна 0.0861; с вакуумом ν^cν^c меняется только у поворотов, задевающих сам вакуум) ⇒ ступень D = 2Z — геометрия окна, не отклик моря; море даёт общий множитель',
    what='Прибор §286; пара ν^cν^c на |00000⟩ (R ≫); спаривание одной пары состояний (a, b) из всех связей каналов 10 внутри 16; жёсткость на единицу нормы.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §301', cost='~1 мин')
def exp_stiffz_31(p, region=None):
    import re
    out = _run_script(_S('stiffz_31.py'), {}); nums = []
    m = re.search(r'без вакуума: .*?χ\(Z=6\)/χ\(Z=4\) = ([0-9.]+)', out)
    if m: nums.append(num('nov', 'χ(Z = 6)/χ(Z = 4) без вакуума (ступень требовала бы 1.5)', float(m.group(1)), 1.0, 0.01, fmt='{:.3f}'))
    m = re.search(r'Z =  4 \(пар 20\): .*?с вакуумом ν\^cν\^c ([0-9.]+) ± ([0-9.]+)', out)
    if m: nums.append(num('z4', 'жёсткость поворотов Z = 4 с вакуумом (не меняется)', float(m.group(1)), 0.0861, 0.003, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['отрицательный результат для «D ∝ χ»']}

@experiment(id='lepfac_31', block='Трек 3+1: перенос', title='Множитель лептонов: данным нужен общий множитель к амплитуде лептона (не добавка части 15) — f = 1.51 при M_R (лептон и кварк объединяются), 1.68 при обрезке; с ним девять масс ×1.20 (3/2) / ×1.23 (√3); число пока не различить',
    what='running_31: бег СМ, подгонка f по τ/b, μ/s, e/d; сравнение с общей добавкой части 15; таблица девяти масс при M_R и обрезке.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §302', cost='~2 с')
def exp_lepfac_31(p, region=None):
    import re
    out = _run_script(_S('running_31.py'), {}); nums = []
    m = re.search(r'M_R = 4\.4·10¹³: .*?f = ([0-9.]+)', out)
    if m: nums.append(num('fR', 'нужный множитель лептонов при M_R', float(m.group(1)), 1.506, 0.01, fmt='{:.3f}'))
    m = re.search(r'M_R = 4\.4·10¹³: .*?\n   множитель 1  : .*?\n   множитель 3/2: девять масс ск\. ×([0-9.]+)', out, re.S)
    if m: nums.append(num('r32', 'девять масс при M_R с множителем 3/2, ск.', float(m.group(1)), 1.203, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['3/2 против √3 при нынешней точности (одношаговый бег) не различить']}

@experiment(id='turnpairs_31', block='Трек 3+1: перенос', title='Повороты чистым счётом событий (пары соседей на нити, каждое — глубокое в своих пустых плоскостях): порядок сортов верный (верх круче низа, ν круче всех), но ступени на глубинах поколений мягкие (τ^0.5…τ^6 вместо τ^8…τ^12), а лептон/кварк зависит от того, несёт ли частица метку — доля событий массу не задаёт',
    what='Кусок 4 + 6 (аппроксимант 5/3 по каждой толстой оси, 29 537 событий, 19 487 пар соседей, 5917 меток); плоскости: цвет — тонкие пары осей, слабые — толстые; глубина k = 0…3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §303', cost='~1 мин')
def exp_turnpairs_31(p, region=None):
    import re
    out = _run_script(_S('turnpairs_31.py'), {}); nums = []
    m = re.search(r'метки независимые.*?верх .*?ступени ([0-9.]+) ([0-9.]+)', out, re.S)
    if m: nums.append(num('up1', 'ступень верха 1→2 (log_τ), независимые метки — правило требует 12', float(m.group(2)), 6.25, 0.3, fmt='{:.2f}'))
    m = re.search(r'метки независимые.*?низ .*?ступени ([0-9.]+) ([0-9.]+)', out, re.S)
    if m: nums.append(num('dn1', 'ступень низа 1→2 (log_τ), независимые метки — правило требует 8', float(m.group(2)), 3.56, 0.3, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['доля годных событий — не масса: ступени задаёт амплитуда на нулях (спектральный прибор, §297)']}

@experiment(id='chanstops_31', block='Трек 3+1: перенос', title='Лептон против кварка на нулевых модах (точный прибор 2 + 6): ступени у лептона и у кварка любого цвета одинаковы точно (×8.7, ×56, ×100); амплитуды равны в пределах шума прибора (лептон/кварк 0.98–1.07 по запускам) — множителя ~1.5 геометрия кристалла не даёт',
    what='perstops_31 (DTH = 2, 5/3, 16 мод), спаривание C = U ⊗ X, ограниченное парами тонких компонент: лептон 000↔111, кварк цвета j — дополнения; правила «раздельно» и «только тонкие».',
    params=[], presets={'как в документе': {}}, ref='track31-doc §304', cost='~1 мин (первый раз ~10 мин — строятся тонкие миры)')
def exp_chanstops_31(p, region=None):
    import re
    out = _run_script(_S('chanstops_31.py'), {}); nums = []
    m = re.search(r'лептон / кварк \(среднее трёх цветов\) по глубинам: ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('lq', 'лептон/кварк на нулях (глубина 2; шум прибора ±10 %)', float(m.group(3)), 1.0, 0.1, fmt='{:.3f}'))
    m = re.search(r'раздельно    лептон 000↔111 .*?ступени ×([0-9.]+), ×([0-9.]+)', out)
    if m: nums.append(num('st', 'ступень 1→2 лептона (раздельно) — та же у кварков', float(m.group(2)), 56.1, 1.0, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['толстую глубину прибор берёт на событие целиком — слеп к сортам верх/низ (§264)']}

@experiment(id='psscale_31', block='Трек 3+1: перенос', title='Где лептон/низ кристалла (0.885, 2.42, 0.30) совпадает с опытом без множителя: μ ≈ 10^5.5 ГэВ (~300 ТэВ, ×1.13); в пределах ×1.2 — 10³·⁷…10⁷·⁴ ГэВ ⇒ объединение лептона и кварка (ломка Пати — Салама) на 10⁵–10⁶·⁵ ГэВ вместо 4.4·10¹³ убирает множитель ~1.5',
    what='running_31: одношаговый бег СМ от M_Z; отношения τ/b, μ/s, e/d против кристаллических; скан масштаба замерзания.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §305', cost='~5 с')
def exp_psscale_31(p, region=None):
    import re
    out = _run_script(_S('running_31.py'), {}); nums = []
    m = re.search(r'лучше всего при μ = 10\^([0-9.]+) ГэВ \(ск\. ×([0-9.]+)', out)
    if m:
        nums.append(num('lg', 'lg масштаба совпадения лептон/низ без множителя', float(m.group(1)), 5.5, 0.3, fmt='{:.2f}'))
        nums.append(num('rms', 'среднее отклонение трёх отношений там', float(m.group(2)), 1.128, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['двухпетлевой бег сдвинет на ~5 %; граница K_L → μe для калибровочных лептокварков Пати — Салама ~2·10⁶ ГэВ']}

@experiment(id='pscheck_31', block='Трек 3+1: перенос', title='Пати — Салам целиком: низкое окно §305 (10⁴–10⁷ ГэВ) закрыто — связи с SU(4), ломающейся ниже 10⁹, не сходятся ни при каком M_R (две ступени 422 → 421 → СМ, оба поля ломки), а конденсат ν^cν^c, ломающий SU(4), даёт там m_ν₃ ≳ 10⁶ эВ. Согласованная точка — одна ступень с (4,1,2): M_PS = 10^13.6, m_ν₃ ≈ 0.17 эВ, и там нужный множитель лептонов f = 1.50',
    what='k5b_31 (двухпетлевые связи) + running_31 (бег масс): одна ступень и две ступени, нужный множитель лептонов и качели на каждом масштабе.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §306–314', cost='~3 с')
def exp_pscheck_31(p, region=None):
    import re
    out = _run_script(_S('pscheck_31.py'), {}); nums = []
    m = re.search(r'поле \(4,1,2\)\s+M_PS = 10\^([0-9.]+).*?f = ([0-9.]+)', out)
    if m:
        nums.append(num('lg', 'lg M_PS (одна ступень, поле (4,1,2))', float(m.group(1)), 13.57, 0.05, fmt='{:.2f}'))
        nums.append(num('f', 'нужный множитель лептонов там', float(m.group(2)), 1.50, 0.03, fmt='{:.2f}'))
    nums.append(num('none', 'низких M_C (≤ 10⁹) без схождения связей, из 10', float(len(re.findall(r'M_C = 10\^(?:4|5|6|7|9)\.[0-9]: решения нет', out))), 10, 0.5, fmt='{:.0f}'))
    m = re.search(r'по поколениям τ, μ, e = ([0-9.]+), ([0-9.]+), ([0-9.]+) \(среднее [0-9.]+\)\n   тяжёлые', out)
    if m:
        for k, nm, ref in ((1, 'τ', 1.655), (2, 'μ', 1.677), (3, 'e', 1.278)):
            nums.append(num('f' + nm, 'точный бег: множитель лептонов при 10^13.57, поколение ' + nm, float(m.group(k)), ref, 0.01, fmt='{:.3f}'))
    m = re.search(r'f = τ при M_PS = 10\^[0-9.]+: там m_ν₃ = ([0-9.]+) эВ', out)
    if m: nums.append(num('nutau', 'm_ν₃ (эВ) там, где f = τ (§309)', float(m.group(1)), 1.7, 0.2, fmt='{:.1f}'))
    m = re.search(r'с f на ν\): M_PS = 10\^([0-9.]+), там f = ([0-9.]+)', out)
    if m: nums.append(num('fnu', 'множитель лептонов в точке, согласной с качелями (§309)', float(m.group(2)), 1.716, 0.01, fmt='{:.3f}'))
    m = re.search(r'f = √3 .*?M_PS = 10\^([0-9.]+); майорановская связь для 0.05 эВ y_M = ([0-9.]+)', out)
    if m:
        nums.append(num('l3', 'lg M_PS, где τ и μ хотят √3 (§310)', float(m.group(1)), 14.84, 0.05, fmt='{:.2f}'))
        nums.append(num('yM3', 'майорановская связь для 0.05 эВ при f = √3 (§310)', float(m.group(2)), 0.50, 0.05, fmt='{:.2f}'))
    m = re.search(r'низ \(цвет 1 ↔ антицвет 1\)\s+100 → 011: цвет сохранён — да, цветовых битов ([0-9])', out)
    if m: nums.append(num('qflip', 'цветовых битов у поворота кварка при сохранённом цвете (§311: как у лептона ⇒ √3 §310 ✗)', float(m.group(1)), 3, 0.5, fmt='{:.0f}'))
    nums.append(num('flip', 'сортов с одним и тем же набором переворачиваемых плоскостей (§314), из 4', float(len(re.findall(r'переворачиваются плоскости \[0, 1, 2, 3\]', out))), 4, 0.5, fmt='{:.0f}'))
    m = re.search(r'Δb₃ = \+2 — лептон/кварк ×([0-9.]+)', out)
    if m: nums.append(num('db3', 'лептон/кварк при Δb₃ = +2 с 1 ТэВ (цветные поля — хуже, §314)', float(m.group(1)), 1.103, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['§307: точный бег — Хуан и др. 2025 (arXiv 2510.01312), юкавы при 10¹², 10¹⁶ ГэВ, лог-интерполяция']}

@experiment(id='twohdm_31', block='Трек 3+1: перенос', title='Два дублета Хиггса (бидублет, тип II, tanβ = 2…60) не убирают множитель лептонов: τ падает до 1.39–1.45, μ не меняется (1.676) — τ и μ расходятся на 16–17 % ✗; с одним дублетом они совпадают (1.3 %) ⇒ множитель живёт во втором поколении, где бег — только калибровочный',
    what='Одношаговый бег 2HDM-II против СМ тем же кодом; сдвиг отношений перенесён на точный бег §307.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §312', cost='~5 с')
def exp_twohdm_31(p, region=None):
    import re
    out = _run_script(_S('twohdm_31.py'), {}); nums = []
    m = re.search(r'tanβ = 10 \(два дублета\): τ, μ, e = ([0-9.]+) ([0-9.]+) ([0-9.]+) \| τ и μ расходятся на ([-+0-9]+) %', out)
    if m:
        nums.append(num('ft', 'множитель τ при tanβ = 10, M_PS = 10^13.57', float(m.group(1)), 1.413, 0.01, fmt='{:.3f}'))
        nums.append(num('fm', 'множитель μ там же (как в СМ 1.677)', float(m.group(2)), 1.676, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='rimx_31', block='Трек 3+1: перенос', title='Обода прямо из перекрытий семейств (texture2_31): x = (0.131, 0.905, −0.980) вместо (−0.059, 0.523, −0.965) ⇒ лептон/низ кристалла 1.28, 4.31, 0.315 против опыта при M_PS 1.47, 4.05, 0.386 — множитель лептонов не нужен (общий 1.10, ск. ×1.155; вес 15 = 1.05 — ×1.12); девять масс ×1.23 вместо ×1.28',
    what='Диагонали перекрытий «10 на ободе 1.146 / 0.382» для семейств 5917, 245, 13 (правило §291: 15 = 10 на ободах, знаки противоположны, вес 1); точный бег §307; девять масс D = 12/8.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §316–317', cost='~3 с')
def exp_rimx_31(p, region=None):
    import re
    out = _run_script(_S('rimx_31.py'), {}); nums = []
    m = re.search(r'M_PS = 10\^13.57.*?перекрытия\s+кристалл .*?общий множитель ([0-9.]+); без множителя ск\. ×([0-9.]+)', out, re.S)
    if m:
        nums.append(num('f', 'общий множитель лептонов при 10^13.57 с ободами из перекрытий', float(m.group(1)), 1.096, 0.01, fmt='{:.3f}'))
        nums.append(num('rms', 'лептон/низ без множителя: ск. отклонение', float(m.group(2)), 1.155, 0.01, fmt='{:.3f}'))
    m = re.search(r'девять масс при 10\^13.57, x перекрытия\s+ск\. ×([0-9.]+)', out)
    if m: nums.append(num('nine', 'девять масс при 10^13.57 (x из перекрытий)', float(m.group(1)), 1.230, 0.01, fmt='{:.3f}'))
    m = re.search(r'x: счёт меток в окне \[ *([-0-9.]+) +([-0-9.]+) +([-0-9.]+)\]', out)
    if m: nums.append(num('xc1', 'грубый счёт = доля ободов в окне глубины 1 (§317; машина 0.523)', float(m.group(2)), 0.604, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['перекрытия — из checks/texture2_31.py (94 с), вписаны числами']}

@experiment(id='dz_31', block='Трек 3+1: перенос', title='D = 2Z по плоскостям: у всех 32 поворотов с сохранённым цветом цвет даёт 3, перевёрнутый слабый бит 1, бит-зритель 2 или 0 ⇒ D = 6 + 2 + 4·[зритель пуст] = 8 или 12; верх и ν 12, низ и e 8; среднее 10 = объём окна',
    what='Перебор 16 SO(10): состояние и партнёр (цвет j ↔ антицвет j, один слабый бит наоборот), пустые биты по плоскостям.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §318', cost='<1 с')
def exp_dz_31(p, region=None):
    import re
    out = _run_script(_S('dz_31.py'), {}); nums = []
    m = re.search(r'всего поворотов с сохранённым цветом внутри 16: ([0-9]+)', out)
    if m: nums.append(num('n', 'поворотов с сохранённым цветом', float(m.group(1)), 32, 0.5, fmt='{:.0f}'))
    for nm, ref in (('верх', 12), ('низ', 8), ('электрон', 8), ('ν', 12)):
        m = re.search(nm + r'\s+\S+ → \S+: .*?D = ([0-9]+)', out)
        if m: nums.append(num('D' + nm, 'D у ' + nm, float(m.group(1)), ref, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='zigzag_31', block='Трек 3+1: перенос', title='Прибор «поворот зигзагом» в толстом куске 4D: на одном событии зритель платит один раз (+2 на ступень, верх/низ 1.07 → 3.11 → 5.35), на двух соседних событиях — оба в копии глубины 2 уже не помещаются (сдвиг тени соседа ≥ 1); геометрия поворота даёт объединение, D_верх = 10, а не 12',
    what='Аппроксимант 5/3 по 4 толстым осям, тень в 4-шаре; зигзаг: пришла по оси 0, ушла по оси 1; условия плоскостей по §318 на одном событии или на «до»/«после».',
    params=[], presets={'как в документе': {}}, ref='track31-doc §319', cost='~1 с')
def exp_zigzag_31(p, region=None):
    import re
    out = _run_script(_S('zigzag_31.py'), {}); nums = []
    m = re.search(r'одно событие \(объединение\)\s+зритель в плоскости зигзага: .*?: 0\.00 ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('on3', 'одно событие: верх/низ на глубине 3 (шаги τ; ≈ 2 на ступень)', float(m.group(3)), 5.35, 0.05, fmt='{:.2f}'))
    m = re.search(r'два события.*?зигзага: .*?: 0\.00 ([0-9.]+) (inf)', out)
    nums.append(num('two', 'два соседних события на глубине 2 — не помещаются (1 = да)', 1.0 if m else 0.0, 1.0, 0.1, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='twowave_31', block='Трек 3+1: перенос', title='Прибор «две волны» (4D, 197 049 событий): перекрытие нормированных волн слепо к сортам (+0.3 на ступень), объединение условий +2, независимые состояния +4 (3.78, 4.01) и ступени толстой части верх 5.92 → 6, низ 1.92 → 2 — правило D = 2Z ровно при независимых «до» и «после»',
    what='Аппроксимант 8/5 по 4 толстым осям; маски состояний по плоскостям (§318); три способа сложить два состояния в массу.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §320', cost='~1 с')
def exp_twowave_31(p, region=None):
    import re
    out = _run_script(_S('twowave_31.py'), {}); nums = []
    for tag, key, ref in (('(1)', 'ov', 0.09), ('(2)', 'un', 2.09), ('(3)', 'ind', 4.01)):
        m = re.search(re.escape(tag) + r'.*?плоскость 0: .*?прирост на ступень [0-9.]+ [0-9.]+ ([0-9.]+)', out)
        if m: nums.append(num(key, 'прирост верх/низ на третьей ступени, способ ' + tag, float(m.group(1)), ref, 0.05, fmt='{:.2f}'))
    m = re.search(r'способ 3\): верх [0-9.]+ [0-9.]+ ([0-9.]+), низ [0-9.]+ [0-9.]+ ([0-9.]+)', out)
    if m:
        nums.append(num('up', 'толстая ступень верха на глубине 3 (правило 6)', float(m.group(1)), 5.92, 0.05, fmt='{:.2f}'))
        nums.append(num('dn', 'толстая ступень низа на глубине 3 (правило 2)', float(m.group(2)), 1.92, 0.05, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='turnvac_31', block='Трек 3+1: перенос', title='Поворот через вакуум счётом событий (4D, глубина 2): отдать на e₁ копии «до», забрать на e₂ копии «после» — перенос в любую сторону 4D (d ≥ 1) даёт верх/низ ≈ произведению долей (правило D = 2Z), перенос вдоль своей нити — нет (поперечная плоскость остаётся связанной, ≈ 3.0 против 6.3)',
    what='Аппроксимант 8/5 по 4 толстым осям; Σ h_до(e₁)·h_после(e₂) по парам на переносе d вдоль нити или в 4D; сравнение с одним событием и с произведением долей.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §321', cost='~5 с')
def exp_turnvac_31(p, region=None):
    import re
    out = _run_script(_S('turnvac_31.py'), {}); nums = []
    for tag, key in (('зигзага', 'z'), ('поперечный', 't')):
        m = re.search(r'перенос в 4D на d = 4…12 \(300 сдвигов\), зритель ' + tag + r'\s*: верх/низ ([0-9.]+) \(произведение долей ([0-9.]+)', out)
        if m: nums.append(num('r' + key, 'перенос в 4D: верх/низ / произведение долей, зритель ' + tag, float(m.group(1)) / float(m.group(2)), 1.0, 0.15, fmt='{:.2f}'))
    m = re.search(r'вдоль своей нити \(ось 0\)\s+зритель поперечный .*?верх/низ ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('th', 'вдоль своей нити, поперечный зритель (≈ 3, не 6.3)', float(m.group(3)), 3.1, 0.3, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['выборка сдвигов с фиксированным зерном']}

@experiment(id='scale_31', block='Трек 3+1: перенос', title='Масштаб масс от зерна (α и G наводит одна башня, M_зерна = 4.8–6.5·10¹⁷ ГэВ): первое поколение на n₀ = 99.4–100.3 копиях ниже зерна (≈ 100); вакуумная пара ν^cν^c (D = 20) на одной ступени: M_R = M_зерна·τ⁻²⁰ = 10^13.5–13.6 ГэВ против M_PS из связей 10^13.57; n₀ − n_R = 79.7 ≈ 4·20; качели там — m_ν₃ 0.25–0.35 эВ (связь 5–7)',
    what='κ′ по девяти массам (D = 12/8, x §316) при M_PS и на зерне; M_R = M_зерна·τ⁻²⁰; качели с дираковской ν₃ = верх × |1 + 1.5x₁|.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §322', cost='~3 с')
def exp_scale_31(p, region=None):
    import re
    out = _run_script(_S('scale_31.py'), {}); nums = []
    m = re.search(r'зерно 6.5e\+17 ГэВ, κ′ при зерно\s+= [0-9.]+ МэВ ⇒ n₀ = log_τ\(M_зерна/κ′\) = ([0-9.]+)', out)
    if m: nums.append(num('n0', 'n₀ первого поколения от зерна 6.5·10¹⁷', float(m.group(1)), 100.26, 0.1, fmt='{:.2f}'))
    m = re.search(r'зерно 6.5e\+17: M_R = M_зерна·τ⁻²⁰ = 10\^([0-9.]+)', out)
    if m: nums.append(num('MR', 'lg M_зерна·τ⁻²⁰ (связи: 13.57)', float(m.group(1)), 13.63, 0.03, fmt='{:.2f}'))
    m = re.search(r'n₀ − n_R \(от зерна не зависит\): при M_R = 10\^13.57 — ([0-9.]+)', out)
    if m: nums.append(num('dn', 'n₀ − n_R при M_R = 10^13.57', float(m.group(1)), 79.72, 0.1, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='nuscale_31', block='Трек 3+1: перенос', title='Нейтрино и n₀ = 100 одним проходом: дираковская ν = верх (верхний канал, c = 0), майорановская — вакуумная пара на M_зерна·τ⁻²⁰ ⇒ m_ν₃ = 0.18–0.24 эВ (×3.5–4.8 к опыту ✗), Δm²₂₁/Δm²₃₁ = τ⁻⁸ = 0.021 (опыт 0.030); лестница вакуума (D = 20) от первого поколения доходит до зерна ровно за 5 ступеней (n₀/20 = 5.01)',
    what='Качели с поколениями ν^c на ступенях τ⁻²⁰; лестницы n = n₀ − D·j для D = 12, 8, 20.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §323–324', cost='~4 с')
def exp_nuscale_31(p, region=None):
    import re
    out = _run_script(_S('nuscale_31.py'), {}); nums = []
    m = re.search(r'зерно 6.5e\+17: M_R = 10\^[0-9.]+, m_t\(M_R\) = [0-9.]+ ГэВ ⇒ m₃ = ([0-9.]+)', out)
    if m: nums.append(num('m3', 'm_ν₃ (эВ) при M_R = M_зерна·τ⁻²⁰, зерно 6.5·10¹⁷', float(m.group(1)), 0.177, 0.01, fmt='{:.3f}'))
    m = re.search(r'n₀ / D_вакуума = ([0-9.]+)', out)
    if m: nums.append(num('five', 'n₀ / D вакуумной пары', float(m.group(1)), 5.01, 0.02, fmt='{:.2f}'))
    m = re.search(r'бег до M_Z: зерно 6.5e\+17 — κ\(M_Z\)/κ\(M_R\) = ([0-9.]+), m₃ = ([0-9.]+)', out)
    if m:
        nums.append(num('r', 'κ(M_Z)/κ(M_R) — бег оператора Вайнберга (§324)', float(m.group(1)), 0.752, 0.01, fmt='{:.3f}'))
        nums.append(num('m3r', 'm_ν₃ с бегом (эВ), M_R = M_зерна·τ⁻²⁰', float(m.group(2)), 0.133, 0.005, fmt='{:.3f}'))
    m = re.findall(r'с бегом m₃ = 0.050 эВ при M_R = 10\^[0-9.]+ = M_зерна·τ\^-([0-9.]+)', out)
    if len(m) == 2: nums.append(num('nR', 'нужный номер ступени пары вакуума (зерно 6.5·10¹⁷, §324)', float(m[1]), 18.03, 0.05, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='vacuum_31', block='Трек 3+1: перенос', title='Масса как обмен с вакуумом без свободной шкалы: m = M_зерна·τ^(−20(1+F) + D(2−k))·|1 + c·x_k|, F = 4 перевёрнутые плоскости у всех дираковских поворотов (пара вакуума F = 0 ⇒ 20) — девять абсолютных масс при зерне 6.5·10¹⁷ и сравнении при M_PS: в среднем ×1.01, разброс ×1.23, худшее b ×1.44',
    what='Зерно из наведённых α и G (§205); основание 20·(1 + F); ступень D = 2Z (§318); обода x_k (§316); массы опыта прогнаны бегом СМ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §325–326', cost='~3 с')
def exp_vacuum_31(p, region=None):
    import re
    out = _run_script(_S('vacuum_31.py'), {}); nums = []
    m = re.search(r'зерно 6.5e\+17, сравнение при M_PS = 10\^13.57: .*?среднее ×([0-9.]+), разброс ×([0-9.]+)', out)
    if m:
        nums.append(num('mean', 'средний модель/опыт без свободной шкалы (зерно 6.5·10¹⁷, при M_PS)', float(m.group(1)), 1.01, 0.02, fmt='{:.2f}'))
        nums.append(num('sp', 'разброс девяти масс', float(m.group(2)), 1.23, 0.02, fmt='{:.2f}'))
    m = re.search(r'\(n₀ − n_R\)/4 = ([0-9.]+)', out)
    if m: nums.append(num('slope', 'ступеней вакуума на перевёрнутую плоскость (§326, гипотеза 20)', float(m.group(1)), 19.93, 0.05, fmt='{:.2f}'))
    m = re.search(r'майорановская пара ×2: m₃ = ([0-9.]+)', out)
    if m: nums.append(num('m3x2', 'm_ν₃ (эВ) с парой одинаковых состояний ×2 (§326)', float(m.group(1)), 0.067, 0.003, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='mixsteps_31', block='Трек 3+1: перенос', title='Ступени по опыту и смешивание: низ = лептоны (7.55 и 7.53 в среднем на ступень), среднее верх и низ 9.93 (объём окна 10) — строение правила D = 2Z подтверждено; раскол верх − низ 4.76 вместо 4 (источник b и u); CKM из перекрытий в 5–30 раз мал (|V_us| 0.010 против 0.225) — у u_L и d_L одна цена уровня',
    what='Массы опыта прогнаны до M_PS, клебш кристалла снят; матрицы масс с перекрытиями семейств texture2_31, строки — L (Z_до), столбцы — R (Z_после).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §327', cost='~3 с')
def exp_mixsteps_31(p, region=None):
    import re
    out = _run_script(_S('mixsteps_31.py'), {}); nums = []
    m = re.search(r'низ = лептоны: ([0-9.]+) и ([0-9.]+); среднее верх и низ ([0-9.]+) .*?раскол верх − низ ([0-9.]+)', out)
    if m:
        nums.append(num('dl', 'среднее на ступень: низ − лептоны', float(m.group(1)) - float(m.group(2)), 0.02, 0.05, fmt='{:.2f}'))
        nums.append(num('avg', 'среднее верх и низ (объём окна 10)', float(m.group(3)), 9.93, 0.05, fmt='{:.2f}'))
        nums.append(num('split', 'раскол верх − низ (правило 4)', float(m.group(4)), 4.76, 0.05, fmt='{:.2f}'))
    m = re.search(r'\|V_us\| = ([0-9.]+)', out)
    if m: nums.append(num('vus', '|V_us| из перекрытий (опыт 0.225)', float(m.group(1)), 0.0104, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='ckmamp_31', block='Трек 3+1: перенос', title='Смешивание как амплитуда: переход L-кварка между соседними копиями ⟨ψ_k|ψ_k+1⟩ = τ⁻³ = 0.236 (|V_us| 0.225) ◐; но оболочки копий u_L и d_L (разные пустые слабые плоскости) дают неунитарную матрицу (V_ud 0.14) — ломают универсальность ✗: поколения u_L и d_L — одни семейства',
    what='Плоскость — круг, доля |тень|² < u равна u; оболочки копий k = 0, 1, 2 по пустым плоскостям; Монте-Карло 4·10⁶ точек.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §328', cost='~5 с')
def exp_ckmamp_31(p, region=None):
    import re
    out = _run_script(_S('ckmamp_31.py'), {}); nums = []
    m = re.search(r'τ⁻³ = ([0-9.]+)', out)
    if m: nums.append(num('amp', 'амплитуда соседних копий L-кварка τ⁻³', float(m.group(1)), 0.236, 0.002, fmt='{:.3f}'))
    m = re.search(r'\[\[ *([0-9.]+)', out)
    if m: nums.append(num('vud', 'V_ud из оболочек (неунитарно, опыт 0.974)', float(m.group(1)), 0.142, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='vacrange_31', block='Трек 3+1: перенос', title='Дальность вакуума и раскол верх − низ (М-б): цена зрителя на состояние относительно перевёрнутой плоскости — 0.8 при переносе по одной (световой) оси, 0.8–1.4 при переносе по 2–4 осям (опыт хочет 1.19); на глубине 2 кусок 8/5 мал (часть переносов пуста) ◐ — не решает',
    what='turnvac_31 с переносом по 1–4 осям на |шаг| d = 1…8; глубина k = 2; цена перевёрнутой плоскости 1.30 на уровень (мягкое окно).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §329', cost='~10 с')
def exp_vacrange_31(p, region=None):
    import re
    out = _run_script(_S('vacrange_31.py'), {}); nums = []
    m = re.search(r'перевёрнутая плоскость стоит ([0-9.]+)', out)
    if m: nums.append(num('fl', 'цена перевёрнутой плоскости на уровень, k = 2', float(m.group(1)), 1.30, 0.03, fmt='{:.2f}'))
    m = re.search(r'одна ось \(свет\)\s+цена зрителя на состояние при d = 1, 2, 3, 5, 8: ([0-9.]+)', out)
    if m: nums.append(num('one', 'цена зрителя на состояние, перенос по одной оси d = 1', float(m.group(1)), 1.04, 0.03, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='rimsign_31', block='Трек 3+1: перенос', title='М-д: знак частей 15 на ободах — не вход. Из 8 вариантов (фаза 0°/90° × знак ободов × общий знак) опыт держит один — фаза 0° и противоположный знак (×1.16), остальные ×2.8–9.1; ровно его дают нулевые моды и море (§293); общий знак — та же ориентация вакуума: её переворот меняет знак B − L у всех 32 состояний, c·x не меняется',
    what='Доли x_k из перекрытий (§316), лептон/низ |1 + 1.5z|/|1 − 0.5z| против опыта при M_PS; B − L = 1 − (2/3)·(единиц в цвете) до и после переворота всех битов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §330', cost='<1 с')
def exp_rimsign_31(p, region=None):
    import re
    out = _run_script(_S('rimsign_31.py'), {}); nums = []
    v = [float(x) for x in re.findall(r'против опыта ×([0-9.]+)', out)]
    if v:
        nums.append(num('best', 'лучший вариант против опыта', min(v), 1.16, 0.02, fmt='{:.2f}'))
        nums.append(num('next', 'следующий за лучшим', sorted(v)[1], 2.76, 0.05, fmt='{:.2f}'))
    nums.append(num('bl', 'переворот вакуума меняет знак B − L (1 = да)', 1.0 if 'состояний: да' in out else 0.0, 1.0, 0.1, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='cup_31', block='Трек 3+1: перенос', title='М-б: часть 15 у верха — с c_верх = +1/4 (знак против низа, как наводит пара вакуума §286) u ×1.32 → ×0.99, нейтрино ×1.33 → ×1.08, разброс девяти масс ×1.23 → ×1.21; величина 1/4 — подбор ◐; b и τ (третье поколение низа и лептонов, ×1.33) не трогает',
    what='Формула без свободной шкалы (§325) с частью 15 у верха; у дираковского ν₃ — |1 − 3·c_верх·x₁|².',
    params=[], presets={'как в документе': {}}, ref='track31-doc §331', cost='~3 с')
def exp_cup_31(p, region=None):
    import re
    out = _run_script(_S('cup_31.py'), {}); nums = []
    m = re.search(r'c_верх \+0.25: .*? u ([0-9.]+) .*?разброс ×([0-9.]+).*?ν₃ к опыту ×([0-9.]+)', out)
    if m:
        nums.append(num('u', 'u к опыту при c_верх = +1/4', float(m.group(1)), 0.99, 0.02, fmt='{:.2f}'))
        nums.append(num('nu', 'ν₃ к опыту при c_верх = +1/4', float(m.group(3)), 1.08, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['c_верх = 1/4 подобран (одно число)']}

@experiment(id='winprof_31', block='Трек 3+1: перенос', title='Профиль окна для первой ступени (М-б): на настоящем куске 4 + 6 с жёсткими условиями по плоскостям лестница сильно неровная — верх 1.10, 6.94, 14.50, низ 0.85, 4.47, 10.18 (опыт: 11.88, 12.75 и 6.78, 8.33); мягкость верхней ступени задевает все сорта, а не только низ и лептоны ✗ — природа идёт по точным копиям (ровно τᴰ), не по долям конечного окна',
    what='События — толстая тень (4-шар, 5/3), метки — 5917 тонких; пара существует при y² < R² − S²; доли состояний по пустым плоскостям, две независимые встречи.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §333', cost='~1 с')
def exp_winprof_31(p, region=None):
    import re
    out = _run_script(_S('winprof_31.py'), {}); nums = []
    m = re.search(r'верх\s+пустых: до 3, после 3 \| ступени k 0→1, 1→2, 2→3: ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m:
        nums.append(num('u1', 'верх: первая ступень на доле событий', float(m.group(1)), 1.10, 0.05, fmt='{:.2f}'))
        nums.append(num('u3', 'верх: третья ступень', float(m.group(3)), 14.50, 0.1, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='collide_31', block='Трек 3+1: перенос', title='Столкновение двух массивных частиц на кристалле (прогулка уголками 1+1, контакт e^{iπ/2}): при однородной массе полный импульс сохраняется точно и всё уходит в {±k₀} или в ветвь удвоителя {±(π − k₀)}, «прочего» 0.000; на кристалле импульс размывает уже свободный пролёт (брэгг на узоре глубоких событий: 0.54 при m = 0.1, 0.25 при m = 0.05 — падает с массой), само столкновение его не портит',
    what='Две различимые частицы, ψ_AB → U ψ Uᵀ, фаза e^{iγ} на общем событии; пакеты ±k₀; распределение (k_A, k_B) до и после; повороты: однородно, на глубоких событиях, случайно.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §334', cost='~25 с')
def exp_collide_31(p, region=None):
    import re
    out = _run_script(_S('collide_31.py'), {'L': '600', 'TH': '0.34', 'K0': '0.2'}); nums = []
    m = re.search(r'однородно .*?упруго \{±k₀\}: ([0-9.]+), удвоитель \{±\(π − k₀\)\}: ([0-9.]+), прочее ([0-9.]+)', out)
    if m:
        nums.append(num('uo', 'однородно: «прочее» после столкновения', float(m.group(3)), 0.0, 0.005, fmt='{:.3f}'))
        nums.append(num('us', 'однородно: упруго + удвоитель', float(m.group(1)) + float(m.group(2)), 1.0, 0.005, fmt='{:.3f}'))
    m = re.search(r'кристалл .*?прочее ([0-9.]+)', out)
    if m: nums.append(num('co', 'кристалл: «прочее» (брэгг свободного пролёта, m = 0.1)', float(m.group(1)), 0.549, 0.03, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['при m = 0.05, L = 1200: «прочее» 0.248 со столкновением и 0.252 без него — размывает пролёт, не столкновение']}

@experiment(id='constructor_31', block='Движок мира', title='Конструктор мира: литий 1s²2s, позитрон, нейтрон — энергия отрыва лития в среднем поле песочницы 0.17593 Ha (непрерывный тем же приближением 0.17596)',
    what='Новые предметы sandbox.py: литий (две орбитали среднего поля, самосогласование точными собственными векторами решётки), позитрон (заряд обратный), нейтрон. Проверки: IE лития против радиального счёта того же приближения; атом стоит; энергия сцены «позитрон + водород» с отдачей сохраняется.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §345 (80³: IE 0.17593 против 0.17596; ⟨r⟩ 1s 0.576/0.575, 2s 4.44/4.30 a₀; обмен первым порядком 0.208, Х — Ф 0.196)', cost='~30 мин (первый раз; литий кэшируется)')
def exp_constructor_31(p, region=None):
    import re
    out = _run_script(_S('constructor_31.py'), {'NS': '80'}); nums = []
    a = re.search(r'IE = ([-0-9.]+) Ha \(непрерывный ([0-9.]+)', out)
    if a: nums.append(num('ie', 'энергия отрыва лития в среднем поле песочницы, Ha (непрерывный — то же приближение)', float(a.group(1)), float(a.group(2)), 0.003, rel=True, fmt='{:.5f}'))
    b = re.search(r'перекрытие с исходным 1s ([0-9.]+), 2s ([0-9.]+)', out)
    if b: nums.append(num('stay', 'литий стоит: перекрытие 2s с исходным через 12.5 ат. ед.', float(b.group(2)), 1.0, 0.002, fmt='{:.5f}'))
    c = re.search(r'дрейф ([0-9.e+-]+) от кинетики позитрона', out)
    if c: nums.append(num('drift', 'позитрон + водород с отдачей: дрейф полной энергии / кинетика позитрона', float(c.group(1)), 0.0, 1e-3, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['Песочница — среднее поле без обмена: обмен 1s↑2s↑ первым порядком поднимает IE до 0.208 (Х — Ф с релаксацией 0.196, опыт 0.198).',
            'Позитроний (связанная пара e⁺e⁻) в среднем поле не образуется — нужна корреляция пары.']}

@experiment(id='scenes4_31', block='Движок мира', title='Сцены конструктора: литий в поле (уходит 2s, 1s остаётся), протон забирает внешний электрон лития, позитрон налетает на водород',
    what='Три сцены с новыми предметами, 80³, среднее поле; записываются в work/scenes.json для страницы песочницы.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §345', cost='~40 мин')
def exp_scenes4_31(p, region=None):
    import re
    out = _run_script(_S('scenes4_31.py'), {}); nums = []
    a = re.search(r'внешний 2s ([0-9.]+) → ([0-9.]+), внутренний 1s ([0-9.]+) → ([0-9.]+)', out)
    if a: nums += [num('o', 'литий в поле: норма внешнего 2s в конце', float(a.group(2)), None, fmt='{:.3f}'), num('i', 'литий в поле: норма внутреннего 1s в конце', float(a.group(4)), 1.0, 0.01, fmt='{:.4f}')]
    b = re.search(r'\(наибольшее ([0-9.]+)\), норма 2s ([0-9.]+), 1s ([0-9.]+)', out)
    if b: nums += [num('cap', 'протон мимо лития: наибольшая доля внешнего электрона у протона', float(b.group(1)), None, fmt='{:.3f}'),
                   num('i2', 'протон мимо лития: внутренний 1s не тронут', float(b.group(3)), 1.0, 0.01, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Среднее поле без обмена — приближение. Протон уносит захваченную часть в поглощающий край, поэтому «после пролёта» у него почти ноль: смотреть наибольшую долю и потерю нормы 2s.']}

@experiment(id='ckmmirror_31', block='Трек 3+1: перенос', title='Смешивание из зеркала (§349): семейства, ортогонализованные с разных концов (верх от t, низ от d) — cb 0.40 против 0.041, us 0.067 против 0.225 ✗',
    what='Ровная часть 10 (c = G), верх — Грам — Шмидт от тяжёлого, низ — от лёгкого; |V| = перекрытие двух ортонормальных базисов. Семейства — fam3_31.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §350', cost='~2 мин (с кэшем семейств)')
def exp_ckmmirror_31(p, region=None):
    import re
    out = _run_script(_S('ckmmirror_31.py'), {}); nums = []
    a = re.search(r'cb ([0-9.]+), us ([0-9.]+)', out)
    if a: nums += [num('cb', '|V_cb| из зеркала (опыт 0.041)', float(a.group(1)), 0.398, 0.01, fmt='{:.3f}'), num('us', '|V_us| из зеркала (опыт 0.225)', float(a.group(2)), 0.067, 0.01, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Тупик: смешивание там, где перекрытие семейств (3–2), и в 10 раз больше опыта; Кабиббо в 3.4 раза меньше.']}

@experiment(id='vacladder_31', block='Трек 3+1: перенос', title='Лестница вакуума точным счётом мест — 8.5, 16.3, 14.4 шага, не τ²⁰; множитель лептонов 1.25 при M_PS — это несхождение b и τ в беге СМ, не число кристалла',
    what='(1) Пара ν^cν^c счётом §338/§341 (общая метка, мера по меткам, бикруг на обеих слабых у обоих состояний): ступени против τ²⁰ закона зеркала (§349). (2) τ/b в беге СМ по масштабам против текстуры Шура 1.19.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §351', cost='~1 мин')
def exp_vacladder_31(p, region=None):
    import re
    out = _run_script(_S('vacladder_31.py'), {}); nums = []
    a = re.search(r'ступень вакуума в точном счёте \(R² = 3.07\): ([0-9.]+), ([0-9.]+), ([0-9.]+)', out)
    if a: nums += [num('v1', 'ступень вакуума 0→1 точным счётом (закон зеркала 20)', float(a.group(1)), 8.48, 0.05, fmt='{:.2f}'), num('v2', 'ступень вакуума 1→2 точным счётом', float(a.group(2)), 16.32, 0.05, fmt='{:.2f}')]
    b = re.search(r'lg μ = 13.57: τ/b в СМ ([0-9.]+) ⇒ множитель лептонов = \(τ/b\)/1.19 = ([0-9.]+)', out)
    if b: nums.append(num('f', 'множитель лептонов при M_PS = (τ/b в СМ)/1.19 (§338: 1.24)', float(b.group(2)), 1.24, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Ступень вакуума τ²⁰ — не счёт мест: общая метка даёт не больше 14 и насыщается; 20 — сплошной предел с цветом у каждого состояния.',
            'Множитель лептонов повторяет бег τ/b в СМ (1.08 при 10¹⁰ … 1.35 при 10¹⁶): это вопрос о частицах между M_Z и M_PS, а не о кристалле.']}

@experiment(id='twoscale_31', block='Трек 3+1: перенос', title='Частицы между M_Z и M_PS не снимают множитель лептонов: он — сильный бег d между 10^8.4 и 10^13.6 (0.20–0.24); низкий четвёртый цвет (10^8.42) уводит M_R к 10^19 ✗',
    what='Одна петля. (1) Одношаговая PS: где α_Y⁻¹ = α_L⁻¹ + (2/3)α₃⁻¹. (2) Цепочка PS → SU(4)×SU(2)_L×U(1)_R при M_R → СМ при M_C: M_R из α_R = α_L при M_C = 10^8.42 (b–τ). (3) Вклад сильного и гиперзаряда в бег e/d между 10^8.42 и 10^13.57.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §352', cost='< 1 с')
def exp_twoscale_31(p, region=None):
    import re
    out = _run_script(_S('twoscale_31.py'), {}); nums = []
    a = re.search(r'n_H = 1: одношаговая PS \(M_C = M_R\): связи сходятся при 10\^([0-9.]+)', out)
    if a: nums.append(num('ps1', 'одношаговая PS, одна петля: lg M (§306 с полем (4,1,2): 13.57)', float(a.group(1)), 13.70, 0.05, fmt='{:.2f}'))
    b = re.search(r'M_C = 10\^8.42 ⇒ M_R \(α_R = α_L\) = 10\^([0-9.]+)', out)
    if b: nums.append(num('mr', 'lg M_R при четвёртом цвете с 10^8.42 (массам нужно 13.6)', float(b.group(1)), 18.99, 0.05, fmt='{:.2f}'))
    c = re.search(r'ln\(множителя\) = ([0-9.]+)', out)
    if c: nums.append(num('qcd', 'ln множителя лептонов из бега между 10^8.42 и 10^13.57 (по §351: 0.235)', float(c.group(1)), 0.200, 0.01, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Цветные частицы только увеличивают α₃ — множитель они не уменьшают.']}

@experiment(id='rules_31', block='Трек 3+1: перенос', title='Автомат масс: правила один раз, без чисел из опыта — на ступень вакуума ниже зерна кварки ×0.98–1.02; заряженные лептоны ×0.81 и m₃ ×1.24 — один сдвиг лептонного сектора',
    what='Семь правил явно (мир и метки, места поворота C(k), уровень τ⁻¹⁰⁰ от зерна, зеркало верха, часть 15 на ободах, нейтрино-качели, масштаб чтения); единица — зерно из G; перевод — бег СМ. Варианты правил переключаются (RULES).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §355', cost='~10 с')
def exp_rules_31(p, region=None):
    import re
    out = _run_script(_S('rules_31.py'), {'RULES': 'канон'}); nums = []
    a = re.search(r'П7′: ступень вакуума ниже \(M_R\) модель/опыт u ([0-9.]+) c ([0-9.]+) t ([0-9.]+) d ([0-9.]+) s ([0-9.]+) b ([0-9.]+) e ([0-9.]+) μ ([0-9.]+) τ ([0-9.]+)', out)
    if a:
        g = [float(x) for x in a.groups()]
        nums += [num('q', 'кварки на ступень вакуума ниже зерна: среднее модель/опыт (шесть)', float(np.exp(np.mean(np.log(g[:6])))), 1.0, 0.03, fmt='{:.3f}'),
                 num('l', 'лептоны там же: среднее модель/опыт (три)', float(np.exp(np.mean(np.log(g[6:])))), 0.807, 0.01, fmt='{:.3f}')]
    b = re.search(r'нейтрино \(П7′\): m₃ ([0-9.]+).*?отношение ([0-9.]+)', out)
    if b: nums += [num('nr', 'нейтрино: Δm²₂₁/Δm²₃₁ (опыт 0.0295)', float(b.group(2)), 0.0295, 0.1, rel=True, fmt='{:.4f}'), num('n3', 'нейтрино: m₃, эВ (опыт 0.0501) — тяжелее в 1.24 раза, как лептоны легче', float(b.group(1)), 0.0620, 0.02, rel=True, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Правила кварков сходятся без свободных чисел, если массы читать на ступень вакуума ниже зерна; лептоны и абсолют нейтрино — нет: это и есть то, что правила пока не умеют.']}

@experiment(id='lepton_rules_31', block='Трек 3+1: перенос', title='Перебор правил лептона в автомате масс: другой счёт мест ломает лестницу (до ×9) ✗; нужен один сдвиг уровня лептона и пары, 1.22–1.27 — τ^½, 2/τ, √(3/2) опытом не различимы',
    what='Правила лептона по одному, ничего не подбирается: (а) счёт мест бикругом, 4-шаром, только метками; (б–г) сдвиг уровня лептона и пары вакуума τ^½, 2/τ, √(3/2); (д) зерно лептона 8.0·10¹⁷ — справка.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §356', cost='~10 с')
def exp_lepton_rules_31(p, region=None):
    import re
    out = _run_script(_S('lepton_rules_31.py'), {}); nums = []
    for key, lab, ref in (('бикруг', '(а) бикруг: худшее', 4.553), ('2/τ', '(в) 2/τ: худшее', 1.024)):
        m = re.search(re.escape(key) + r'.*?худшее ×([0-9.]+)', out)
        if m: nums.append(num(key, lab + ' из девяти масс', float(m.group(1)), ref, 0.01, rel=True, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Сдвиг — уровень, а не счёт: одинаков на трёх поколениях и у пары вакуума. Простые числа рядом опытом не различаются; правила из порядка для него нет.']}

@experiment(id='mixvac_31', block='Трек 3+1: перенос', title='Смешивание как правило «переход между копиями через вакуум, амплитуда — корень доли мест»: Кабиббо √(13/245) = 0.230 (×1.02), но cb ×5, ub ×13 ✗',
    what='Вероятность попасть из копии в копию — доля общих мест (меток N_k или мест C(k)), амплитуда — корень. Сверка с |V_us|, |V_cb|, |V_ub|.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §357', cost='< 1 с')
def exp_mixvac_31(p, region=None):
    import re
    out = _run_script(_S('mixvac_31.py'), {}); nums = []
    a = re.search(r'метки N_k  us \(1↔2\): ([0-9.]+).*?cb \(2↔3\): ([0-9.]+)', out)
    if a: nums += [num('us', '|V_us| = √(N₂/N₁) (опыт 0.2250)', float(a.group(1)), 0.2304, 0.01, rel=True, fmt='{:.4f}'), num('cb', '|V_cb| = √(N₁/N₀) (опыт 0.0410)', float(a.group(2)), 0.2035, 0.01, rel=True, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Тупик как правило: иерархия опыта (λ, λ², λ³) не воспроизводится; совпадение Кабиббо — одно число из трёх.']}

@experiment(id='step10d_31', block='Трек 3+1: перенос', title='«Вакуума нет — ступень 20 = шаг копии во всём 10D окне»: точный кристалл даёт шаги 11.4, 9.0, 4.5 (сплошной предел 10); сдвига 0.45 у бесцветных из этого нет',
    what='События 10D-окна копии k (метки × толстый 4-шар метки), шаг копии — log_τ отношения соседних копий; сравнение с 10 и с нужным сдвигом log_τ 1.24 = 0.45.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §358', cost='< 1 с')
def exp_step10d_31(p, region=None):
    import re
    out = _run_script(_S('step10d_31.py'), {}); nums = []
    a = re.search(r'R² = 3.070: шаг копии в 10D \(события\) ([0-9.]+), ([0-9.]+), ([0-9.]+)', out)
    if a: nums += [num('s1', 'шаг копии 10D, 0→1 (сплошной 10)', float(a.group(1)), 11.383, 0.01, fmt='{:.3f}'), num('s2', 'шаг копии 10D, 1→2', float(a.group(2)), 9.017, 0.01, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Прочтение «ступень = 10D-шаг копии» чисел автомата не меняет; уровень 100 и пара 20 — сплошной предел (в окне только 3–4 копии).']}

@experiment(id='bound11_31', block='Трек 3+1: перенос', title='Н3, честный 1+1: связанная пара двух массивных частиц на кристалле — притяжение из порядка (линейное), без среднего поля; пара держится (~35 шагов против ~57 без притяжения)',
    what='Две частицы — прогулка уголками, одна волна на парах мест ψ(x_A, x_B); притяжение — закон поля 1+1 из порядка V = κ|x_A − x_B| (мгновенно — названное приближение). Разлёт по времени с притяжением и без; уровни по автокорреляции против p²/2μ + κ|r|.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §359', cost='~5 мин')
def exp_bound11_31(p, region=None):
    import re
    out = _run_script(_S('bound11_31.py'), {}); nums = []
    def mean_sep(tag):
        m = re.search(re.escape(tag) + r'\s+(с притяжением|без притяжения)?\s*разлёт ⟨\|x_A − x_B\|⟩ по времени: ([0-9. ]+)', out)
        return float(np.mean([float(x) for x in m.group(2).split()[1:]])) if m else None
    for case, key in (('однородно (θ·p везде)      с притяжением', 'u_on'), ('однородно (θ·p везде)      без притяжения', 'u_off'), ('кристалл (θ на глубоких)   с притяжением', 'c_on')):
        v = mean_sep(case)
        if v is not None: nums.append(num(key, 'средний разлёт пары, шагов: ' + case.split('   ')[0].strip() + ', ' + case.split()[-2] + ' ' + case.split()[-1], v, {'u_on': 35.6, 'u_off': 58.5, 'c_on': 37.4}[key], 0.1, rel=True, fmt='{:.1f}'))
    m = re.search(r'однородно.*?с притяжением.*?четыре сильнейших пика\): ([-0-9.]+)', out)
    if m: nums.append(num('e1', 'однородно: нижний уровень пары E − 2m (точная задача без поправок 0.0075)', float(m.group(1)), 0.0088, 0.1, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Пара держится и в однородной среде, и на кристалле; размер — как у точной задачи (36.6 шага).', 'Возбуждённые уровни автокорреляцией разрешены плохо — следующий шаг: спектр шага пары напрямую.']}

@experiment(id='mixroot_31', block='Трек 3+1: перенос', title='Смешивание «корнем отношения мест» на массах автомата: Кабиббо 0.227 при четверти оборота (опыт 0.225) ✓, но V_cb ≥ 0.086 (0.041) и V_ub ≥ 0.030 (0.0037) ✗',
    what='|V_ij| = |√(m_d,i/m_d,j) − e^{iφ}√(m_u,i/m_u,j)| на массах автомата (§355); φ не подбирается — печатаются 0, π/2, π.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §360', cost='< 1 с')
def exp_mixroot_31(p, region=None):
    import re
    out = _run_script(_S('mixroot_31.py'), {}); nums = []
    for nm, ref in (('us', 0.2274), ('cb', 0.1550)):
        m = re.search(r'\|V_' + nm + r'\|.*?φ = π/2: ([0-9.]+)', out)
        if m: nums.append(num(nm, '|V_' + nm + '| при φ = π/2', float(m.group(1)), ref, 0.01, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Это известное соотношение Гатто — Сартори — Тонина на массах автомата; для 2–3 и 1–3 оно не работает и в непрерывной теории.']}

@experiment(id='pairspec_31', block='Трек 3+1: перенос', title='Н3: спектр связанной пары 1+1 напрямую — три уровня в пределах 1 % от точной задачи (однородно, κ = 2·10⁻⁴); на кристалле нижний уровень на 1.2 % ниже',
    what='Собственные числа одного шага пары: однородно — сектор полного импульса K = 0 (матрица 4L × 4L), кристалл — полный шаг на L² точках (обращение со сдвигом у дна). Притяжение — закон поля 1+1 из порядка, мгновенно.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §362', cost='~30 с')
def exp_pairspec_31(p, region=None):
    import re
    out = _run_script(_S('pairspec_31.py'), {}); nums = []
    a = re.search(r'κ = 2e-04, L = 512: .*?отношение ([0-9.]+), ([0-9.]+), ([0-9.]+)', out)
    if a: nums += [num('r1', 'однородно, κ = 2·10⁻⁴: уровень 1 / точная задача', float(a.group(1)), 1.0, 0.02, fmt='{:.3f}'), num('r2', 'уровень 2 / точная', float(a.group(2)), 1.0, 0.02, fmt='{:.3f}'), num('r3', 'уровень 3 / точная', float(a.group(3)), 1.0, 0.02, fmt='{:.3f}')]
    b = re.search(r'κ = 1e-03, L = 128: .*?кристалл/однородно ([0-9.]+)', out)
    if b: nums.append(num('cr', 'кристалл / однородно: нижний уровень пары (κ = 10⁻³)', float(b.group(1)), 0.9875, 0.005, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Каждый уровень шага удвоен (удвоитель дискретного шага); при большом κ — релятивистские поправки (связь не мала против m).']}

@experiment(id='retard11_31', block='Трек 3+1: перенос', title='Запаздывание в 1+1: поле из порядка (½ за событие источника в прошлом конусе, с током) даёт силу ровно ±½ при любом движении источника — в 1+1 поле действует мгновенно точно',
    what='Источник — любая цепочка по свету (ровно с v = 0…0.7, случайно, туда-сюда); φ = ½·(события в прошлом конусе), A = ½·Σ(шаг по x) по тем же событиям; E = −∂ₓφ − ∂ₜA на пробном заряде в 5, 10, 20 шагах.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §363', cost='< 10 с')
def exp_retard11_31(p, region=None):
    import re
    out = _run_script(_S('retard11_31.py'), {}); nums = []
    vals = [float(x) for x in re.findall(r'([+-]0\.\d{3})', out)]
    if vals: nums.append(num('dev', 'наибольшее отклонение |E| от ½ по всем путям и расстояниям', float(max(abs(abs(v) - 0.5) for v in vals)), 0.0, 1e-9, fmt='{:.1e}'))
    return {'numbers': nums, 'series': [], 'notes': ['У света в 1+1 нет своих волн: поле — закон Гаусса, мгновенно. Мгновенное притяжение пары (§359–362) — не приближение.']}

@experiment(id='schwed_31', block='Трек 3+1: перенос', title='Швингер на кристалле полным счётом (точная диагонализация, N ≤ 20): масса Швингера ≈ 0.58 (точно 0.5642); разрыв струны — энергия растёт и выходит на полку, море экранирует заряд',
    what='Стаггерированные фермионы на цепочке среза (кристалл — длины звеньев по Фибоначчи), закон Гаусса из порядка исключён точно; сектор заряда 0 целиком. (1) щель при m = 0 по N и ā; (2) статические заряды ±1 на расстоянии d, m/g = 0.3: V(d) и заряд моря у заряда.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §364', cost='~2 мин')
def exp_schwed_31(p, region=None):
    import re
    out = _run_script(_S('schwed_31.py'), {}); nums = []
    a = re.search(r'однородно ā → 0: μ/g = ([0-9.]+) \(линейно\)', out)
    if a: nums.append(num('mu', 'масса Швингера μ/g, однородно, ā → 0 линейно (точно 0.5642)', float(a.group(1)), 0.5796, 0.01, rel=True, fmt='{:.4f}'))
    b = re.search(r'однородно V\(d\) − V при d = [0-9., ]+: ([0-9., ]+)', out)
    if b:
        V = [float(x) for x in b.group(1).split(',')]
        nums += [num('rise', 'разрыв струны: V(3.6) − V(1.2) — рост по натяжению', V[2] - V[0], 0.843, 0.03, rel=True, fmt='{:.3f}'), num('flat', 'полка: V(7.2) − V(4.8) — после разрыва почти не растёт', V[5] - V[3], 0.076, 0.03, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['N ≤ 20 мало для чистого предела ā → 0 (линейно +2.7 %, квадратично +9.5 %) — длинные срезы: schwmps_31 (тензорные цепочки).']}

@experiment(id='schwmps_31', block='Трек 3+1: перенос', title='Швингер на кристалле тензорными цепочками (DMRG, срезы до 64): масса Швингера 0.568 однородно (+0.7 %), 0.59–0.60 на кристалле (+4…6 %); точно 0.5642',
    what='Тот же гамильтониан, что schwed_31 (сверка на N = 14 до всех знаков), закон Гаусса раскрыт точно по всем парам узлов; щель m = 0 по N = 32, 48, 64 (N → ∞ по 1/N²), затем ā → 0.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §364', cost='~70 мин')
def exp_schwmps_31(p, region=None):
    import re
    out = _run_script(_S('schwmps_31.py'), {'CHECK': '0'}); nums = []
    for tag, key, ref in (('однородно', 'u', 0.5681), ('кристалл ', 'c', 0.5962)):
        m = re.search(tag + r'\s*ā → 0: μ/g = ([0-9.]+) \(квадратично по всем\), ([0-9.]+) \(линейно', out)
        if m: nums.append(num(key, 'масса Швингера μ/g, ' + tag.strip() + ', ā → 0 по трём мелким шагам (точно 0.5642)', float(m.group(2)), ref, 0.01, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['На кристалле две длины звена — поправки решётки больше и предел ā → 0 грубее (+4…6 %); однородно +0.7 %.']}

@experiment(id='qcd11_31', block='Трек 3+1: перенос', title='Цвет на кристалле полным счётом в 1+1: SU(2) и SU(3) с кварками — струна с натяжением ~ C_F, разрыв (цвет кварка переходит от далёкого антикварка к соседу из моря), барион — синглет',
    what='Стаггерированные кварки с N_c цветами на цепочке среза (кристалл — звенья по Фибоначчи), поле цвета исключено законом Гаусса (энергия J_n·(Σ_{k≤n}Q_k)²), полный цвет — синглет; точная диагонализация, сверка с прямой сборкой через генераторы до всех знаков. Статические q, q̄ — узлы без прыжков.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §367', cost='~4 мин')
def exp_qcd11_31(p, region=None):
    import re
    out = _run_script(_S('qcd11_31.py'), {'HAD': '0'}); nums = []
    chk = re.findall(r'прямая сборка с генераторами ([-0-9.]+), [-0-9., ]+/ счёт ([-0-9.]+)', out)
    for k, (a, b) in enumerate(chk): nums.append(num('chk%d' % (k + 2), 'сверка с прямой сборкой SU(%d): разница E₀' % (k + 2), abs(float(a) - float(b)), 0.0, 1e-6, fmt='{:.1e}'))
    sg = re.findall(r'натяжение, пока струна цела: ([0-9.]+) ⇒ σ/\(g²C_F/2\) = ([0-9.]+)', out)
    qq = re.findall(r'⟨Q_q·Q_q̄⟩/C_F \(−1 — струна, 0 — разорвана\) = ([-+0-9., ]+)', out)
    ref = [(0.279, 'SU(2) однородно'), (0.310, 'SU(2) кристалл'), (0.462, 'SU(3) однородно')]
    for (a, b), (r, nm) in zip(sg, ref): nums.append(num('s' + nm.replace(' ', ''), 'натяжение, пока струна цела, ' + nm, float(a), r, 0.02, rel=True, fmt='{:.3f}'))
    if len(qq) >= 3:
        v = [float(x) for x in qq[0].split(',')]; w = [float(x) for x in qq[2].split(',')]
        nums += [num('qq2a', 'SU(2): кварк в паре с антикварком на d = 1 (−1 — струна)', v[0], -0.93, 0.03, fmt='{:+.2f}'), num('qq2b', 'SU(2): после разрыва (d = 8) связь с антикварком', v[-1], 0.0, 0.03, fmt='{:+.2f}'),
                 num('qq3a', 'SU(3): кварк в паре с антикварком на d = 1', w[0], -0.92, 0.03, fmt='{:+.2f}'), num('qq3b', 'SU(3): после разрыва (d = 4)', w[-1], -0.02, 0.03, fmt='{:+.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Срезы короткие (SU(2) — 10 событий, SU(3) — 6; 4 и 8 цветовых состояний на узел): полка V(d) видна грубо, переключение партнёра по цвету — чётко. Массы адронов при ā = 1 — решёточные (барион «на одном событии»), без ā → 0 не сравнивать.']}

@experiment(id='pdecay_31', block='Трек 3+1: перенос', title='A2: распад протона — на ступени Пати — Салама ΔB = 1 запрещён точно (счёт индексов SU(4)); от зерна τ_p ~ 10⁴²–10⁴³ лет (граница 2.4·10³⁴); нейтрино 0.06 эВ — одновременно',
    what='Перебор всех перенормируемых вершин содержимого ступени (ψ, бидублет, пара вакуума Δ_R, Δ_L, калибровочные): барионное число = число ε у SU(4); ε на двух индексах одного симметричного Δ — ноль. Контроль — цветной триплет (6, 1, 1) сразу даёт ΔB = 1. Время жизни — стандартная формула с решёточным элементом W = 0.131 ГэВ².',
    params=[], presets={'как в документе': {}}, ref='track31-doc §368', cost='~1 с')
def exp_pdecay_31(p, region=None):
    import re
    out = _run_script(_S('pdecay_31.py'), {}); nums = []
    a = re.search(r'с нечётным числом ε \(ΔB = ±1\): (\d+)', out)
    if a: nums.append(num('odd', 'вершин ступени с ΔB = ±1', float(a.group(1)), 0, 0.5, fmt='{:.0f}'))
    b = re.search(r'контроль: .*? — вершин с ΔB = ±1 сразу (\d+)', out)
    if b: nums.append(num('ctrl', 'контроль: с цветным триплетом (6,1,1) вершин с ΔB = ±1', float(b.group(1)), 72, 0.5, fmt='{:.0f}'))
    c = re.search(r'зерно, сила связи 4πα\s+τ_p = ([0-9.e+]+) лет', out)
    if c: nums.append(num('tp', 'lg τ_p от операторов зерна (сила 4πα), лет; граница 34.4', np.log10(float(c.group(1))), 43.0, 0.1, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Предпосылки (названы): содержимое ступени — то, что выбрали нейтрино (пара вакуума, §113), и вращения, смешивающие R⁴ и R⁶, не калибровочные ниже зерна (окно — произведение шаров).']}

@experiment(id='mixaudit_31', block='Трек 3+1: перенос', title='М-г: смешивание тяжёлых поколений — аудит девяти простых правил на массах и метках автомата: все три угла сразу не даёт ни одно ✗; V_cb «попадают» 2 — столько же дал бы случай (1.5)',
    what='Каждое правило — одна фраза без свободного числа (корни и отношения масс, метки копий, места поворота C(k), степени Кабиббо); проверка — V_us, V_cb, V_ub вместе, попадание ×1.25; контроль случайности: сколько правил попадало бы в любое число 0.02–0.08.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §371', cost='< 1 с')
def exp_mixaudit_31(p, region=None):
    import re
    out = _run_script(_S('mixaudit_31.py'), {}); nums = []
    a = re.search(r'правил: (\d+); все три угла сразу — (\d+); V_cb отдельно попадают (\d+)', out)
    if a: nums += [num('all', 'правил, дающих все три угла сразу', float(a.group(2)), 0, 0.5, fmt='{:.0f}'), num('cb', 'правил, попадающих только в V_cb', float(a.group(3)), 2, 0.5, fmt='{:.0f}')]
    b = re.search(r'в среднем попадало бы ([0-9.]+)', out)
    if b: nums.append(num('rnd', 'контроль: попаданий в случайное число того же порядка', float(b.group(1)), 1.5, 0.2, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Вывод: V_cb ~ 0.04 — «удобное» число, его задевают многие простые правила; проверять можно только все углы вместе (и фазу CP).']}

QREF = (-0.93, 0.0)                                                                     # эталоны быстрого среза — после первого прогона
@experiment(id='qcdmps_31', block='Трек 3+1: перенос', title='Цвет SU(3) тензорными цепочками: 16 событий со статическими q, q̄ — партнёр кварка по цвету переходит от антикварка к морю к d ≈ 3–4; после разрыва три ровные полки по чётности событий (сумма двух «статический кварк + море»)',
    what='Тот же гамильтониан, что qcd11_31; узел — событие целиком (8 состояний, сохраняется число каждого цвета); поле раскрыто точно автоматом с 2 + N_c² + 1 каналами; одноузловой DMRG с миксером. Сверка с точной диагонализацией (SU(3) 6 событий, SU(2) 8 — со статическими зарядами).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §369', cost='~6 мин (быстрый срез 10 событий; полный — 16 событий, ~27 мин)')
def exp_qcdmps_31(p, region=None):
    import re
    out = _run_script(_S('qcdmps_31.py'), {'S3': '10', 'CHI': '80', 'MEDIA': 'uniform'}); nums = []
    for k, (a, b) in enumerate(re.findall(r'точно ([-0-9.]+) / цепочки ([-0-9.]+)', out)):
        nums.append(num('chk%d' % k, 'сверка с точной диагонализацией (%s): разница E₀' % ('SU(3), 6 событий' if k == 0 else 'SU(2), 8 событий'), abs(float(a) - float(b)), 0.0, 1e-4, fmt='{:.1e}'))
    q = re.findall(r'd = ([0-9.]+): V = ([-0-9.]+), ⟨Q_q·Q_q̄⟩/C_F = ([-+0-9.]+)', out)
    if q:
        nums += [num('q1', 'SU(3), 10 событий: кварк — антикварк на d = 1 (−1 — струна)', float(q[0][2]), QREF[0], 0.03, fmt='{:+.2f}'), num('qN', 'на d = %s (после разрыва)' % q[-1][0], float(q[-1][2]), QREF[1], 0.03, fmt='{:+.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Полный прогон §369 (16 событий, обе среды): python3 qcdmps_31.py с S3=16 CHI=120. Полки после разрыва зависят от чётности событий зарядов — артефакт стаггерированных кварков; их сумма сходится (0.95 + 1.70 ≈ 2 × 1.32).']}

@experiment(id='nucleon11_31', block='Трек 3+1: перенос', title='↺ §387 (nuclight_31): «≈ 1.3» — след массового члена m(−1)ⁿ, ломающего симметрию мезон — барион. Нуклон в 1+1: барион и мезон SU(3) тензорными цепочками — барион/мезон к мелкому шагу 1.06 → 1.23 → 1.27 → 1.28 (χ проверен) при m/g = 0.2; SU(2) → 0.93 (точно 1 по симметрии); мишень τ = 1.618 — режим очень лёгких кварков, ещё не достигнут',
    what='Мезон — первое возбуждение сектора B = 0, барион — основное с N_c лишними кварками (оба синглеты); предел по длине (1/S²), затем по шагу ā = 1, 0.7, 0.5 при m/g = 0.2. Мишень — известный результат: КХД₂ с одним лёгким ароматом = синус-Гордон с β² = 4π/N_c ⇒ M_π/M_B = 2 sin(π/(2(2N_c − 1))): SU(2) — 1, SU(3) — 1/τ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §370', cost='~3 мин (быстрый: один шаг ā = 1, сверка с точной диагонализацией); полный — ~1.5 ч')
def exp_nucleon11_31(p, region=None):
    import re
    out = _run_script(_S('nucleon11_31.py'), {'QUICK': '1', 'NC': '3', 'MEDIA': 'uniform'}); nums = []
    a = re.search(r'ā = 1.0,  8 событий: мезон ([0-9.]+), барион ([0-9.]+)', out)
    if a: nums += [num('mp8', 'SU(3), 8 событий: мезон (точная диагонализация §367: 0.945)', float(a.group(1)), 0.945, 0.002, fmt='{:.4f}'), num('mb8', 'SU(3), 8 событий: барион (точно 0.995)', float(a.group(2)), 0.995, 0.002, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Полный прогон §370: python3 nucleon11_31.py (шаги ā = 1, 0.7, 0.5; обе среды) + ā = 0.35 с χ = 240. На кристалле барион «садится» на выгодное место узора — при этих шагах кристалл не сходится. τ проверять при m/g ≲ 0.02.']}

@experiment(id='winmix_31', block='Трек 3+1: перенос', title='Решающий опыт «частица = малое окно в окне мира»: смешивание как перекрытие окон верха и низа, сдвинутых на событие решётки, — ни один из 19 сдвигов не даёт CKM; |V_ud| ≤ 0.15 при любом сдвиге ✗ ⇒ окна дублета концентричны',
    what='Поколение k — окно радиуса R·τ⁻ᵏ (копия: 5917, 245, 13 меток), состояние — его оболочка; низ — окна в нуле, верх — сдвинуты на вектор s; перебор всех меток мира как сдвигов (19 классов по симметрии); варианты: сдвинуты все окна (А) или только меньшие копии (В).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §374', cost='~10 с')
def exp_winmix_31(p, region=None):
    import re
    out = _run_script(_S('winmix_31.py'), {}); nums = []
    g = re.findall(r'все три угла сразу и \|V_tb\| > 0.95 — (\d+)', out)
    for k, x in enumerate(g): nums.append(num('g%d' % k, 'сдвигов, дающих CKM целиком (%s)' % ('А' if k == 0 else 'В'), float(x), 0, 0.5, fmt='{:.0f}'))
    m = re.findall(r'при любом ненулевом сдвиге: \|V_tb\| ≤ ([0-9.]+), \|V_ud\| ≤ ([0-9.]+)', out)
    if len(m) == 2: nums += [num('tbA', '(А) |V_tb| при любом сдвиге не больше (опыт 0.999)', float(m[0][0]), 0.738, 0.002, fmt='{:.3f}'), num('udB', '(В) |V_ud| при любом сдвиге не больше (опыт 0.974)', float(m[1][1]), 0.154, 0.002, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Сдвиг на событие решётки грубее окна первого поколения (радиус² 0.455 против наименьшего сдвига² 0.382): лёгкие поколения расходятся целиком. По битам сдвига нет вовсе (слабый бит — в толстой тени) ⇒ V = 1: окна дублета концентричны, смешивание — из содержимого окна (обода, текстура), а не из положения.']}

@experiment(id='texmix_31', block='Трек 3+1: перенос', title='М-г: смешивание как разница левых поворотов текстур верха (зеркало) и низа (обода) на общих семействах — углы ≤ 0.012, Кабиббо в 18 раз больше ✗: общие левые семейства + иерархия гасят смешивание',
    what='Y = Σ_k y_k |f_k⟩_L⟨g_k|_R: левые семейства общие (дублет, Грам G), правые — у низа с ободами части 15, у верха по зеркалу в обратном порядке; массы — автомат; V = U_верх†U_низ из Y·Y†. Четыре варианта (с зеркалом/без, с ободами/без, контроль).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §375', cost='< 1 с (после fam3_31)')
def exp_texmix_31(p, region=None):
    import re
    out = _run_script(_S('texmix_31.py'), {}); nums = []
    a = re.search(r'наибольший угол во всех вариантах: ([0-9.]+)', out)
    if a: nums.append(num('max', 'наибольший угол смешивания во всех вариантах (Кабиббо 0.225)', float(a.group(1)), 0.0123, 0.03, rel=True, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Смешивание размера Кабиббо (≈ √(m_d/m_s), §360) требует поворота, соединяющего разные семейства (недиагональная юкава); поворот «на своём семействе» его не даёт.']}

@experiment(id='crossmix_31', block='Трек 3+1: перенос', title='М-г: перекрёстный поворот между соседними копиями, сосчитанный как C(k) — симметричный счёт ≈ корень (ρ 1.03 и 1.10: правило Кабиббо получает смысл), но ослабления 2–3 нет (нужно 0.26) и лестница масс ломается ✗',
    what='Перекрёстное место: тонкое условие одной копии, толстое — другой (два порядка и их среднее); ρ = X/√(C_k C_{k+1}) для пар 245–13 и 5917–245; полная текстура низа с перекрёстными местами — левые углы и массы.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §376', cost='< 1 с (после fam3_31)')
def exp_crossmix_31(p, region=None):
    import re
    out = _run_script(_S('crossmix_31.py'), {}); nums = []
    for tag, key, ref in (('245–13', 'r12', 1.033), ('5917–245', 'r01', 1.103)):
        m = re.search(tag + r'[^|]+\| ρ: D1 ([0-9.]+), D2 ([0-9.]+), D3 ([0-9.]+)', out)
        if m: nums.append(num(key, 'ρ симметричного счёта, пара ' + tag + ' (корень = 1)', float(m.group(3)), ref, 0.003, fmt='{:.3f}'))
    m = re.search(r'симметрично D3\s+θ32 [0-9.]+ \[0.041\]  θ21 [0-9.]+ \[0.225\]  θ31 [0-9.]+ \[0.0037\]  массы ([0-9.]+), ([0-9.]+), ([0-9.]+)', out)
    if m: nums.append(num('m2', 'масса 2-го поколения с перекрёстными местами (без них 198.8)', float(m.group(2)), 54.9, 0.01, rel=True, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Перекрёстных мест столько же, сколько своих: при таком счёте они ломают лестницу масс; ослабления 2–3 относительно 1–2 нет ни в одном порядке.']}

@experiment(id='sortdepth_31', block='Трек 3+1: перенос', title='«Каждый сорт меряет глубину по своим пустым плоскостям» — одно правило для CKM и лептонного сдвига: места электрона = места автомата ✓, но лептон/низ 1.00, 0.73, 1.02 (нужно общее 1.24) ✗; CKM V_ud 0.47, V_cb 0.16, ток неуниверсален ✗',
    what='Глубина состояния — сумма квадратов теней по его пустым плоскостям (таблица битов §295, §311); место поворота — событие, глубокое для L и R; CKM — перекрытие L-оболочек верха и низа (общие c₂, c₃, различие w₂/w₁). Метки — 5917 точных, толстые — Монте-Карло в 4-шаре.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §377', cost='~30 с')
def exp_sortdepth_31(p, region=None):
    import re
    out = _run_script(_S('sortdepth_31.py'), {}); nums = []
    a = re.search(r'лептон/низ C_e/C_низ по поколениям 3, 2, 1: ([0-9.]+), ([0-9.]+), ([0-9.]+)', out)
    if a: nums.append(num('le2', 'лептон/низ во втором поколении (нужно 1.24)', float(a.group(2)), 0.731, 0.01, rel=True, fmt='{:.3f}'))
    b = re.search(r'u: ([0-9.]+)  ([0-9.]+)  ([0-9.]+)\s+c: ([0-9.]+)  ([0-9.]+)  ([0-9.]+)', out)
    if b: nums += [num('ud', '|V_ud| по правилу (опыт 0.974)', float(b.group(1)), 0.4674, 0.01, rel=True, fmt='{:.4f}'), num('cb', '|V_cb| по правилу (опыт 0.041)', float(b.group(6)), 0.1597, 0.01, rel=True, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Любое правило, где глубины верха и низа различаются целой плоскостью, рассогласует лестницы слишком сильно (утечка нормы 70–80 % вместо 2.6 %).']}

@experiment(id='mirrormix_31', block='Трек 3+1: перенос', title='М-г: смешивание из лестницы копий и зеркала верха — два числа кристалла √(C₁/C₀) = 0.183 и √(C₂/C₁) = 0.141: V_us 0.228 (×1.01), V_cb 0.0425 (×1.04), V_ts ×1.06, J ×1.5, V_td ×0.71, V_ub ×2.15 — при фазах (90°, 0°), фазы пока выбор',
    what='Амплитуда перехода между соседними поколениями — корень отношения мест копий (перекрёстные места = корень, §376); низ на копиях 0, 1, 2, верх по зеркалу §349 — на 2, 1, 0; левые повороты «от тяжёлого», V = U_верх†U_низ; фазы верх/низ для пар 2–1 и 3–2 — 0 или 90°. Контроль: 32 варианта (места/массы, зеркало/нет, порядок, фазы).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §378', cost='< 1 с (после fam3_31)')
def exp_mirrormix_31(p, region=None):
    import re
    out = _run_script(_S('mirrormix_31.py'), {}); nums = []
    m = re.search(r'\( 90°,   0°\): us ([0-9.]+) \(×[0-9.]+\)  cb ([0-9.]+) \(×[0-9.]+\)  ub ([0-9.]+)', out)
    if m: nums += [num('us', '|V_us| (опыт 0.2250)', float(m.group(1)), 0.2280, 0.002, rel=True, fmt='{:.4f}'), num('cb', '|V_cb| (опыт 0.0410)', float(m.group(2)), 0.04251, 0.002, rel=True, fmt='{:.4f}'), num('ub', '|V_ub| (опыт 0.00369)', float(m.group(3)), 0.007926, 0.002, rel=True, fmt='{:.5f}')]
    h = re.search(r'вариантов 32; V_us и V_cb оба в 10 % — (\d+)', out)
    if h: nums.append(num('hits', 'контроль: вариантов из 32, где V_us и V_cb оба в 10 %', float(h.group(1)), 2, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Фазы (90° для 2–1, 0° для 3–2) выбраны по опыту из четырёх — это единственная свобода; причины пока нет ☐. V_ub больше опыта в 2.15 раза ✗.']}

@experiment(id='pmns_31', block='Трек 3+1: перенос', title='Решающий тест §378 на лептонах: та же сборка (лептон = низ, дирак ν = верх-зеркало, лестница ν^c τ⁻²⁰) даёт малые углы нейтрино θ₁₂ 13°, θ₂₃ 2.5°, θ₁₃ 0.35° ✗; корни в лестнице вакуума дают большие углы, но ни при какой фазе θ₂₃ и Δm² вместе ✗',
    what='U_e как у низа, U_D как у верха (§378), M_k = M_R·τ⁻²⁰ᵏ; лёгкие m = m_D·M⁻¹·m_Dᵀ; три прочтения правого поворота дирака; затем перекрёстные переходы в лестнице вакуума √(M_k M_k+1)·e^{iφ} с перебором φ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §379', cost='~2 с')
def exp_pmns_31(p, region=None):
    import re
    out = _run_script(_S('pmns_31.py'), {}); nums = []
    m = re.search(r'Л: правого поворота нет\s+θ₁₂\s+([0-9.]+)°\s+θ₂₃\s+([0-9.]+)°\s+θ₁₃\s+([0-9.]+)°', out)
    if m: nums += [num('t12', 'θ₁₂ по сборке §378 (опыт 33.4°)', float(m.group(1)), 13.2, 0.02, rel=True, fmt='{:.1f}'), num('t23', 'θ₂₃ (опыт 49°)', float(m.group(2)), 2.5, 0.05, rel=True, fmt='{:.1f}')]
    h = re.search(r'θ₂₃ ≤ ([0-9.]+)°', out)
    if h: nums.append(num('t23max', 'θ₂₃ при верном отношении Δm², по всем фазам вакуума — не больше', float(h.group(1)), 15, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Лептонное смешивание не продолжает кварковое: у бесцветных (лептоны, вакуум ν^c) есть что-то сверх лестницы копий — там же, где лептонный сдвиг 1.24.']}

@experiment(id='tbmvac_31', block='Трек 3+1: перенос', title='Смешивание нейтрино: «вакуум без метки» (ν^c = 00000 ⇒ демократический вектор) + лептонная CKM из лестницы копий (§378) — θ₁₂ 30.0°, θ₂₃ 46.7°, θ₁₃ 9.4° (опыт 33.4, 49, 8.6), |J| 0.029; μ ↔ τ взято стандартным — зеркало кристалла не подходит',
    what='PMNS = U_e†·U_D·U_вакуум: U_e как у низа, U_D как у верха (П6, §378), U_вакуум — демократический столбец + антисимметричный/симметричный по перестановке Z₂; перебор Z₂ (зеркало 1↔3, μ↔τ, e↔μ) и назначений столбцов массам; контроль — без U_D с фазами U_e (всего 90 вариантов).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §380', cost='< 1 с (после fam3_31)')
def exp_tbmvac_31(p, region=None):
    import re
    out = _run_script(_S('tbmvac_31.py'), {}); nums = []
    m = re.search(r'симм\., демокр\., антисимм\.: θ₁₂ ([0-9.]+)°  θ₂₃ ([0-9.]+)°  θ₁₃ ([0-9.]+)°;  \|J\| = ([0-9.]+)', out)
    if m: nums += [num('t12', 'θ₁₂ (опыт 33.4°)', float(m.group(1)), 30.0, 0.01, rel=True, fmt='{:.1f}'), num('t23', 'θ₂₃ (опыт 49°)', float(m.group(2)), 46.7, 0.01, rel=True, fmt='{:.1f}'),
                   num('t13', 'θ₁₃ (опыт 8.6°)', float(m.group(3)), 9.43, 0.01, rel=True, fmt='{:.2f}'), num('J', '|J| (опыт ~0.02–0.03)', float(m.group(4)), 0.029, 0.02, rel=True, fmt='{:.4f}')]
    h = re.search(r'всего вариантов (\d+); попаданий (\d+)', out)
    if h: nums.append(num('hits', 'попаданий из 90 вариантов', float(h.group(2)), 1, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Демократический столбец — из битов вакуума (ни одного заполненного); два других столбца — по стандартной симметрии μ ↔ τ, которой у кристалла пока нет (его зеркало 1 ↔ 3 даёт неверное) ☐.']}

@experiment(id='mutau_31', block='Трек 3+1: перенос', title='Откуда μ ↔ τ: перекрытия семейств кристалла почти симметричны по 2 ↔ 3 (нарушение 9.5 %; собственный вектор в 2.8° от μ ↔ τ) — вакуум видит семейства только через них; с демократическим вакуумом и лептонной CKM: θ₁₂ 30°, θ₂₃ 46–48°, θ₁₃ 9–11.5° при любом выборе вектора',
    what='G — матрица Грама семейств (миры 5917, 245, 13; §337): G₂₂ = G₃₃ = 1, G₂₃ = 0.40, G₁₂ 0.067 ≈ G₁₃ 0.040. U_вакуум = демократический + собственный вектор G (ортогонализованный) + третий; PMNS = (лептонная CKM §378)·U_вакуум; перебор 36 вариантов.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §381', cost='< 1 с (после fam3_31)')
def exp_mutau_31(p, region=None):
    import re
    out = _run_script(_S('mutau_31.py'), {}); nums = []
    a = re.search(r'нарушение μ ↔ τ: [^=]+= ([0-9.]+)', out)
    if a: nums.append(num('br', 'нарушение μ ↔ τ в перекрытиях семейств (доля)', float(a.group(1)), 0.095, 0.02, rel=True, fmt='{:.3f}'))
    b = re.search(r'λ = 0.601: [^—]+— угол до ближайшего μ ↔ τ-вектора ([0-9.]+)°', out)
    if b: nums.append(num('ang', 'собственный вектор G до μ ↔ τ-вектора, градусы', float(b.group(1)), 2.8, 0.05, rel=True, fmt='{:.1f}'))
    c = re.search(r'G-вектор λ = 1.412, ν₁, ν₂, ν₃ = G2, демокр., третий, с CKM: θ₁₂ ([0-9.]+)°  θ₂₃ ([0-9.]+)°  θ₁₃ ([0-9.]+)°', out)
    if c: nums += [num('t12', 'θ₁₂ (опыт 33.4°)', float(c.group(1)), 30.0, 0.01, rel=True, fmt='{:.1f}'), num('t23', 'θ₂₃ (опыт 49°)', float(c.group(2)), 46.4, 0.01, rel=True, fmt='{:.1f}'), num('t13', 'θ₁₃ (опыт 8.6°)', float(c.group(3)), 9.08, 0.01, rel=True, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['μ ↔ τ — свойство перекрытий семейств (миры 5917 и 245 — «полные», с нитями и морем; мир 13 — почти точка), а не зеркала (зеркало — симметрия лестницы масс, не перекрытий).']}

@experiment(id='leptshift_31', block='Трек 3+1: перенос', title='Лептонный сдвиг ×1.24: зерно лестницы = наведённое зерно цветовой орбиты её поворота (низ 3 ↔ 3̄ — 6 цветных компонент, e и пара ν^c — 2 бесцветные; верх и дирак ν — по зеркалу на лестнице низа) — девять масс + m₃ одним множителем ×1.055, разброс ×1.014 (без правила ×1.14)',
    what='Наведённые зёрна §361 (adcolor_31): цветные 6.844·10¹⁷, бесцветные 8.445·10¹⁷ ГэВ; кварки — по цветному, заряженные лептоны и M_R — по бесцветному, дирак ν = верх — по цветному (зеркало); сравнение девяти масс и m₃ с опытом; контроли — одно зерно, чтения 3 и 4 §361, дирак ν по бесцветному.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §382', cost='~2 с')
def exp_leptshift_31(p, region=None):
    import re
    out = _run_script(_S('leptshift_31.py'), {}); nums = []
    m = re.search(r'ПРАВИЛО: зерно цветовой орбиты поворота[^|]+\| m₃ ×([0-9.]+) \| общий множитель ×([0-9.]+), разброс десяти ×([0-9.]+)', out)
    if m: nums += [num('sp', 'разброс десяти чисел (девять масс + m₃) по правилу', float(m.group(3)), 1.014, 0.003, fmt='{:.3f}'), num('f', 'общий множитель (нормировка зерна)', float(m.group(2)), 1.055, 0.003, fmt='{:.3f}')]
    b = re.search(r'одно зерно для всех[^|]+\| m₃ ×[0-9.]+ \| общий множитель ×[0-9.]+, разброс десяти ×([0-9.]+)', out)
    if b: nums.append(num('sp0', 'разброс без правила (одно зерно)', float(b.group(1)), 1.140, 0.003, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Зёрна групп взяты из прогона adcolor_31 (§361, расчётная сессия); общий множитель 1.055 — абсолютная нормировка зерна, её 4D-регуляторы двигают на ±9 %.']}

@experiment(id='nuB_31', block='Трек 3+1: перенос', title='А2-нейтрино: при составе B (схождение связей 1.2·10¹⁶ — выше границы протона) M_R = 9·10¹⁰ ⇒ m_ν₃ ≈ 60–100 эВ — нужно M_R ~ 10¹⁴',
    what='m_D(ν₃) = m_t, поднятая бегом СМ к M_R; майорановская масса f·M_R (f = 1).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §149', cost='~1 с')
def exp_nuB_31(p, region=None):
    import re
    out = _run_script(_S('nuB_31.py'), {}); nums = []
    m = re.search(r'M_R = 9\.11e\+10 ГэВ: .*?m_ν₃ = ([0-9.]+) эВ', out)
    if m: nums.append(num('mnu', 'm_ν₃ при составе B, эВ (опыт 0.05)', float(m.group(1)), 96.2, 1.0, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': []}

@experiment(id='fam3_31', block='Трек 3+1: перенос', title='Текстура лептон/низ точно: семейства миров 5917, 245, 13 — скаляр × рамка (мир 13: обод 48/49; мир 245: амплитуды 73 : 78 : 156 : 42 : 312), перекрытия 0.398, 0.067, 0.040; массы — дополнения Шура (ортогонализация от тяжёлого), часть 15 на трёх ободах со знаком по уровню (−, +, −) ⇒ лептон/низ 1.19, 3.27, 0.319; инвариант бега (μ/e)/(s/d) 10.25 против опыта 10.61 (по диагонали §316 — 13.66)',
    what='Нули оператора §192 на трёх мирах (мир 5917 — по 64 секторам поворотов); матрицы профилей по 19 типам меток; отношения главных миноров c = G + клебш·(обода) и G.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §345', cost='~90 с первый раз (нули мира 5917), затем 1 с')
def exp_fam3_31(p, region=None):
    import re
    out = _run_script(_S('fam3_31.py'), {}); nums = []
    m = re.search(r'перекрытия семейств G: 5917–245 ([0-9.]+), 245–13 ([0-9.]+)', out)
    if m: nums += [num('g01', 'перекрытие семейств 5917–245', float(m.group(1)), 0.3983, 0.0005, fmt='{:.4f}'), num('g12', 'перекрытие семейств 245–13', float(m.group(2)), 0.0671, 0.0005, fmt='{:.4f}')]
    m = re.search(r'вес обода ([0-9.]+) \(48/49', out)
    if m: nums.append(num('w13', 'вес семейства 13 на своём ободе (точно 48/49)', float(m.group(1)), 48 / 49, 1e-6, fmt='{:.6f}'))
    m = re.search(r'Шур, три обода:\s+F низ ([0-9.]+) ([0-9.]+) ([0-9.]+) \| F лептон ([0-9.]+) ([0-9.]+) ([0-9.]+) \| лептон/низ ([0-9.]+) ([0-9.]+) ([0-9.]+) \| \(F_μ/F_e\)/\(F_s/F_d\) = ([0-9.]+)', out)
    if m:
        v = [float(x) for x in m.groups()]
        nums += [num('fs', 'F низа, второе поколение (s)', v[1], 0.5875, 0.0005, fmt='{:.4f}'), num('fmu', 'F лептона, второе поколение (μ)', v[4], 1.9231, 0.0005, fmt='{:.4f}'),
                 num('lq3', 'лептон/низ, третье поколение (τ/b)', v[6], 1.1905, 0.001, fmt='{:.4f}'), num('lq2', 'лептон/низ, второе (μ/s)', v[7], 3.2732, 0.002, fmt='{:.4f}'),
                 num('lq1', 'лептон/низ, первое (e/d)', v[8], 0.3193, 0.0005, fmt='{:.4f}'), num('inv', 'инвариант бега (μ/e)/(s/d) (опыт 10.61 ± 0.2)', v[9], 10.25, 0.02, fmt='{:.2f}')]
    m = re.search(r'диагональ, два обода \(§316\):.*?\(F_μ/F_e\)/\(F_s/F_d\) = ([0-9.]+)', out)
    if m: nums.append(num('invd', 'тот же инвариант по диагонали §316', float(m.group(1)), 13.66, 0.02, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['третий (внешний) обод и знак (−, +, −) выбраны по τ/b; правило §330 для него — см. rim3sea_31']}

@experiment(id='ladderc_31', block='Трек 3+1: перенос', title='Точная лестница поколений: C(k) = Σ по меткам подмира доли толстых событий метки со слабой плоскостью в круге R/τᵏ = 5917, 198.77, 3.929 (ступени ×29.77, ×50.59 — τ^7.05, τ^8.15 вместо τ⁸ дважды); шесть масс низа и лептонов одной шкалой и одним масштабом M_C = 10^8.42 — ск. 1.2 % (формула §316 — 21 %); на высоком масштабе — общий множитель лептонов 1.24 (10^13.57)',
    what='Правило «6 + 2» (§318) без непрерывного предела: метка в подмире k, доля круга в 4-шаре своей метки P₁(u) = 2u − u²; текстура — fam3_31; опыт — бегущие юкавы СМ (arXiv:2510.01312).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §338', cost='~2 с (после fam3_31)')
def exp_ladderc_31(p, region=None):
    import re
    out = _run_script(_S('masses11_31.py'), {}); nums = []
    m = re.search(r'лестница: C\(k\) = ([0-9.]+), ([0-9.]+), ([0-9.]+); ступени ×([0-9.]+), ×([0-9.]+)', out)
    if m: nums += [num('c1', 'C(1) — второе поколение (245 меток)', float(m.group(2)), 198.767, 0.005, fmt='{:.3f}'), num('c2', 'C(2) — первое поколение (13 меток)', float(m.group(3)), 3.9294, 0.0005, fmt='{:.4f}'),
                   num('s1', 'ступень третье → второе (опыт части 10: 28.8–30.3)', float(m.group(4)), 29.77, 0.02, fmt='{:.2f}'), num('s2', 'ступень второе → первое (опыт 50.9 ± 0.9)', float(m.group(5)), 50.59, 0.02, fmt='{:.2f}')]
    m = re.search(r'C\(k\), Шур, три обода:\s+lg M_C =\s+([0-9.]+) \|.*?ск\. ([0-9.]+) %', out)
    if m: nums += [num('lgmc', 'lg M_C, где лептон и кварк одно (ГэВ)', float(m.group(1)), 8.42, 0.03, fmt='{:.2f}'), num('rms6', 'шесть масс: ск. отклонение, %', float(m.group(2)), 1.2, 0.15, fmt='{:.1f}')]
    m = re.search(r'τ⁸, диагональ, два обода \(§316\):.*?ск\. ([0-9.]+) %', out)
    if m: nums.append(num('old6', 'шесть масс формулой §316 (τ⁸, диагональ), %', float(m.group(1)), 21.3, 0.5, fmt='{:.1f}'))
    m = re.search(r'10\^13\.57 f = ([0-9.]+)', out)
    if m: nums.append(num('f', 'общий множитель лептонов при 10^13.57', float(m.group(1)), 1.241, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['подобрано: шкала κ, масштаб M_C (или множитель f); C(k) выбран из ~15 точных счётов; третий обод — по τ/b']}

@experiment(id='nine_31', block='Трек 3+1: перенос', title='Девять масс на точной лестнице: низ и лептоны κ·C(k)·F, верх κ·(2/3)·10^(2−k)·C(k) — ск. 1.0 %, худшее 2 % (при M_C = 10^8.42; при 10^13.57 с множителем лептонов 1.23 — 1.2 %); у верха обе ступени дают один множитель на поколение (9.87 и 10.02; инвариант бега c/u — 10.00 ± 0.30), «зритель τ⁴» (§318) — 18 %; числа 2/3 и 10 найдены, не выведены ◐',
    what='Лестница C(k) (ladderc_31), текстура (fam3_31); верх без части 15; сравнение с бегущими юкавами СМ при M_Z … 10¹⁶ ГэВ (arXiv:2510.01312).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §339', cost='~2 с (после fam3_31)')
def exp_nine_31(p, region=None):
    import re
    out = _run_script(_S('masses11_31.py'), {}); nums = []
    m = re.search(r'10\^[0-9.]+, f = 1\.000, κ = ([0-9.e+-]+): .*?ск\. ([0-9.]+) %, худшее ([0-9.]+) %', out)
    if m: nums += [num('rms9', 'девять масс при M_C: ск. отклонение, %', float(m.group(2)), 1.0, 0.15, fmt='{:.1f}'), num('worst', 'худшее отклонение, %', float(m.group(3)), 2.0, 0.3, fmt='{:.1f}'),
                   num('kap', 'шкала κ (юкава на единицу C при M_C), 10⁻⁶', 1e6 * float(m.group(1)), 1.543, 0.01, fmt='{:.3f}')]
    m = re.search(r'y_u/C = \S+ \S+ \S+ \| q = ([0-9.]+), ([0-9.]+) \| верх/низ\(10\) = ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums += [num('q1', 'множитель верха на поколение, ступень 3 → 2 (при M_C)', float(m.group(1)), 9.87, 0.03, fmt='{:.2f}'), num('q2', 'то же, ступень 2 → 1', float(m.group(2)), 10.02, 0.03, fmt='{:.2f}'),
                   num('ud', 'верх/низ(часть 10) в первом поколении (2/3)', float(m.group(5)), 0.665, 0.005, fmt='{:.3f}')]
    m = re.search(r'q\(2→1\) = ([0-9.]+)', out)
    if m: nums.append(num('qinv', 'q по инварианту бега c/u', float(m.group(1)), 10.00, 0.03, fmt='{:.2f}'))
    m = re.search(r'10\^13\.57, f = ([0-9.]+), κ = \S+ опыт/модель.*?ск\. ([0-9.]+) %', out)
    if m: nums += [num('f9', 'множитель лептонов при 10^13.57 (девять масс)', float(m.group(1)), 1.230, 0.005, fmt='{:.3f}'), num('rms9h', 'девять масс при 10^13.57 с множителем, %', float(m.group(2)), 1.2, 0.15, fmt='{:.1f}')]
    m = re.search(r'«зритель τ⁴» \(§318\)\s+([0-9.]+) %', out)
    if m: nums.append(num('tau4', 'девять масс с правилом «зритель τ⁴», %', float(m.group(1)), 17.9, 0.5, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['подобрано: κ, M_C (или f), 2/3 и 10 у верха; C(k) — один из ~15 счётов; третий обод — по τ/b; независимых проверок пять на девять масс']}

@experiment(id='nulad_31', block='Трек 3+1: перенос', title='Нейтрино с настоящей лестницей верха: дираковская часть = верх, правые ∝ τ^(−20k) ⇒ m₃/m₂ = (t/c)²/τ²⁰ = 5.7–6.1, Δm²₂₁ = 6.7–7.7·10⁻⁵ эВ² (опыт 7.41; со ступенью τ¹² у верха было 5.2), m₁ ≈ 0.5 мэВ, Σ = 59 мэВ',
    what='Качели m_ν = m_D²/M_R по поколениям; t/c и c/u — бегущие юкавы СМ при 10^8.42, 10¹², 10¹⁴ ГэВ; m₃ из Δm²₃₁ = 2.507·10⁻³ эВ².',
    params=[], presets={'как в документе': {}}, ref='track31-doc §340', cost='~2 с (после fam3_31)')
def exp_nulad_31(p, region=None):
    import re
    out = _run_script(_S('masses11_31.py'), {}); nums = []
    v = re.findall(r't/c при 10\^([0-9.]+): m₃/m₂ = ([0-9.]+), m₂/m₁ = ([0-9.]+) ⇒ m = [0-9.]+, [0-9.]+, ([0-9.]+) мэВ; Δm²₂₁ = ([0-9.]+)', out)
    if len(v) == 3:
        nums += [num('d21a', 'Δm²₂₁ при t/c на M_C, 10⁻⁵ эВ² (опыт 7.41 ± 0.21)', float(v[0][4]), 7.68, 0.05, fmt='{:.2f}'), num('d21b', 'Δm²₂₁ при t/c на 10¹⁴ ГэВ', float(v[2][4]), 6.71, 0.05, fmt='{:.2f}'),
                 num('r32', 'm₃/m₂ при t/c на 10¹² ГэВ (опыт 5.8 при m₁ → 0)', float(v[1][1]), 5.97, 0.03, fmt='{:.2f}'), num('m1', 'm₁, мэВ', float(v[0][3]), 0.52, 0.02, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['масштаб M_R и ступень τ²⁰ правых нейтрино — из §295, §322; смешивание нейтрино не считается']}

@experiment(id='meet2_31', block='Трек 3+1: перенос', title='C(k) как две встречи через вакуум: сумма по меткам подмира произведения толстых долей «до» и «после» на одной метке равна C(k) точно — при трёх уточнениях к §333 (цвет — подмир, а не плоскости; метка общая; мера по меткам); (P, E, I) воспроизводит §333 (0.9, 4.5); у низа и лептонов толстое условие только у одного состояния — независимость встреч не проверяется; у верха та же конструкция даёт ×47, ×585 (бикруг) против опыта ×294, ×506 — первая ступень ✗',
    what='Точные доли (толстая тень — 4-шар метки, метки — 5917 точек) при 12 сочетаниях: цвет P/B/W, мера E/L, метка I/C; сорта по §318.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §341', cost='~2 с (после fam3_31)')
def exp_meet2_31(p, region=None):
    import re
    out = _run_script(_S('meet2_31.py'), {}); nums = []
    m = re.search(r'\(P, E, I\): лептон\s+([0-9.]+)\s+([0-9.]+) \| низ\s+([0-9.]+)\s+([0-9.]+)', out)
    if m: nums += [num('pei1', '(P, E, I) = §333: низ, ступень 0→1 (winprof_31: 0.85)', float(m.group(3)), 0.89, 0.02, fmt='{:.2f}'), num('pei2', '(P, E, I): низ, ступень 1→2 (winprof_31: 4.47)', float(m.group(4)), 4.49, 0.02, fmt='{:.2f}')]
    m = re.search(r'\(W, L, C\): лептон\s+([0-9.]+)\s+([0-9.]+) \| низ\s+([0-9.]+)\s+([0-9.]+) \| верх \(бикруг\)\s+([0-9.]+)\s+([0-9.]+)', out)
    if m:
        v = [float(x) for x in m.groups()]
        nums += [num('wlc1', '(W, L, C): лептон = низ, ступень 0→1 (шаги τ; C(k): 7.05)', v[0], 7.05, 0.01, fmt='{:.2f}'), num('wlc2', '(W, L, C): ступень 1→2 (C(k): 8.15)', v[1], 8.15, 0.01, fmt='{:.2f}'),
                 num('lq', '(W, L, C): лептон − низ на первой ступени', v[0] - v[2], 0.0, 0.005, fmt='{:.3f}'), num('up1', '(W, L, C): верх, ступень 0→1 (опыт 11.8–11.9)', v[4], 8.01, 0.02, fmt='{:.2f}'), num('up2', '(W, L, C): верх, ступень 1→2 (опыт 12.94)', v[5], 13.24, 0.02, fmt='{:.2f}')]
    m = re.search(r'сверка: \(W, L, C\) у лептона × число меток = [0-9.]+, ([0-9.]+), ([0-9.]+)', out)
    if m: nums.append(num('c1', '(W, L, C) × число меток = C(1)', float(m.group(1)), 198.767, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['три выбора (W, L, C) из двенадцати сочетаний выделены цветом и «поколение = семейство» (§328–329), но и совпадением с опытом']}

@experiment(id='spect10_31', block='Трек 3+1: перенос', title='Откуда ×10 на поколение у верха: множитель — чистая степень глубины (9.87 и 10.02 на M_C, 10.18 и 10.01 на M_PS; от числа меток не зависит, a = 0.07 ± 0.14), инвариант бега 10.0 ± 0.3 = τ^4.79; τ⁴ (§318) и τ⁵ исключены (−19 σ, +6 σ), не различить 10, π², (3/2)τ⁴; точный счёт двух встреч насыщается на первой ступени (×47–90 вместо ×294), со сдвигом вакуумных плоскостей на уровень — первая ×301 ✓, вторая ×613 ✗ — вывода нет ☐',
    what='y_верх(k)/C(k) по бегущим юкавам (arXiv:2510.01312); кандидаты на число; точные доли Q (круг) × u^c (бикруг, 4-шар) на глубине k + δ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §342', cost='~2 с (после fam3_31)')
def exp_spect10_31(p, region=None):
    import re
    out = _run_script(_S('spect10_31.py'), {}); nums = []
    m = re.search(r'10\^13\.57 q = ([0-9.]+) ± [0-9.]+, ([0-9.]+)', out)
    if m: nums += [num('q1', 'q на M_PS, ступень 3→2', float(m.group(1)), 10.18, 0.03, fmt='{:.2f}'), num('q2', 'q, ступень 2→1 (инвариант бега)', float(m.group(2)), 10.01, 0.03, fmt='{:.2f}')]
    m = re.search(r'a = ([-+0-9.]+) ± ([0-9.]+)', out)
    if m: nums.append(num('a', 'показатель зависимости от числа меток (совместим с нулём, ± 0.14)', float(m.group(1)), 0.07, 0.02, fmt='{:+.2f}'))
    m = re.search(r'бикруг\s+δ = 1: ×([0-9.]+), ×([0-9.]+)', out)
    if m: nums += [num('d1a', 'две встречи, вакуумные плоскости на уровень глубже: ступень 3→2 (опыт 294)', float(m.group(1)), 301.0, 0.5, fmt='{:.1f}'), num('d1b', 'то же, ступень 2→1 (опыт 506)', float(m.group(2)), 613.1, 0.5, fmt='{:.1f}')]
    m = re.search(r'абсолютные доли \(чистая степень τ⁻⁴ᵏ\): ×([0-9.]+), ×([0-9.]+)', out)
    if m: nums.append(num('abs2', 'чистая степень τ⁴ на зрителя: ступень 2→1 (опыт 506)', float(m.group(2)), 346.7, 0.5, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['числа 10 и 2/3 у верха — из опыта; здесь только границы и исключённые варианты']}

@experiment(id='scale11_31', block='Трек 3+1: перенос', title='Точная лестница со шкалой §325 без подгонки: уровень первого поколения κ·C(2) = M_зерна·τ^(−99.98) при M_PS = 10^13.57 (зерно 6.5·10¹⁷; 100.05 при 10^14.5, 99.48 при M_C = 10^8.42); девять абсолютных масс без свободной шкалы — кварки 0.97–1.01, лептоны 0.79–0.82 (тот же множитель 1.23); с ним среднее ×0.990, разброс ×1.012, худшее ×1.03; t-кварк на 76.07 ступени (опыт 76.01)',
    what='κ по девяти массам на точной лестнице (nine_31) против M_зерна·τ⁻¹⁰⁰ (§325); масса на масштабе μ — y·v/√2, v = 246.22 ГэВ; юкавы — arXiv:2510.01312.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §343', cost='~2 с (после fam3_31)')
def exp_scale11_31(p, region=None):
    import re
    out = _run_script(_S('scale11_31.py'), {}); nums = []
    m = re.search(r'M_PS = 10\^13\.57, множитель лептонов:\s+f = ([0-9.]+), κ = \S+ a₁ = ([0-9.]+) МэВ ⇒ n = log_τ\(M_зерна/a₁\) = ([0-9.]+)', out)
    if m: nums += [num('n', 'номер ступени первого поколения при M_PS (гипотеза 100, §325)', float(m.group(3)), 99.98, 0.03, fmt='{:.2f}'), num('a1', 'уровень первого поколения a₁ при M_PS, МэВ (M_зерна·τ⁻¹⁰⁰ = 0.8206)', float(m.group(2)), 0.8289, 0.002, fmt='{:.4f}')]
    m = re.search(r'M_C = 10\^[0-9.]+, без множителя:.*?n = log_τ\(M_зерна/a₁\) = ([0-9.]+)', out)
    if m: nums.append(num('nc', 'то же при M_C = 10^8.42', float(m.group(1)), 99.48, 0.03, fmt='{:.2f}'))
    m = re.search(r'с множителем лептонов 1\.23 \(§339\):.*?среднее ×([0-9.]+), разброс ×([0-9.]+), худшее ×([0-9.]+)', out)
    if m: nums += [num('mean', 'девять абсолютных масс без свободной шкалы: среднее модель/опыт', float(m.group(1)), 0.990, 0.005, fmt='{:.3f}'), num('sp', 'разброс', float(m.group(2)), 1.012, 0.003, fmt='{:.3f}'), num('worst', 'худшее', float(m.group(3)), 1.03, 0.01, fmt='{:.2f}')]
    m = re.search(r'одно число 3/2:.*?среднее ×([0-9.]+), разброс ×([0-9.]+), худшее ×([0-9.]+)', out)
    if m: nums += [num('mean32', 'то же с одним числом 3/2 (верх τ⁴·(3/2) на поколение, лептоны ×√(3/2)): среднее', float(m.group(1)), 0.998, 0.005, fmt='{:.3f}'), num('sp32', 'разброс', float(m.group(2)), 1.018, 0.003, fmt='{:.3f}')]
    m = re.search(r'по лестнице n_t = .*? = ([0-9.]+); по опыту при M_PS m_t = [0-9.]+ ГэВ ⇒ n_t = ([0-9.]+)', out)
    if m: nums += [num('nt', 't-кварк: ступень по лестнице', float(m.group(1)), 76.07, 0.02, fmt='{:.2f}'), num('nte', 't-кварк: ступень по опыту при M_PS', float(m.group(2)), 76.01, 0.03, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['M_зерна = 6.5·10¹⁷ ГэВ — из §205 (вилка 4.8–6.5·10¹⁷ ⇒ n = 99.35–99.98); множитель лептонов 1.23 и числа 2/3, 10 у верха — подобраны']}

@experiment(id='rim3sea_31', block='Трек 3+1: перенос', title='Обода по правилу §330 на трёх ободах: море всего кристалла (5917 меток, фаза 0°) подтверждает противоположный знак ободов 1.146 и 0.382 (+5·10⁻⁴) и независимость от общего знака (точно), но внешний обод 3.000 ставит против обода 0.382, а не чередованием: (+, +, −) ниже (−, +, −) на 0.18, минимум — (−, +, +) с узором не Дж. — Я. ✗; попарно все пары ободов хотят противоположных знаков (связи: 3.000–0.382 +0.097, 3.000–1.146 +0.005, 1.146–0.382 +0.0003) — тройка фрустрирована; сильную связь несёт тип меток (τ, τ⁻¹) обода 3.000 (+0.095; на нём 98 % веса семейства 5917 на ободе), и с типом (1, 1, 1) того же обода он тоже хочет разных знаков (+0.047); множитель лептонов при 10^13.57 не уходит ни в одной расстановке: два обода 1.14, 1.22, 1.22; чередование 1.23, 1.26, 1.22 (общий 1.235); выбор моря (+, +, −) — 1.07, 1.20, 1.22',
    what='Энергия BdG по Намбу, блочно по 64 секторам поворотов (сверка с плотным счётом на мире 245); Δ = a·U + a·β·(s₀P₃.₀₀₀ + s₁P₁.₁₄₆ + s₂P₀.₃₈₂)·UJ, a = 0.3, β = 1; при знаках ±1 энергия точно раскладывается на попарные связи, E = E₀ + Σ J·s·s′; обод 3.000 — и целиком, и по двум типам меток; лептон/низ — дополнения Шура (fam3_31).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §344', cost='~11 мин')
def exp_rim3sea_31(p, region=None):
    import re
    out = _run_script(_S('rim3sea_31.py'), {'PHASES': '0'}); nums = []
    m = re.search(r'сверка, мир 245, φ =  0°: плотно ([-0-9.]+), секторами ([-0-9.]+)', out)
    if m: nums += [num('chk', 'сверка машины: мир 245 секторами (rim15_31: −7.815)', float(m.group(2)), -7.815221, 1e-5, fmt='{:.6f}'), num('chkd', 'секторами − плотно', float(m.group(2)) - float(m.group(1)), 0.0, 1e-8, fmt='{:.1e}')]
    m = re.search(r'фаза  0°: два обода — E\(0,\+,\+\) − E\(0,\+,−\) = ([-+0-9.e]+) .*?общий знак: E\(\+,−,\+\) − E\(−,\+,−\) = ([-+0-9.e]+)', out)
    if m: nums += [num('two', 'два обода: E(одинаковый) − E(противоположный), ×10⁻⁴ (> 0 — Дж. — Я., §330)', 1e4 * float(m.group(1)), 5.22, 0.05, fmt='{:.2f}'), num('sym', 'общий знак: разность энергий', float(m.group(2)), 0.0, 1e-8, fmt='{:.1e}')]
    m = re.search(r'фаза  0°: внешний обод — E\(\+,\+,−\) − E\(−,\+,−\) = ([-+0-9.e]+) .*?\(−, \+, \+\) ([-+0-9.e]+)', out)
    if m: nums += [num('out', 'внешний обод: E(как 1.146) − E(чередование) (< 0 — чередование не выбрано)', float(m.group(1)), -0.184, 0.002, fmt='{:.3f}'), num('min', 'минимум моря (−, +, +) относительно чередования', float(m.group(2)), -0.193, 0.002, fmt='{:.3f}')]
    for key, pat, mref, sref in (('alt', r'знаки \(−, \+, −\)', 1.235, 1.012), ('sea', r'знаки \(\+, \+, −\)', 1.157, 1.061), ('two', r'знаки \(0, \+, −\)', 1.195, 1.031)):
        m = re.search(pat + r': лептон/низ .*?средний ([0-9.]+), разброс ×([0-9.]+)', out)
        if m: nums += [num('f' + key, 'множитель лептонов при 10^13.57, %s: средний' % {'alt': 'чередование', 'sea': 'выбор моря (+, +, −)', 'two': 'два обода'}[key], float(m.group(1)), mref, 0.005, fmt='{:.3f}'),
                       num('s' + key, 'то же: разброс по поколениям', float(m.group(2)), sref, 0.003, fmt='{:.3f}')]
    m = re.search(r'фаза  0°: попарные связи трёх ободов.*?J\(3\.000–0\.382\) = ([-+0-9.]+), J\(3\.000–1\.146\) = ([-+0-9.]+), J\(1\.146–0\.382\) = ([-+0-9.]+)', out)
    if m: nums += [num('j02', 'связь ободов 3.000–0.382 (J > 0 — выгоден противоположный знак)', float(m.group(1)), 0.0968, 0.0005, fmt='{:+.4f}'), num('j01', 'связь 3.000–1.146', float(m.group(2)), 0.0047, 0.0002, fmt='{:+.4f}'),
                   num('j12', 'связь 1.146–0.382, ×10⁻⁴', 1e4 * float(m.group(3)), 3.4, 0.2, fmt='{:+.1f}')]
    m = re.search(r'фаза  0°: обод 3\.000 по типам меток: J\(\(τ, τ⁻¹\)–0\.382\) = ([-+0-9.]+), J\(\(1, 1, 1\)–0\.382\) = ([-+0-9.]+), J\(\(τ, τ⁻¹\)–1\.146\) = ([-+0-9.]+), J\(\(1, 1, 1\)–1\.146\) = ([-+0-9.]+), J\(\(τ, τ⁻¹\)–\(1, 1, 1\)\) = ([-+0-9.]+)', out)
    if m: nums += [num('jT', 'обод 3.000 по типам меток: связь (τ, τ⁻¹)–0.382', float(m.group(1)), 0.0950, 0.0005, fmt='{:+.4f}'), num('jO', 'связь (1, 1, 1)–0.382', float(m.group(2)), 0.0018, 0.0002, fmt='{:+.4f}'),
                   num('jTO', 'связь (τ, τ⁻¹)–(1, 1, 1) внутри обода 3.000', float(m.group(5)), 0.0474, 0.0005, fmt='{:+.4f}')]
    m = re.search(r'из них на метках \(τ, τ⁻¹\) [0-9.]+ \(([0-9.]+) %\)', out)
    if m: nums.append(num('wT', 'доля веса семейства 5917 на ободе 3.000, лежащая на метках (τ, τ⁻¹), %', float(m.group(1)), 97.8, 0.2, fmt='{:.1f}'))
    m = re.search(r'по типам (\([^)]*\)): от минимума \+0\.0000', out); m2 = re.search(r'по типам \(−, \+, \+, −\): от минимума ([-+0-9.]+)', out)
    if m and m2: nums += [num('min4', 'минимум из восьми расстановок по типам — (−, +, +, +): тип (τ, τ⁻¹) против трёх остальных (1 — да)', float(m.group(1) == '(−, +, +, +)'), 1.0, 0.1, fmt='{:.0f}'),
                          num('alt4', 'чередование на типе (τ, τ⁻¹) — расстановка (−, +, +, −) — выше минимума на', float(m2.group(1)), 0.186, 0.002, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['амплитуда спаривания a = 0.3 и вес β = 1 заданы; при a = 0.1 порядок расстановок тот же (+5.8·10⁻⁵; −0.019; −0.022; связи +0.0111, +0.0014, +0.00003; по типам +0.0108, +0.0002, +0.0056), при фазе 90° внешний обод — так же, а два внутренних — одинаковый знак (−9.9·10⁻⁵)']}

@experiment(id='seaprof_31', block='Трек 3+1: перенос', title='Какой профиль части 15 выбирает море (все 19 типов меток): при фазе 0° море BdG — точно два дираковских моря с потенциалами ±(a − c·p·J), часть 10 двигает только нули (ΔE = −4a, щель над нулями 0.380), часть 15 — потенциал, связанный с B−L; выигрыш на метку решает число нитей через метку: тип (τ⁻¹, τ) на краю окна — −0.536 (2 нити) против −0.21…−0.35 у остальных; главная форма (λ = −0.539) на 99 % сидит на этом типе, а обода 1.146 и 0.382 море не выделяет (−0.270 и −0.220 при равномерном профиле −0.241) ✗; в собственных морях малых миров обод 0.382 — первая форма ✓, обод 1.146 — вторая (первая — метки (1) с одной нитью); текстура главной формы Дж. — Я. не даёт ✗',
    what='Второй порядок по части 15 на фоне части 10 (запись двумя морями — точная; сверка с точными энергиями §344); формы обобщённой задачи (q, N) на 19 типах меток, на 38 классах полной симметрии и на 193 орбитах поворотов; собственные моря миров 245 и 13 — плотно.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §347', cost='~3 мин')
def exp_seaprof_31(p, region=None):
    import re
    out = _run_script(_S('seaprof_31.py'), {}); nums = []
    m = re.search(r'запись, мир 245, обода \(\+, −\):.*?BdG ([-0-9.]+), два моря H ± A ([-0-9.]+) \(расхождение ([-+0-9.e]+)\)', out)
    if m: nums += [num('ident', 'запись: BdG минус два моря H ± A (мир 245)', float(m.group(1)) - float(m.group(2)), 0.0, 1e-8, fmt='{:.1e}'), num('bdg', 'энергия BdG, мир 245, обода (+, −)', float(m.group(1)), -8.067345, 1e-5, fmt='{:.6f}')]
    m = re.search(r'всё море: уровней (\d+), нулей (\d+), щель над нулями ([0-9.]+)', out)
    if m: nums += [num('zeros', 'нулей у H на всём кристалле', float(m.group(2)), 8, 0.1, fmt='{:.0f}'), num('gap', 'щель над нулями (часть 10 при a < щели двигает только нули: ΔE = −4a)', float(m.group(3)), 0.379638, 1e-5, fmt='{:.6f}')]
    m = re.search(r'сверка с §344: точная энергия двух ободов \(0, \+, −\) двумя морями ([-0-9.]+)', out)
    if m: nums.append(num('ex', 'точная энергия двух ободов (0, +, −) двумя морями (§344 по Намбу: −5.319396)', float(m.group(1)), -5.319396, 3e-6, fmt='{:.6f}'))
    m = re.search(r'один тип \(τ⁻¹, τ\) при весе 1: q_XX/N = ([-0-9.]+), точно ([-0-9.]+)', out)
    if m: nums += [num('qT', 'выигрыш на метку типа (τ⁻¹, τ), второй порядок (2 нити через метку)', float(m.group(1)), -0.5357, 0.0005, fmt='{:.4f}'), num('qTx', 'то же точно при весе 1', float(m.group(2)), -0.5441, 0.0005, fmt='{:.4f}')]
    m = re.search(r'a = 0\.3: \(τ⁻¹, τ\)–0\.382 ([-+0-9.]+) ', out); m2 = re.search(r'a = 0\.1: \(τ⁻¹, τ\)–0\.382 ([-+0-9.]+) ', out)
    if m and m2: nums += [num('j3', 'связь (τ⁻¹, τ)–0.382 вторым порядком при a = 0.3 (точно, §344: +0.0950)', float(m.group(1)), 0.0977, 0.0003, fmt='{:+.4f}'), num('j1', 'то же при a = 0.1 (точно: +0.01084)', float(m2.group(1)), 0.01086, 0.00003, fmt='{:+.5f}')]
    for key, t, nm, ref in (('qA', 4, 'обода 1.146', -0.2699), ('qB', 1, 'обода 0.382', -0.2204), ('qO', 18, '(1, 1, 1) (3 нити)', -0.3518)):
        m = re.search(r'тип %2d [^\n]*нитей через метку \d: ([-0-9.]+)' % t, out)
        if m: nums.append(num(key, 'выигрыш на метку типа ' + nm, float(m.group(1)), ref, 0.0005, fmt='{:.4f}'))
    m = re.search(r'равномерный профиль \(p = 1 на всех метках\): ([-0-9.]+)', out)
    if m: nums.append(num('uni', 'равномерный профиль: энергия на единицу веса', float(m.group(1)), -0.2406, 0.0005, fmt='{:.4f}'))
    m = re.search(r'формы по 19 типам: λ = ([-0-9.]+) ([-0-9.]+)', out); m2 = re.search(r'главная форма: λ = [-0-9.]+, вес на типе \(τ⁻¹, τ\) ([0-9.]+);.*?1\.146 ([-+0-9.]+), 0\.382 ([-+0-9.]+)', out)
    if m and m2: nums += [num('l0', 'главная форма по 19 типам: λ', float(m.group(1)), -0.5385, 0.0005, fmt='{:.4f}'), num('l1', 'вторая форма: λ', float(m.group(2)), -0.3657, 0.0005, fmt='{:.4f}'),
                          num('w0', 'вес главной формы на типе (τ⁻¹, τ)', float(m2.group(1)), 0.991, 0.002, fmt='{:.3f}'), num('pA', 'главная форма на ободе 1.146 (в долях значения на (τ⁻¹, τ))', float(m2.group(2)), -0.0013, 0.0003, fmt='{:+.4f}'),
                          num('pB', 'главная форма на ободе 0.382', float(m2.group(3)), -0.1412, 0.001, fmt='{:+.4f}')]
    m = re.search(r'противоположный знак выгоден (\d+) парам типов из (\d+)', out)
    if m: nums.append(num('anti', 'пар типов, которым выгоден противоположный знак (из 171)', float(m.group(1)), 159, 0.1, fmt='{:.0f}'))
    m = re.search(r'формы по 38 классам полной симметрии: λ = ([-0-9.]+) ([-0-9.]+)', out); m2 = re.search(r'формы по 193 орбитам \(симметрия не требуется\): λ = ([-0-9.]+)', out)
    if m and m2: nums += [num('s0', 'симметричные профили (38 классов): низшая λ (на (τ⁻¹, τ), знаки классов разные)', float(m.group(1)), -0.6021, 0.0005, fmt='{:.4f}'), num('s1', 'вторая λ (на (τ⁻¹, τ), знаки одинаковые)', float(m.group(2)), -0.5360, 0.0005, fmt='{:.4f}'),
                          num('o0', 'без требования симметрии (193 орбиты): низшая λ (24 метки, нечётна при отражении)', float(m2.group(1)), -0.7856, 0.0005, fmt='{:.4f}')]
    for key, pat, nm, ref in (('r2', r'два обода \(0, \+, −\):', 'два обода (0, +, −)', -0.2664), ('r3', r'чередование \(−, \+, −\):', 'чередование (−, +, −)', -0.3648)):
        m = re.search(pat + r'\s+([-0-9.]+)', out)
        if m: nums.append(num(key, 'энергия на единицу веса: ' + nm, float(m.group(1)), ref, 0.0005, fmt='{:.4f}'))
    m = re.search(r'собственное море мира 245:[^\n]*\n\s+форма 0: λ = ([-0-9.]+), вес ([0-9.]+) на типе (\([^)]*\))[^\n]*\n\s+форма 1: λ = ([-0-9.]+), вес ([0-9.]+) на типе (\([^)]*\))', out)
    if m: nums += [num('w245a', 'собственное море мира 245: первая форма λ', float(m.group(1)), -0.7772, 0.0005, fmt='{:.4f}'), num('w245t', 'она на метках (1), не на ободе (1 — да)', float(m.group(3) == '(1)'), 1.0, 0.1, fmt='{:.0f}'),
                   num('w245b', 'вторая форма λ', float(m.group(4)), -0.4591, 0.0005, fmt='{:.4f}'), num('w245r', 'она на ободе 1.146 (1 — да)', float(m.group(6) == '(τ⁻¹, τ⁻¹, τ⁻¹)'), 1.0, 0.1, fmt='{:.0f}')]
    m = re.search(r'собственное море мира 13:[^\n]*\n\s+форма 0: λ = ([-0-9.]+), вес ([0-9.]+) на типе (\([^)]*\))', out)
    if m: nums += [num('w13a', 'собственное море мира 13: первая форма λ', float(m.group(1)), -0.7820, 0.0005, fmt='{:.4f}'), num('w13r', 'она на ободе 0.382 (1 — да)', float(m.group(3) == '(τ⁻¹)'), 1.0, 0.1, fmt='{:.0f}')]
    m = re.search(r'главная форма моря со значением −1 на \(τ⁻¹, τ\) — ([0-9.]+) ([0-9.]+) ([0-9.]+); со значением \+1 — ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums += [num('tx2', 'текстура главной формы: лептон/низ второго поколения (опыт 4.11; Дж. — Я. — 3)', float(m.group(5)), 1.010, 0.003, fmt='{:.3f}'), num('tx1', 'то же, первое поколение (опыт 0.389)', float(m.group(6)), 0.743, 0.003, fmt='{:.3f}')]
    m = re.search(r'семейство 245 — на своём ободе ([0-9.]+); семейство 5917 — на ободе 3\.000 ([0-9.]+) \(из них на \(τ⁻¹, τ\) [0-9.]+\), наибольший вес ([0-9.]+)', out)
    if m: nums += [num('f245', 'для сравнения — вес семейства 245 на своём ободе 1.146', float(m.group(1)), 0.909, 0.002, fmt='{:.3f}'), num('f5917', 'вес семейства 5917 на ободе 3.000', float(m.group(2)), 0.041, 0.002, fmt='{:.3f}'),
                   num('fmax', 'наибольший вес семейства 5917 на одном типе (оболочка 2.910)', float(m.group(3)), 0.203, 0.002, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['мера выгоды — энергия на единицу веса Σ N p² (равная локальная связь на всех метках); фаза 0°; второй порядок сверен с точным счётом: один тип при весе 1 — 0.1–0.2 % (у (τ⁻¹, τ) 1.6 %), связи при a = 0.1 — до 1 %']}

@experiment(id='mirror_31', block='Трек 3+1: перенос', title='Верх — зеркало низа относительно лестницы вакуума: числа 10 и 2/3 у верха не новые входы. Три соотношения без подгонки (части 10): (t/u)(b/d) = τ⁴⁰ — по опыту τ^39.97 ± 0.06 на любом масштабе; (t/c)(s/d) = τ²⁰ — τ^20.01; c/s = τ⁴ — τ^3.94; отсюда t = d·τ²⁴, c = s·τ⁴, u = b·τ⁻¹⁶ (опыт: 23.95, 3.94, −16.02 ± 0.05). Множитель на поколение q = τ²⁰·C₂/C₀ = 10.05 (опыт, не зависящий от масштаба: 10.01 и 9.93), у первого поколения τ⁴/q = 0.682 вместо «2/3»; девять масс одной шкалой — 1.4 % (с подобранными 10 и 2/3 было 1.2 %), без свободной шкалы — в среднем ×0.999, разброс ×1.015; ступени «в том же порядке» — 21 % ✗',
    what='Лестница низа — точный счёт мест C(k) (§338), части 10 — масса, делённая на множитель текстуры (§337); правило суммы D_верх + D_низ = 20 (§318, §325) — для всей лестницы и для ступеней, считанных каждым от своего конца (верх от t, низ от d); опыт — бегущие юкавы arXiv:2510.01312.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §349', cost='~2 с (после fam3_31)')
def exp_mirror_31(p, region=None):
    import re
    out = _run_script(_S('mirror_31.py'), {}); nums = []
    m = re.search(r'закон без подгонки: q = τ²⁰·C₂/C₀ = ([0-9.]+); .*?τ⁴·q = ([0-9.]+), τ⁴ = [0-9.]+, τ⁴/q = ([0-9.]+); ступени верха: t/c = τ²⁰/\(s/d\)₁₀ = ([0-9.]+), c/u = τ²⁰/\(b/s\)₁₀ = ([0-9.]+)', out)
    if m: nums += [num('q', 'множитель верха на поколение по закону: q = τ²⁰·C₂/C₀ (в §339 подобрано 10)', float(m.group(1)), 10.0455, 0.002, fmt='{:.4f}'), num('u1', 'верх/низ(10) в первом поколении: τ⁴/q (в §339 подобрано 2/3)', float(m.group(3)), 0.6823, 0.0005, fmt='{:.4f}'),
                   num('tc', 't/c по закону (опыт 294–303)', float(m.group(4)), 299.0, 0.3, fmt='{:.1f}'), num('cu', 'c/u по закону (опыт 506 ± 15)', float(m.group(5)), 508.2, 0.3, fmt='{:.1f}')]
    m = re.search(r'опыт при 10\^13\.57 \(текстура — Шур, три обода\): t/d₁₀ = τ\^([-0-9.]+) ± [0-9.]+ \(закон 24\), c/s₁₀ = τ\^([-0-9.]+) ± [0-9.]+ \(закон 4\), u/b₁₀ = τ\^([-0-9.]+)', out)
    if m: nums += [num('et', 't/d₁₀ по опыту, показатель τ (закон 24; ошибка опыта ±0.04)', float(m.group(1)), 23.95, 0.03, fmt='{:.2f}'), num('ec', 'c/s₁₀ (закон 4; ±0.05)', float(m.group(2)), 3.94, 0.03, fmt='{:.2f}'),
                   num('eu', 'u/b₁₀ (закон −16; ±0.05)', float(m.group(3)), -16.02, 0.03, fmt='{:.2f}')]
    m = re.search(r'П1 \(t/u\)\(b/d\)₁₀ = τ\^([0-9.]+) ± [0-9.]+ \(40\); П2 \(t/c\)\(s/d\)₁₀ = τ\^([0-9.]+) ± [0-9.]+ \(20\); вторая ступень \(c/u\)\(b/s\)₁₀ = τ\^([0-9.]+)', out)
    if m: nums += [num('p1', 'П1: (t/u)(b/d)₁₀, показатель τ (закон 40; не зависит от масштаба; ±0.06)', float(m.group(1)), 39.97, 0.03, fmt='{:.2f}'), num('p2', 'П2: (t/c)(s/d)₁₀ (закон 20; ±0.06)', float(m.group(2)), 20.01, 0.03, fmt='{:.2f}'),
                   num('p2b', 'вторая ступень: (c/u)(b/s)₁₀ (закон 20; ±0.07)', float(m.group(3)), 19.96, 0.03, fmt='{:.2f}')]
    m = re.search(r'от масштаба не зависят: \(t/c\)\(b/s\)₁₀ = τ\^([0-9.]+) ± [0-9.]+ \(закон 20 − Δ = ([0-9.]+)\), \(c/u\)\(s/d\)₁₀ = τ\^([0-9.]+) ± [0-9.]+ \(закон 20 \+ Δ = ([0-9.]+)\)', out)
    if m: nums += [num('i1', '(t/c)(b/s)₁₀ по опыту, не зависит от масштаба (закон 18.898; ±0.05)', float(m.group(1)), 18.89, 0.03, fmt='{:.2f}'), num('i1l', 'то же по закону: 20 − Δ', float(m.group(2)), 18.898, 0.002, fmt='{:.3f}'),
                   num('i2', '(c/u)(s/d)₁₀ по опыту (закон 21.102; ±0.07)', float(m.group(3)), 21.08, 0.03, fmt='{:.2f}')]
    m = re.search(r'q₁ = \(t/c\)\(b/s\)₁₀/\(C₀/C₁\)² = ([0-9.]+), q₂ = \(c/u\)\(s/d\)₁₀/\(C₁/C₂\)² = ([0-9.]+)', out)
    if m: nums += [num('q1', 'множитель на поколение по опыту, ступень 3 → 2 (закон 10.046)', float(m.group(1)), 10.01, 0.05, fmt='{:.2f}'), num('q2', 'то же, ступень 2 → 1', float(m.group(2)), 9.93, 0.05, fmt='{:.2f}')]
    m = re.search(r'Δ по опыту = половина разности двух произведений = ([0-9.]+) ± [0-9.]+, их полусумма ([0-9.]+) \(закон 20\); у C\(k\) Δ = ([0-9.]+)', out)
    if m: nums += [num('dexp', 'неровность лестницы мест Δ по опыту, без выбора масштаба (±0.046)', float(m.group(1)), 1.094, 0.01, fmt='{:.3f}'), num('dC', 'то же у счёта C(k) (у других счётов: −0.52, 0, 2.32, 3.42, 0.20)', float(m.group(3)), 1.102, 0.002, fmt='{:.3f}'),
                   num('half', 'полусумма двух произведений (закон 20)', float(m.group(2)), 19.985, 0.01, fmt='{:.3f}')]
    m = re.search(r'девять масс одной шкалой при 10\^13\.57[^\n]*\n\s+зеркало:[^\n]*?f = ([0-9.]+) [^\n]*ск\. ([0-9.]+) %, худшее ([0-9.]+) %\n\s+§339:[^\n]*ск\. ([0-9.]+) %[^\n]*\n[^\n]*\n\s+та же сумма, ступени в том же порядке:[^\n]*ск\. ([0-9.]+) %', out)
    if m: nums += [num('rms', 'девять масс одной шкалой при 10^13.57, зеркало: ск. отклонение, %', float(m.group(2)), 1.4, 0.15, fmt='{:.1f}'), num('worst', 'худшее отклонение, %', float(m.group(3)), 2.1, 0.2, fmt='{:.1f}'),
                   num('f', 'общий множитель лептонов (остаётся подобранным)', float(m.group(1)), 1.247, 0.005, fmt='{:.3f}'), num('rms339', 'то же с подобранными 10 и 2/3 (§339), %', float(m.group(4)), 1.2, 0.15, fmt='{:.1f}'),
                   num('same', 'ступени в том же порядке (t/c = τ²⁰/(b/s)₁₀): ск. отклонение, %', float(m.group(5)), 20.9, 1.0, fmt='{:.1f}')]
    m = re.search(r'зеркало, множитель лептонов 1\.23:[^\n]*среднее ×([0-9.]+), разброс ×([0-9.]+), худшее ×([0-9.]+)', out)
    if m: nums += [num('mean', 'девять абсолютных масс без свободной шкалы, зеркало: среднее модель/опыт', float(m.group(1)), 0.999, 0.004, fmt='{:.3f}'), num('sp', 'разброс', float(m.group(2)), 1.015, 0.003, fmt='{:.3f}'), num('wa', 'худшее', float(m.group(3)), 1.030, 0.005, fmt='{:.3f}')]
    m = re.search(r'm₃/m₂ = τ²⁰/\[\(s/d\)₁₀\]² = ([0-9.]+) [^\n]*⇒ m₁ = ([0-9.]+) мэВ', out)
    if m: nums += [num('nu', 'нейтрино: m₃/m₂ = τ²⁰/[(s/d)₁₀]² (опыт 5.82 ± 0.08)', float(m.group(1)), 5.91, 0.02, fmt='{:.2f}'), num('m1', 'm₁, мэВ', float(m.group(2)), 0.50, 0.02, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['в секторе верха подгоняемых чисел нет; выбрано опытом из дискретных вариантов: порядок ступеней (зеркальный, а не тот же) и место центра (второе поколение); закон q = 10.046 от «ровно 10» опыт не отличает; множитель лептонов, текстура и счёт C(k) — как в §337–339']}

@experiment(id='lepnu_31', block='Трек 3+1: перенос', title='Множитель лептонов и недостача у нейтрино — одно число. Множитель общий для трёх поколений: 1.232, 1.255, 1.218 (f = 1.235 ± 0.009 при 10^13.57). Качели канона (дираковская ν₃ = t на M_R, M_R = 2·M_зерна·τ⁻²⁰, бег вниз) с точной таблицей юкав: на сетке кварков m₃ = 0.0616 эВ — тяжелее опыта в 1.230 раза; на сетке заряженных лептонов — 0.0493–0.0509 эВ при опытных 0.0501. Без зерна: уровень лептонов − уровень пары вакуума = 79.97 ступени (канон 80 = 4·20), у кварков 80.42. Три массы нейтрино от заряженных лептонов без нового числа: 49–51, 8.3–8.6, 0.5 мэВ. «Дело в масштабе» (лептон = кварк при 10^8.5) даёт m₃ ×1.82 ✗, «все лептоны тяжелее» — ×1.51 ✗',
    what='Уровень первого поколения (часть 10: масса, делённая на множитель текстуры и ступень лестницы мест) — по трём заряженным лептонам и по кваркам; уровень пары вакуума — из опытного m₃ через качели; канон требует между ними четыре ступени вакуума. Зерно сокращается. Юкавы — arXiv:2510.01312, бег оператора Вайнберга — одна петля СМ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §354', cost='~2 с (после fam3_31)')
def exp_lepnu_31(p, region=None):
    import re
    out = _run_script(_S('lepnu_31.py'), {}); nums = []
    m = re.search(r'при 10\^13\.57: третье ([0-9.]+), второе ([0-9.]+), первое ([0-9.]+); общий f = ([0-9.]+) ± ([0-9.]+) \(τ\^([0-9.]+)\), χ² общности = ([0-9.]+)', out)
    if m: nums += [num('f3', 'множитель лептонов к части 10, третье поколение (τ/b), 10^13.57', float(m.group(1)), 1.2324, 0.002, fmt='{:.4f}'), num('f2', 'второе (μ/s)', float(m.group(2)), 1.2548, 0.002, fmt='{:.4f}'),
                   num('f1', 'первое (e/d)', float(m.group(3)), 1.2175, 0.002, fmt='{:.4f}'), num('f', 'общий множитель (ошибка опыта ±0.009)', float(m.group(4)), 1.2346, 0.002, fmt='{:.4f}'),
                   num('chi', 'χ² общности трёх поколений (2 степени свободы)', float(m.group(7)), 2.01, 0.15, fmt='{:.2f}')]
    m = re.search(r'при 10\^14\.00 f = ([0-9.]+) [^\n]*множитель равен 1 при 10\^([0-9.]+)', out)
    if m: nums += [num('f14', 'общий множитель при 10^14', float(m.group(1)), 1.2509, 0.002, fmt='{:.4f}'), num('lmc', 'lg масштаба, где множитель равен 1', float(m.group(2)), 8.48, 0.03, fmt='{:.2f}')]
    m = re.search(r'лептоны ([0-9.]+) МэВ [^\n]*по одному электрону ([0-9.]+); кварки d s b ([0-9.]+) МэВ, шесть кварков по зеркалу ([0-9.]+); лептоны/кварки = ([0-9.]+) и ([0-9.]+)', out)
    if m: nums += [num('bl', 'уровень первого поколения по лептонам при 10^13.57, МэВ', float(m.group(1)), 1.0197, 0.001, fmt='{:.4f}'), num('bq', 'то же по кваркам d, s, b, МэВ', float(m.group(3)), 0.8217, 0.001, fmt='{:.4f}'),
                   num('lq', 'лептоны/кварки (отношение уровней)', float(m.group(5)), 1.2409, 0.002, fmt='{:.4f}')]
    m = re.search(r'до M_Z: r = ([0-9.]+) ', out)
    if m: nums.append(num('r', 'бег оператора Вайнберга: κ(M_Z)/κ(M_R) (в §324 — 0.752)', float(m.group(1)), 0.7599, 0.002, fmt='{:.4f}'))
    m = re.search(r'зерно по кваркам d s b ([0-9.e+]+) ГэВ: m₃ = ([0-9.]+) эВ \(×([0-9.]+)\); по шести кваркам [0-9.e+]+: m₃ = [0-9.]+ \(×([0-9.]+)\)', out)
    if m: nums += [num('gq', 'зерно по кваркам d, s, b (уровень 100 при 10^13.57), ГэВ; наведённое §205 — 6.4–6.5e17', float(m.group(1)), 6.509e17, 0.01e17, fmt='{:.3e}'),
                   num('mq', 'качели на сетке кварков: m₃, эВ (опыт 0.0501)', float(m.group(2)), 0.0616, 0.0003, fmt='{:.4f}'), num('xq', 'то же к опыту — недостача у нейтрино (в §326 было 1.33)', float(m.group(3)), 1.230, 0.005, fmt='{:.3f}'),
                   num('x6', 'то же по шести кваркам', float(m.group(4)), 1.236, 0.005, fmt='{:.3f}')]
    m = re.search(r'зерно по лептонам ([0-9.e+]+) ГэВ: M_R = 10\^([0-9.]+), m_t\(M_R\) = ([0-9.]+) ГэВ, m₃ = ([0-9.]+) эВ \(×([0-9.]+)\); t на 10\^13\.57 вместо M_R: m₃ = ([0-9.]+) \(×([0-9.]+)\)', out)
    if m: nums += [num('gl', 'зерно по заряженным лептонам, ГэВ', float(m.group(1)), 8.077e17, 0.01e17, fmt='{:.3e}'), num('ml', 'качели на сетке лептонов: m₃, эВ (опыт 0.0501)', float(m.group(4)), 0.0493, 0.0003, fmt='{:.4f}'),
                   num('xl', 'то же к опыту', float(m.group(5)), 0.984, 0.005, fmt='{:.3f}'), num('xl2', 'то же, t на 10^13.57 вместо M_R', float(m.group(7)), 1.017, 0.005, fmt='{:.3f}')]
    m = re.search(r'нужно M_R = [0-9.e+]+ ГэВ \(10\^([0-9.]+)\); уровень лептонов − уровень пары \(M_R/2\) = ([0-9.]+) ступени \(канон 80 = 4·20\); уровень кварков − уровень пары = ([0-9.]+) \(d s b\), ([0-9.]+) \(шесть\)', out)
    if m: nums += [num('LN', 'уровень лептонов − уровень пары вакуума, ступени τ (канон 80 = 4·20; ошибка ±0.06)', float(m.group(2)), 79.967, 0.01, fmt='{:.3f}'),
                   num('QN', 'уровень кварков d, s, b − уровень пары (канон 80)', float(m.group(3)), 80.416, 0.01, fmt='{:.3f}'), num('QN6', 'то же по шести кваркам', float(m.group(4)), 80.426, 0.01, fmt='{:.3f}'),
                   num('MR', 'lg M_R, нужного опытному m₃', float(m.group(1)), 14.022, 0.005, fmt='{:.3f}')]
    m = re.search(r'по одному электрону ([0-9.]+); уровни при 10\^14\.00 — ([0-9.]+) [^\n]*два обода \(0,\+,−\) ([0-9.]+); обода \(\+,\+,−\) ([0-9.]+); t на 10\^13\.57 — ([0-9.]+); r на 1 % меньше — ([0-9.]+); без двойки Майораны ([0-9.]+)', out)
    if m: nums += [num('LNe', 'L − N по одному электрону', float(m.group(1)), 79.973, 0.01, fmt='{:.3f}'), num('LN2', 'L − N при текстуре с двумя ободами', float(m.group(3)), 80.019, 0.01, fmt='{:.3f}'),
                   num('LN0', 'L − N без двойки Майораны', float(m.group(7)), 81.408, 0.01, fmt='{:.3f}')]
    m = re.search(r'три массы нейтрино от заряженных лептонов \(t на M_R\): ([0-9.]+), ([0-9.]+), ([0-9.]+) мэВ; Σ = ([0-9.]+) мэВ; Δm²₃₁ = ([0-9.]+)·10⁻³ эВ² [^\n]*Δm²₂₁ = ([0-9.]+)·10⁻⁵', out)
    if m: nums += [num('m3', 'нейтрино от заряженных лептонов: m₃, мэВ (опыт 50.1)', float(m.group(1)), 49.26, 0.3, fmt='{:.2f}'), num('m2', 'm₂, мэВ (опыт 8.62)', float(m.group(2)), 8.33, 0.05, fmt='{:.2f}'),
                   num('m1', 'm₁, мэВ', float(m.group(3)), 0.488, 0.005, fmt='{:.3f}'), num('sum', 'Σ, мэВ', float(m.group(4)), 58.1, 0.3, fmt='{:.1f}')]
    m = re.search(r'проверка чтений: \(а\) [^\n]*?m₃ ×([0-9.]+) ✗; \(б\) [^\n]*?m₃ ×([0-9.]+) ✗; \(в\) [^\n]*?×([0-9.]+)', out)
    if m: nums += [num('ra', 'дираковская ν₃ на сетке лептонов: m₃ к опыту ✗', float(m.group(1)), 1.51, 0.02, fmt='{:.2f}'), num('rb', '«дело в масштабе» (лептон = кварк при 10^8.5): m₃ к опыту ✗', float(m.group(2)), 1.82, 0.03, fmt='{:.2f}'),
                   num('rc', 'пара на 18 ступенях без двойки (§324), сетка кварков: m₃ к опыту', float(m.group(3)), 0.931, 0.005, fmt='{:.3f}')]
    m = re.search(r'с множителем 3 вместо двойки Майораны чтение \(а\) сошлось бы: ×([0-9.]+) \(ν₃ = t·f\), ×([0-9.]+)', out)
    if m: nums.append(num('rd', 'оговорка: чтение «все лептоны тяжелее» с множителем 3 вместо двойки Майораны — m₃ к опыту (тогда f² = 3/2)', float(m.group(1)), 1.010, 0.005, fmt='{:.3f}'))
    m = re.search(r'множитель в первом поколении не меньше ([0-9.]+) ± ', out)
    if m: nums.append(num('fmin', 'граница при любых весах обода между 2/3 и 1: множитель в первом поколении не меньше (e/d = 0.389 против предела 1/3)', float(m.group(1)), 1.166, 0.003, fmt='{:.3f}'))
    m = re.search(r'пара вакуума по нейтрино ([0-9.e+]+) — две группы', out)
    if m: nums.append(num('gn', 'зерно по паре вакуума из нейтрино (пара на ступени 20), ГэВ', float(m.group(1)), 7.950e17, 0.01e17, fmt='{:.3e}'))
    return {'numbers': nums, 'series': [], 'notes': ['новых подгоняемых чисел нет; сдвиг между кварками и лептонами (1.23–1.25) остаётся единственным подобранным числом таблицы масс — теперь на двенадцать масс; какая сетка настоящая (зерно 6.5·10¹⁷ и сдвинуты лептоны с парой вакуума или 8.0·10¹⁷ и сдвинуты кварки) — массы не различают']}

@experiment(id='adcolor_31', block='Трек 3+1: перенос', title='Зерно из наведённых α и G отдельно по бесцветным и цветным модам башни (проверка «кварк одет цветом», §354). Башня группы не различает точно: отражение одной тонкой оси переворачивает бит её плоскости, спектральный вес у всех восьми компонент спинора одинаков (до 10⁻¹⁵), зерно «на компоненту» одно — 6.515·10¹⁷ ГэВ, отношение 1.00000000. В чтении «каждая группа сама» (и связь, и тяготение наводят только её моды) зерно бесцветных 8.44·10¹⁷, цветных 6.84·10¹⁷ — отношение 1.234 при нужных по массам 1.235 ± 0.009; сами зёрна на 5 % выше массовых. Если тяготение общее — 0.71, если общая связь — 1.73; при склейке μ_R = 0.5 — 1.20, при 1.0 — 0.98',
    what='Расчёт `ad_31` (§205): башня мод тонкого оператора из порядка, наведённые α и G одной метрологией, самосогласование α_инд(s) = α₄,бег(M(s)); вклад каждой моды разложен по восьми компонентам тонкого спинора (базис битов трёх цветовых плоскостей: бесцветные 000 и 111, цветные — остальные шесть). Первый запуск ~4 мин (полный спектр), далее из кэша.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §361', cost='~4 мин первый раз, ~1 мин из кэша')
def exp_adcolor_31(p, region=None):
    import re
    out = _run_script(_S('adcolor_31.py'), {}); nums = []; F = '([0-9.]+(?:e[+-]?[0-9]+)?)'
    m = re.search(r'все моды \(как ad_31\): s\* = ' + F + ', α⁻¹ = ' + F + ', ā₄/ℓ_P = ' + F + ', зерно ' + F + ' ГэВ', out)
    if m: nums += [num('s0', 'все моды (сверка с §205): самосогласованный шаг s*', float(m.group(1)), 0.7082, 0.0005, fmt='{:.4f}'), num('a4', 'ā₄/ℓ_P', float(m.group(3)), 5.542, 0.005, fmt='{:.3f}'),
                   num('M0', 'зерно всех мод, ГэВ (§205: 6.5·10¹⁷)', float(m.group(4)), 6.5146e17, 0.002e17, fmt='{:.4e}')]
    m = re.search(r'наибольшее отклонение доли компоненты от 1/8 — ' + F, out)
    if m: nums.append(num('dev', 'симметрия башни: наибольшее отклонение доли компоненты спинора от 1/8 по 356 уровням |λ| (кэш одинарной точности дал бы 10⁻¹⁰)', float(m.group(1)), 0.0, 1e-9, fmt='{:.1e}'))
    m = re.search(r's = 0\.708: α⁻¹ ' + F + ', G⁻¹ ' + F, out)
    if m: nums += [num('sha', 'доля бесцветных мод в наведённой α⁻¹ (ожидание 1/4)', float(m.group(1)), 0.25, 1e-8, fmt='{:.10f}'), num('shg', 'то же в наведённом G⁻¹', float(m.group(2)), 0.25, 1e-8, fmt='{:.10f}')]
    m = re.search(r'бесцветные ' + F + ' ГэВ, цветные ' + F + ' ГэВ; отношение = ' + F, out)
    if m: nums.append(num('r1', 'чтение 1 (на компоненту): зерно бесцветных / цветных', float(m.group(3)), 1.0, 1e-6, fmt='{:.8f}'))
    m = re.search(r'только бесцветные: s\* = ' + F + ', α⁻¹ = ' + F + ', ā₄/ℓ_P = ' + F + ', зерно ' + F + r' ГэВ \(к общему ×' + F + r'\)\s+только цветные:\s+s\* = ' + F + ', α⁻¹ = ' + F + ', ā₄/ℓ_P = ' + F + ', зерно ' + F + r' ГэВ \(к общему ×' + F, out)
    if m: nums += [num('sl', 'чтение 2 (каждая группа сама): шаг s* мира из бесцветных мод', float(m.group(1)), 0.2816, 0.0005, fmt='{:.4f}'), num('Ml', 'зерно бесцветных, ГэВ (по массам §354: лептоны 8.08, пара вакуума 7.95·10¹⁷)', float(m.group(4)), 8.4449e17, 0.003e17, fmt='{:.4e}'),
                   num('sq', 'шаг s* мира из цветных мод', float(m.group(6)), 0.5970, 0.0005, fmt='{:.4f}'), num('Mq', 'зерно цветных, ГэВ (по массам: кварки 6.51·10¹⁷)', float(m.group(9)), 6.8441e17, 0.003e17, fmt='{:.4e}'),
                   num('xl', 'зерно бесцветных к общему', float(m.group(5)), 1.2963, 0.0005, fmt='{:.4f}'), num('xq', 'зерно цветных к общему', float(m.group(10)), 1.0506, 0.0005, fmt='{:.4f}')]
    m = re.search(r'зерно бесцветных / зерно цветных = ' + F + ' — по массам', out)
    if m: nums.append(num('r2', 'чтение 2: зерно бесцветных / цветных (по массам §354: 1.235 ± 0.009; 1.241; пара 1.221)', float(m.group(1)), 1.2339, 0.0005, fmt='{:.4f}'))
    m = re.search(r'чтение 3[^\n]*отношение ' + F + r'\s+чтение 4[^\n]*отношение ' + F, out)
    if m: nums += [num('r3', 'чтение 3 (связь своя, тяготение общее): отношение', float(m.group(1)), 0.7138, 0.0005, fmt='{:.4f}'), num('r4', 'чтение 4 (связь общая, тяготение своё): отношение (√3)', float(m.group(2)), 1.7278, 0.0005, fmt='{:.4f}')]
    for key, pat, ref, lab in (('m05', 'склейка μ_R = 0.5', 1.2006, 'устойчивость чтения 2: склейка μ_R = 0.5'), ('m10', 'склейка μ_R = 1.0', 0.9792, 'склейка μ_R = 1.0'), ('pp', 'π_D × 1.1', 1.2295, 'π_D × 1.1'), ('pm', 'π_D × 0.9', 1.2391, 'π_D × 0.9'),
                               ('cp', 'жёсткость конуса × 1.2', 1.2338, 'жёсткость конуса × 1.2 (общий множитель зёрен, отношение не трогает)'), ('rp', r'бег: α₄⁻¹ \+ 3', 1.2371, 'бег: α₄⁻¹ + 3'), ('rm', 'бег: α₄⁻¹ − 3', 1.2306, 'бег: α₄⁻¹ − 3')):
        m = re.search(pat + r':\s+' + F + r' \(', out)
        if m: nums.append(num(key, lab, float(m.group(1)), ref, 0.0005, fmt='{:.4f}'))
    m = re.search(r'обе группы с α_L — ' + F + '; бесцветные с α_L, цветные с α₄ — ' + F, out)
    if m: nums += [num('rLL', 'чтение 2, обе группы сверяются со слабой связью бега α_L вместо α₄', float(m.group(1)), 1.2264, 0.0005, fmt='{:.4f}'), num('rL4', 'чтение 2, бесцветные с α_L, цветные с α₄', float(m.group(2)), 1.3194, 0.0005, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['ничего не подбиралось; выборы: чтение 2 — одно из четырёх чтений слова «отдельно» (каждая группа наводит и свою связь, и своё тяготение), склейка MUR = kk (§205); сама башня бесцветные и цветные моды не различает (точная симметрия отражения оси)']}

@experiment(id='walk3_31', block='Трек 3+1: перенос', title='Н4 — честный движок 3+1, одна частица: прогулка уголками на срезе кристалла (четыре компоненты, поворот только на глубоких событиях по тени, сдвиги по нитям). На решётке счёта (окно-куб, все нити одинаковы): без поворотов — свет (скорость вдоль оси 1.000000, вдоль диагоналей 0.98–0.99 при k ≈ 0.2–0.3), масса = θ × доля глубоких с точностью ~1 % для слоёв 1–3 и для случайных мест, ступени масс ×4.1 и ×4.0 (τ³ = 4.24), закон дисперсии E² = m² + k². На настоящем срезе (окно-шар) шаг «к следующему событию нити» у разных нитей разный (0.75–1.6 в координатах среза), и это мерится числом: свет идёт со скоростью среднего шага нити, одинаковой по направлениям, но затухает как диффузия, Γ = D·k² с D = 0.23–0.34, и скорость падает с импульсом линейно; масса/(θ·доля) → 1 и затухание уровня массы → 0 при малом угле; E² = m² + E_свет² выполняется до долей процента. Закон k² — длина пробега света ~0.05·λ²/шаг: при шаге порядка планковского это исключено ✗, поэтому движок честен на решётке счёта, где затухания нет. Затухание — не от разной длины шага самой по себе: на решётке счёта шаги тоже трёх длин (по слову оси), но слово одно на все нити, и волна по координате держится на полке; на срезе у каждой нити своё слово своей густоты, а нить меняется на каждом шаге. На видеокарте те же числа на мирах до 165³ = 4.5 млн мест. Быстрый прогон — аппроксимант 13/8',
    what='Мир — периодический аппроксимант среза t = 0 кристалла 3+1 (τ → 13/8; в журнале — 21/13); события — тройки точек осей, глубокие слоя k — тень в шаре r·τ^−k. Шаг: монета между правым и левым на глубоких событиях (как в 1+1, `qwalk_31`), затем три сдвига по нитям со спином вдоль оси; порядок осей чередуется. Масса — наклон фазы однородного состояния; энергия плоской волны — наклон фазы автокорреляции; затухание на срезе — спад модуля автокорреляции. Счёт — видеокарта (CuPy), если она есть, иначе numpy; числа совпадают.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §365 (большие миры и закон затухания на срезе — §373; откуда затухание — §385)', cost='~10 с на видеокарте, ~8 мин на numpy (аппроксимант 13/8)')
def exp_walk3_31(p, region=None):
    import re
    out = _run_script(_S('walk3_31.py'), {'QUICK': '1'}); nums = []
    m = re.search(r'наибольшее \|E_прогон − E_точн\| = ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('eng', 'сверка движка: наибольшее |E_прогон − E_точн| на решётке при повороте везде', float(m.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    m = re.search(r'cos θ·cos k = [-0-9.e+]+; норма ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('nrm', 'норма после 64 шагов (решётка)', float(m.group(1)), 1, 1e-09, fmt='{:.12f}'))
    m = re.search(r'скорость E/\|k\|: \(100\) ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('v100', '(а) свет на решётке счёта: скорость вдоль оси', float(m.group(1)), 1, 1e-06, fmt='{:.6f}'))
    m = re.search(r'\(110\) ([-0-9.]+(?:e[+-]?[0-9]+)?), \(111\)', out)
    if m: nums.append(num('v110', '(а) свет: скорость вдоль (110)', float(m.group(1)), 0.99119, 0.0002, fmt='{:.5f}'))
    m = re.search(r'\(111\) ([-0-9.]+(?:e[+-]?[0-9]+)?), \(210\)', out)
    if m: nums.append(num('v111', '(а) свет: скорость вдоль (111) (при одном порядке осей было бы на 5 % меньше)', float(m.group(1)), 0.98243, 0.0002, fmt='{:.5f}'))
    m = re.search(r'в координатах среза: наименьший ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('vmin', '(а) срез: наименьший шаг нити в координатах среза', float(m.group(1)), 0.747, 0.002, fmt='{:.3f}'))
    m = re.search(r'медиана / 90 % = [0-9.]+ / ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('vmed', '(а) срез: медианный шаг нити (по событиям)', float(m.group(1)), 0.94, 0.002, fmt='{:.3f}'))
    m = re.search(r'⟨v²⟩\^½ = ([-0-9.]+(?:e[+-]?[0-9]+)?) \(на решётке', out)
    if m: nums.append(num('vrms', '(а) срез: среднеквадратичный шаг нити', float(m.group(1)), 1.286, 0.002, fmt='{:.3f}'))
    m = re.search(r'\|C\| через 20 / 50 / 200 шагов = [0-9.]+ / ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('c50', '(а) срез: |C| плоской волны через 50 шагов (на решётке 1.000) — свет размыт', float(m.group(1)), 0.534, 0.005, fmt='{:.3f}'))
    m = re.search(r'\(б\) решётка\s+глубокие слоя 1:\s+доля [0-9.]+: масса [0-9.]+, θ·доля [0-9.]+, отношение ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('mL1', '(б) решётка: масса/(θ·доля), глубокие слоя 1', float(m.group(1)), 0.991, 0.002, fmt='{:.4f}'))
    m = re.search(r'\(б\) решётка\s+глубокие слоя 2:\s+доля [0-9.]+: масса [0-9.]+, θ·доля [0-9.]+, отношение ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('mL2', '(б) решётка: слой 2', float(m.group(1)), 1.004, 0.002, fmt='{:.4f}'))
    m = re.search(r'\(б\) решётка\s+глубокие слоя 3:\s+доля [0-9.]+: масса [0-9.]+, θ·доля [0-9.]+, отношение ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('mL3', '(б) решётка: слой 3', float(m.group(1)), 1.0065, 0.003, fmt='{:.4f}'))
    m = re.search(r'\(б\) решётка\s+случайные, доля слоя 1:\s+доля [0-9.]+: масса [0-9.]+, θ·доля [0-9.]+, отношение ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('mLr', '(б) решётка: случайные места, доля слоя 1', float(m.group(1)), 0.9832, 0.003, fmt='{:.4f}'))
    m = re.search(r'решётка: ступени масс слой 1 → 2 → 3: ×([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('st1', '(б) решётка: ступень масс слой 1 → 2 (τ³ = 4.236)', float(m.group(1)), 4.105, 0.005, fmt='{:.3f}'))
    m = re.search(r'решётка: ступени масс слой 1 → 2 → 3: ×[0-9.]+, ×([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('st2', '(б) решётка: ступень масс слой 2 → 3', float(m.group(1)), 3.978, 0.005, fmt='{:.3f}'))
    m = re.search(r'\(б\) срез\s+глубокие слоя 1:\s+доля [0-9.]+: масса [0-9.]+, θ·доля [0-9.]+, отношение [0-9.]+ \(по первым 64 шагам ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('mS1', '(б) срез: масса/(θ·доля) по первым 64 шагам, слой 1', float(m.group(1)), 0.9394, 0.003, fmt='{:.4f}'))
    m = re.search(r'\(б\) срез\s+глубокие слоя 1:[^\n]*\|C\(T\)\| = ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('cS1', '(б) срез: |C(T)| однородного состояния, слой 1 — уровень массы распадается', float(m.group(1)), 0.1355, 0.01, fmt='{:.4f}'))
    m = re.search(r'E\(k\): \(100\) ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('e100', '(в) решётка, глубокие слоя 1: энергия плоской волны (100)', float(m.group(1)), 0.16354, 0.0005, fmt='{:.5f}'))
    m = re.search(r'от однородной прогулки с той же массой до ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('dh', '(в) решётка: отклонение E(k) от однородной прогулки с той же массой при |k| < 0.3, %', float(m.group(1)), 1.29, 0.05, fmt='{:.2f}'))
    m = re.search(r'слой 1: доля глубоких событий [0-9.]+ [^\n]*наклон фазы по первой и второй половине прогона ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('g1a', '(г) глубина по 4D-тени, слой 1: наклон фазы, первая половина прогона', float(m.group(1)), 0.006841, 0.0003, fmt='{:.6f}'))
    m = re.search(r'слой 1: доля глубоких событий [0-9.]+ [^\n]*наклон фазы по первой и второй половине прогона [-0-9.]+ и ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('g1b', '(г) то же, вторая половина — наклон непостоянен ✗', float(m.group(1)), 0.010684, 0.0003, fmt='{:.6f}'))
    m = re.search(r'\(д\) срез, свет[^\n]*скорость E/\|k\| = ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('vl1', '(д) срез: скорость света вдоль оси при k = 2π/L (средний шаг нити 1.125)', float(m.group(1)), 1.05, 0.005, fmt='{:.3f}'))
    m = re.search(r'Γ/k² = ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('gk1', '(д) срез: затухание света Γ/k² при k = 2π/L вдоль оси', float(m.group(1)), 0.265, 0.01, fmt='{:.3f}'))
    m = re.search(r'Γ/k² = [0-9.]+ [0-9.]+ ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('gk3', '(д) срез: то же при втрое большем k — закон Γ ∝ k²', float(m.group(1)), 0.234, 0.01, fmt='{:.3f}'))
    m = re.search(r'\(д\) решётка, та же покоящаяся частица[^\n]*: 0\.30 — ([-0-9.]+(?:e[+-]?[0-9]+)?) — [0-9.]+; 0\.10 — ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums += [num('rl3', '(д) решётка, покоящаяся частица, θ = 0.3: масса/(θ·доля)', float(m.group(1)), 0.991, 0.001, fmt='{:.4f}'), num('rl1', '(д) решётка, θ = 0.1: то же — отличие от 1 падает как θ²', float(m.group(2)), 0.999, 0.0005, fmt='{:.4f}')]
    m = re.search(r'\(д\) срез, покоящаяся частица[^\n]*: 0\.30 — ([-0-9.]+(?:e[+-]?[0-9]+)?) — ([-0-9.]+(?:e[+-]?[0-9]+)?); 0\.10 — ([-0-9.]+(?:e[+-]?[0-9]+)?) — ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums += [num('rm3', '(д) срез, покоящаяся частица, θ = 0.3: масса/(θ·доля)', float(m.group(1)), 0.9151, 0.003, fmt='{:.4f}'), num('gm3', '(д) то же: затухание Γ/m', float(m.group(2)), 0.1213, 0.005, fmt='{:.4f}'),
                   num('rm1', '(д) срез, θ = 0.1: масса/(θ·доля) — ближе к 1', float(m.group(3)), 0.9832, 0.003, fmt='{:.4f}'), num('gm1', '(д) то же: затухание Γ/m — меньше', float(m.group(4)), 0.055, 0.004, fmt='{:.4f}')]
    m = re.search(r'закон дисперсии при θ = 0\.30[^\n]*при том же k: ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('dk3', '(д) срез, θ = 0.3: E/√(m² + E_свет²) при k = 2π/L', float(m.group(1)), 0.9944, 0.002, fmt='{:.4f}'))
    m = re.search(r'закон дисперсии при θ = 0\.10[^\n]*при том же k: ([-0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('dk1', '(д) срез, θ = 0.1: то же', float(m.group(1)), 0.9988, 0.002, fmt='{:.4f}'))
    m = re.search(r'\(е\)    шаги по слову оси:[^\n]*наименьшее за прогон ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('fib', '(е) решётка, плоская волна по координате, шаги по слову оси: наименьшее |C| за прогон — полка, затухания нет', float(m.group(1)), 0.9964, 0.002, fmt='{:.4f}'))
    m = re.search(r'\(е\)    шаги вперемешку:[^\n]*наименьшее за прогон ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('mix', '(е) те же шаги вперемешку (одно слово на все нити): наименьшее |C| — тоже полка, пониже', float(m.group(1)), 0.9897, 0.003, fmt='{:.4f}'))
    m = re.search(r'\(е\) решётка счёта[^\n]*полудисперсия ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('hv', '(е) полудисперсия длины шага нити на решётке (на срезе — 0.19)', float(m.group(1)), 0.0254, 0.001, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['ничего не подбиралось; угол поворота θ = 0.3 — масштаб (вход, как в §260); решётка счёта — мир с окном-кубом (все тройки точек осей — места), глубокие события те же, что у среза; на срезе с шагом по нитям свет затухает как диффузия, Γ ≈ 0.25·k² в этом мире (0.23–0.34 по мирам до 55/34), — это свойство шага «одно событие нити за шаг» (длина шага случайна), а не счёта']}

@experiment(id='pair2_31', block='Трек 3+1: перенос', title='Н5 — честный 3+1, две частицы со сжатием: прогулка уголками пары на решётке счёта (16 компонент на паре мест; встреча — фаза e^{iγ} на общем событии среза: общее место решётки, которое не событие, встречей не считается). В 1+1 тот же движок даёт числа коллайдера `collide_31`. Сжатие: пара = произведение одночастичных волн + поправка по блокам; сжатое хранение совпадает с полным до 10⁻¹⁸ при обоих правилах встречи. Детектор — поглощающая оболочка вокруг места встречи: память ограничена, учёт нормы точный (без порога — до 10⁻¹⁶). На решётке 165³ × 165³ рассеивается 0.28 % (при правиле «любое общее место» — 0.64 %), число выходит на полку; за оболочку частицы выходят вперёд и назад чаще, чем вбок; импульсы рассеянных частиц размазаны по всей зоне — встреча короче периода волны. Встретиться могут только пары с чётной разностью мест по всем трём осям — восьмая часть (в 1+1 — половина: это и был «удвоитель»). Быстрый прогон',
    what='Шаг: повороты и сдвиги каждой частицы — как в `walk3_31`, затем встреча на общем событии среза. Частицы различимы. Полное хранение — малый куб 10³ × 10³; сжатое — Ψ = ψ_A ⊗ ψ_B + Δ, блок заводится при норме выше порога и выбрасывается ниже порога; память под блоки берётся один раз, шаги идут на месте. Детектор: блоки, где хотя бы одна частица ушла от места встречи дальше радиуса оболочки, после каждого сдвига снимаются в счётчик (направление, норма, перекрытие с произведением) и убираются. Счёт — видеокарта (CuPy), если она есть, иначе numpy; числа совпадают.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §366 (видеокарта — §373; правило встречи и детектор — §384)', cost='~15 с на видеокарте, ~5 мин на numpy (быстрый прогон)')
def exp_pair2_31(p, region=None):
    import re
    out = _run_script(_S('pair2_31.py'), {'QUICK': '1'}); nums = []
    m = re.search(r'однородно \(θ·p везде\): упруго \{±k₀\} ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('el1', '(1) 1+1, однородно: упруго {±k₀} (быстрый прогон L = 300; при L = 600 — 0.481, как `collide_31`)', float(m.group(1)), 0.482, 0.003, fmt='{:.3f}'))
    m = re.search(r'однородно \(θ·p везде\): упруго \{±k₀\} [-0-9.]+, удвоитель \{±\(π − k₀\)\} ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('db1', '(1) 1+1, однородно: удвоитель — половина пар (нечётная разность мест) не встречается', float(m.group(1)), 0.518, 0.003, fmt='{:.3f}'))
    m = re.search(r'кристалл \(θ на глубоких\): упруго \{±k₀\} [-0-9.]+, удвоитель \{±\(π − k₀\)\} [-0-9.]+, прочее ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('ot1', '(1) 1+1, кристалл: прочее (рассеяние на узоре глубоких событий; при L = 600 — 0.549)', float(m.group(1)), 0.456, 0.003, fmt='{:.3f}'))
    m = re.search(r'сжато без порога против полного — наибольшая разность ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('d2', '(2) малый куб: сжатое хранение против полного, встреча — любое общее место', float(m.group(1)), 0.0, 1e-12, fmt='{:.1e}'))
    m = re.search(r'любое общее место\) и ([-+0-9.]+(?:e[+-]?[0-9]+)?) \(только событие среза', out)
    if m: nums.append(num('d2e', '(2) то же, встреча — только событие среза', float(m.group(1)), 0.0, 1e-12, fmt='{:.1e}'))
    m = re.search(r'хранимое \+ снятое − 1 по шагам не больше ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('acc', '(2) учёт нормы с детектором без порога: хранимое + снятое − 1', float(m.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    m = re.search(r'доля её нормы там ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('par', '(2) поправка живёт на парах с чётной разностью мест по каждой оси: доля нормы там', float(m.group(1)), 1.0, 1e-09, fmt='{:.9f}'))
    m = re.search(r'без встреч \(γ = 0\) [-0-9.e]+ [-0-9.e]+ ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('p0', '(3) без встреч: доля нормы вне произведения одночастичных волн (последний шаг)', float(m.group(1)), 0.0, 1e-10, fmt='{:.1e}'))
    m = re.search(r'со встречами \(γ = π/2\) [0-9.]+ [0-9.]+ ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('p1', '(3) со встречами (любое общее место): доля вне произведения (последний шаг)', float(m.group(1)), 0.013, 0.0003, fmt='{:.4f}'))
    m = re.search(r'\(4\) однородно \(θ·доля везде\):[^\n]*изменение ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('k0', '(4) однородная среда: изменение ⟨сдвига пары⟩ — полный импульс сохраняется', float(m.group(1)), 0.0, 1e-09, fmt='{:.1e}'))
    m = re.search(r'\(4\) кристалл \(θ на глубоких\):[^\n]*изменение ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('k1', '(4) кристалл: изменение ⟨сдвига пары⟩ (импульс не сохраняется — мир не однороден)', float(m.group(1)), 0.076, 0.003, fmt='{:.2e}'))
    m = re.search(r'при γ = 0\.1, 0\.2, π/2 — ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('b1', '(4) первое приближение теории рассеяния: доля/sin²(γ/2) при γ = 0.1', float(m.group(1)), 0.04152, 0.0005, fmt='{:.5f}'))
    m = re.search(r'при γ = 0\.1, 0\.2, π/2 — [0-9.]+ [0-9.]+ ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('b3', 'то же при γ = π/2 (встреча сильная — меньше)', float(m.group(1)), 0.02662, 0.0005, fmt='{:.5f}'))
    m = re.search(r'\(5а\) правило встречи, шаг \d+: рассеяно ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('ra', '(5а) решётка 39³ × 39³, 10 шагов: рассеяно, если встреча — любое общее место', float(m.group(1)), 0.0029, 0.0001, fmt='{:.5f}'))
    m = re.search(r'\(5а\)[^\n]*, и ([-+0-9.]+(?:e[+-]?[0-9]+)?), если только событие среза', out)
    if m: nums.append(num('re', '(5а) то же, если встреча — только событие среза (правило)', float(m.group(1)), 0.00112, 6e-05, fmt='{:.5f}'))
    m = re.search(r'\(5а\)[^\n]*если только событие среза \(отношение ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('rr', '(5а) отношение', float(m.group(1)), 0.385, 0.02, fmt='{:.3f}'))
    m = re.search(r'\(5а\)[^\n]*сумма норм источника [0-9.]+ и [0-9.]+ \(отношение ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('rs', '(5а) доля перекрытия пакетов, пришедшаяся на события среза (событий — 52 % мест)', float(m.group(1)), 0.368, 0.01, fmt='{:.3f}'))
    m = re.search(r'итог: рассеяно всего ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('tot', '(5б) детектор, 14 шагов: рассеяно всего', float(m.group(1)), 0.00209, 0.0001, fmt='{:.5f}'))
    m = re.search(r'итог: рассеяно всего [0-9.]+ = в детекторе ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('det', '(5б) из них снято детектором', float(m.group(1)), 0.00104, 6e-05, fmt='{:.5f}'))
    m = re.search(r'итог:[^\n]*− 1 = ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('res', '(5б) учёт нормы: хранимое + снятое + отброшенное порогом − 1 (порог 10⁻⁸; невязка — перекрытие отброшенного с произведением)', float(m.group(1)), 0.0, 0.0003, fmt='{:.1e}'))
    m = re.search(r'\(5б\)[^\n]*наибольшее число блоков ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('nb', '(5б) наибольшее число блоков поправки (из 4.8 млн) — память ограничена оболочкой', float(m.group(1)), 1263, 101, fmt='{:.0f}'))
    m = re.search(r'\(5в\)[^\n]*— [0-9.]+ [0-9.]+ [0-9.]+ [0-9.]+ [0-9.]+ ([-+0-9.]+(?:e[+-]?[0-9]+)?) \(входной', out)
    if m: nums.append(num('kz', '(5в) импульсы рассеянной волны на шаге 10: доля с |k| > 1.1 (ровно по всей зоне — 0.820)', float(m.group(1)), 0.815, 0.02, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['ничего не подбиралось; условия опыта: угол поворота θ = 0.3 (0.34 в 1+1), фаза встречи π/2, порог блока 10⁻⁸, радиус оболочки детектора; частицы различимы; притяжения нет; решётка счёта — мир с окном-кубом (как в `walk3_31`); большие прогоны — §384: решётка 165³ × 165³, оболочка 12 и 15 мест, пороги 10⁻¹⁰ и 10⁻¹¹']}

@experiment(id='orbit_31', block='Трек 3+1: перенос', title='Орбиты поворота из алгебры и из динамики оператора башни — проверка правила §382–383. Алгебра: компоненты тонкого спинора делятся на 2 + 6 под {поворот, SU(3)} и не делятся под {поворот, SU(4)}. Динамика: оператор башни действует одиночными Γ_a, каждая переворачивает один цветовой бит, — зонд лептона 000 и зонд кварка 100 расходятся по всем восьми компонентам, со связями SU(3) и SU(4) одинаково; зерно лептона/кварка по динамическим орбитам 1.0000 при опытном 1.235 ± 0.009 ✗. Орбиты 2 + 6 выходят только при добавке пары вакуума сильнее уровней башни (Δ = 30: 1.228). Быстрый прогон',
    what='Мир 5917 меток, оператор §192 H = Σ Γ_a ⊗ iD_a; на звеньях нитей — случайные связи SU(3) или SU(4), действующие на восемь компонент. Зонд — одна метка, одна компонента; эволюция e^{−iHt} (многочлены Чебышёва, на видеокарте или numpy), веса по компонентам в среднем по второй половине времени; число участия 1/Σp² — на скольких компонентах живёт зонд. Зерно — прибором `adcolor_31` (чтение 2 §361) с долей компонент k = число участия / 8. Добавка: Δ·(a₁†a₂†a₃† + э. с.) на каждой метке — инвариант SU(3), ломает SU(4).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §386', cost='~5–10 мин (быстрый прогон: по одной конфигурации связей; эволюция на видеокарте, без неё numpy)')
def exp_orbit_31(p, region=None):
    import re
    out = _run_script(_S('orbit_31.py'), {'QUICK': '1'}); nums = []
    m = re.search(r'под \{T, SU\(3\)\}:[^\n]*размерности: (\d) \+ \d;', out)
    if m: nums.append(num('o3a', '(1) алгебра: под {поворот, SU(3)} бесцветные компоненты {000, 111} — отдельная орбита, компонент в ней', float(m.group(1)), 2, 0.01, fmt='{:.0f}'))
    m = re.search(r'под \{T, SU\(3\)\}:[^\n]*размерности: \d \+ (\d);', out)
    if m: nums.append(num('o3b', '(1) под {поворот, SU(3)} цветные компоненты — одна орбита, компонент в ней', float(m.group(1)), 6, 0.01, fmt='{:.0f}'))
    m = re.search(r'под \{T, SU\(4\)\}:[^\n]*размерности: (\d);', out)
    if m: nums.append(num('o4', '(1) под {поворот, SU(4)} — одна орбита из всех компонент', float(m.group(1)), 8, 0.01, fmt='{:.0f}'))
    m = re.search(r'под одиночные Γ_a[^\n]*размерности: (\d);', out)
    if m: nums.append(num('og', '(1) под одиночные Γ_a (так действует сам оператор башни) — одна орбита из всех компонент', float(m.group(1)), 8, 0.01, fmt='{:.0f}'))
    m = re.search(r'без связей \(конф[^\n]*\n[^\n]*\n[^\n]*\n\s+по шагам, зонд 000: t = 0\.5: 000 [0-9.]+, 3 ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('t05', '(2) без связей: вес зонда лептона 000 на цветных компонентах 3 уже к t = 0.5 (поровну было бы 0.375)', float(m.group(1)), 0.592, 0.005, fmt='{:.3f}'))
    m = re.search(r'\n   без связей:\s+число участия лептона ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('pl0', '(2) без связей: число участия зонда лептона (ожидание §383 — 2)', float(m.group(1)), 5.99, 0.03, fmt='{:.2f}'))
    m = re.search(r'\n   без связей:\s+число участия лептона [0-9.]+, кварка ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('pq0', '(2) без связей: число участия зонда кварка (ожидание — 6; равно лептонному по точной симметрии §361)', float(m.group(1)), 5.99, 0.03, fmt='{:.2f}'))
    m = re.search(r'\n   связи SU\(3\) по мере Хаара:\s+число участия лептона ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('pl3', '(2) связи SU(3) по Хаару: число участия зонда лептона', float(m.group(1)), 8, 0.03, fmt='{:.2f}'))
    m = re.search(r'\n   связи SU\(3\) по мере Хаара:\s+число участия лептона [0-9.]+, кварка ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('pq3', '(2) связи SU(3) по Хаару: число участия зонда кварка', float(m.group(1)), 8, 0.03, fmt='{:.2f}'))
    m = re.search(r'\n   связи SU\(3\) по мере Хаара:\s+число участия лептона [0-9.]+, кварка [0-9.]+ ⇒ зерно лептона/кварка = ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('r3', '(3) зерно лептона/кварка по динамическим орбитам, связи SU(3) — ✗ (опыт 1.235 ± 0.009)', float(m.group(1)), 1, 0.002, fmt='{:.4f}'))
    m = re.search(r'\n   связи SU\(4\) по мере Хаара:\s+число участия лептона ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('pl4', '(4) связи SU(4) по Хаару: число участия зонда лептона', float(m.group(1)), 8, 0.03, fmt='{:.2f}'))
    m = re.search(r'\n   связи SU\(4\) по мере Хаара:\s+число участия лептона [0-9.]+, кварка [0-9.]+ ⇒ зерно лептона/кварка = ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('r4', '(4) зерно лептона/кварка, связи SU(4) — то же, что при SU(3)', float(m.group(1)), 1, 0.002, fmt='{:.4f}'))
    m = re.search(r'k = 2/8 и 6/8 — бесцветное/цветное = ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('rid', '(3) орбиты §383 руками (2 и 6 компонент): зерно бесцветное/цветное', float(m.group(1)), 1.2339, 0.001, fmt='{:.4f}'))
    m = re.search(r'\n   SU\(3\) по Хаару \+ пара вакуума Δ = 3:\s+число участия лептона [0-9.]+, кварка [0-9.]+ ⇒ зерно лептона/кварка = ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('rd3', '(5) пара вакуума Δ = 3 (половина верхнего уровня башни): зерно лептона/кварка', float(m.group(1)), 1.033, 0.005, fmt='{:.4f}'))
    m = re.search(r'\n   SU\(3\) по Хаару \+ пара вакуума Δ = 30:\s+число участия лептона ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('pld', '(5) пара вакуума Δ = 30: число участия зонда лептона', float(m.group(1)), 2.05, 0.03, fmt='{:.2f}'))
    m = re.search(r'\n   SU\(3\) по Хаару \+ пара вакуума Δ = 30:\s+число участия лептона [0-9.]+, кварка ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('pqd', '(5) пара вакуума Δ = 30: число участия зонда кварка', float(m.group(1)), 6.05, 0.03, fmt='{:.2f}'))
    m = re.search(r'\n   SU\(3\) по Хаару \+ пара вакуума Δ = 30:\s+число участия лептона [0-9.]+, кварка [0-9.]+ ⇒ зерно лептона/кварка = ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('rd30', '(5) пара вакуума Δ = 30: зерно лептона/кварка (полный прогон, три конфигурации — 1.2281)', float(m.group(1)), 1.2289, 0.004, fmt='{:.4f}'))
    m = re.search(r'\n   SU\(4\) по Хаару \+ пара вакуума Δ = 30:\s+число участия лептона [0-9.]+, кварка [0-9.]+ ⇒ зерно лептона/кварка = ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('rd4', '(5) то же со связями SU(4): группа связей не важна', float(m.group(1)), 1.2305, 0.004, fmt='{:.4f}'))
    return {'numbers': nums, 'series': [], 'notes': ['ничего не подбиралось; выборы: связь вставлена симметрично (блок i·D·½(Γ_aU + UΓ_a)), число участия как счёт компонент, метки зондов и окно усреднения, вид члена пары вакуума; полный прогон §386 — три конфигурации связей, t до 20, Δ = 0.3 … 100: 1.0000, 1.0001, 1.0332, 1.1883, 1.2281, 1.2338; без связей зонды лептона и кварка равны точно (симметрия §361)']}

@experiment(id='nuclight_31', block='Трек 3+1: перенос', title='Нуклон в 1+1 при лёгких кварках, длинные срезы и лестница χ (продолжение `nucleon11_31`). Контроль SU(2) с массовым членом m(−1)ⁿ не проходит: барион/мезон 0.75–0.81 вместо 1 — этот член ломает симметрию мезон — барион на срезе; при m = 0 и при массе перекосом прыжков симметрия точна (1.0000). SU(3) с массой перекосом прыжков: на шаге 0.5 — 1.53–1.61 на срезах 16–48 событий, предел по длине 1.61–1.64 при мишени τ = 1.618; на шаге 0.35 при той же длине на 0.01–0.02 меньше, предел нулевого шага по двум шагам 1.55–1.60 — мишень не подтверждена и не исключена; с массой m(−1)ⁿ — 1.18–1.38. Быстрый прогон: сверка с `hadrons` и три проверки симметрии SU(2) на 12 событиях',
    what='Гамильтониан `qcdmps_31`; мезон — первое возбуждение сектора B = 0, барион — основное состояние с N_c лишними кварками. Лестница χ: каждое следующее χ стартует с состояния предыдущего, массы печатаются на каждой ступени. Масса двумя способами: потенциал m(−1)ⁿ на событиях (как в `nucleon11_31`) и перекос прыжков — шаги по очереди ā/(1 + δ) и ā/(1 − δ), δ = m·ā (щель свободного кварка та же, m). Оператор B₊ = Σ(−1)ⁿ a†_{n,1}a†_{n,2} коммутирует с прыжками при любых длинах шагов и с полем, но не с потенциалом m(−1)ⁿ. Нужна библиотека TeNPy.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §387 (продолжение §370)', cost='~4–8 мин (быстрый прогон, процессор); точки §387 — от 10 мин до нескольких часов каждая')
def exp_nuclight_31(p, region=None):
    import re
    out = _run_script(_S('nuclight_31.py'), {'QUICK': '1'}); nums = []
    m = re.search(r'сверка с hadrons[^\n]*мезон [0-9.]+ / ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('m8', 'сверка: SU(3), 8 событий — мезон лестницей χ 60 → 100 (`hadrons` и точный счёт §367: 0.945)', float(m.group(1)), 0.9446, 0.001, fmt='{:.4f}'))
    m = re.search(r'сверка с hadrons[^\n]*барион [0-9.]+ / ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('b8', 'сверка: SU(3), 8 событий — барион (точно 0.995)', float(m.group(1)), 0.9953, 0.001, fmt='{:.4f}'))
    m = re.search(r'при m = 0 мезон [0-9.]+, барион [0-9.]+, барион/мезон ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('r0', 'SU(2), 12 событий, m = 0: барион/мезон — симметрия мезон — барион на решётке точна', float(m.group(1)), 1, 0.0003, fmt='{:.5f}'))
    m = re.search(r'при m = 0\.05 — [0-9.]+, [0-9.]+, ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('r05', 'SU(2), m = 0.05 потенциалом m(−1)ⁿ: барион/мезон — симметрия нарушена', float(m.group(1)), 0.9785, 0.002, fmt='{:.4f}'))
    m = re.search(r'масса перекосом прыжков \(δ = m·ā, m = 0\.05\): мезон [0-9.]+, барион [0-9.]+, барион/мезон ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('rh', 'SU(2), m = 0.05 перекосом прыжков: барион/мезон — симметрия точна при любой массе', float(m.group(1)), 1, 0.0003, fmt='{:.5f}'))
    m = re.search(r'масса перекосом прыжков \(δ = m·ā, m = 0\.05\): мезон ([-+0-9.]+(?:e[+-]?[0-9]+)?)', out)
    if m: nums.append(num('mh', 'там же: масса мезона', float(m.group(1)), 0.56337, 0.001, fmt='{:.5f}'))
    return {'numbers': nums, 'series': [], 'notes': ['ничего не подбиралось; полные точки §387: NC, MQ, ABAR, SIZES, CHIS, MASS=hop, JSON=файл; таблицы — SUMMARY=work/chains/nuclight.jsonl (сходимость по χ и предел по длине двумя способами); мишени 1 и 1.618 — чужой известный результат для лёгких кварков, с ним только сравниваем']}

@experiment(id='crysnuc_31', block='Трек 3+1: перенос', title='§389: нуклон в 1+1 на самом кристалле — звенья по слову Фибоначчи (τ : 1), масса перекосом прыжков поверх узора. Контроль SU(2) точен (1.0000). SU(3) на шаге 0.5, m = 0.2: барион/мезон 1.518 / 1.561 / 1.65 на 16 / 24 / 32 событиях (однородно 1.551 / 1.575 / 1.589), но это не мерка τ: сам узор — добавочная масса кварка ±0.15–0.28, больше заданной (0.1), щель свободного кварка плывёт с длиной (0.35 → 0.175 → 0.13), и барион садится туда, где узор гасит массу (на 24 событиях — у края, где и лёгкая мода свободного кварка). Быстрый прогон: SU(2), 12 событий',
    what='Гамильтониан `qcdmps_31` (поле цвета — закон Гаусса), звенья a_n = a_n^(Фибоначчи)/(1 + δ(−1)ⁿ), δ = m·ā — масса той же формы, что в `nuclight_31`. Мезон — первое возбуждение сектора B = 0, барион — основное состояние с N_c лишними кварками; печатается, где сидит барион (избыток заполнения над вакуумом), и щель свободного кварка (без поля) на кристалле и однородно. Нужна библиотека TeNPy.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §389 (продолжение §387, ↺ §370)', cost='~1 мин (быстрый прогон); точки §389 — 6–25 мин (16–24 события), 32 события — около часа')
def exp_crysnuc_31(p, region=None):
    import re
    out = _run_script(_S('crysnuc_31.py'), {'NC': '2', 'SIZES': '12', 'CHIS': '80'}); nums = []
    m = re.search(r'SU\(2\) кристалл[^\n]*мезон ([0-9.]+), барион ([0-9.]+), барион/мезон ([0-9.]+)', out)
    if m:
        nums.append(num('r2', 'SU(2) на кристалле, 12 событий: барион/мезон — симметрия мезон — барион точна при любых длинах звеньев', float(m.group(3)), 1, 0.0003, fmt='{:.5f}'))
        nums.append(num('m2', 'там же: масса мезона', float(m.group(1)), 0.8198, 0.001, fmt='{:.4f}'))
    m = re.search(r'128 событий — однородно ([0-9.]+), кристалл ([0-9.]+)', out)
    if m:
        nums.append(num('fu', 'щель свободного кварка, однородно, 128 событий (→ m = 0.2)', float(m.group(1)), 0.205, 0.002, fmt='{:.3f}'))
        nums.append(num('fc', 'щель свободного кварка на кристалле, 128 событий — узор сам меняет массу кварка', float(m.group(2)), 0.132, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['ничего не подбиралось; полные точки §389: NC=3 MQ=0.2 ABAR=0.5 SIZES=16,24 CHIS=120,240 MEDIA=crystal JSON=файл. Вывод: на доступных длинах кристалл не мерит τ — барион сидит в ловушке узора; честный счёт требует срезов ≫ 40 событий (период узора, на котором местная масса меняет величину) или сравнения при равной щели свободного кварка.']}

@experiment(id='gluegrain_31', block='Трек 3+1: перенос', title='§390: лептонный сдвиг от глюонов? Зерно частицы наводят вся башня фермионов и моды полей, под которыми частица заряжена: кварк — плюс 8 глюонов (моды лапласиана нитей на метках), лептон — нет. Знак и порядок верные: при весе массивного поля 3/4 лептон/кварк 1.212 (опыт 1.235 ± 0.009, 3σ), нужный вес 0.844; но из 8 естественных выборов (вес 2/4 или 3/4, слабые поля, поля в α) не попал ни один (1.07–1.21) — механизм ◐ как направление, ✗ как вывод числа',
    what='Прибор `adcolor_31` (наведённые α⁻¹ и G⁻¹, самосогласование с бегом α₄) плюс моды поля: оператор поля — Σ_a D_aᵀD_a на 5917 метках (та же производная нитей, что у фермионов), уровень √λ. Выборы: поля только в G (или и в α), вес моды w = степени свободы поля / фермионного состояния, слабые поля у обоих или нет. Выше ступени вакуума (SU(4)) лептон и кварк заряжены одинаково — отношение 1 по построению.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §390 (продолжение §361, §386)', cost='~5 мин (спектр башни, если нет кэша work/adcolor_tower.npz), иначе ~1 мин')
def exp_gluegrain_31(p, region=None):
    import re
    out = _run_script(_S('gluegrain_31.py'), {}); nums = []
    m = re.search(r'контроль: одни фермионы — зерно ([0-9.e+]+) ГэВ', out)
    if m: nums.append(num('g0', 'контроль: одни фермионы — зерно, ГэВ (как adcolor_31)', float(m.group(1)), 6.5146e17, 0.002e17, fmt='{:.4e}'))
    m = re.search(r'w = 0\.75 \(массивное, 3/4\):[^\n]*\| ([0-9.]+) ', out)
    if m: nums.append(num('r75', 'кварк + 8 глюонов, вес 3/4, поля только в G: лептон/кварк (опыт 1.235)', float(m.group(1)), 1.2116, 0.002, fmt='{:.4f}'))
    m = re.search(r'нужный вес для 1\.235: w = ([0-9.]+)', out)
    if m: nums.append(num('wn', 'нужный вес моды поля для опытного 1.235', float(m.group(1)), 0.844, 0.005, fmt='{:.3f}'))
    m = re.search(r'попаданий в 2σ: (\d+) из 8', out)
    if m: nums.append(num('hits', 'попаданий в 2σ из 8 естественных выборов', float(m.group(1)), 0, 0.01, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['ничего не подбиралось; перебор 8 вариантов печатается целиком. Оговорка: на шаге зерна (выше ступени вакуума) группа — SU(4), и лептон заряжен так же, как кварк; глюоны отличают кварк только ниже ступени вакуума, а башня мод живёт на шаге зерна.']}

@experiment(id='lamb31', block='Движок мира', title='Q1: лэмбовский сдвиг 2s½ − 2p½ — бетевские логарифмы 2s и 2p с решётки (продолжение к шагу → 0), поляризация с решётки, релятивистские константы — формула',
    what='Квадратура Гаусса по Ланцошу спектральной меры pψ для 2s и 2p (переходы вниз — ln|Δ|; нормировка — правило сумм 2s на той же решётке) при a₀/ā = 3…6; закон обрезки §19; сдвиг первого порядка.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §72', cost='~1 ч')
def exp_lamb31(p, region=None):
    import re
    out = _run_script(_S('lamb31.py'), {}); nums = []
    a = re.search(r'ln k₀\(2s\) = ([0-9.]+) \(точно 2\.8118', out)
    if a: nums.append(num('l2s', 'ln k₀(2s), продолжение к шагу → 0 (точно 2.8118)', float(a.group(1)), 2.8117699, 0.01, rel=True, fmt='{:.4f}'))
    b = re.search(r'с логарифмами решётки ([0-9.]+) МГц', out)
    if b: nums.append(num('lamb', 'лэмбовский сдвиг первого порядка, МГц (точные логарифмы ≈ 1027; опыт 1057.8)', float(b.group(1)), 1027, 0.01, rel=True, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Атомные части лэмбовского сдвига (бетевские логарифмы 2s и 2p, поляризация вакуума) — с решётки, релятивистские константы (19/30, −1/8, ln 1/α²) — из формулы КЭД. '
            'Остаток до опыта (~30 МГц) — высшие порядки КЭД.']}

@experiment(id='engine_h31', block='Движок мира', title='Движок мира, опыт 1: водород собран один раз и перенесён готовым в поле — поляризуемость 4.53 a₀³ (тем же прибором 4.514, непрерывный 4.5)',
    what='Движок (engine31): явный список правил мира; предмет «водород 1s» собирается по ним один раз и сохраняется; опыт берёт готовый атом, медленно включает поле и ведёт '
         'во времени теми же правилами; наведённый диполь → поляризуемость. Эталоны: статический ответ на той же решётке (Штернхаймер), непрерывный 4.5 a₀³.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §50 (E₁s/Ry = 0.9990; статический 4.5138 a₀³; опыт: 1.0152 / 1.0043 к статическому при dt = 0.5 / 0.25 — ошибка расщепления ∝ dt²)', cost='~1 мин')
def exp_engine_h31(p, region=None):
    import re
    out = _run_script(_S('engine_h31.py'), {}); nums = []
    a = re.search(r'E₁s = ([-0-9.]+) \(Ридберг тем же m, κ: ([-0-9.]+)\)', out)
    if a: nums.append(num('e1s', 'предмет «водород 1s»: E₁s / Ридберг (a₀ = 4ā)', float(a.group(1)) / float(a.group(2)), 0.999, 0.003, rel=True, fmt='{:.4f}'))
    b = re.search(r'Штернхаймер на той же решётке\): α = [0-9.]+ ā³ = ([0-9.]+) a₀³', out)
    if b: nums.append(num('ast', 'поляризуемость, статический ответ на той же решётке, a₀³ (непрерывный 4.5)', float(b.group(1)), 4.5, 0.01, rel=True, fmt='{:.4f}'))
    c = re.search(r'= ([0-9.]+) a₀³; к эталону тем же прибором ([0-9.]+)', out)
    if c: nums += [num('adyn', 'опыт с готовым атомом: поляризуемость, a₀³', float(c.group(1)), 4.5, 0.02, rel=True, fmt='{:.4f}'),
                   num('ratio', 'опыт / тот же прибор (статический)', float(c.group(2)), 1.0, 0.01, rel=True, fmt='{:.4f}')]
    r = re.search(r'взят готовым', out); nums.append(num('reuse', 'атом взят готовым из файла предметов (1 — да, 0 — собран заново)', 1.0 if r else 0.0, None, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Правила движка печатаются списком: [порядок] — ядро, срез, поле заряда; [выбор] — кинетика (точный импульс); [руками] — неподвижное ядро-протон, m и α. Этот список и есть «что надо добавить в мир».']}

@experiment(id='engine_coll31', block='Движок мира', title='Движок мира, опыт 2: протон пролетает мимо готового водорода — возбуждение 2p (первый порядок / дипольное приближение 0.98 при b = 6a₀)',
    what='Готовый предмет «водород, нижние уровни» (1s, 2s, 2p×3, решётка 80³) берётся из хранилища; протон летит по прямой мимо (прицельный параметр b, скорость v), его поле — '
         'G той же бесконечной решётки, без периодических образов (облако в ячейке); электрон ведётся теми же правилами. Эталоны: первый порядок на той же решётке и том же отрезке пути; '
         'дипольное приближение на том же отрезке с решёточным d.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §51 (b = 6a₀: 1-й порядок / диполь 0.982 при v = 2 и 4 v₀; опыт / 1-й порядок 0.963 и 0.988; b = 3a₀: 0.685 — диполь не годится, атом не точка)', cost='~4 мин')
def exp_engine_coll31(p, region=None):
    import re
    out = _run_script(_S('engine_coll31.py'), {'B': '6', 'VS': '2,4'}); nums = []
    d = re.search(r'на решётке ([0-9.]+) a₀, в непрерывном ([0-9.]+) a₀', out)
    if d: nums.append(num('d', 'дипольный элемент 1s→2p на решётке, a₀ (непрерывный 0.7449)', float(d.group(1)), 0.7449, 0.04, rel=True, fmt='{:.4f}'))
    for v, P2p, Q2p, rat, rd in re.findall(r'v = ([0-9.]+) v₀, b = 6 a₀.*?P\(2p\) = ([0-9.]+),.*?1-й порядок на решётке\) — P\(2p\) = ([0-9.]+),.*?опыт/1-й порядок ([0-9.]+)\).*?1-й порядок к нему ([0-9.]+)', out):
        nums += [num('dip' + v, 'v = %s v₀, b = 6a₀: первый порядок на решётке / дипольное приближение (решёточный d)' % v, float(rd), 1.0, 0.03, rel=True, fmt='{:.3f}'),
                 num('exp' + v, 'v = %s v₀, b = 6a₀: опыт / первый порядок (тот же прибор)' % v, float(rat), 1.0, 0.05, rel=True, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Поле пролетающего заряда должно быть открытым: Фурье-сдвиг в коробке (образы + компенсирующий фон) занижал возбуждение до 0.65 от диполя — найдено и исправлено (engine31.coulomb_open). '
            'При b = 3a₀ первый порядок = 0.68 диполя — это физика (атом не точка), а не решётка; отклонение опыта от первого порядка растёт с вероятностью возбуждения (второй порядок).']}

@experiment(id='engine_h2_31', block='Движок мира', title='Движок мира, опыт 3: H₂ из двух готовых атомов — Гайтлер–Лондон на решётке совпал с непрерывным (D_e ≈ 3.15 эВ); H₂⁺ — сборка против точного',
    what='Готовый «водород 1s» ставится дважды (узлы 0 и R) и из двух готовых кусков собирается молекула по Гайтлеру–Лондону; все интегралы — на той же решётке, теми же правилами. '
         'Эталоны: непрерывный Гайтлер–Лондон (Сугиура) — тот же метод; точное H₂ 4.75 эВ — сколько теряет перенос атомов без деформации. Контроль на H₂⁺: сборка (ЛКАО) против точного решения той же решётки.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §52', cost='~3 мин')
def exp_engine_h2_31(p, region=None):
    import re
    out = _run_script(_S('engine_h2_31.py'), {}); nums = []
    m = re.search(r'минимум R_e = ([0-9.]+) a₀, D_e = ([0-9.]+) Ha = [0-9.]+ эВ; непрерывный ГЛ \(Сугиура\): R_e = ([0-9.]+) a₀, D_e = ([0-9.]+) Ha', out)
    if m: nums += [num('de', 'H₂ (ГЛ из готовых атомов): D_e / непрерывный ГЛ', float(m.group(2)) / float(m.group(4)), 1.0, 0.03, rel=True, fmt='{:.4f}'),
                   num('re', 'H₂ (ГЛ из готовых атомов): R_e, a₀ (непрерывный ГЛ 1.64)', float(m.group(1)), 1.64, 0.05, rel=True, fmt='{:.3f}'),
                   num('dex', 'H₂: D_e сборки / точное 0.1745 Ha (что теряет перенос без деформации)', float(m.group(2)) / 0.1745, 0.66, 0.05, rel=True, fmt='{:.3f}')]
    for R, ex, lc in re.findall(r'R = ([0-9.]+) a₀: точное на той же решётке ([-+0-9.]+) Ha, сборка из двух готовых \(ЛКАО\) ([-+0-9.]+) Ha', out):
        if R == '2.00': nums += [num('h2p', 'H₂⁺ при 2a₀: точное решение той же решётки, Ha (непрерывное −0.1026)', float(ex), -0.1026, 0.05, rel=True, fmt='{:+.4f}'),
                                 num('h2pl', 'H₂⁺ при 2a₀: сборка из готовых / точное (непрерывное 0.52)', float(lc) / float(ex), 0.52, 0.05, rel=True, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Все электронные интегралы (S, C, X, J, K) совпадают с непрерывными до 0.1–0.3%. У ТОЧЕЧНЫХ ядер на расстоянии в несколько шагов поле решётки звенит ±2% (чёт/нечет R) — '
            'ядра в энергии через κ/R, сырой вариант печатается. Перенос готовых атомов без деформации теряет треть связи H₂ и половину H₂⁺ — как и в непрерывном: это свойство метода, его исправляет точное решение (у H₂⁺ — та же решётка, eigsh).']}

# ---------- статусы опытов 3+1 (чистка 18 окт.): канон / история / тупик — чтобы новое не терялось рядом со старым ----------
STATUS31 = {'spin31': 'история', 'ens31': 'история', 'pauli31': 'история', 'grow31': 'история', 'fuzzy31': 'история', 'ladder31': 'история',
            'lightatom31': 'история', 'energyatom31': 'история', 'hinvatom31': 'история', 'massive31': 'история',
            'ordercone31': 'тупик', 'boxorder31': 'тупик', 'rules31': 'канон', 'atomorder31': 'канон', 'chaingeom31': 'канон', 'observers31': 'канон', 'algebra31': 'канон', 'domain31': 'канон', 'localrule31': 'тупик', 'density31': 'канон', 'phase31': 'канон', 'spinflip31': 'канон', 'cornerspin31': 'тупик', 'moving31': 'канон', 'twobody31': 'канон', 'abcorner11': 'канон', 'helium31': 'история', 'gauge31': 'канон', 'phasonmass11': 'канон', 'geomatom11': 'канон', 'pairgeo11': 'тупик', 'h2vertex11': 'канон', 'h2phase11': 'канон', 'schwinger11': 'канон', 'nopair11': 'канон', 'color11': 'канон', 'baryon11': 'история', 'vacuum11': 'канон', 'scatter11': 'канон', 'disp11': 'канон', 'kappa11': 'канон', 'lightq11': 'канон', 'h2ao11': 'канон', 'gap11': 'канон', 'slice11': 'канон', 'cov11': 'канон', 'chiral11': 'канон', 'same31': 'канон', 'tail31': 'канон', 'atom31s': 'канон', 'mol31s': 'канон', 'poisson31': 'канон', 'count31': 'канон', 'dirac31': 'канон', 'gap31': 'канон', 'baryon31': 'канон', 'latcheck31': 'канон', 'levels31': 'канон', 'twoe31': 'канон', 'scat31': 'канон', 'wave31': 'канон', 'rad31': 'канон', 'nucleon31': 'канон', 'ym31': 'канон', 'gamma31': 'канон', 'clock31': 'канон', 'zeeman31': 'канон', 'slicelaw31': 'канон', 'ylaw31': 'канон', 'twoslit31': 'канон', 'h2show31': 'канон', 'atom3d31': 'канон', 'scatshow31': 'канон', 'observer31': 'канон', 'hom31': 'канон', 'bell31': 'канон', 'schwslice11': 'канон', 'onen11': 'канон', 'ymtube31': 'канон', 'clockshow31': 'канон', 'arrow31': 'канон', 'lepton31': 'канон', 'su3_31': 'канон', 'glueball31': 'канон', 'doublers31': 'канон', 'vacpol31': 'канон', 'localkin31': 'канон', 'arith31': 'канон', 'classes31': 'канон', 'wall31': 'канон', 'inner31': 'канон', 'phason31': 'канон', 'gen31': 'канон', 'chiral31': 'канон', 'aoki31': 'канон', 'aoki2f31': 'канон', 'patterns31': 'канон', 'gen_a4_31': 'канон', 'holo31': 'канон', 'n1_31': 'канон', 'charges31': 'канон', 'icosian31': 'канон', 'nbhd31': 'канон', 'w1_31': 'канон', 'w2_31': 'канон', 'unify31': 'канон', 'where31': 'канон', 'engine_h2b_31': 'канон', 'engine_p31': 'канон', 'ai5_31': 'канон', 'engine_h2c_31': 'канон', 'nucleon_hf31': 'канон', 'w4_31': 'канон', 'bob31': 'канон', 'lithium31': 'канон', 'dc31': 'канон', 'w5_31': 'канон', 'engine_h2d_31': 'канон', 'li_ci31': 'канон', 'tree31': 'канон', 'd1_31': 'канон', 'w6_31': 'канон', 'worldgen31': 'канон', 'k3_31': 'канон', 'k6_31': 'канон', 'k5_31': 'канон', 'k2_31': 'канон', 'k5b_31': 'канон', 'k4_31': 'канон', 'k6b_31': 'канон', 'ga1_31': 'канон', 'ga2_31': 'канон', 'ga3_31': 'канон', 'ga4_31': 'канон', 'b2_31': 'канон', 'b3_31': 'канон', 'b4_31': 'канон', 'b5_31': 'канон', 'ga5_31': 'канон', 'g1_31': 'канон', 'b6_31': 'канон', 'g2_31': 'тупик', 'g3_31': 'канон', 'ytop31': 'канон', 'g4_31': 'канон', 'b7_31': 'канон', 'g5_31': 'канон', 'k10_31': 'канон', 'k10c_31': 'канон', 'k10dw_31': 'канон', 'k10p_31': 'канон', 'k10s_31': 'канон', 'k10m_31': 'тупик', 'd3b_31': 'канон', 'bd31': 'тупик', 'bd2_31': 'тупик', 'bd5_31': 'канон', 'bd6_31': 'канон', 'gold31': 'канон', 'g6_31': 'канон', 'k10z_31': 'канон', 'bdcone2_31': 'канон', 'bdcone3_31': 'тупик', 'core31': 'канон', 'seam31': 'канон', 'sakh31': 'тупик', 'cone31': 'канон', 'cone4_31': 'канон', 'cone4f_31': 'канон', 'cone4g_31': 'канон', 'conecr31': 'канон', 'tt31': 'канон', 'cone4cr_31': 'канон', 'ttw31': 'канон', 'gw31': 'канон', 'k7a_31': 'тупик', 'gen2_31': 'тупик', 'k7c_31': 'канон', 'k7c6_31': 'канон', 'rscan_31': 'канон', 'evac_31': 'тупик', 'gmass_31': 'тупик', 'chir6_31': 'канон', 'color6_31': 'канон', 'gen7_31': 'канон', 'so4_31': 'канон', 'sec6_31': 'канон', 'ene6_31': 'тупик', 'flux6_31': 'канон', 'fluxm_31': 'тупик', 'fluxcol_31': 'тупик', 'score31': 'канон', 'ind10_31': 'канон', 'ind10f_31': 'история', 'ind10w_31': 'канон', 'ev4_31': 'тупик', 'vp4_31': 'канон', 'alpha10_31': 'канон', 'alpha2_31': 'канон', 'unif_31': 'канон', 'vac3_31': 'канон', 'vac3a_31': 'канон', 'vac3g_31': 'канон', 'idx6_31': 'канон', 'ov6_31': 'канон', 'ov6m_31': 'канон', 'ov6y_31': 'канон', 'ovwin_31': 'канон', 'vac3t_31': 'канон', 'ovedge_31': 'история', 'ovtun_31': 'канон', 'ovpock_31': 'канон', 'ovdepth_31': 'канон', 'ovlayer_31': 'канон', 'ovanat_31': 'канон', 'ovmix_31': 'канон', 'ovt3_31': 'канон', 'ovwint_31': 'тупик', 'ovK_31': 'канон', 'ov6g_31': 'канон', 'ovbil_31': 'канон', 'ovgap_31': 'канон', 'ovphs_31': 'канон', 'ovcol_31': 'канон', 'ovMR_31': 'канон', 'ovhop_31': 'канон', 'ovdir_31': 'канон', 'ovhig_31': 'канон', 'ovhpi_31': 'канон', 'ovhq_31': 'канон', 'ovhnl_31': 'канон', 'ovhfb_31': 'канон', 'ovy15_31': 'канон', 'ovhP_31': 'канон', 'ovM_31': 'канон', 'ovwr_31': 'канон', 'ovrip_31': 'канон', 'ovcount_31': 'канон', 'ovlink_31': 'канон', 'ovthr_31': 'канон', 'ovchord_31': 'канон', 'ovward_31': 'канон', 'ovMcw_31': 'канон', 'ovwalkD_31': 'тупик', 'ovstop_31': 'канон', 'ovz3_31': 'канон', 'ovd1a_31': 'тупик', 'ovd1b_31': 'тупик', 'ovd1c_31': 'канон', 'ovd1c6_31': 'канон', 'doublersW_31': 'тупик', 'ovd1cs_31': 'канон', 'ovd1d_31': 'канон', 'ovsj16_31': 'канон', 'ovsj16s_31': 'канон', 'cliffC_31': 'канон', 'ad_31': 'канон', 'b1o_31': 'канон', 'b7p_31': 'канон', 'gapthin_31': 'канон', 'deepmass_31': 'канон', 'massform_31': 'канон', 'deeprob_31': 'канон', 'gapH_31': 'канон', 'higgsdef_31': 'канон', 'tiltthin_31': 'канон', 'tiltsym_31': 'канон', 'tiltmass_31': 'канон', 'tilt_31': 'канон', 'tiltrim_31': 'канон', 'tiltmass32_31': 'канон', 'torsion_31': 'канон', 'hops_31': 'канон', 'tsplit_31': 'канон', 'nambu_31': 'канон', 'layer_31': 'канон', 'layermix_31': 'канон', 'layerchk_31': 'канон', 'mass1_31': 'канон', 'onefield_31': 'канон', 'texture_31': 'канон', 'mass5_31': 'канон', 'zcount_31': 'канон', 'nest11_31': 'канон', 'chan15_31': 'канон', 'bitshelf_31': 'канон', 'higgsprof_31': 'тупик', 'gap2_31': 'канон', 'subsea_31': 'канон', 'point_31': 'канон', 'worlds_31': 'тупик', 'transport_31': 'канон', 'famread_31': 'тупик', 'phase_31': 'канон', 'transport2d_31': 'канон', 'stops_31': 'канон', 'famrank_31': 'канон', 'selfsim_31': 'канон', 'stitch_31': 'тупик', 'stops10_31': 'канон', 'stops2d_31': 'канон', 'ladder4_31': 'канон', 'shift_31': 'канон', 'shiftE_31': 'тупик', 'qwalk_31': 'канон', 'stop31_31': 'тупик', 'dirac3_31': 'канон', 'dirac3c_31': 'канон', 'sortangle_31': 'канон', 'wind_31': 'канон', 'carry_31': 'тупик', 'flux_31': 'тупик', 'classes_31': 'тупик', 'order10': 'канон', 'pairs31': 'канон', 'sepladder_31': 'история', 'stops3d_31': 'канон', 'perstops_31': 'канон', 'induced_31': 'канон', 'local_31': 'канон', 'turncount_31': 'канон', 'copies_31': 'канон', 'target_31': 'канон', 'bitsea_31': 'канон', 'mix15_31': 'канон', 'bitworld_31': 'канон', 'screen31': 'канон', 'light31': 'канон', 'unified_31': 'тупик', 'splitdepth_31': 'канон', 'running_31': 'канон', 'vacflip_31': 'канон', 'lepq_31': 'канон', 'stiffz_31': 'тупик', 'lepfac_31': 'канон', 'turnpairs_31': 'тупик', 'chanstops_31': 'канон', 'psscale_31': 'канон', 'pscheck_31': 'канон', 'twohdm_31': 'тупик', 'rimx_31': 'канон', 'dz_31': 'канон', 'zigzag_31': 'тупик', 'twowave_31': 'канон', 'turnvac_31': 'канон', 'scale_31': 'канон', 'nuscale_31': 'канон', 'vacuum_31': 'канон', 'mixsteps_31': 'канон', 'ckmamp_31': 'тупик', 'vacrange_31': 'тупик', 'rimsign_31': 'канон', 'cup_31': 'канон', 'winprof_31': 'тупик', 'collide_31': 'канон', 'twoscale_31': 'тупик', 'schwmps_31': 'канон', 'schwed_31': 'канон', 'retard11_31': 'канон', 'pairspec_31': 'канон', 'bound11_31': 'канон', 'mixroot_31': 'канон', 'step10d_31': 'канон', 'mixvac_31': 'тупик', 'lepton_rules_31': 'канон', 'rules_31': 'канон', 'vacladder_31': 'канон', 'ckmmirror_31': 'тупик', 'nuB_31': 'тупик', 'fam3_31': 'канон', 'ladderc_31': 'канон', 'nine_31': 'канон', 'nulad_31': 'канон', 'meet2_31': 'канон', 'spect10_31': 'канон', 'scale11_31': 'канон', 'rim3sea_31': 'канон', 'seaprof_31': 'канон', 'mirror_31': 'канон', 'lepnu_31': 'канон', 'adcolor_31': 'канон', 'walk3_31': 'канон', 'pair2_31': 'канон', 'orbit_31': 'канон', 'nuclight_31': 'канон', 'crysnuc_31': 'канон', 'gluegrain_31': 'канон', 'qcd11_31': 'канон', 'pdecay_31': 'канон', 'mixaudit_31': 'канон', 'qcdmps_31': 'канон', 'nucleon11_31': 'канон', 'winmix_31': 'канон', 'texmix_31': 'канон', 'crossmix_31': 'канон', 'sortdepth_31': 'канон', 'mirrormix_31': 'канон', 'pmns_31': 'канон', 'tbmvac_31': 'канон', 'mutau_31': 'канон', 'leptshift_31': 'канон', 'sandbox31': 'канон', 'scenes31': 'канон', 'objects31': 'канон', 'recoil31': 'канон', 'scenes2_31': 'канон', 'scenes3_31': 'канон', 'lamb31': 'канон', 'engine_h31': 'канон', 'engine_coll31': 'канон', 'engine_h2_31': 'канон', 'constructor_31': 'канон', 'scenes4_31': 'канон'}
for _k, _v in STATUS31.items():
    if _k in REG and not REG[_k]['title'].startswith('['): REG[_k]['status'] = _v; REG[_k]['title'] = f'[{_v}] ' + REG[_k]['title']

# ---------- гигиена 19 окт.: блоки по смыслу, архив отдельно (история и тупики не удаляются — на них ссылаются документы) ----------
for _k, _v in {'lithium_scf': 'история', 'lithiumnew': 'история', 'helium_field': 'история', 'baryon11': 'история'}.items():
    if _k in REG and not REG[_k]['title'].startswith('['): REG[_k]['status'] = _v; REG[_k]['title'] = f'[{_v}] ' + REG[_k]['title']
BLOCK_OF = {
    'Движок мира': ['engine_h31', 'engine_coll31', 'engine_h2_31', 'engine_h2b_31', 'engine_p31', 'engine_h2c_31', 'nucleon_hf31', 'bob31', 'lithium31', 'engine_h2d_31', 'li_ci31', 'lamb31', 'sandbox31', 'scenes31', 'objects31', 'recoil31', 'scenes2_31', 'scenes3_31', 'constructor_31', 'scenes4_31'],
    'Показ 3+1 (3D)': ['twoslit31', 'observer31', 'hom31', 'h2show31', 'atom3d31', 'scatshow31', 'ymtube31', 'clockshow31'],
    'Мир, свет, масса': ['world', 'clock', 'dispersion', 'whytau', 'nonull', 'light31'],
    'Поле и атом 1+1': ['field11', 'charge_force', 'atom11', 'hydrogen11', 'geom_charge', 'abcorner11'],
    'Фермионы 1+1: спин, Паули, обмен': ['dirac_walk', 'lightspin', 'orderatom', 'pauli_atom', 'onebody_long', 'onerule', 'heliumorder', 'pairexchange', 'pairnorm', 'vectorvertex', 'pairensemble'],
    'Трек 1+1: масса-дефект, химия, Швингер, цвет, вакуум': ['phasonmass11', 'kappa11', 'geomatom11', 'disp11', 'h2vertex11', 'h2phase11', 'schwinger11', 'vacuum11', 'nopair11', 'color11', 'scatter11', 'lightq11', 'h2ao11', 'gap11', 'slice11', 'cov11', 'chiral11', 'schwslice11', 'onen11'],
    'Пары и Белл': ['light_point', 'bell', 'pair'],
    'Трек 3+1: перенос': ['same31', 'tail31', 'atom31s', 'mol31s', 'poisson31', 'count31', 'dirac31', 'gap31', 'baryon31', 'latcheck31', 'levels31', 'twoe31', 'scat31', 'wave31', 'rad31', 'nucleon31', 'ym31', 'gamma31', 'clock31', 'zeeman31', 'slicelaw31', 'ylaw31', 'bell31', 'arrow31', 'lepton31', 'su3_31', 'glueball31', 'doublers31', 'vacpol31', 'localkin31', 'arith31', 'classes31', 'wall31', 'inner31', 'phason31', 'gen31', 'chiral31', 'aoki31', 'aoki2f31', 'patterns31', 'gen_a4_31', 'holo31', 'n1_31', 'charges31', 'icosian31', 'nbhd31', 'w1_31', 'w2_31', 'unify31', 'where31', 'ai5_31', 'w4_31', 'dc31', 'w5_31', 'tree31', 'd1_31', 'w6_31', 'worldgen31', 'k3_31', 'k6_31', 'k5_31', 'k2_31', 'k5b_31', 'k4_31', 'k6b_31', 'ga1_31', 'ga2_31', 'ga3_31', 'ga4_31', 'b2_31', 'b3_31', 'b4_31', 'b5_31', 'ga5_31', 'g1_31', 'b6_31', 'g2_31', 'g3_31', 'ytop31', 'g4_31', 'b7_31', 'g5_31', 'k10_31', 'k10c_31', 'k10dw_31', 'k10p_31', 'k10s_31', 'k10m_31', 'd3b_31', 'bd31', 'bd2_31', 'bd5_31', 'bd6_31', 'gold31', 'g6_31', 'k10z_31', 'bdcone2_31', 'bdcone3_31', 'core31', 'seam31', 'sakh31', 'cone31', 'cone4_31', 'cone4f_31', 'cone4g_31', 'conecr31', 'tt31', 'cone4cr_31', 'ttw31', 'gw31', 'k7a_31', 'gen2_31', 'k7c_31', 'k7c6_31', 'rscan_31', 'evac_31', 'gmass_31', 'chir6_31', 'color6_31', 'gen7_31', 'so4_31', 'sec6_31', 'ene6_31', 'flux6_31', 'fluxm_31', 'fluxcol_31', 'score31', 'ind10_31', 'ind10f_31', 'ind10w_31', 'ev4_31', 'vp4_31', 'alpha10_31', 'alpha2_31', 'unif_31', 'vac3_31', 'vac3a_31', 'vac3g_31', 'idx6_31', 'ov6_31', 'ov6m_31', 'ov6y_31', 'ovwin_31', 'vac3t_31', 'ovedge_31', 'ovtun_31', 'ovpock_31', 'ovdepth_31', 'ovlayer_31', 'ovanat_31', 'ovmix_31', 'ovt3_31', 'ovwint_31', 'ovK_31', 'ov6g_31', 'ovbil_31', 'ovgap_31', 'ovphs_31', 'ovcol_31', 'ovMR_31', 'ovhop_31', 'ovdir_31', 'ovhig_31', 'ovhpi_31', 'ovhq_31', 'ovhnl_31', 'ovhfb_31', 'ovy15_31', 'ovhP_31', 'ovM_31', 'ovwr_31', 'ovrip_31', 'ovcount_31', 'ovlink_31', 'ovthr_31', 'ovchord_31', 'ovward_31', 'ovMcw_31', 'ovwalkD_31', 'ovstop_31', 'ovz3_31', 'ovd1a_31', 'ovd1b_31', 'ovd1c_31', 'ovd1c6_31', 'doublersW_31', 'ovd1cs_31', 'ovd1d_31', 'ovsj16_31', 'ovsj16s_31', 'cliffC_31', 'ad_31', 'b1o_31', 'b7p_31', 'gapthin_31', 'deepmass_31', 'massform_31', 'deeprob_31', 'gapH_31', 'higgsdef_31', 'tiltthin_31', 'tiltsym_31', 'tiltmass_31', 'tilt_31', 'tiltrim_31', 'tiltmass32_31', 'torsion_31', 'hops_31', 'tsplit_31', 'nambu_31', 'layer_31', 'layermix_31', 'layerchk_31', 'mass1_31', 'onefield_31', 'texture_31', 'mass5_31', 'zcount_31', 'nest11_31', 'chan15_31', 'bitshelf_31', 'higgsprof_31', 'gap2_31', 'subsea_31', 'point_31', 'worlds_31', 'transport_31', 'famread_31', 'phase_31', 'transport2d_31', 'stops_31', 'famrank_31', 'selfsim_31', 'stitch_31', 'stops10_31', 'stops2d_31', 'ladder4_31', 'shift_31', 'shiftE_31', 'qwalk_31', 'stop31_31', 'dirac3_31', 'dirac3c_31', 'sortangle_31', 'wind_31', 'carry_31', 'flux_31', 'classes_31', 'order10', 'pairs31', 'sepladder_31', 'stops3d_31', 'perstops_31', 'induced_31', 'local_31', 'turncount_31', 'copies_31', 'target_31', 'bitsea_31', 'mix15_31', 'bitworld_31', 'screen31', 'light31', 'unified_31', 'splitdepth_31', 'running_31', 'vacflip_31', 'lepq_31', 'stiffz_31', 'lepfac_31', 'turnpairs_31', 'chanstops_31', 'psscale_31', 'pscheck_31', 'twohdm_31', 'rimx_31', 'dz_31', 'zigzag_31', 'twowave_31', 'turnvac_31', 'scale_31', 'nuscale_31', 'vacuum_31', 'mixsteps_31', 'ckmamp_31', 'vacrange_31', 'rimsign_31', 'cup_31', 'winprof_31', 'collide_31', 'nuB_31', 'fam3_31', 'ladderc_31', 'nine_31', 'nulad_31', 'meet2_31', 'spect10_31', 'scale11_31', 'rim3sea_31', 'seaprof_31', 'mirror_31', 'ckmmirror_31', 'vacladder_31', 'twoscale_31', 'lepnu_31', 'rules_31', 'lepton_rules_31', 'mixvac_31', 'step10d_31', 'bound11_31', 'mixroot_31', 'adcolor_31', 'pairspec_31', 'retard11_31', 'schwed_31', 'schwmps_31', 'walk3_31', 'pair2_31', 'qcd11_31', 'pdecay_31', 'mixaudit_31', 'qcdmps_31', 'nucleon11_31', 'winmix_31', 'texmix_31', 'crossmix_31', 'sortdepth_31', 'mirrormix_31', 'pmns_31', 'tbmvac_31', 'mutau_31', 'leptshift_31', 'orbit_31', 'nuclight_31'],
    'Атом 3+1 (задел; канон)': ['coulomb31', 'hydrogen31', 'rules31', 'atomorder31', 'chaingeom31', 'observers31', 'algebra31', 'domain31', 'density31', 'phase31', 'spinflip31', 'moving31', 'twobody31', 'gauge31'],
    'Гравитация среза, цвет, космология': ['slice_rt', 'nonabelian', 'color', 'eos'],
}
_ARCH = 'Архив: история и тупики'
_order = []
for _b, _ids in BLOCK_OF.items():
    for _k in _ids:
        if _k in REG and REG[_k].get('status') not in ('история', 'тупик'): REG[_k]['block'] = _b; _order.append(_k)
for _k, _v in REG.items():
    if _k not in _order and _v.get('status') not in ('история', 'тупик'): _order.append(_k)       # не разнесённые — в конец своих блоков
for _k, _v in REG.items():
    if _v.get('status') in ('история', 'тупик'): _v['block'] = _ARCH; _order.append(_k)
REG = {_k: REG[_k] for _k in _order}


# ======================= ВЗЯТО РУКАМИ =======================
# Всё, что опыт берёт не из ядра (core.py: тень в шаре + порядок). Плотность ρ и размер области — масштаб и окно обзора, не физика;
# здесь их нет. Цель роадмапа — чтобы эти списки сокращались. Пустой список — опыт целиком из ядра.
JOHNSTON = 'закон движения — пропагатор Джонстона (сумма по цепочкам: ½ на шаг, −m²/ρ на остановку)'
HAND = {
    'geomatom11': ['масса — остановки на глубоких событиях (k = 1), κ = m²/ρ_k (масса задана)', 'поле ядра — трубка событий'],
    'pairgeo11': ['вершина (F/2)·[несравнимы]·4m₁m₂/ρ² (массы в вершине — статика)', 'прибор — подгонка с известными частотами'],
    'h2vertex11': ['ядра неподвижны (Борн — Оппенгеймер)', 'вершина (Ē − U)·[несравнимы] — «полюсное» приближение'],
    'disp11': ['κ (вес остановки) задан'],
    'h2ao11': ['закон поля V = F|x| с наклоном кристалла (как во всей химии 1+1)', 'атом кристалла переносится к каждому ядру (кристалл однороден в среднем)', 'спин ½ как внутренняя метка (из 3+1)'],
    'chiral11': ['закон поля цвета', 'большое N', 'связь g — единственная данность'],
    'latcheck31': ['настоящие координаты — только в приборе сверки'],
    'levels31': ['масса m, связь κ — условия опыта', 'окно волновой функции периодическое (L ≥ 45a₀)'],
    'twoe31': ['ядра неподвижны (Борн — Оппенгеймер)', 'Z, масса — условия опыта', 'окно периодическое (L = 8–10a₀)'],
    'clock31': ['форма среза — Шварцшильд (M — условие опыта)', 'слой наблюдателя — по времени Киллинга (симметрия мира)'],
    'twoslit31': ['стенка и щели — условия опыта (толщина 10ā: точный импульс нелокален)', 'поглощающий слой у краёв окна (экран бесконечен)', 'масса, k₀ пакета'],
    'h2show31': ['ядра — события на узлах (R = 2ā)', 'окно 16³ на электрон — показ'],
    'atom3d31': ['ядро — событие на узле; κ = 0.5', 'окно 24a₀ — показ'],
    'ymtube31': ['группа SU(3), β = 5.7 — условия опыта', 'неподвижные кварки — петля Вильсона (прибор чтения)'],
    'clockshow31': ['форма среза — Шварцшильд (M — условие опыта)'],
    'arrow31': ['беспорядочное поле и начальный пакет — условия опыта'],
    'lepton31': ['закон КЭД Ṽ = 4πα/q² (мгновенный кулон), α — условие опыта'],
    'su3_31': ['кубическое поле θ = 2cos 2π/7 — выбор кандидата (тень из двух копий)', 'образующие группы Лоренца — бусты из Z[θ] и повороты куба'],
    'glueball31': ['группа SU(3), β = 5.7 — условия опыта', 'сглаживание APE — прибор чтения'],
    'patterns31': ['ничего: только ядро и точная арифметика (генераторы Лоренца кристалла — бусты из Z[τ] и повороты куба)'],
    'gen_a4_31': ['ничего; сравнение смешивания — со стандартной схемой A₄ (остаточные Z₃ и Z₂ — допущение схемы)'],
    'holo31': ['способы переноса стрелки тени — три естественных кандидата (выбор опыта); куб-окно — проба'],
    'n1_31': ['в части В: N = 3 и случайные связи — проба принципа калибровки'],
    'charges31': ['ничего: точная арифметика (генераторы — бусты Z[τ], повороты куба, отражение)'],
    'icosian31': ['другое кольцо — икосианы (проба ветки Р2), форма q той же записи'],
    'nbhd31': ['лабораторная система (словарь, не инвариант); радиусы окрестностей'],
    'w1_31': ['слова из генераторов — выборка; пути из 4 связей — случайные цепочки'],
    'w2_31': ['параметры закрученной массы m, μ, r — проба; слова Лоренца — выборка'],
    'unify31': ['сама сущность (5 битов, чётный набор) — кандидат в правило мира, не вывод из ядра'],
    'where31': ['ничего: точная алгебра Клиффорда и арифметика зарядов'],
    'engine_h2b_31': ['ядра — неподвижные точки; базис — готовые состояния (и орбитали H₂⁺ как проба); m, κ — числа мира'],
    'engine_p31': ['масса составляющего кварка, α_s, √σ = 440 МэВ (радиус); правило «5 битов» — сущность §60'],
    'ai5_31': ['ничего: точная алгебра'],
    'engine_h2c_31': ['ядра — неподвижные точки; семейство ζ = 1, 1.25, 1.6 — выбор набора масштабов'],
    'nucleon_hf31': ['m_q, α_s, √σ = 440 МэВ; контактный δ на узле'],
    'w4_31': ['ничего: точная алгебра Клиффорда'],
    'bob31': ['прямые траектории, скорость, начальное |↑↓⟩'],
    'lithium31': ['ядро Z = 3 — неподвижная точка; κ = 0.2, окно 96 — выбор решётки; конфигурация 1s²2s'],
    'dc31': ['второе внутреннее пространство R⁶ — гипотеза (новая структура)'],
    'w5_31': ['юкавы y; унитарная калибровка — выбор'],
    'engine_h2d_31': ['ядра — неподвижные точки; набор масштабов ζ — выбор'],
    'li_ci31': ['ядро Z = 3 — точка; набор семейств Z — выбор базиса'],
    'tree31': ['лабораторная окрестность (словарь); радиус 0.6'],
    'd1_31': ['n = 10 и толщина слоя — гипотеза Д1 (слой — руками)'],
    'w6_31': ['выбор 2-форм (кратчайшие связи) — проба'],
    'objects31': ['R = 1.5 a₀ (узлы решётки); два электрона в одной орбитали — синглет'],
    'scenes31': ['состав сцен, b, R, F — выбор; поглощающий край — прибор; траектории ядер заданы'],
    'sandbox31': ['траектории ядер заданы (без отдачи); электроны независимы; R = 2.5 a₀, b = 3 a₀, v = 2 v₀ — выбор сцены'],
    'k3_31': ['толщина слоя и плотность — как в Д1 (руками)'],
    'k6_31': ['какое состояние конденсирует (пустое) — правило-кандидат; масштаб — руками'],
    'k5_31': ['состав полей ступени (бидублет, поле ломки) — выбор; одна петля без порогов; опытные α, sin²θ_W, α_s на M_Z'],
    'b2_31': ['поле ломки (дублет/триплет) и бидублет (вещ./компл.) — варианты; 3 поколения — опыт; пороги не учтены'],
    'b3_31': ['гипотеза Калуцы — Клейна для поворотов тени; ρ и w — свободные параметры кристалла'],
    'b4_31': [],
    'b5_31': ['гипотеза Калуцы — Клейна; Ц2 с дублетом; запутанность 4.9 — из §92 (свои допущения)'],
    'g1_31': ['гипотеза Калуцы — Клейна; мишень 0.81–0.93 из §96, §100'],
    'b7_31': ['составы поля ломки — перебор (шесть); f = 1; m_D(ν₃) = m_t на M_R (Пати — Салам); пороги не учтены'],
    'k10_31': ['жёсткость ребра — средний вес / h²; s(M) — скаляр на кубической решётке (как ga2)'],
    'bdcone2_31': ['ρ = 4, L = 18'],
    'bdcone3_31': ['ρ = 4, L = 18, 4 посева'],
    'core31': ['составы СМ и полный'],
    'seam31': ['ρ = 4, L = 16'],
    'sakh31': ['48 × 24²'],
    'cone31': ['R = 14, 20, 26'],
    'cone4_31': ['R = 8, 12, 16; сетка 48²'],
    'cone4f_31': ['R = 4, 6, 8; сетка 10²'],
    'cone4g_31': ['R = 12'],
    'conecr31': ['R = 14–26 и 8–16'],
    'tt31': ['96³'],
    'cone4cr_31': ['R = 12, R_t = 10…22'],
    'ttw31': ['96³'],
    'gw31': ['h₀ = 0.25, период 60'],
    'k7a_31': ['r = 1.7654, k = 2, 4'], 'gen2_31': ['r = 1.7654, k = 4'], 'rscan_31': ['k = 4 вместо 6'], 'evac_31': ['только фермионы, без потенциала стенки'], 'so4_31': ['k = 4 вместо 6', 'поле Q_j = y·y·Γ — модель конденсата', 'энергия — только море фермионов (цена поля не учтена)'], 'ind10_31': ['шаг слоя a = 4.77·ā₄ (ā₄ = 0.178, вариант D)', 'регулятор — квадратная 4D-решётка (кристалл ≈ решётка в 3–5 %, §129–130)'], 'vp4_31': ['решётка Вильсона r = 1, тор L = 16'], 'nuB_31': ['f = 1', 'm_D(ν₃) = m_t'], 'unif_31': ['опыт при M_Z — вход', 'составы поля ломки A–D'], 'vac3_31': ['член спаривания — модель J', 'среднее ε = 0.01 и M = 11.7195 зафиксированы'], 'vac3a_31': ['то же'], 'vac3g_31': ['член спаривания и поле Q_j — модели J', 'фон ρ = 0.2'], 'ov6y_31': ['наклон t·y·Γ₇ — модель Хиггса', 'первый порядок по полю', 'фон «2 + 1» при ρ = 0.2'], 'ovwin_31': ['член спаривания — модель J'], 'vac3t_31': ['наклон — модель Хиггса', 'фон «2 + 1» при ρ = 0.2'], 'ovedge_31': ['член спаривания — модель J', 'вывод «стена = слой W = M» снят §155'], 'ovtun_31': ['член спаривания — модель J'], 'ovpock_31': ['член спаривания — модель J'], 'ov6m_31': ['наклон t·y·Γ₇ — модель Хиггса', 'фон «2 + 1» при ρ = 0.2', 'вид в слитом секторе — по наибольшему весу'], 'ov6_31': ['член спаривания — модель J', 'масса стенки M — параметр перекрытия'], 'idx6_31': ['член спаривания ε = 0.01 — модель', 'окно открытое — индекс не топологический', 'поток — фазы Пайерлса, симметричная калибровка'], 'alpha2_31': ['бег α₄ от опыта при M_Z (цепочка D) — вход', 'форма метрологии — по меткам (W), общий масштаб s — из условия', 'μ_R = 1'], 'alpha10_31': ['средний индекс T = 1/8 на вейлевское состояние', 'μ_R — масштаб шага (1 или 0.5)', 'метрология U/W'], 'ev4_31': ['2 толстые оси вместо 4, 1–2 тонкие вместо 6', 'поперечные толстые — решёточные импульсы', 'кинетика — МКЭ на Делоне (не из порядка)'], 'ind10w_31': ['регулятор — квадратная 4D-решётка', 'вклад моды — среднее по слоям меток с весом p'], 'ind10f_31': ['шаг слоя a = 0.849 одинаков для всех меток (неверно: плотность по меткам ∝ w, §145)', 'регулятор — квадратная 4D-решётка', 'калибровочные поля — геометрия, в наведение не входят (§128)', 'Калуца — Клейн 4.43 — со связью из опыта'], 'score31': ['v = 246 ГэВ — вход', 'm_D(ν₃) на M_R = 84 ГэВ (§113)'], 'fluxcol_31': ['поток как модель J', 'член спаривания ε = 0.01 — модель'], 'flux6_31': ['поток как модель J', 'член спаривания ε = 0.01 — модель'], 'fluxm_31': ['поток как модель J; величины потока — целые кванты по оценке площади окна (2τ)²', 'масса стенки — от мира без потока'], 'ene6_31': ['поле Q_j = y·y·Γ₇ — модель конденсата', 'энергия — только море фермионов, цена поля не учтена'], 'sec6_31': ['поле Q_j = y·y·Γ₇ — модель конденсата', 'член спаривания ε = 0.01 — модель'], 'gen7_31': ['член спаривания ε — модель, его неравенство по плоскостям задано руками (δ)', 'цена конденсата c·ΣΔε² — модель', 'векторы из work/k7c6_Xe.npy'], 'color6_31': ['член спаривания ε = 0.01 — модель', 'векторы из work/k7c6_Xe.npy'], 'chir6_31': ['член спаривания ε = 0.01 — модель', 'векторы из work/k7c6_Xe.npy'], 'gmass_31': ['перекрытия плотностей вместо спинорной свёртки', 'член спаривания ε = 0.01 — модель', 'векторы из work/k7c6_Xe.npy'], 'k7c6_31': ['член спаривания ε·Σ y²y² (ε = 0.01) — модель действия конденсата', 'векторы LOBPCG из work/ (пересчитываются прогоном k7c6_31)'], 'k7c_31': ['k = 4 вместо 6 (точный счёт)', 'член спаривания ε·(y₀²y₁² + y₂²y₃²) — модель действия конденсата, сила ε выбрана'],
    'k10z_31': ['r = 1.7654 (ρ* = 0.24)'],
    'g6_31': ['варианты D и A'],
    'gold31': ['ящик 24⁴'],
    'bd31': ['NW', 'TMAX'],
    'bd2_31': ['L = 30, ρ = 1'],
    'bd5_31': ['4 мира, v ≤ 40'],
    'bd6_31': ['ящик 18⁴'],
    'd3b_31': ['5 мод, состояние χ = ν^c + 0.1 ν'],
    'k10m_31': ['два кандидата профиля массы; k = 2, 4; сетки значений'],
    'k10s_31': ['масса стенки M = 4.75 — вход (лучшая из трёх проб); LOBPCG, 1500 итераций'],
    'k10p_31': ['коэффициент μ — вход (скан); k = 2, 4; Вильсон r = 1'],
    'k10dw_31': ['масса доменной стенки M — вход (скан); k = 2, 4 вместо 6; Вильсон r = 1'],
    'k10c_31': ['k = 2, 4 вместо 6; разность — к ближайшей метке; Вильсон r = 1 в эрмитовой форме'],
    'g5_31': ['молекулы — перенос 0.88 со слоя-куба; G₁₀ = ā⁸ и 8πG₁₀ = ā⁸ — соглашения'],
    'g4_31': ['пороги — множитель 3 в обе стороны (оценка, не расчёт масс тяжёлых полей)'],
    'ytop31': ['гипотеза y_t = g₂ на масштабе ломки; одна петля; СМ-бег и выше M_R (эпоха Пати — Салама не учтена)'],
    'g3_31': ['гипотеза Калуцы — Клейна; Ц2 (дублет); sin²θ_W — опыт (одно число вместо ρ)'],
    'g2_31': ['гипотеза Калуцы — Клейна; Ц2; α и α_s при M_Z — опыт; пороги не учтены (±2 % в отношении ⇒ ±0.015 в sin²θ_W)'],
    'scenes3_31': ['прямые траектории ядер; скорость 0.1 ат. ед. (в `bob31` — 0.001: сцена иначе не уложится во время); прицельный параметр выбран для φ ≈ π/2'],
    'scenes2_31': ['среднее поле (без обмена и корреляции); масса нуклона 20 (чтобы колебание было быстрым); поле F = 0.002 ат. ед.'],
    'recoil31': ['масса нуклона 50 (чтобы отдача была видна); ядра классические'],
    'b6_31': ['m_ν^D = m_u (один бидублет); коэффициент оператора размерности 5 = 1; f = 1'],
    'ga5_31': ['гипотеза Доу — Соркина S = N; буст ≤ 0.3; 8 миров — тяжёлый хвост'],
    'ga4_31': ['соглашение α_g = G·E²/4π — выбор (другие дают 0.08–3.9); n из §90 при ρ = 1'],
    'ga3_31': ['составы хиггсов SO(10) — выбор; формула трансмутации — оценка; N_int — при слоях w = 1.4–2.6'],
    'ga2_31': ['гипотеза наведённой гравитации; калибровочные поля как пары скаляров (без члена Кабата); удвоители Вильсона входят в счёт'],
    'ga1_31': ['гипотеза Доу — Соркина (энтропия = число молекул); случайные бусты ≤ 0.6, поперечник 12ℓ'],
    'k6b_31': ['M_G, M_R — из К5б; формула срока жизни — порядок без адронного множителя; гипотеза «шаг = 1/M_G»'],
    'k4_31': ['β, κ, решётка 8⁴ — выбор; решётка гиперкубическая (не граф кристалла); конденсат — в унитарной калибровке'],
    'k5b_31': ['состав полей ступени — выбор; опытные α, sin²θ_W, α_s на M_Z; без юкав; пороги — оценка'],
    'k2_31': ['перебор коэффициентов |a|, |b| ≤ 6 — выборка'],
    'worldgen31': ['перебор (d, k) — выбор кандидатов; толщина слоя тонких координат (алфавит) — свободный параметр; 6 тонких — руками (слой)'],
    'lamb31': ['релятивистские константы КЭД (19/30, −1/8, ln 1/α²) — формула; α — число мира'],
    'engine_h31': ['ядро атома — неподвижный заряд; m, κ — числа мира; однородное поле — условие опыта'],
    'engine_coll31': ['ядро атома — неподвижный заряд; пролетающий протон — заданная прямая (без отдачи); m, κ — числа мира'],
    'engine_h2_31': ['ядра — неподвижные точечные заряды на узлах; форма Гайтлера–Лондона — выбор метода; m, κ — числа мира'],
    'aoki2f31': ['канал аннигиляции — контакт g_A руками (знак — из 1+1, §69; величина не выведена)'],
    'aoki31': ['кинетика Вильсона r = 1 (заместитель оператора порядка); струна σ, C_F; среднее поле (Хартри — Фок)'],
    'chiral31': ['ручность связи — инвариант куба f(d); пути — случайные блуждания по связям (4 шага)'],
    'gen31': ['модули n = 2…5; мир ромб ρ = 4, H = 9'], 'classes31': ['мир ромб ρ = 4, H = 9'], 'wall31': ['эталон стенки — свободный Дирак Шамира, M = 0.9'], 'inner31': ['модуль 2'], 'phason31': ['три случайных сдвига окна'],
    'arith31': ['модуль 2 — выбор самого малого идеала (проверены и другие: 3, 5, 7, 11, 13)'],
    'localkin31': ['кинетика Вильсона (r = 1) — заместитель оператора порядка с ближайшим слоем', 'законы взаимодействия — как в gap31 / lepton31'],
    'vacpol31': ['кинетика Вильсона (r = 1) — заместитель оператора порядка с ближайшим слоем (тот же характер: одна лёгкая, удвоители тяжёлые), не он сам', 'α — малый параметр (первый порядок)'],
    'doublers31': ['первый порядок из ядра порядка — по первому моменту ядра (s = Σ K(d) d sin p·d) — выбор способа', 'срез как у dirac31 (ρ = 1, R = 7.5)'],
    'schwslice11': ['КЭД₂ один аромат, σ = e²/2 — условия модели (Швингер)', 'кольцо (без краёв) — условие опыта'],
    'onen11': ['большое N + RPA; жёсткость — через ГОР при малой m'],
    'bell31': ['поле прибора Штерна — Герлаха (вдоль n, градиент) — идеализация, направления — условия опыта', 'молекула разведена без потери спинового состояния (только спин)', 'Боб: идеальный Белл (вариант а) или обмен + повороты полем (вариант б)'],
    'observer31': ['поле в левой щели (метка пути) — условие опыта', 'стенка, щели, поглощающий слой — как twoslit31'],
    'hom31': ['делитель — барьер с прохождением ½ (высота — по прохождению одной частицы)', 'статистика (бозоны / фермионы) — симметрия волны по перестановке'],
    'scatshow31': ['Юкава g = 0.4, μ = 0.5 — условия опыта (обмен массивным бозоном)', 'окно 72³ — показ'],
    'ylaw31': ['группа SU(3) и β = 5.7 — условия опыта', 'сглаживание пространственных связей и multihit — только чтение (⟨W⟩ не меняют)'],
    'slicelaw31': ['срез — решение Р–Т; M и δA (материя вложения) — условия опыта', 'слой наблюдателя — по времени Киллинга (симметрия мира)'],
    'zeeman31': ['масса, связь κ, поле B — условия опыта'],
    'gamma31': ['форма среза — Шварцшильд, вложенный с поворотом (масса M и ω — условия опыта)', 'порядок — хорда в объемлющем R^{1,7}'],
    'ym31': ['группа SU(3) и связь β — условия опыта', 'евклидово чтение: ось слоёв как ровная (шаги слоёв 1 : τ : τ² не моделируются)', 'сглаживание пространственных связей — прибор чтения'],
    'nucleon31': ['σ — масштаб; C_F = 4/3, лестница', 'вакуум — на большой решётке того же шага, перенос по |p|', 'окно волновой функции периодическое'],
    'wave31': ['скорость v, размер заряда — условия опыта', 'время — непрерывное между срезами (шаг слоёв не моделируется)'],
    'rad31': ['масса m, связь κ — условия опыта', 'фотон — моды решётки с ω = |k| (поперечные)'],
    'scat31': ['масса бозона μ, связь g — условия опыта', 'пакет (ширины, k₀) — условие опыта'],
    'baryon31': ['σ задаёт масштаб (единицы √σ)', 'масса кварка, α_s — условия опыта', 'закон Δ: цвет ε на вершине (как в 1+1)', 'окно волновой функции периодическое (≫ адрона)'],
    'gap31': ['σ задаёт масштаб (единицы √σ)', 'C_F = 4/3, лестница (Хартри — Фок)', 'масса кварка — условие опыта (κ = 0 — киральный предел)', 'коробка L√σ = 8 периодическая'],
    'dirac31': ['масса, связь — условия опыта', 'стенка вне шара событий'],
    'count31': ['массы и связи — условия опыта', 'кубическая решётка узлов — выбор формы ячейки (как ровная цепочка в 1+1)'],
    'poisson31': ['масса m, связь α — условия опыта', 'стенка у края среза'],
    'mol31s': ['закон поля 1/r с размазкой Λ (кулоновская часть)', 'стенка у края среза', 'массы, α, α_s, σ — условия опыта', 'антикварк — неподвижный (статический предел, кинетика приведённая 2√(k² + m²))'],
    'atom31s': ['закон поля 1/r с размазкой Λ (поле из счёта — пока сравнение)', 'стенка у края среза', 'масса m, связь α — условия опыта', 'окно мира — ромб высоты 2h'],
    'tail31': ['масса m задана (вопрос — даёт ли хвост счёта оболочку)', 'нормировка 8π — та же, что у счёта (§3)', 'окно мира — ромб высоты 2h'],
    'same31': ['масса m задана (J0(mτ̂) на паре — вопрос опыта: даёт ли счёт оболочку)', 'окно мира — ромб высоты 2h (τ̂ = 2h(N/n)^{1/d̂})', 'сдвиг a = 0.5 в счёте интервала'],
    'slice11': ['закон поля цвета V = σ|x| без нулевой моды', 'большое N'],
    'cov11': ['закон поля цвета', 'большое N', 'буст η = ln τ — выбор системы для проверки'],
    'gap11': ['срез — слой кристалла (равновременная постановка, как у эталона Барса — Грина)', 'энергия свободного кварка — синк-производная на счётной цепочке', 'закон поля цвета V = σ|x| без нулевой моды', 'большое N (только обмен)'],
    'lightq11': ['непрерывная КХД₂ (эталон, не кристалл): кулоновская калибровка, большое N'],
    'kappa11': ['закон Джонстона (½ за шаг, −κ за остановку); κ сканируется — это и есть вопрос'],
    'scatter11': ['g², μ, p — условия опыта'],
    'vacuum11': ['вакуум частиц — функция Минковского W₊(s²) из непрерывной теории (контроль; цель — вакуум из порядка)', 'цвет — метка на вершине (σ/2 на пару)'],
    'baryon11': ['цвет — метка на вершине: ε_abc → σ/2 на пару', 'вакуум заполнен: только тяжёлые кварки', 'норма вершины трёх тел — тест Уорда'],
    'color11': ['цвет — метка на вершине (в 1+1 обмен мгновенный, глюонов нет)', 'вакуум заполнен: только тяжёлые кварки'],
    'nopair11': ['вакуум заполнен: частицы — только положительной частью (без пар)', 'вакуум — функция Минковского от интервала (форма функции — из непрерывной теории; интервал — счётом)'],
    'schwinger11': ['связь «аномалия → масса» — из бозонизации (непрерывная теорема), не с кристалла'],
    'h2phase11': ['ядра неподвижны (Борн — Оппенгеймер)', 'спин ½ — внутренняя метка (в 1+1 её нет)', 'орбитали — МНК по времени на частотах уровней (прибор)'],
    'phasonmass11': ['вес остановки κ — одно безразмерное число для всех k', 'тип частицы k (глубина в окне тени) — выбор', 'прибор — подгонка частот на срезах (slices.py)', 'источник — широкий пинок у начала'],
    'gauge31': ['масса m = 1, Zα = 0.6 (электрон у зерна: m ≈ ρ^¼)', 'вставка при собственной E (неподвижная точка)', 'мир — цилиндр (прошлое обрезано: не причинно-выпуклый)', 'гармоническая инверсия по равномерным корзинам — прибор'],
    'helium31': ['Z = 2, α_e = 0.4, масса 1 (как в 1+1-«гелии» по смыслу)', 'энергия в полюсе (вставка при собственной E, как в 1+1)', 'одновременность пар в приборе — по времени ядра (покоится)'],
    'abcorner11': ['поле — потенциал U0 справа от линии внутри ромба (внешний прибор)', 'фаза путей — интеграл U по прямым ногам'],
    'twobody31': ['одновременность пар для чтения — по времени кристалла (рамка центра масс)', 'константа обмена из нерелятивистского предела Вика–Каткоски', 'одна частица — вставка −2μU/ρ (нерелятивистски)'],
    'moving31': ['путь ядра задан (прямая x = vt)', 'поле — мягкий Кулон в рамке ядра (формула)', 'масса M = 0.618, α = 0.6'],
    'spinflip31': ['член Паули из уравнения Дирака (вставка в событиях — аналог −iU′ из 1+1)', 'рамка спина — стоянки цепей (наблюдатель)', 'масса m = 1/τ², α = 0.6'],
    'cornerspin31': ['направления уголков и время шага — по координатам (проверка механизма)', 'гладкое поле — формула'],
    'phase31': ['гладкое поле −α/√(r² + a²) — для сравнения с полем по связям', 'ΔT — время ядра (покоится; радар даёт то же до 0.1 %)', 'ядро существует за 8 единиц до пинка'],
    'localrule31': ['канон как эталон (поправка калибруется по нему)', 'вес связи c, остановка −m²/ρ', 'частота — гармоническая инверсия'],
    'density31': ['масса m = 1/τ², α = 0.6', 'стоянки цепей ±6', 'гармоническая инверсия — прибор'],
    'algebra31': ['вес связи c = √ρ/(2π√6) и остановка −m²/ρ (Джонстон)', 'число 3π — из непрерывного □⁻¹∗□⁻¹ = □⁻²', 'измеритель роста — как в grow31'],
    'domain31': ['масса m = 1/τ², α = 0.6', 'прибор — слои до r = 7 (координатный; радарный — observers31)', 'гармоническая инверсия — прибор'],
    'observers31': ['таблица n → ρV кристалла (часы цепей)', 'стоянки цепей: ядро и ±6 по трём осям (расстояния — радаром)', 'член Паули из уравнения Дирака', 'масса — Бессель, τ внутренних пар из объёма (Ф5 открыт)', 'гармоническая инверсия — прибор'],
    'chaingeom31': ['таблица n → ρV кристалла (калибровка счёта)', 'шаги цепочки выбраны по числу событий в интервале (n ∈ [20, 80])'],
    'atomorder31': ['масса — Бессель по τ из объёма (в 1+1 = сумма по цепочкам; в 3+1 — открыто)', 'спин — не учитывается (Ф7 открыт)', 'вес связи c = √ρ/(2π√6)', 'единица заряда — счёт событий за единицу времени', 'прибор — слои по r (часы из счёта проверены отдельно)'],
    'rules31': ['масса m = 1/τ², α = 0.6, a = 0.5', 'вес связи c = √ρ/(2π√6) (Джонстон)', 'τ внутренних пар — из объёма (ускоритель; на малом мире = счёт)', 'член Паули из уравнения Дирака; ∇U — аналитический', 'гармоническая инверсия — прибор'],
    'massive31': ['масса M = 0.7, α = 0.6, ядро смягчено a = 1, шар R = 6 (малый мир)', 'таблица n → v кристалла (калибровка счёта)', 'вес связи c = √ρ/(2π√6) (Джонстон)', 'потенциал вставкой при энергии E', 'член Паули из уравнения Дирака'],
    'boxorder31': ['плотность ρ = 1, ромб-мир', 'моменты — по распределению Пуассона (как у Соркина)', 'окно по времени 4 — обрезка', 'нормировка и голая масса — средняя теория'],
    'ordercone31': ['плотность ρ = 1, ромб-мир', 'вес e^{−ρV} — гауссиан по τ² (форма — выбор)', 'вершины наименьшего ромба ищутся среди близких (≤ 12 событий)', 'β′ = 0.05 у одностороннего — подбор под лёгкую частицу'],
    'hinvatom31': ['масса m = 1/τ²', 'размытый конус (β = 0.115), голая масса из ядра', 'потенциал вставкой при энергии E (самосогласование)', 'член Паули из уравнения Дирака', 'гармоническая инверсия: 6 слоёв, 8 мод — выбор прибора'],
    'energyatom31': ['масса m = 1/τ²', 'размытый конус (β = 0.115), голая масса из ядра', 'потенциал −α/√(r² + a²), α = 0.6 — вставкой при энергии E (точна для стационарного состояния; самосогласование)', 'член Паули из уравнения Дирака', 'несравнимые пары — по координатному времени'],
    'lightatom31': ['масса m = 1/τ² (относительно зерна)', 'размытый конус (c/2)e^{−ρπτ⁴/24}(1 ∓ β), β = 0.115; голая масса — из ядра', 'потенциал ядра −α/√(r² + a²), α = 0.6 — по нити Вильсона', 'член Паули из уравнения Дирака', 'несравнимые пары — по координатному времени'],
    'ladder31': ['масса m (скан)', 'размытый конус (c/2)e^{−ρπτ⁴/24}(1 ∓ β), β = 0.115; голая масса — из ядра', 'несравнимые пары — по координатному времени'],
    'fuzzy31': ['масса m = 1 (голая — выведена из ядра)', 'закон движения — сумма по цепочкам; свет — размытый конус (c/2)e^{−ρπτ⁴/24}(1 ∓ β) по обе стороны (форма — гауссиан, выбор; β — из средней теории)', 'несравнимые пары — по координатному времени', 'потенциал ядра по нити Вильсона', 'член Паули из уравнения Дирака'],
    'grow31': ['масса m = 1', JOHNSTON + '; в 3+1 — по связям', 'средняя теория — по посыпке (приближение)', 'веса слоёв (3, −7, 4) — выведены из трёх условий'],
    'ens31': ['масса m = 1', JOHNSTON + '; в 3+1 — по связям', 'потенциал ядра по нити Вильсона', 'член Паули из уравнения Дирака', 'сдвиги шара тени — выбор ансамбля', 'экстраполяция к нулевому росту — приближение'],
    'pauli31': ['масса m = 1', JOHNSTON + '; в 3+1 — по связям', 'потенциал ядра по нити Вильсона', 'величина заряда e² = α/2', 'облако 1s — из непрерывной теории (поле — из порядка или точное)', 'первый порядок по отталкиванию (приближение)'],
    'spin31': ['масса m = 1', JOHNSTON + '; в 3+1 — по связям, множитель √ρ/(2π√6)', 'потенциал ядра −α/√(r² + a²), a = 0.5 — вставлен по нити Вильсона', 'член Паули ∓iσ·∇U — из уравнения Дирака (готовый)', 'вставка z·e^{−r/2} — пробник второго порядка'],
    'whytau': ['число θ вместо τ (выбор опыта)'],
    'nonull': [],
    'pairensemble': ['масса m = 1', JOHNSTON, 'ядро — трубка, заряд e²', 'векторная вершина (энергия в полюсе — приближение)', 'сдвиги шара тени — выбор ансамбля', 'нуль энергии — калибровка'],
    'eos': ['вселенная — посыпка с заданным a(η) (мир не кристалл)', 'постоянное w, известный темп h и начало отсчёта', 'конформная плоскость'],
    'lithiumnew': ['масса m = 1', JOHNSTON, 'ядро — трубка, заряд e²', 'векторная вершина (энергия в полюсе — приближение)', 'парное приближение для трёх тел', 'нуль энергии — калибровка'],
    'vectorvertex': ['масса m = 1', JOHNSTON, 'ядро — трубка, заряд e²', 'вершина i·(e²/ρ²)(E − U)(E − U)·[несравнимы]: форма из порядка, нормировка выведена; энергия в полюсе — приближение', 'нуль энергии — калибровка'],
    'pairnorm': ['масса m = 1', JOHNSTON, 'ядро — трубка, заряд e²', 'вершина i·λ·[несравнимы]: λ сшита с весами частиц (зависит от пары состояний)', 'нуль энергии — калибровка'],
    'pairexchange': ['масса m = 1', JOHNSTON, 'ядро — трубка, заряд e²', 'вершина пары i·λ·[несравнимы] — форма из порядка, нормировка λ не выведена', 'нуль энергии — калибровка'],
    'heliumorder': ['масса m = 1', JOHNSTON, 'ядро — трубка событий радиуса 1', 'величина заряда e² (ядро +2)', 'нуль энергии: вычтены однородные части α·t + β (калибровка)', 'Хартри и обмен — первый порядок (приближение)'],
    'orderatom': ['масса m = 1', JOHNSTON, 'ядро — трубка событий радиуса a = 1', 'величина заряда g (ядро × электрон)', 'нуль энергии: вычтена однородная часть α·t + β (калибровка)'],
    'lightspin': ['масса m = 1', JOHNSTON, 'потенциал ядра U = F|x| — вставлен готовым (фаза по световому уголку)'],
    'onebody_long': ['масса m = 1', JOHNSTON, 'поле ядра F|x| — вставлено готовым'],
    'dirac_walk': ['правило нитей (паросочетание в системе кристалла)', 'монета: смешение компонент на угол m·Δt', 'масса m', 'две компоненты — «спин» 1+1'],
    'field11': ['заряд — трубка событий (форма, радиус)', 'пропагатор света ½ за отношение (Джонстон)'],
    'pauli_atom': ['правило нитей', 'монета', 'масса m = 1', 'поле ядра −α/√(x² + 1) — вставлено готовым'],
    'helium_field': ['правило нитей', 'монета', 'масса m = 1', 'величина заряда e²'],
    'lithium_scf': ['правило нитей', 'монета', 'масса m = 1', 'величина заряда e²', 'метод Хартри (среднее поле, без обмена) — приближение'],
    'onerule': [JOHNSTON, 'масса m'],
    'world': [],
    'dispersion': ['масса m', JOHNSTON, 'источник: широкая волна e^{ikx}'],
    'clock': ['масса m', JOHNSTON, 'источник «покоя» — полоса'],
    'light31': ['масса m', JOHNSTON + '; в 3+1 — по связям, множитель √ρ/(2π√6) из предела континуума'],
    'coulomb31': ['заряд — неподвижная трубка событий (его форма и радиус)', 'потенциал = функция Грина Джонстона × число связей с трубкой'],
    'charge_force': ['внешнее поле: V-образный потенциал, его сила и место', 'масса m = 1', JOHNSTON, 'связь поля — световой уголок (выведена из калибровочной инвариантности)'],
    'atom11': ['потенциал ядра U = F|x| — вставлен готовым', 'масса m = 1', JOHNSTON],
    'hydrogen11': ['потенциал ядра −α/√(x² + a²) — вставлен готовым, размер ядра a', 'масса m = 1', JOHNSTON],
    'hydrogen31': ['потенциал ядра −α/√(r² + a²), a = 0.5 — вставлен по нити Вильсона', 'масса m = 1', JOHNSTON],
    'geom_charge': ['форма среза (закрутка κ) — задана, не из уравнений', 'масса m = 1', JOHNSTON, 'заряда q нет: только целое число оборотов m', 'контроль: внешнее поле U = F·x'],
    'light_point': ['правило события: ближайшая изометрия входа в выход, масштаб ядра m₀'],
    'bell': ['правило события (m₀ = 2)', 'накачка пары (нечётная) — выбор состояния', 'измерение — идеальный поворот базиса'],
    'pair': ['массы m₁, m₂', 'взаимодействие: мгновенная вершина F|x₁ − x₂| — сила и форма руками', 'мера вершины (нормировка не установлена)', JOHNSTON],
    'slice_rt': ['закон среза — экстремум действия (Редже–Тейтельбойм), выбран', 'начальные данные: отклонение δA от Шварцшильда', 'масса центра M = 1, скорость ω в тени'],
    'nonabelian': ['форма среза (изгиб κ, поворот плоскостей) — задана'],
    'color': ['форма среза — задана', 'масса m = 1', JOHNSTON, 'цвет источника — выбор состояния'],
    'fam3_31': ['часть 15 = B − L на ободах, вес 1, клебш лептон +3/2, кварк −1/2 (§291)', 'третий (внешний) обод и знак по уровню (−, +, −) — подобраны по опыту (τ/b)', 'плотность окна ρ* = 0.24 (R² = 3.117)'],
    'ladderc_31': ['счёт C(k) подобран по опыту из ~15 точных счётов (совпал один)', 'шкала κ', 'масштаб M_C, где лептон и кварк одно (или общий множитель лептонов f)', 'опыт: бег СМ без порогов (arXiv:2510.01312)'],
    'nine_31': ['шкала κ', 'масштаб M_C (или множитель лептонов f = 1.23 при 10^13.57)', 'у верха числа 2/3 и 10 — подобраны по опыту', 'C(k) — один из ~15 счётов; третий обод — по τ/b', 'опыт: бег СМ без порогов (arXiv:2510.01312)'],
    'nulad_31': ['дираковская часть ν = верх (SU(4))', 'ступень правых нейтрино τ²⁰ (§295) — гипотеза', 'm₃ взято по опыту (Δm²₃₁)'],
    'meet2_31': ['сочетание (цвет — подмир, мера по меткам, метка общая) — одно из двенадцати; выделено цветом и «поколение = семейство» (§328–329), но и совпадением: выбор по опыту', 'у u^c обе слабые плоскости — бикруг или 4-шар (оба варианта)'],
    'spect10_31': ['числа 10 и 2/3 у верха — подобраны по опыту', 'опыт: бег СМ без порогов (arXiv:2510.01312)'],
    'scale11_31': ['зерно 6.5·10¹⁷ ГэВ (§205) и номер ступени 100 (§325) — гипотеза', 'множитель лептонов 1.23; 2/3 и 10 у верха (§339) — подобраны по опыту', 'v = 246.22 ГэВ в m = y·v/√2'],
    'rim3sea_31': ['амплитуда спаривания a = 0.3 и вес части 15 β = 1', 'профили: часть 10 ровная, часть 15 — на последних оболочках трёх миров — вход', 'фаза 0° — от нулевых мод (§330)'],
    'orbit_31': ['связь на нити вставлена симметрично: блок i·D·½(Γ_aU + UΓ_a) — выбор (Γ_a со связью не коммутирует)', 'число участия 1/Σp² как счёт компонент зонда; другой счёт печатается рядом', 'зонды — две метки (y = 0 и одна среднего веса), среднее по второй половине времени', 'член пары вакуума Δ·(a₁†a₂†a₃† + э. с.), одинаковый на всех метках, — добавка расчётной сессии, вид члена — выбор', 'зерно — прибором `adcolor_31` (чтение 2 §361)'],
    'gluegrain_31': ['оператор поля — лапласиан нитей Σ D_aᵀD_a на метках (выбор: та же производная, что у фермионов)', 'вклад моды поля в G — та же функция жёсткости, что у фермиона, с весом w (выбор)', 'какие поля различают лептон и кварк: ниже ступени вакуума — 8 глюонов (выбор ступени)', 'перебор 8 естественных выборов печатается'],
    'crysnuc_31': ['звенья — слово Фибоначчи с отношением τ : 1 (узор кристалла), среднее ā', 'масса перекосом прыжков δ = m·ā поверх узора — та же форма, что в `nuclight_31`', 'мишень τ = 1.618 — чужой известный результат для лёгких кварков; только сравниваем', 'длина среза и χ — условия счёта; печатаются'],
    'nuclight_31': ['срез однородный (шаги равные или два чередующихся): на узоре Фибоначчи при этих шагах счёт не сходится (§370)', 'масса перекосом прыжков δ = m·ā — выбор расчётной сессии: с потенциалом m(−1)ⁿ контроль SU(2) не проходит', 'мишени — чужой известный результат для лёгких кварков: SU(2) — 1, SU(3) — 1.618; с ними только сравниваем', 'обрезка χ и длина среза — условия счёта: лестница χ и предел по длине печатаются'],
    'pair2_31': ['угол поворота и фаза встречи π/2 — условия опыта', 'решётка счёта: мир с окном-кубом, как в `walk3_31`', 'частицы различимы; встреча — фаза на общем событии среза (правило; для сравнения считается и «любое общее место»)', 'порог блока 10⁻⁸ — отброшенная норма печатается', 'радиус оболочки детектора — условие измерения (6 мест в быстром прогоне, 12 и 15 в больших)', 'память под блоки поправки отводится заранее; когда её не хватает, прогон останавливается с сообщением'],
    'walk3_31': ['угол поворота θ = 0.3 задаёт масштаб массы — условие опыта (§260)', 'решётка счёта: мир с окном-кубом, все тройки точек осей считаются местами (у среза с окном-шаром нити разной густоты)', 'порядок осей в шаге чередуется (иначе у света поправка первого порядка по импульсу)', 'периодический аппроксимант 13/8 (в журнале 21/13, 34/21, 55/34)', 'затухание на срезе меряется, пока от состояния осталось больше 0.3, — условие измерения'],
    'adcolor_31': ['чтение 2 «каждая группа сама» (и связь, и тяготение — только от своих мод) — одно из четырёх чтений, гипотеза', 'склейка MUR = kk (§205, «без ручки») — вход: при μ_R = 0.5 отношение 1.20, при 1.0 — 0.98', '4D-регуляторы π_D и жёсткость конуса — таблицы `ad_31`', 'бег цепочки D (Пати — Салам, §205)'],
    'lepnu_31': ['дираковская масса ν₃ = масса t на M_R (верхний канал без части 15, §323) — гипотеза', 'пара вакуума на одной ступени τ⁻²⁰ от зерна и двойка Майораны (§322, §330) — гипотеза', 'бег оператора Вайнберга — одна петля СМ; масштаб, где берётся t (M_R или 10^13.57), — вход (±3 % в m₃)', 'текстура лептонов и низа (§337; третий обод — по τ/b), счёт мест C(k) (§338) — выбраны по опыту', 'опыт: бег СМ без порогов (arXiv:2510.01312), Δm² — NuFIT 5.2'],
    'mirror_31': ['текстура низа F (§337: три обода, третий — по τ/b) и счёт мест C(k) (§338)', 'целые канона: ступень вакуума 20 и цена зрителя 4 (§318, §325)', 'порядок ступеней (зеркальный) и центр (второе поколение) — выбраны по опыту из двух и трёх вариантов', 'общий множитель лептонов 1.23–1.25 при 10^13.57 — подобран по опыту', 'опыт: бег СМ без порогов (arXiv:2510.01312)'],
    'seaprof_31': ['мера выгоды — энергия на единицу веса Σ N p², то есть равная локальная связь на всех метках — гипотеза', 'второй порядок по части 15 (сверен с точным счётом)', 'фаза 0° (§330); часть 10 ровная', 'в текстуру входит только среднее профиля по типу метки'],
}
for _k, _v in HAND.items(): REG[_k]['hand'] = _v

# ---------- порядок в проекте 11 нояб. (§346): витрина для показа, остальное — «Исследование», тупики — архив ----------
# Метка честности: «из порядка» — одно правило, на входе только условия опыта; «приближение: …» — названо и сходится; «с ухищрением: …» — подгонка,
# готовое поле вместо порядка, непрерывная теория вместо кристалла. Опыты не удаляются: на них ссылается журнал.
_LAT = 'известная физика на решётке счёта: обычная квантовая механика, события среза на узлах ровной решётки (latcheck31: не портится с размером)'
SHOWCASE = {
    'Витрина: 1+1 на самом кристалле': [
        ('world', 'из порядка', 'размерность мира — из числа отношений, входов нет'),
        ('nonull', 'из порядка', 'у кристалла нет световых пар — наименьший интервал'),
        ('whytau', 'из порядка', 'почему золотое сечение: другие θ — для сравнения'),
        ('qwalk_31', 'из порядка', 'масса = как часто цепочка поворачивает (повороты на глубоких событиях), m = θ·p'),
        ('collide_31', 'из порядка', 'столкновение двух массивных частиц: встреча на одном событии; в однородной среде — только упругие исходы'),
        ('field11', 'из порядка', 'поле заряда из порядка; заряд — трубка событий (условие опыта)'),
        ('bell', 'из порядка', 'синглет и CHSH: состояние пары и направления — условия опыта'),
        ('orderatom', 'приближение: закон движения — сумма по цепочкам (Джонстон), масса задана', 'атом Дирака целиком из порядка'),
        ('heliumorder', 'приближение: закон движения — сумма по цепочкам (Джонстон), масса задана', '«гелий»: Паули и обмен, всё поле из порядка'),
        ('bound11_31', 'из порядка: поле 1+1 мгновенно точно (retard11_31); приближение — две частицы, пары из моря не рождаются', 'связанная пара двух частиц на кристалле без среднего поля: держится на размере точной задачи'),
        ('pairspec_31', 'из порядка: поле 1+1 мгновенно точно (retard11_31); приближение — две частицы, пары из моря не рождаются', 'уровни связанной пары — в пределах 1 % от точной задачи'),
        ('retard11_31', 'из порядка', 'запаздывание в 1+1: поле из порядка с током даёт силу ровно ±½ при любом движении источника — мгновенно точно'),
        ('schwed_31', 'известная физика на решётке кристалла: гамильтониан калибровочной теории (Когут — Сасскинд, закон Гаусса) взят готовым; порядок задаёт только звенья', 'Швингер полным счётом: разрыв струны — энергия растёт и выходит на полку, море экранирует заряд'),
        ('schwmps_31', 'известная физика на решётке кристалла: гамильтониан калибровочной теории (Когут — Сасскинд, закон Гаусса) взят готовым; порядок задаёт только звенья', 'Швингер тензорными цепочками: масса Швингера 0.568 (точно 0.5642), на кристалле 0.59–0.60'),
        ('qcd11_31', 'известная физика на решётке кристалла: гамильтониан калибровочной теории (Когут — Сасскинд, закон Гаусса) взят готовым; порядок задаёт только звенья', 'цвет SU(2), SU(3) полным счётом: струна с натяжением ~ C_F рвётся — цвет кварка переходит от антикварка к морю'),
        ('qcdmps_31', 'известная физика на решётке кристалла: гамильтониан калибровочной теории (Когут — Сасскинд, закон Гаусса) взят готовым; порядок задаёт только звенья', 'SU(3) на 16 событиях: цвет кварка переходит от антикварка к морю; после разрыва полки ровные'),
    ],
    'Витрина: 3+1 из порядка': [
        ('coulomb31', 'из порядка', 'закон Кулона из числа связей 3+1; заряд — трубка событий (условие)'),
        ('poisson31', 'из порядка', 'один оператор среза даёт Кулон K⁻² и конфайнмент K⁻⁴'),
        ('twobody31', 'приближение: одновременность пар — по времени кристалла', 'две частицы на порядке P×P: обмен светом по связям, приведённая масса'),
        ('walk3_31', 'приближение: решётка счёта', 'честный движок 3+1, одна частица: свет и масса из поворотов, E² = m² + k²'),
        ('pair2_31', 'приближение: решётка счёта; пара хранится сжато (сверено с полным счётом)', 'честный 3+1, две частицы: в 1+1 совпадает с коллайдером, сжатое хранение равно полному'),
    ],
    'Витрина: структура из кристалла (точный счёт)': [
        ('bd6_31', 'из порядка (точный счёт)', 'точная дискретная группа Лоренца: золотой буст переводит мир в себя событие в событие'),
        ('gold31', 'из порядка (точный счёт)', 'два золотых умножения: буст и растяжение в τ — точные симметрии'),
        ('order10', 'из порядка (точный счёт)', 'полный мир 10D: у тонких миров 8 нулей 4 + 4 — одно поколение'),
        ('where31', 'из порядка (точная алгебра)', 'где хранятся биты: 2 слабых в тени, 2 спиновых в мире; ручность мира связана с тенью'),
        ('w4_31', 'из порядка (точная алгебра)', 'одна ручность у каждого поля тени (V − A); масса требует бидублета'),
        ('charges31', 'из порядка (точная арифметика)', 'заряды дислокаций окна — ровно Z₂ × Z₂'),
        ('pairs31', 'из порядка', 'мир кристалла рождает пары частица–античастица из моря'),
        ('tt31', 'приближение: решётка счёта', 'гравитационные волны: жёсткость = жёсткости конического дефекта (одна G)'),
        ('cone4cr_31', 'из порядка (счёт на событиях)', 'наведённая G — полный счёт на событиях кристалла'),
        ('pdecay_31', 'из порядка (точный счёт индексов) + известная физика: стандартная формула распада', 'распад протона: на ступени ΔB = 1 запрещён точно; протон живёт ~10⁴³ лет при нейтрино 0.06 эВ'),
    ],
    'Витрина: массы из кристалла (автомат правил)': [
        ('rules_31', 'из порядка + названные выборы (счёт мест C(k), третий обод, зеркало верха); масштаб — известная физика: зерно из наведённых α и G (4D-регуляторы, бег Пати — Салама), сверка с опытом — бег СМ', 'автомат масс: семь правил один раз, без чисел из опыта — кварки ×0.98–1.02, нейтрино Δm²-отношение 0.028; заряженные лептоны ×0.81 (открыто)'),
        ('lepton_rules_31', 'из порядка + названные выборы; масштаб и сверка — как у автомата (известная физика)', 'перебор правил лептона: другой счёт мест ломает лестницу — у лептонов один общий сдвиг уровня'),
        ('step10d_31', 'из порядка (точный счёт)', 'вакуума как сущности нет: ступень τ²⁰ = шаг копии во всём 10D окне (точно 11.4, 9.0, 4.5; сплошной предел 10)'),
        ('mixroot_31', 'известная физика: соотношение Гатто — Сартори — Тонина на массах автомата', 'смешивание корнем отношения масс: угол Кабиббо 0.227 (опыт 0.225) ✓, тяжёлые углы ✗ — честно как есть'),
    ],
    'Витрина: 3D — известная физика на решётке счёта': [
        ('latcheck31', 'проверка приближения', 'решётка счёта не портится с размером среза: размерность 3, масштаб'),
        ('atom3d31', _LAT, 'водород в 3D: орбитали 1s, 2s, 2p'),
        ('levels31', _LAT, 'водород и Дирак: 2s, сходимость по плотности'),
        ('dirac31', _LAT, 'спин: тонкая структура 2p½ / 2p3/2 — спин не задан'),
        ('zeeman31', _LAT, 'g-фактор связанного электрона выходит сам'),
        ('rad31', _LAT, 'излучение: распад 2p → 1s'),
        ('twoe31', _LAT + '; ядра неподвижны', 'гелий и H₂: два электрона целиком в 6D, без орбиталей'),
        ('h2show31', _LAT + '; ядра неподвижны', 'молекула H₂: плотность, связь, корреляция'),
        ('lithium31', _LAT + '; Хартри — Фок (среднее поле с обменом)', 'литий: энергия отрыва 0.19638 против 0.19633 Х — Ф'),
        ('li_ci31', _LAT + '; ВК в базисе семейств (сходится по базису)', 'литий с корреляцией: 0.19754 Ha, опыт 0.19814'),
        ('twoslit31', _LAT, 'две щели: полосы; одна щель — без полос'),
        ('observer31', _LAT, 'наблюдатель и стиратель: полосы гаснут ровно настолько, насколько известен путь'),
        ('hom31', _LAT, 'Хонг — Оу — Мандель: бозоны слипаются, фермионы расходятся'),
        ('bell31', _LAT + '; приборы Штерна — Герлаха — идеализация', 'Белл на синглете H₂ из 6D'),
        ('wave31', _LAT + '; время между срезами непрерывно', 'запаздывание и магнетизм: Хевисайд, v×B'),
        ('scat31', _LAT, 'рассеяние пакета: сечение против парциальных волн'),
        ('scatshow31', _LAT, 'показ: рассеяние пакета во времени'),
    ],
}
_TRICK = [(r'вставлен\w* готов', 'поле ядра вставлено готовым'), (r'подобран|по опыту|подгон', 'число подобрано по опыту'),
          (r'из непрерывной теории|непрерывн\w+ (теорем|КХД|теори)|бозонизац', 'непрерывная теория вместо кристалла'), (r'Шварцшильд|посыпка|не кристалл', 'мир задан не кристаллом'),
          (r'модель|гипотез|— вход|кандидат', 'модель или гипотеза на входе')]
_APPROX = [(r'среднее поле|Хартри|Х — Ф', 'среднее поле'), (r'Борн — Оппенгеймер|неподвижн', 'неподвижные ядра'), (r'большое N|RPA', 'большое N'),
           (r'Джонстон', 'сумма по цепочкам (Джонстон)'), (r'решётк\w* счёта', 'решётка счёта')]
def _honesty(e):
    import re as _re
    if e.get('status') in ('история', 'тупик'): return 'архив: ' + e['status']
    h = ' | '.join(e.get('hand') or []); t = [w for p_, w in _TRICK if _re.search(p_, h, _re.I)]
    if t: return 'с ухищрением: ' + '; '.join(dict.fromkeys(t))
    a = [w for p_, w in _APPROX if _re.search(p_, e['title'] + ' ' + h, _re.I)]
    return ('приближение: ' + '; '.join(dict.fromkeys(a))) if a else ('не размечено' if not h else 'не размечено (в списке «взято руками» флагов нет)')
_show = {}
for _b, _l in SHOWCASE.items():
    for _k, _h, _why in _l:
        if _k in REG: REG[_k]['block'] = _b; REG[_k]['honesty'] = _h; REG[_k]['showcase'] = _why; _show[_k] = _b
for _k, _v in REG.items():
    if _k in _show: continue
    _v['honesty'] = _honesty(_v)
    if _v['block'] != _ARCH and not _v['block'].startswith('Исследование'): _v['block'] = 'Исследование · ' + _v['block']
REG = {**{_k: REG[_k] for _b, _l in SHOWCASE.items() for _k, _h, _w in _l if _k in REG}, **{_k: _v for _k, _v in REG.items() if _k not in _show}}


# ---------- уборка 12 нояб.: три яруса — витрина, рабочие (только под пункты плана I «механизмы из порядка»), архив; ничего не удаляется ----------
# Рабочие — опыты, которые нужны открытым вопросам плана (docs/00-ПЛАН.md). Остальное «Исследование» — пройденный путь: итог каждого — в журнале по ссылке (§).
WORK = {
    'Рабочие: правила масс (почему такие)': ['ladderc_31', 'meet2_31', 'mirror_31', 'vacladder_31', 'vacuum_31', 'dz_31', 'fam3_31', 'rimsign_31', 'rim3sea_31', 'seaprof_31', 'scale_31'],
    'Рабочие: сдвиг лептонов': ['lepnu_31', 'leptshift_31', 'orbit_31', 'adcolor_31', 'chanstops_31'],
    'Рабочие: смешивание': ['crossmix_31', 'mirrormix_31', 'sortdepth_31', 'tbmvac_31', 'mutau_31'],
}
KONSTR = 'Конструктор мира (приближение: среднее поле)'
HEAVY = {'nucleon11_31', 'nuclight_31', 'crysnuc_31', 'gluegrain_31', 'lamb31', 'nucleon_hf31', 'nucleon31', 'baryon31', 'glueball31', 'ym31', 'ymtube31', 'pscheck_31', 'psscale_31', 'running_31'}
_wk = {_k: _b for _b, _l in WORK.items() for _k in _l}
for _k, _v in REG.items():
    _v['title'] = re.sub(r'^\[канон\] ', '', _v['title'])
    if _k in _show: continue
    if _k in _wk: _v['block'] = _wk[_k]; _v['honesty'] = _honesty(_v); continue
    if _v['block'].endswith('Движок мира'): _v['block'] = KONSTR; continue
    if _v.get('status') not in ('история', 'тупик'):
        _st = 'проверка тяжёлой физикой' if _k in HEAVY else 'пройдено'; _v['status'] = _st; _v['title'] = '[%s] ' % _st + _v['title']
    _v['block'] = _ARCH; _v['honesty'] = 'архив: ' + _v['status']
_ARCH_N = 'Архив: пройденный путь, тупики, проверки тяжёлой физикой'
for _v in REG.values():
    if _v['block'] == _ARCH: _v['block'] = _ARCH_N
REG = {**{_k: _v for _k, _v in REG.items() if _k in _show}, **{_k: REG[_k] for _b, _l in WORK.items() for _k in _l if _k in REG},
       **{_k: _v for _k, _v in REG.items() if _v['block'] == KONSTR}, **{_k: _v for _k, _v in REG.items() if _v['block'] == _ARCH_N}}

def catalog():
    out = []
    for e in REG.values():
        out.append({k: v for k, v in e.items() if k != 'run'})
    return out

def run(exp_id, params=None, region=None):
    e = REG[exp_id]; pr = {q['name']: q['default'] for q in e['params']}; pr.update(params or {})
    for q in e['params']:
        if q['choices'] is None and pr.get(q['name']) is not None: pr[q['name']] = float(pr[q['name']])
    T0 = time.time(); res = e['run'](pr, region); res['seconds'] = round(time.time() - T0, 1); res['params'] = pr; res['region'] = region; res['exp'] = exp_id
    return res
