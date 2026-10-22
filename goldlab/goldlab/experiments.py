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
    env = dict(os.environ, **env_extra)
    return subprocess.run([_s.executable, path, *args], capture_output=True, text=True, env=env, cwd=cwd).stdout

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
    return {'numbers': nums, 'series': [], 'notes': ['Шаг h мерится от a₀/Z: у гелия ядро Z = 2 — решётка вдвое «грубее», чем для водорода.']}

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
    return {'numbers': nums, 'series': [], 'notes': ['Недобор сечения — конечная ширина пакета (0.956 → 0.982 при σ_⊥ 10 → 14), не решётка.']}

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
    return {'numbers': nums, 'series': [], 'notes': ['Заряд — гаусс ~ шага: место источника на решётке счёта известно до ~0.6ā; точечная дельта решётки звенит у края полосы.']}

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
    return {'numbers': nums, 'series': [], 'notes': ['Конфайнмент здесь — следствие самодействия (некоммутативность связей), а не символ (−Δ)⁻² из счёта.']}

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
    out = _run_script(_S(script), dict(env, VOLSAVE=f)); return out, (np.load(f) if _os_.path.exists(f) else None)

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
        A = float(z['A']); nuc = [{'p': [24, 24, 24], 'c': '#e08a74', 'r': 0.7, 'label': 'ядро'}]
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
        k = int(z['k']); c = 8; mk = [{'p': [c - k / 2, c, c], 'c': '#e08a74', 'r': 0.35, 'label': 'A'}, {'p': [c + k / 2, c, c], 'c': '#e08a74', 'r': 0.35, 'label': 'B'}]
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
        vols.append(V.volume('рассеяние пакета', fr[:-1], lab[:-1], 1.0, [{'p': [c, c, c], 'c': '#e08a74', 'r': 0.6, 'label': 'центр'}], 'Пакет идёт вдоль z (синяя ось).', nmax=36, common=True, gamma=0.5))
        vols.append(V.volume('рассеянная волна', fr[-1:], lab[-1:], 1.0, [{'p': [c, c, c], 'c': '#e08a74', 'r': 0.6, 'label': 'центр'}], 'ψ − ψ_своб после пролёта: сферическая волна от центра.', nmax=36, common=False, gamma=0.5))
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': []}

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
        vols.append(V.volume('двухщелевой опыт: пакет во времени', fr, ['t = %.1f' % v for v in t], 1.0, [], 'Пакет идёт вдоль z (синяя ось) на стенку (серая) с двумя щелями; за стенкой — две волны и их интерференция.',
                             nmax=40, common=False, gamma=0.45, solid=z['wall']))
        iw = int(np.nonzero(z['wall'].any((0, 1)))[0].max()) + 2                                           # первый слой за стенкой
        vols.append(V.volume('за стенкой: две волны и полосы (своя шкала)', [f[:, :, iw:] for f in fr[4:]], ['t = %.1f' % v for v in t[4:]], 1.0, [], 'Только область за стенкой (z за щелями), шкала — своя для каждого кадра: видно, как из двух щелей выходят две волны и складываются в полосы.',
                             nmax=54, common=False, gamma=0.5))
        I2 = z['I2']; I1 = z['I1']; scr = np.zeros(sh, np.float32); scr1 = np.zeros(sh, np.float32); iz = sh[2] - 30
        scr[:, :, iz - 1:iz + 2] = np.maximum(I2, 0)[:, :, None]; scr1[:, :, iz - 1:iz + 2] = np.maximum(I1, 0)[:, :, None]
        vols.append(V.volume('экран: картина I(x, y)', [scr, scr1], ['две щели — полосы', 'одна щель — полос нет'], 1.0, [], 'Поток через экран за всё время (плоскость z = 50).', nmax=40, common=False, gamma=0.7, solid=z['wall']))
    return {'numbers': nums, 'series': series, 'volumes': vols, 'notes': ['Стенка — 10 узлов: точный импульс решётки нелокален, сквозь стенку в 2 узла «прыгает» 8·10⁻³ — полосы портились бы интерференцией с утечкой.']}

# ---------- статусы опытов 3+1 (чистка 18 окт.): канон / история / тупик — чтобы новое не терялось рядом со старым ----------
STATUS31 = {'spin31': 'история', 'ens31': 'история', 'pauli31': 'история', 'grow31': 'история', 'fuzzy31': 'история', 'ladder31': 'история',
            'lightatom31': 'история', 'energyatom31': 'история', 'hinvatom31': 'история', 'massive31': 'история',
            'ordercone31': 'тупик', 'boxorder31': 'тупик', 'rules31': 'канон', 'atomorder31': 'канон', 'chaingeom31': 'канон', 'observers31': 'канон', 'algebra31': 'канон', 'domain31': 'канон', 'localrule31': 'тупик', 'density31': 'канон', 'phase31': 'канон', 'spinflip31': 'канон', 'cornerspin31': 'тупик', 'moving31': 'канон', 'twobody31': 'канон', 'abcorner11': 'канон', 'helium31': 'история', 'gauge31': 'канон', 'phasonmass11': 'канон', 'geomatom11': 'канон', 'pairgeo11': 'тупик', 'h2vertex11': 'канон', 'h2phase11': 'канон', 'schwinger11': 'канон', 'nopair11': 'канон', 'color11': 'канон', 'baryon11': 'история', 'vacuum11': 'канон', 'scatter11': 'канон', 'disp11': 'канон', 'kappa11': 'канон', 'lightq11': 'канон', 'h2ao11': 'канон', 'gap11': 'канон', 'slice11': 'канон', 'cov11': 'канон', 'chiral11': 'канон', 'same31': 'канон', 'tail31': 'канон', 'atom31s': 'канон', 'mol31s': 'канон', 'poisson31': 'канон', 'count31': 'канон', 'dirac31': 'канон', 'gap31': 'канон', 'baryon31': 'канон', 'latcheck31': 'канон', 'levels31': 'канон', 'twoe31': 'канон', 'scat31': 'канон', 'wave31': 'канон', 'rad31': 'канон', 'nucleon31': 'канон', 'ym31': 'канон', 'gamma31': 'канон', 'clock31': 'канон', 'zeeman31': 'канон', 'slicelaw31': 'канон', 'ylaw31': 'канон', 'twoslit31': 'канон', 'h2show31': 'канон', 'atom3d31': 'канон', 'scatshow31': 'канон'}
for _k, _v in STATUS31.items():
    if _k in REG and not REG[_k]['title'].startswith('['): REG[_k]['status'] = _v; REG[_k]['title'] = f'[{_v}] ' + REG[_k]['title']

# ---------- гигиена 19 окт.: блоки по смыслу, архив отдельно (история и тупики не удаляются — на них ссылаются документы) ----------
for _k, _v in {'lithium_scf': 'история', 'lithiumnew': 'история', 'helium_field': 'история', 'baryon11': 'история'}.items():
    if _k in REG and not REG[_k]['title'].startswith('['): REG[_k]['status'] = _v; REG[_k]['title'] = f'[{_v}] ' + REG[_k]['title']
BLOCK_OF = {
    'Показ 3+1 (3D)': ['twoslit31', 'h2show31', 'atom3d31', 'scatshow31'],
    'Мир, свет, масса': ['world', 'clock', 'dispersion', 'whytau', 'nonull', 'light31'],
    'Поле и атом 1+1': ['field11', 'charge_force', 'atom11', 'hydrogen11', 'geom_charge', 'abcorner11'],
    'Фермионы 1+1: спин, Паули, обмен': ['dirac_walk', 'lightspin', 'orderatom', 'pauli_atom', 'onebody_long', 'onerule', 'heliumorder', 'pairexchange', 'pairnorm', 'vectorvertex', 'pairensemble'],
    'Трек 1+1: масса-дефект, химия, Швингер, цвет, вакуум': ['phasonmass11', 'kappa11', 'geomatom11', 'disp11', 'h2vertex11', 'h2phase11', 'schwinger11', 'vacuum11', 'nopair11', 'color11', 'scatter11', 'lightq11', 'h2ao11', 'gap11', 'slice11', 'cov11', 'chiral11'],
    'Пары и Белл': ['light_point', 'bell', 'pair'],
    'Трек 3+1: перенос': ['same31', 'tail31', 'atom31s', 'mol31s', 'poisson31', 'count31', 'dirac31', 'gap31', 'baryon31', 'latcheck31', 'levels31', 'twoe31', 'scat31', 'wave31', 'rad31', 'nucleon31', 'ym31', 'gamma31', 'clock31', 'zeeman31', 'slicelaw31', 'ylaw31'],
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
}
for _k, _v in HAND.items(): REG[_k]['hand'] = _v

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
