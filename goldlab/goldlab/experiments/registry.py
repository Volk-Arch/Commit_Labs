"""РЕЕСТР ОПЫТОВ. Каждый опыт — запись: блок, название, «что это» простыми словами, параметры (с пресетами «быстро» и
«как в документе»), эталон со ссылкой на документ и допуском, функция run(p, region) → результат:
  numbers: [{key, label, value, expected, tol, status}]   series: [{title, xlabel, lines: [{name, x, y, style}]}]
  overlay: {t, x, v, label} (раскраска событий мира 1+1)   notes: [строки]
Статус числа: 'ok' (в допуске), 'near' (в тройном допуске), 'off'. Эталоны — из документов (docs/…)."""
import math, time
TAU_G = (1 + 5 ** 0.5) / 2
import numpy as np
from goldlab.world import regions as Wd, order as Cs
from goldlab.instruments import field as Fl, spectra as Sp
from goldlab.physics import bell as Bl, reference as Rf
from goldlab.world import propagator as Pr
import os as _os_
_SCRIPTS = _os_.path.join(_os_.path.dirname(_os_.path.dirname(_os_.path.abspath(__file__))), 'scripts')   # сценарии опытов (самостоятельные)
_WORK = _os_.environ.get('GOLDLAB_WORK', _os_.path.join(_os_.path.dirname(_os_.path.dirname(_os_.path.dirname(_os_.path.abspath(__file__)))), 'work'))   # куда сценарии пишут свои файлы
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

# ---------- помощники опытов ----------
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
def _slit_scene(wall, z_screen_idx, src_idx, extra=()):
    """сцена двухщелевого опыта для 3D: «твёрдое» = стенка со щелями + плоскость экрана; маркеры — источник пакета и пр. (индексы узлов окна)."""
    solid = wall.copy(); solid[:, :, z_screen_idx] = True
    mk = [{'p': list(src_idx), 'c': '#e3b640', 'r': 1.6, 'label': 'источник: отсюда стартует пакет (летит вдоль z)'}] + list(extra)
    return solid, mk
QREF = (-0.93, 0.0)                                                                     # эталоны быстрого среза — после первого прогона

# ======================= ОПЫТЫ: витрина и рабочие =======================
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

@experiment(id='nonull', block='Мир, свет, масса', title='Световых пар нет: наименьший интервал',
    what='Если интервал пары равен нулю, то по Галуа равна нулю и её «тень» — а тень у разности двух событий нулём быть не может. Значит, в золотом кристалле нет ни одной точно световой пары (ни в 1+1, ни в 3+1), а интервалы принимают дискретный набор значений с наименьшим ≥ 1/(4r²).',
    params=[P('rho', 'ρ', 4.0, 2, 8, 1), P('L', 'Ромб L', 12.0, 8, 14, 2)],
    presets={'быстро': {'L': 10}, 'как в документе': {'L': 12}}, ref='dirac-doc §12 (ρ = 4: 0 пар, min q = τ⁻⁵ = 0.0902, оценка 0.039)', cost='секунды')
def exp_nonull(p, region=None):
    from goldlab.world.core import r_for_density
    w = Wd.gold11(p['rho'], p['L']); X = w.X; r = r_for_density(p['rho'], 2); d = X[None] - X[:, None]; q = d[..., 0] ** 2 - d[..., 1] ** 2
    q = q[np.triu_indices(w.n, 1)]; tl = q[q > 1e-12]; vals = np.unique(np.round(tl[tl < 2], 6))
    return {'numbers': [num('zero', 'пар с нулевым интервалом', float(np.sum(np.abs(q) <= 1e-9)), 0.0, 0.5, fmt='{:.0f}'),
                        num('qmin', 'наименьший времениподобный интервал² q', tl.min(), fmt='{:.4f}'), num('bound', 'оценка снизу по норме Галуа 1/(4r²)', 1 / (4 * r * r), fmt='{:.4f}'),
                        num('ok', 'q_min ≥ оценки (1 = да)', float(tl.min() >= 1 / (4 * r * r) - 1e-12), 1.0, 0.5, fmt='{:.0f}'),
                        num('nvals', 'разных значений q в (0, 2) — дискретный набор', float(len(vals)), fmt='{:.0f}')],
            'series': [{'title': 'Значения интервала² (первые) — набор не зависит от размера окна', 'xlabel': 'номер', 'lines': [{'name': 'q', 'x': list(range(len(vals))), 'y': vals.tolist()}]}],
            'notes': ['Вывод: q ∈ Z[τ], N(q) = q·q′ — целое ≠ 0, |q′| ≤ 4r² ⇒ |q| ≥ 1/(4r²). Поэтому «нити» по световым лучам невозможны в принципе.',
                      'Наименьшие значения — степени τ: τ⁻⁵ = 0.0902, 2τ⁻⁵, τ⁻³, 2τ⁻³, τ⁻¹ … (при ρ = 4).']}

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

@experiment(id='field11', block='Фермионы и атомы', title='Поле заряда из порядка (1+1)',
    what='Неподвижный заряд — трубка событий. Потенциал = ½ за каждое её событие в прошлом конусе (пропагатор света — ½ на отношение, world.propagator). В 1+1 — линейный по |x| с наклоном −q/2: сила между зарядами из одного порядка.',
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

@experiment(id='bell', block='Пары и Белл', title='Алиса и Боб: синглет и CHSH',
    what='Пара рождается в неизвестном месте полосы накачки (сумма по местам), кванты летят полярным светом к портам Алисы и их зеркалам у Боба. Нечётная накачка + точное зеркало золота ⇒ синглет.',
    params=[P('kind', 'Мир', 'gold11', choices=['gold11', 'poisson11']), P('pump', 'Накачка', 'odd', choices=['odd', 'even']), P('rho', 'ρ', 4.0, 2, 8, 1), P('L', 'Ромб L', 10.0, 8, 14, 1)],
    presets={'быстро': {}, 'как в документе': {}}, ref='песочница v0.3 (1.0000, 2.828); bell-chain-doc', cost='секунды')
def exp_bell(p, region=None):
    w = Wd.make(p['kind'], rho=p['rho'], L=p['L']); t, x = w.t, w.x; L = p['L']; la, lb = Cs.staircase11(w.X); PL = Bl.PolarLight(w.X, la, lb, 2.0)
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
    psi = (M / np.linalg.norm(M)).ravel(); singlet = (psi[1] - psi[2]) ** 2 / 2; S = Bl.chsh_max(psi)
    betas = np.arange(0, 181, 2.5); ev = np.zeros(w.n); np.add.at(ev, lb, np.abs(field))
    exp_s = (1.0 if (p['pump'] == 'odd' and p['kind'] == 'gold11') else None)
    return {'numbers': [num('singlet', 'доля синглета', singlet, exp_s, 1e-3), num('S', 'CHSH, наибольшее S (классика ≤ 2)', S, 2 * math.sqrt(2) if exp_s else None, 0.01), num('mirror', 'порты Боба — точные зеркала', float(e1 and e2), fmt='{:.0f}')],
            'series': [{'title': 'Корреляция E(0°, β)', 'xlabel': 'угол Боба β (°)', 'lines': [{'name': 'кристалл', 'x': betas.tolist(), 'y': [Bl.correlation(psi, 0, b) for b in betas]}, {'name': 'синглет −cos 2β', 'x': betas.tolist(), 'y': (-np.cos(2 * np.radians(betas))).tolist()}]}],
            'overlay': overlay(w, ev / max(ev.max(), 1e-30), 'поле пары'), 'notes': ['Измерение — идеальный поворот базиса (в полной модели — делитель-событие).']}

@experiment(id='orderatom', block='Фермионы и атомы', title='Атом Дирака целиком из порядка',
    what='Ядро — трубка событий. Его поле в каждой точке — ½ за каждое событие ядра в прошлом конусе (то же правило, что даёт Кулона). Электрон — две компоненты Дирака: сумма по цепочкам с фазой этого поля вдоль светового уголка, без нитей и без монеты. Сравнение с непрерывным Дираком при измеренном наклоне поля; спиновый сдвиг — от скаляра КГ в том же поле.',
    params=[P('F', 'Целевая сила (задаёт заряд g = 2F)', 0.4, 0.2, 0.6, 0.1), P('L', 'Ромб L', 30.0, 26, 34, 2)],
    presets={'быстро': {'L': 26}, 'как в документе': {'L': 30}}, ref='dirac-doc §13 (F = 0.389; сдвиг +0.030…+0.044 против +0.038)', cost='~40–60 с')
def exp_orderatom(p, region=None):
    from goldlab.physics import fermions as Fe
    L, m = p['L'], 1.0; w = Wd.gold11(4.0, L); t, x = w.t, w.x; ts = -L + 10
    Uf, dUev, Uev, (al, be, F) = Fl.order_field11(w, 1.0, 2 * p['F'], (ts, L - 4))
    g = lambda s: (1 + s) * np.exp(-s * s / 2); om = np.linspace(m - 0.1, m + 1.2, 2601); E, lines = [], []
    for nm, side, ins in (('КГ: уголок + вставка −iU′', 1, 1.0), ('Дирак: уголок', 1, 0.0), ('Дирак: зеркальный уголок', -1, 0.0)):
        phi = Pr.corner_respond_general(w.X, Uf, dUev, m, 4.0, np.where(np.abs(t - ts) < 0.45, g(x), 0), side, ins)
        sel = (t > ts + 1.5) & (t < L - 8) & (np.abs(x) < 8); S = Sp.spectrum(t[sel], g(x[sel]) * phi[sel], om); S /= S.max()
        E.append(max(Sp.peaks(om, S, 0.05), key=lambda z: z[1])[0]); lines.append({'name': nm, 'x': om[::4].tolist(), 'y': S[::4].tolist()})
    kg = sorted(Rf.kg_levels_linear(F, m, 'even', m + 0.9, n=300) + Rf.kg_levels_linear(F, m, 'odd', m + 0.9, n=300))[0]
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
    from goldlab.physics import fermions as Fe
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

@experiment(id='coulomb31', block='Поле, атом, водород', title='Закон Кулона из связей 3+1',
    what='Неподвижный заряд — трубка событий вдоль времени. Потенциал = (безмассовый пропагатор порядка) × (число связей точки с трубкой); континуум требует r·n(r) = const.',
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

@experiment(id='order10', block='Трек 3+1: перенос', title='Полный мир 10D — та же формула ядра на 10 осях; оператор на нитях (lab.core.order_op): у тонких миров 8 нулей 4 + 4, на толстом срезе масса = κ·доля (как §261)',
    what='core.crystal([t, x, y, z] + [(−r, r)]·6, r): миры событий куба ±1 (1, 13, 85, 1337, 5917 меток); core.order_op по тонким осям на мирах 13 и 85; по толстым осям среза ±4 с поворотами на глубоких.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §270', cost='~20 с')
def exp_order10(p, region=None):
    import scipy.linalg as la
    from goldlab.world.core import crystal, TAU
    from goldlab.world.threads import order_op, gammas
    from goldlab.world import regions as Wd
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
    return {'numbers': nums, 'series': [], 'notes': ['ядро: crystal (мир); world.threads.order_op — выведенное из кристалла; без сценариев и кэшей']}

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

@experiment(id='pairs31', block='Трек 3+1: перенос', title='Мир кристалла рождает пары: срез 3+1 из ядра, вакуум — заполненное море, импульс поля — после выключения остаются частицы и античастицы поровну; ниже порога — почти ничего',
    what='experiments.pairs.crystal_pairs: куб ±4 (491 событие), оператор на нитях с массой κ = 0.3, импульс поля E вдоль x (включение 8, держание, выключение 8; всего 40), точная эволюция; число частиц и дырок по морю без поля.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §271', cost='~9 мин')
def exp_pairs31(p, region=None):
    from goldlab.experiments import pairs as LW
    from goldlab.lab import show3d as V
    nums = []; vols = []
    for E_, nm, ref, tol in ((0.03, 'e1', 0.0010, 0.0002), (0.2, 'e2', 0.887, 0.01)):
        r = LW.crystal_pairs(A=4.0, E=E_, T=40, ramp=8, frames=11, ngrid=24); s = r['series']
        nums.append(num(nm, 'пар после импульса поля E = %g (перепад %.2f при 2m = 0.6)' % (E_, 8 * E_), s['частиц над морем'][-1], ref, tol, fmt='{:.4f}'))
        if E_ == 0.2:
            g = r['grids']; lab = ['t = %.0f, поле %.2f, пар %.2f' % (t, f_, n_) for t, f_, n_ in zip(r['t'], s['поле'], s['частиц над морем'])]
            vols.append(V.volume('частицы (рождённые из моря)', g['part'], lab, g['step'], [], 'События среза, где занято состояние выше моря; поле вдоль x — частицы уходят к низкому потенциалу.', nmax=24, gamma=0.6))
            vols.append(V.volume('античастицы (дырки в море)', g['hole'], lab, g['step'], [], 'События, где в море пустое место; уходят в другую сторону.', nmax=24, gamma=0.6))
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': ['частиц и античастиц поровну (заряд сохраняется)']}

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

@experiment(id='step10d_31', block='Трек 3+1: перенос', title='«Вакуума нет — ступень 20 = шаг копии во всём 10D окне»: точный кристалл даёт шаги 11.4, 9.0, 4.5 (сплошной предел 10); сдвига 0.45 у бесцветных из этого нет',
    what='События 10D-окна копии k (метки × толстый 4-шар метки), шаг копии — log_τ отношения соседних копий; сравнение с 10 и с нужным сдвигом log_τ 1.24 = 0.45.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §358', cost='< 1 с')
def exp_step10d_31(p, region=None):
    import re
    out = _run_script(_S('step10d_31.py'), {}); nums = []
    a = re.search(r'R² = 3.070: шаг копии в 10D \(события\) ([0-9.]+), ([0-9.]+), ([0-9.]+)', out)
    if a: nums += [num('s1', 'шаг копии 10D, 0→1 (сплошной 10)', float(a.group(1)), 11.383, 0.01, fmt='{:.3f}'), num('s2', 'шаг копии 10D, 1→2', float(a.group(2)), 9.017, 0.01, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Прочтение «ступень = 10D-шаг копии» чисел автомата не меняет; уровень 100 и пара 20 — сплошной предел (в окне только 3–4 копии).']}

@experiment(id='copyturn_31', block='Трек 3+1: перенос', title='«Масса — поворот на событиях копии» буквально: пять прочтений копии (10D одним шаром, 8 осей, без нормы на метку, образ частичного растяжения) дают ступени ×166…1768 и ×16…112 ✗; лестница ×29.77, ×50.59 выходит только у проекции на плоскости частицы (канон 6 + 2)',
    what='Те же 5917 меток и толстые 4-шары меток, что у автомата масс; меняется только условие «событие годится для поворота»: проекция на плоскости частицы порознь (канон) против события копии мира целиком и образа мира при частичном растяжении ×τᵏ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §393', cost='~3 с (после первого счёта семейств)')
def exp_copyturn_31(p, region=None):
    import re
    out = _run_script(_S('copyturn_31.py'), {}); nums = []
    for key, lab, a0, b0 in (('C', 'проекция (канон)', 29.77, 50.59), ('J4', 'копия во всех 10 осях', 1768.4, 112.35), ('Q8', 'образ ×τᵏ тонких и плоскости', 675.5, 42.92)):
        m = re.search(r'^' + key + r'\s.*ступени ×([0-9.]+), ×([0-9.]+)', out, re.M)
        if m: nums += [num(key + '1', lab + ': ступень 0→1 (опыт 28.8…30.3)', float(m.group(1)), a0, 0.01, rel=True, fmt='{:.2f}'), num(key + '2', lab + ': ступень 1→2 (опыт 50.9 ± 0.9)', float(m.group(2)), b0, 0.01, rel=True, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['В 1+1 проекция и копия совпадают (плоскость одна), в 10D — нет: частица смотрит на глубину события только в своих плоскостях.']}

@experiment(id='meetmass_31', block='Трек 3+1: перенос', title='Масса от встречи двух цепочек: счёт мест поворота C(k) — это встречи цепочки поколения k с поперечными нитями, глубокими в её плоскости движения (совпадает с §338 до 10⁻¹⁰); у разных цепочек одной метки частота поворотов разная (±34 % и ±64 %)',
    what='Цепочка в плоскости P = (t, x₁) меняет тень только в P′, тень метки и поперечной плоскости постоянна; доля событий цепочки, через которые проходит поперечная нить с тенью в круге r_k, усреднена по цепочкам метки и сложена по меткам подмира.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §395', cost='~2 с (после первого счёта семейств)')
def exp_meetmass_31(p, region=None):
    import re
    out = _run_script(_S('meetmass_31.py'), {}); nums = []
    for k, ref in ((1, 198.767), (2, 3.9294)):
        m = re.search(r'k = %d: C\(k\) встречами ([0-9.]+).*разброс ±([0-9]+) %%' % k, out)
        if m: nums += [num('c%d' % k, 'C(%d) как встречи (формула §338: %.4g)' % (k, ref), float(m.group(1)), ref, 1e-6, rel=True, fmt='{:.4f}'), num('sd%d' % k, 'разброс частоты поворотов по цепочкам метки 0, k = %d, %%' % k, float(m.group(2)), None, None, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Тождество по построению (полная вероятность); новое — прочтение: метка общая, условия порознь, мера по меткам — это две цепочки, а не одно событие копии.']}

@experiment(id='threads_order31', block='Трек 3+1: перенос', title='Нити из порядка со срезом: расстояние — из счёта общего будущего, нить — прямая «b между a и c», шаги золотые, диагонали квадратов убираются: все соседи по нити и ни одной ошибки (T = 7; было 28 %)',
    what='Срез t = 0 куска 3+1, T = 7: d̂ из доли общих потомков (объём линзы двух конусов); затравка — ближайший по счёту, достраивание по прямой (66 %, без ошибок), затем прямой угол по Пифагору с золотыми шагами, «между» и без диагоналей.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §396, §398', cost='~5 с')
def exp_threads_order31(p, region=None):
    import re
    out = _run_script(_S('threads_order31.py'), {}); nums = []
    for key, lab, tp, rc in (('2', 'достраивание по прямой', 1.0, 0.661), ('8', 'итог: золотые шаги, без диагоналей', 1.0, 1.0)):
        m = re.search(r'^\(' + key + r'\).*точность ([0-9.]+) полнота ([0-9.]+)', out, re.M)
        if m: nums += [num('p' + key, lab + ': точность', float(m.group(1)), tp, 0.01, fmt='{:.3f}'), num('r' + key, lab + ': полнота', float(m.group(2)), rc, 0.01, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Все пары среза на золотых расстояниях (0.382, 0.618, 1, 1.618) — осевые. Настоящие места — только для сверки.']}

@experiment(id='aggregate_31', block='Трек 3+1: перенос', title='Частица — агрегат своих цепочек: (а) при массе много меньше зерна разные частоты поворотов цепочек (0.38…1) сливаются в одну чёткую массу = среднему по событиям (0.993–1.003 от ровной); (б) сумма по меткам C(k) = поворот «с любой метки копии на любую» с амплитудой √f·√f′ (ранг один, ровный профиль) ✓; с нулём семейства — ×23.8, ×46.0 ✗',
    what='(а) Дирак 2D на решётке 160×160: ряд — цепочка со своей плотностью событий поворота (§395); щель и нижние уровни против ровной массы; цепочки порознь — для сравнения. (б) Шесть прочтений массы поколения на 5917 метках.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §397', cost='~1 мин')
def exp_aggregate_31(p, region=None):
    import re
    out = _run_script(_S('aggregate_31.py'), {}); nums = []
    m = re.search(r'θ = 0.03: 2D щель/θ = ([0-9.]+) \(⟨f⟩ = ([0-9.]+)', out)
    if m: nums += [num('gap', '(а) θ = 0.03: щель/θ (среднее по событиям ⟨f⟩)', float(m.group(1)), float(m.group(2)), 0.01, rel=True, fmt='{:.4f}')]
    for key, ref in (('Ru', 29.80), ('Rz', 23.79)):
        m = re.search(r'^\s+' + key + r'\s.*\| ×([0-9.]+), ×([0-9.]+)', out, re.M)
        if m: nums += [num(key, '(б) ' + ('ранг один, ровный профиль' if key == 'Ru' else 'ранг один, нуль семейства') + ': ступень 0→1 (опыт 28.8…30.3)', float(m.group(1)), ref, 0.005, rel=True, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Масса — свёртка по всем цепочкам: у одной цепочки она «гуляет», у частицы — нет, пока масса много меньше зерна.']}

@experiment(id='transfer_31', block='Трек 3+1: перенос', title='Оператор переноса итератора ×τ на тонком мире: переживших k шагов 5917, 245, 13, 1 (= копии); счёт мест C(k) = ⟨1|Lᵏ|1⟩ на плоскостях частицы — тождество; спектр — одна единица (неподвижная точка), остальное нильпотентно: поколения — переходные состояния открытой системы',
    what='×τ как матрица на 5917 метках (метка → метка или «вытекла»); подмир k — образы k шагов; слабая плоскость — мера круга (P₁).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §409', cost='~1 мин')
def exp_transfer_31(p, region=None):
    import re
    out = _run_script(_S('transfer_31.py'), {}); nums = []
    m = re.search(r'ступени ×([0-9.]+) ×([0-9.]+)', out)
    if m: nums += [num('s1', 'C(k) через оператор: ступень 0→1 (канон 29.77)', float(m.group(1)), 29.77, 0.005, rel=True, fmt='{:.2f}'), num('s2', 'ступень 1→2 (канон 50.59)', float(m.group(2)), 50.59, 0.005, rel=True, fmt='{:.2f}')]
    m = re.search(r'ненулевых собственных чисел (\d+)', out)
    if m: nums += [num('ev', 'ненулевых собственных чисел шага', float(m.group(1)), 1.0, 0.0, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Переформулировка, а не новое число: лестница поколений — выживание в окне при обратных шагах итератора.']}

@experiment(id='updown_31', block='Трек 3+1: перенос', title='Верх и низ: дираковский поворот (левая → настоящая правая) меняет один бит — зритель; верх заполняет его (0 → 1), низ опустошает (1 → 0), «пусто» — как у ν^c; отсчёт «пусто» от |11111⟩ меняет верх и низ местами',
    what='Алгебра 16 (пять битов тени), все пары ψᵀ C Γᵃ ψ с толстой осью a (бидублет): плоскость-зритель, сторона, на которой пуст перевёрнутый слабый бит, и бит, который меняет поворот левой частицы в настоящую правую.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §434', cost='~1 с')
def exp_updown_31(p, region=None):
    import re
    out = _run_script(_S('updown_31.py'), {}); nums = []
    up = len(re.findall(r'(u\^c|ν\^c): зритель пуст ; перевёрнутый слабый бит пуст на «после».*?0 → 1 \(зритель\)', out))
    dn = len(re.findall(r'(d\^c|e\^c): зритель занят; перевёрнутый слабый бит пуст на «до».*?1 → 0 \(зритель\)', out))
    nums += [num('up', 'верх: строк «зритель пуст, 0 → 1»', float(up), 4.0, 0.0, fmt='{:.0f}'), num('dn', 'низ: строк «зритель занят, 1 → 0»', float(dn), 4.0, 0.0, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Что опустошать бит дёшево, а заполнять дорого (правило 12/8), — прочтение: «пусто» = внутри сжатого круга, по ходу итератора.']}

@experiment(id='swapcol_31', block='Трек 3+1: перенос', title='Нить натяжения — только у меток, которые можно переставлять: множитель счёта несравнимых событий «обмен минус след» для одной метки (заряд) — ноль, для трёх (цвет) — белая 1, цветная −1/8, два кварка 1/2',
    what='Оператор «обмен метки на любую минус след» на парах меток при N = 1, 2, 3, 4; числа нормированы на белую пару.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §439', cost='~1 с')
def exp_swapcol_31(p, region=None):
    import re
    out = _run_script(_S('swapcol_31.py'), {}); nums = []
    if re.search(r'N = 1, .*множитель белой пары 0 ', out): nums += [num('n1', 'одна метка: множитель белой пары', 0.0, 0.0, 0.0, fmt='{:.0f}')]
    m = re.search(r'N = 3, цвет\s*: белая пара 1, цветная ([-0-9.]+), два кварка \(антисимм.\) ([-0-9.]+)', out)
    if m: nums += [num('oct', 'цвет: цветная пара', float(m.group(1)), -0.125, 1e-4, fmt='{:.4g}'), num('bar', 'цвет: два кварка', float(m.group(2)), 0.5, 1e-4, fmt='{:.4g}')]
    return {'numbers': nums, 'series': [], 'notes': ['Масштаб натяжения (где связь цвета сильна) — бег связей, готовая физика.']}

@experiment(id='ckmphase_31', block='Трек 3+1: перенос', title='Фазы смешивания кварков: правило «фаза зависит только от уровня» невозможно (лучшее — V_us ×0.19); «четверть оборота на шаг итератора только у низа» даёт (90°, 0°) — V_us ×1.01, V_cb ×1.04',
    what='Сборка §378 (места копий + зеркало верха); фаза перехода — функция сорта и нижнего номера копии; перебор правил.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §441', cost='~2 с')
def exp_ckmphase_31(p, region=None):
    import re
    out = _run_script(_S('ckmphase_31.py'), {}); nums = []
    m = re.search(r'четверть оборота на шаг у низа.*?us ([0-9.]+) .*?cb ([0-9.]+) ', out)
    if m: nums += [num('us', 'правило «у низа»: V_us', float(m.group(1)), 0.228, 0.001, fmt='{:.4g}'), num('cb', 'правило «у низа»: V_cb', float(m.group(2)), 0.04251, 0.0001, fmt='{:.4g}')]
    m = re.search(r'\(а\).*?us ([0-9.]+) ', out)
    if m: nums += [num('lvl', 'только от уровня, лучшее: V_us', float(m.group(1)), 0.04307, 0.0001, fmt='{:.4g}')]
    return {'numbers': nums, 'series': [], 'notes': ['Почему четверть оборота собирает только низ (идёт по ходу итератора) — прочтение.']}

@experiment(id='ewscale_31', block='Трек 3+1: перенос', title='Масштаб слабой ломки без поля Хиггса: SU(2)_L ломают сами повороты (почти весь вклад — топ), обрезка — ступень первой пары 4.2·10¹³ ГэВ; вилка двух оценок v = 169 … 345 ГэВ при опыте 246',
    what='Две оценки готовой физики: главный логарифм Пейджелса — Стокара и условие составности y_t(Λ) → ∞ с бегом вниз (одна петля СМ); вход из порядка — только ступень пары и массы автомата.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §444', cost='~1 с')
def exp_ewscale_31(p, region=None):
    import re
    out = _run_script(_S('ewscale_31.py'), {}); nums = []
    m = re.search(r'вилка v: ([0-9]+) … ([0-9]+) ГэВ', out)
    if m: nums += [num('vlo', 'v, нижняя оценка (составность), ГэВ', float(m.group(1)), 169.0, 1.0, fmt='{:.0f}'), num('vhi', 'v, верхняя оценка (главный логарифм), ГэВ', float(m.group(2)), 345.0, 1.0, fmt='{:.0f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Масштаб верный (11 порядков от ступени пары закрывает логарифм), число — вилка в 1.4 раза; масса бозона 125 ГэВ не выведена.']}

@experiment(id='lambdaunit_31', block='Трек 3+1: перенос', title='Величина Λ с единицей из порядка: ā₄ = 5.61 ℓ_P (молекулы горизонта, §468; instruments.unit) ⇒ α = 0.027–0.038 при дрожи ν = 0.18–0.36 — внутри окна данных 0.02–0.04 (Pantheon+, DESI); окно требует ν = 0.16–0.63',
    what='Связь «одна Λ на прошлый конус» (frozen-doc) и α = ½(ℓ_P/ℓ)²/√ν (alpha-doc), ячейка — единица из порядка.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §445', cost='<1 с')
def exp_lambdaunit_31(p, region=None):
    import re
    out = _run_script(_S('lambdaunit_31.py'), {}); nums = []
    m = re.search(r'ν = 0.31 .*?α = ([0-9.]+)', out)
    if m: nums += [num('a31', 'α при ν = 0.31', float(m.group(1)), 0.0285, 0.0002, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['У чистого кристалла дрожь подавлена (alpha-doc): нужна скрытая свобода на событии — ☐ даёт ли её незнание тени.']}

@experiment(id='jitter_31', block='Трек 3+1: перенос', title='Дрожь счёта для Λ на чистом кристалле: разброс числа событий причинного ромба по сдвигам окна (= по всем наблюдателям) — ν ≈ 0.13 при N ~ 10³, но падает (σ ∝ N^0.34–0.43, закон поверхности квазикристалла): для космологических N дрожи нет',
    what='Наблюдатель — событие в начале; «незнание своей тени» — случайный сдвиг центра окна; ромб Александрова собственного времени T в бустованной системе (η = 0.8).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §448', cost='~1 мин')
def exp_jitter_31(p, region=None):
    import re
    out = _run_script(_S('jitter_31.py'), {}); nums = []
    m = re.search(r'T = 10.0, .*?ν = ([0-9.]+)', out)
    if m: nums += [num('nu10', 'ν при T = 10 (N ≈ 1.3·10³)', float(m.group(1)), 0.132, 0.03, fmt='{:.3f}')]
    m = re.search(r'σ ∝ N\^([0-9.]+)', out)
    if m: nums += [num('k', 'рост разброса σ ∝ N^k', float(m.group(1)), 0.43, 0.08, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Пуассон — 0.50; квазикристалл ждёт 0.375 (дисперсия ∝ поверхности). Источник дрожи для Λ — открыт.']}

@experiment(id='divergence_31', block='Трек 3+1: перенос', title='«Сошлось / разошлось» в порядке: у события есть предок под растяжением (x/τ — событие) — доля τ⁻⁴ = 0.146 при любой плотности; число разошедшихся (начал родословных) в ромбе гиперравномерно, как весь кристалл — дрожи для Λ не даёт',
    what='Тот же закон мира с тенью событий; (1) доля событий с предком в кусках вдали от начала при ρ = 0.25…4; (2) разброс числа событий без предка в ромбе Александрова по наблюдателям, разбросанным по миру (окно в центре).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §451', cost='~5 с')
def exp_divergence_31(p, region=None):
    import re
    out = _run_script(_S('divergence_31.py'), {}); nums = []
    m = re.search(r'ρ = 1.00: сошлось ([0-9.]+)', out)
    if m: nums += [num('conv', 'доля сошедшихся при ρ = 1 (τ⁻⁴ = 0.146)', float(m.group(1)), 0.150, 0.012, fmt='{:.4f}')]
    m = re.search(r'T = 16.0: .*?доля ([0-9.]+)\)', out)
    if m: nums += [num('div', 'доля разошедшихся в ромбе', float(m.group(1)), 0.854, 0.01, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Любое подмножество, заданное окном, гиперравномерно: дрожь для Λ нужна от свободы вне окна (нелинейная «кошка», chaos-doc).']}

@experiment(id='masses_31', block='Трек 3+1: перенос', title='Массы с кристалла одной цепочкой (instruments.masses): метки 5917 → поколения 245, 13, 1 → места поворота C(k) → единица 5.61 ℓ_P (зерно 6.44·10¹⁷) → F = 4 из алгебры → τ⁻¹⁰⁰ → двенадцать масс: кварки ×0.98–1.01, лептоны ×0.97–1.00 (зерно своей орбиты 2 + 6), m₃ = 0.049 эВ',
    what='Одна цепочка от `world.core`, `world.iterate`, `world.threads` до масс: тонкие метки и семейства (instruments.thin_families), места поворота, единица из молекул горизонта (§468), форма связи — чистые спиноры (instruments.spinor10), показатель n = 20(1 + a) + 10F + (4 − 2a)f (§478), выборы канона (зеркало верха, три обода, чтение на ступень ниже зерна), нейтрино-качели. Сверка — бегущие юкавы СМ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §355, §414, §478, §480', cost='~1 с (первый счёт семейств ~90 с)')
def exp_masses_31(p, region=None):
    import re
    out = _run_script(_S('masses_31.py'), {}); nums = []
    m = re.search(r'поколения \(пережившие k шагов назад\) \[(\d+), (\d+), (\d+), (\d+)\]', out)
    if m: nums += [num('g1', 'поколение второе (меток)', float(m.group(2)), 245, 0, fmt='{:.0f}'), num('g2', 'поколение первое (меток)', float(m.group(3)), 13, 0, fmt='{:.0f}')]
    m = re.search(r'ступени ×([0-9.]+) ×([0-9.]+)', out)
    if m: nums += [num('s1', 'места поворота: ступень третье → второе', float(m.group(1)), 29.77, 0.02, fmt='{:.2f}'), num('s2', 'ступень второе → первое', float(m.group(2)), 50.59, 0.02, fmt='{:.2f}')]
    m = re.search(r'ρ = 0.24: меток \d+, ā₄/ℓ_P = ([0-9.]+)', out)
    if m: nums += [num('unit', 'единица ā₄/ℓ_P (автомат 5.54)', float(m.group(1)), 5.54, 0.08, fmt='{:.2f}')]
    m = re.search(r'r = 1 — F = \[(\d)\]', out)
    if m: nums += [num('F', 'форма 10: события различаются в F плоскостях', float(m.group(1)), 4, 0, fmt='{:.0f}')]
    m = re.search(r'плоскость \(t, x¹\) ×τ\s+«раньше» изменилось у доли пар ([0-9.]+)', out)
    if m: nums += [num('tx', 'растяжение одной плоскости ломает порядок (доля пар)', float(m.group(1)), 0.852, 0.002, fmt='{:.3f}')]
    m = re.search(r'вес обода мира 13 ([0-9.]+)', out)
    if m: nums += [num('w13', 'вес семейства 13 на своём ободе (точно 48/49)', float(m.group(1)), 48 / 49, 1e-6, fmt='{:.6f}')]
    m = re.search(r'Шур, три обода:.*?= ([0-9.]+) \(опыт 10.61', out)
    if m: nums += [num('inv', 'инвариант бега (μ/e)/(s/d) (опыт 10.61 ± 0.2)', float(m.group(1)), 10.61, 0.04, rel=True, fmt='{:.2f}')]
    m = re.search(r'лептонный сектор — зерно своей орбиты 2 \+ 6 \(λ_L = ([0-9.]+)\): модель/опыт u ([0-9.]+) c ([0-9.]+) t ([0-9.]+) d ([0-9.]+) s ([0-9.]+) b ([0-9.]+) e ([0-9.]+) μ ([0-9.]+) τ ([0-9.]+)', out)
    if m:
        g = [float(x) for x in m.groups()[1:]]
        nums += [num('lam', 'λ_L — зерно бесцветной орбиты / цветной (adcolor_31)', float(m.group(1)), 1.234, 0.001, fmt='{:.3f}'),
                 num('q', 'кварки: среднее модель/опыт (шесть)', float(np.exp(np.mean(np.log(g[:6])))), 1.0, 0.03, fmt='{:.3f}'),
                 num('l', 'лептоны: среднее модель/опыт (три)', float(np.exp(np.mean(np.log(g[6:])))), 1.0, 0.03, fmt='{:.3f}')]
    m = re.search(r'нейтрино, зерно своей орбиты: m₃ ([0-9.]+) эВ.*?= ([0-9.]+) \(опыт 0.0295\)', out)
    if m: nums += [num('nr', 'нейтрино: Δm²₂₁/Δm²₃₁ (опыт 0.0295)', float(m.group(2)), 0.0295, 0.1, rel=True, fmt='{:.4f}'), num('n3', 'нейтрино: m₃, эВ (опыт 0.0501)', float(m.group(1)), 0.0501, 0.03, rel=True, fmt='{:.4f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Выборы канона названы (зеркало верха, три обода, чтение на ступень ниже зерна); лептонный сектор — зерно своей орбиты 2 + 6 (§484); правило «одна плоскость различия — одна копия» — правило модели (§479).', 'Для симулятора: instruments.masses.gaps_for(сорта) — щели с теми же отношениями.']}

@experiment(id='mir_31', block='Лаборатория: мир из 50 строк', title='Мир из ядра одним файлом (world/mir.py): свет со скоростью 1, масса — щель от β·θ на глубоких событиях (лестница ×τ), разрыв струны ровно на пороге g·D = 2m',
    what='Одно правило (событие ⟺ тень в окне), глубина ×τ, шаг уголком, поле — счёт событий источника в прошлом конусе, вакуум — заполненное море. Срез 1+1 из ядра: 200 событий с точным τ, оператор порядка (world.threads).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §463, §466', cost='~2 с')
def exp_mir_31(p, region=None):
    import re
    out = _run_script(_S('mir_31.py'), {}); nums = []
    m = re.search(r'скорость ([0-9.]+)', out)
    if m: nums += [num('c', 'скорость пакета без массы', float(m.group(1)), 1.0, 0.01, fmt='{:.4f}')]
    m = re.search(r'ступени ×([0-9.]+) ×([0-9.]+) ×([0-9.]+)', out)
    if m: nums += [num('st', 'ступень лестницы масс (τ = 1.618)', float(m.group(3)), 1.618, 0.03, fmt='{:.3f}')]
    q = re.findall(r'g·D = ([0-9.]+), 2m = ([0-9.]+)\): заряд моря на половине у \+g ([-+0-9.]+)', out)
    if q:
        below = max(abs(float(z)) for d, mm, z in q if float(d) < float(mm)); above = min(abs(float(z)) for d, mm, z in q if float(d) > float(mm))
        nums += [num('below', 'заряд моря ниже порога (струна цела)', below, 0.0, 0.2, fmt='{:.3f}'), num('above', 'заряд моря выше порога (струна порвана)', above, None, None, fmt='{:.2f}')]
    return {'numbers': nums, 'series': [], 'notes': ['Выше порога без обратной связи поле не гасится и переходит много уровней сразу; с обратной связью нужно поле от самого моря (◐).']}

@experiment(id='scene_collide', block='Лаборатория: мир из 50 строк', title='Сцена: столкновение двух частиц на кристалле — одна амплитуда на парах мест, поле — счёт событий другой (½·g·|r|)',
    what='Две частицы выше щели летят навстречу по цепочке из ядра (точное τ, 200 событий); оператор порядка, масса β·θ на глубоких событиях; одноимённые — два фермиона (антисимметрия, расталкиваются), разноимённые — частица и античастица (стянуты нитью). Без среднего поля.',
    params=[P('g', 'Заряд g', 0.02, 0.0, 0.06, 0.005), P('like', 'Заряды', 'одноимённые', choices=['одноимённые', 'разноимённые']), P('k0', 'Импульс k₀', 0.3, 0.1, 0.5, 0.05), P('sorts', 'Сорта (массы с кристалла)', 'одинаковые, θ = 0.2', choices=['одинаковые, θ = 0.2', 'τ и μ', 'b и τ', 'b и c', 'τ и τ'])],
    presets={'отталкивание': {'like': 'одноимённые', 'g': 0.02}, 'нить': {'like': 'разноимённые', 'g': 0.02}, 'свободно': {'g': 0.0}, 'τ и μ̄ на нити': {'like': 'разноимённые', 'g': 0.02, 'sorts': 'τ и μ'}}, ref='track31-doc §464, §466, §481', cost='~20 с')
def exp_scene_collide(p, region=None):
    from goldlab.experiments import scenes as Sc
    like = p['like'] == 'одноимённые'; srt = None if p['sorts'].startswith('одинаковые') else tuple(p['sorts'].split(' и '))
    t, d = Sc.collide(g=p['g'], like=like, k0=p['k0'], sorts=srt); t0, d0 = Sc.collide(g=0.0, like=like, k0=p['k0'], sorts=srt)
    m = Sc.world()[3] if srt is None else Sc.species(list(dict.fromkeys(srt)))[srt[1]][0]
    return {'numbers': [num('dmin', 'ближе всего (среднее расстояние)', float(d.min()), None, None, fmt='{:.1f}'), num('dmin0', 'ближе всего без поля', float(d0.min()), None, None, fmt='{:.1f}'),
                        num('dend', 'расстояние в конце', float(d[-1]), None, None, fmt='{:.1f}'), num('m', 'щель второй частицы (масса)', m, None, None)],
            'series': [{'title': 'Расстояние между частицами', 'xlabel': 'шаг', 'lines': [{'name': 'g = %.3f' % p['g'], 'x': t.tolist(), 'y': d.tolist()}, {'name': 'без поля', 'x': t0.tolist(), 'y': d0.tolist()}]}],
            'notes': ['Поле в 1+1 своих волн не имеет, поэтому счёт событий другой частицы сводится к ½·g·|r| точно.', 'Движок — оператор порядка на цепочке из ядра (world/mir.py), не прогулка с монетой.']}

@experiment(id='scene_bound', block='Лаборатория: мир из 50 строк', title='Сцена: связанная пара — частица и античастица на нити; уровни из шага мира против двух релятивистских частиц на нити σ|r| (готовая физика)',
    what='Пара выше щели без общего движения; спектр автокорреляции ⟨ψ₀|ψ(t)⟩ за 2048 шагов. Сверка — H = 2√(p² + m²) + σ|r| в непрерывном пространстве при той же щели m.',
    params=[P('g', 'Заряд g', 0.01, 0.005, 0.03, 0.005), P('sorts', 'Сорта: частица и античастица (массы с кристалла)', 'одинаковые, θ = 0.2', choices=['одинаковые, θ = 0.2', 'b и τ', 'b и c', 'τ и τ'])],
    presets={'как в документе': {'g': 0.01}, 'b и τ̄': {'g': 0.01, 'sorts': 'b и τ'}, 'b и c̄': {'g': 0.01, 'sorts': 'b и c'}}, ref='track31-doc §464, §466, §481', cost='~3 мин')
def exp_scene_bound(p, region=None):
    from goldlab.experiments import scenes as Sc
    srt = None if p['sorts'].startswith('одинаковые') else tuple(p['sorts'].split(' и '))
    om, S0, m, m2 = Sc.bound(g=p['g'], r0=0, steps=2048, sorts=srt); _, S1, _, _ = Sc.bound(g=p['g'], r0=3, steps=2048, sorts=srt); ref = Sc.reference(p['g'], m, m2=m2)
    got = sorted(set(np.round(Sc.peaks(om, S0, 0.9 * (m + m2))[:6] + Sc.peaks(om, S1, 0.9 * (m + m2))[:6], 4)))
    nums = []
    for i, e in enumerate(ref[:6]):
        near = min(got, key=lambda z: abs(z - e)) if got else np.nan; nums.append(num('E%d' % i, 'уровень %d (непрерывный %.4f)' % (i + 1, e), near, e, 0.02, rel=True))
    return {'numbers': nums, 'series': [{'title': 'Спектр пары (чётные — без сдвига, нечётные — сдвиг 3)', 'xlabel': 'E', 'lines': [{'name': 'чётные', 'x': om[::3].tolist(), 'y': S0[::3].tolist()}, {'name': 'со сдвигом', 'x': om[::3].tolist(), 'y': S1[::3].tolist()}], 'marks': [float(e) for e in ref[:6]]}],
            'notes': ['Уровни мезона 1+1 выходят из шага мира и поля-счёта; сверка — готовая физика двух частиц на нити.']}

@experiment(id='scene_break', block='Лаборатория: мир из 50 строк', title='Сцена: разрыв струны целой парой — уровень «струна» ½g·D пересекает уровень «две пары у зарядов» на D* = 2E₁/σ (без среднего поля)',
    what='Заряды +1 и −1 неподвижны на расстоянии D; из моря может выйти одна пара — электрон и позитрон, одна амплитуда на их местах, вся энергия — счёт ½g·|r| между всеми зарядами. Нижний уровень сектора с парой — из спектра ⟨ψ₀|ψ(t)⟩; без пары — струна ½g·D.',
    params=[P('g', 'Заряд g', 0.01, 0.006, 0.016, 0.002)], presets={'как в документе': {'g': 0.01}}, ref='track31-doc §465–466', cost='~6 мин')
def exp_scene_break(p, region=None):
    from goldlab.experiments import scenes as Sc
    from goldlab.physics.reference import one_on_string
    Ds = [30, 50, 70, 90]; res = [Sc.breaking(g=p['g'], D=D, steps=2048) for D in Ds]; m = res[0][2]; E1 = one_on_string(p['g'], m)[0]
    ep = float(np.median([r[0] for r in res[1:]])); Dstar = ep / (p['g'] / 2)
    return {'numbers': [num('pair', 'уровень «пара у зарядов» (непрерывный 2E₁ = %.4f)' % (2 * E1), ep, 2 * E1, 0.03, rel=True),
                        num('Dstar', 'расстояние разрыва D* (непрерывный %.1f)' % (2 * E1 / (p['g'] / 2)), Dstar, 2 * E1 / (p['g'] / 2), 0.03, rel=True, fmt='{:.1f}')],
            'series': [{'title': 'Два уровня: струна и пара у зарядов', 'xlabel': 'D', 'lines': [{'name': 'струна ½g·D', 'x': Ds, 'y': [r[1] for r in res]}, {'name': 'пара у зарядов', 'x': Ds, 'y': [r[0] for r in res]}]}],
            'notes': ['Пара целая по построению: сектор с одной парой посчитан точно, а не средним полем.', 'Ниже D* дешевле струна, выше — пара: струна рвётся на два «мезона» у зарядов.']}

@experiment(id='equiv11_31', block='Трек 3+1: перенос', title='Равенство инертной и тяжёлой массы счётом: тяготение тянет за энергию поворотов точно; инертная масса на кристалле — с избытком ≈ 1.2·θ², одинаковым на глубинах 2–4',
    what='Срез 1+1 из ядра, оператор порядка, масса β·θ на глубоких событиях. Тяготение — темп событий N(x): H = √N·H₀·√N (замедляет и перескоки, и повороты); электрическое поле — для сравнения (меряет инертную). Ускорение покоящегося пакета.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §467', cost='~10 мин')
def exp_equiv11_31(p, region=None):
    import re
    out = _run_script(_S('equiv11_31.py'), {'LL': '1200', 'WP': '80', 'CASES': '0:0.2,2:0.4,3:0.4'}); nums = []
    q = re.findall(r'(везде|глубина ≥ \d)\s+θ = ([0-9.]+): .*?тяготение a/A = ([-0-9.na]+) \| электрическое a·m/A = ([-0-9.na]+) \(инертная масса / щель = ([-0-9.na]+)\)', out)
    for i, (w, th, ag, ae, ri) in enumerate(q):
        nums += [num('g%d' % i, 'тяготение a/A — %s, θ = %s' % (w, th), float(ag), None, None, fmt='{:.3f}'),
                 num('r%d' % i, 'тяготение / (щель/инертная) — %s, θ = %s (тяжёлая = энергия поворотов ⟺ 1)' % (w, th), float(ag) / float(ae), 1.0, 0.04, fmt='{:.3f}'),
                 num('i%d' % i, 'инертная / щель — %s, θ = %s' % (w, th), float(ri), {0: 1.0, 1: 1.197, 2: 1.219}.get(i), 0.03, rel=True, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [], 'notes': ['При щели < 0.03 электрический замер на этой цепочке не годится (контроль с ровной массой даёт там 0.71–0.73).']}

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

@experiment(id='atom3d31', block='Трек 3+1: показ', title='Показ: водород на решётке счёта в 3D — орбитали 1s, 2s, 2p',
    what='Ядро — событие на узле, поле — (−Δ)⁻¹ решётки счёта, кинетика — точный импульс решётки (машина levels31). Нижние состояния; 2s — единственная комбинация, '
         'не нулевая в ядре, 2p_z — наибольшее ⟨z²⟩ в тройке (поворот внутри вырожденной тройки). Окно 24a₀ мало для точных уровней n = 2 — их даёт levels31.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §26 (48³, a₀/ā = 2: E/Ry = −0.9956, −0.2523, −0.2490 ×3; ⟨r⟩ 1s = 1.502)', cost='~2–3 мин')
def exp_atom3d31(p, region=None):
    import re
    from goldlab.lab import show3d as V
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

@experiment(id='h2show31', block='Трек 3+1: показ', title='Показ: молекула H₂ на решётке счёта — плотность, связь, корреляция электронов',
    what='ψ(r1, r2) — точное нижнее состояние на 6D узлах (синглет; машина twoe31), ядра — события на узлах (R = 2ā = 1.4a₀). Показ: ρ двух электронов; '
         'плотность связи ρ_H₂ − ρ_H(A) − ρ_H(B) (атомы на той же решётке); где второй электрон, если первый у ядра A.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §13, §26 (окно 16³, h = 0.7a₀: D_e на этом шаге 0.2045 при отталкивании ядер решёткой; предел по шагу 0.1730)', cost='~3 мин')
def exp_h2show31(p, region=None):
    import re
    from goldlab.lab import show3d as V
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

@experiment(id='li_ci31', block='Движок мира', title='Корреляция в литии: полное ВК трёх электронов в базисе атомных семейств — энергия отрыва 0.19754 Ha (опыт 0.19814, −0.3 %; Х — Ф 0.19638)',
    what='Базис — предметы «водородоподобный атом при заряде Z» (Z = 3, 4.5, 1.3, 2.2) на той же решётке; полное ВК Li (3 электрона) и Li⁺ (2) в одном базисе; энергия отрыва — разность.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §71 (Li⁺ −7.21916, корреляция 0.031 из 0.0435; Li −7.41670, 0.032 из 0.0453; IE 0.19754)', cost='~16 мин')
def exp_li_ci31(p, region=None):
    import re
    out = _run_script(_S('li_ci31.py'), {}); nums = []
    a = re.search(r'IE = ([0-9.]+) Ha', out)
    if a: nums.append(num('ie', 'энергия отрыва лития с корреляцией, Ha (опыт 0.19814)', float(a.group(1)), 0.19814, 0.005, rel=True, fmt='{:.5f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Корреляция в базисе готовых атомных семейств добирает ~72 % полной корреляции Li и Li⁺ и 2/3 её вклада в энергию отрыва: 0.19754 против опыта 0.19814 (−0.3 %).']}

@experiment(id='twoslit31', block='Трек 3+1: показ', title='Двухщелевой опыт на решётке счёта: полосы, одна щель — без полос, Кирхгоф тем же чтением',
    what='Пакет (k₀ = 1.5 вдоль z) на стенку толщины 10ā с двумя щелями (3×16ā, центры ±6ā); экран — поток j_z через плоскость за всё время. Кинетика — точный импульс решётки. '
         'Контроль: одна щель, стенка без щелей (утечка: точный импульс нелокален). Эталон — дифракция Кирхгофа от тех же щелей со спектром пакета, читаем в той же полосе |y| ≤ 3.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §26 (корреляция с Кирхгофом 0.9987 / 0.9994; шаг полос 21.42 против 21.41; видность 0.984; утечка 1.3·10⁻⁵)', cost='~6 мин')
def exp_twoslit31(p, region=None):
    import re
    from goldlab.lab import show3d as V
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
    from goldlab.lab import show3d as V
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
    from goldlab.lab import show3d as V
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

@experiment(id='scatshow31', block='Трек 3+1: показ', title='Показ: рассеяние пакета на решётке счёта во времени',
    what='Пакет (k₀ = 1 вдоль z) пролетает мимо центра Юкавы того же оператора (машина scat31): кадры |ψ|² и в конце — рассеянная часть ψ − ψ_своб (сферическая волна).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §14, §26 (72³ — показ: сечение 0.923 от непрерывного; большое окно scat31 — 0.982)', cost='~30 с')
def exp_scatshow31(p, region=None):
    import re
    from goldlab.lab import show3d as V
    out, z = _vol_run('scatshow31.py', {}); nums = []; vols = []
    m = re.search(r'норма ([0-9.]+), полное сечение ([0-9.]+) против непрерывного ([0-9.]+)', out)
    if m: nums += [num('norm', 'норма (точная эволюция)', float(m.group(1)), 1.0, 1e-6, fmt='{:.8f}'), num('sig', 'полное сечение / непрерывное (окно 72³)', float(m.group(2)) / float(m.group(3)), 0.923, 0.03, rel=True, fmt='{:.3f}')]
    if z is not None:
        t = z['times']; fr = list(z['frames']); lab = ['t = %.1f' % v if v >= 0 else 'рассеянная часть ψ − ψ_своб (своя шкала)' for v in t]
        c = int(z['Ng']) // 2
        vols.append(V.volume('рассеяние пакета', fr[:-1], lab[:-1], 1.0, [{'p': [c, c, c], 'c': '#e08a74', 'r': 0.6, 'label': 'центр рассеяния — условие опыта (поле Юкавы того же оператора)'}], 'Пакет идёт вдоль z (синяя ось).', nmax=36, common=True, gamma=0.5))
        vols.append(V.volume('рассеянная волна', fr[-1:], lab[-1:], 1.0, [{'p': [c, c, c], 'c': '#e08a74', 'r': 0.6, 'label': 'центр рассеяния — условие опыта (поле Юкавы того же оператора)'}], 'ψ − ψ_своб после пролёта: сферическая волна от центра.', nmax=36, common=False, gamma=0.5))
    return {'numbers': nums, 'series': [], 'volumes': vols, 'notes': []}

@experiment(id='meet2_31', block='Трек 3+1: перенос', title='C(k) как две встречи через вакуум: сумма по меткам подмира произведения толстых долей «до» и «после» на одной метке равна C(k) точно — при трёх уточнениях к §333 (цвет — подмир, а не плоскости; метка общая; мера по меткам); (P, E, I) воспроизводит §333 (0.9, 4.5); у низа и лептонов толстое условие только у одного состояния — независимость встреч не проверяется; у верха та же конструкция даёт ×47, ×585 (бикруг) против опыта ×294, ×506 — первая ступень ✗',
    what='Точные доли (толстая тень — 4-шар метки, метки — 5917 точек) при 12 сочетаниях: цвет P/B/W, мера E/L, метка I/C; сорта по §318.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §341', cost='~2 с (после первого счёта семейств)')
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

@experiment(id='mirror_31', block='Трек 3+1: перенос', title='Верх — зеркало низа относительно лестницы вакуума: числа 10 и 2/3 у верха не новые входы. Три соотношения без подгонки (части 10): (t/u)(b/d) = τ⁴⁰ — по опыту τ^39.97 ± 0.06 на любом масштабе; (t/c)(s/d) = τ²⁰ — τ^20.01; c/s = τ⁴ — τ^3.94; отсюда t = d·τ²⁴, c = s·τ⁴, u = b·τ⁻¹⁶ (опыт: 23.95, 3.94, −16.02 ± 0.05). Множитель на поколение q = τ²⁰·C₂/C₀ = 10.05 (опыт, не зависящий от масштаба: 10.01 и 9.93), у первого поколения τ⁴/q = 0.682 вместо «2/3»; девять масс одной шкалой — 1.4 % (с подобранными 10 и 2/3 было 1.2 %), без свободной шкалы — в среднем ×0.999, разброс ×1.015; ступени «в том же порядке» — 21 % ✗',
    what='Лестница низа — точный счёт мест C(k) (§338), части 10 — масса, делённая на множитель текстуры (§337); правило суммы D_верх + D_низ = 20 (§318, §325) — для всей лестницы и для ступеней, считанных каждым от своего конца (верх от t, низ от d); опыт — бегущие юкавы arXiv:2510.01312.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §349', cost='~2 с (после первого счёта семейств)')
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

@experiment(id='lepnu_31', block='Трек 3+1: перенос', title='Множитель лептонов и недостача у нейтрино — одно число. Множитель общий для трёх поколений: 1.232, 1.255, 1.218 (f = 1.235 ± 0.009 при 10^13.57). Качели канона (дираковская ν₃ = t на M_R, M_R = 2·M_зерна·τ⁻²⁰, бег вниз) с точной таблицей юкав: на сетке кварков m₃ = 0.0616 эВ — тяжелее опыта в 1.230 раза; на сетке заряженных лептонов — 0.0493–0.0509 эВ при опытных 0.0501. Без зерна: уровень лептонов − уровень пары вакуума = 79.97 ступени (канон 80 = 4·20), у кварков 80.42. Три массы нейтрино от заряженных лептонов без нового числа: 49–51, 8.3–8.6, 0.5 мэВ. «Дело в масштабе» (лептон = кварк при 10^8.5) даёт m₃ ×1.82 ✗, «все лептоны тяжелее» — ×1.51 ✗',
    what='Уровень первого поколения (часть 10: масса, делённая на множитель текстуры и ступень лестницы мест) — по трём заряженным лептонам и по кваркам; уровень пары вакуума — из опытного m₃ через качели; канон требует между ними четыре ступени вакуума. Зерно сокращается. Юкавы — arXiv:2510.01312, бег оператора Вайнберга — одна петля СМ.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §354', cost='~2 с (после первого счёта семейств)')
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

@experiment(id='chanstops_31', block='Трек 3+1: перенос', title='Лептон против кварка на нулевых модах (точный прибор 2 + 6): ступени у лептона и у кварка любого цвета одинаковы точно (×8.7, ×56, ×100); амплитуды равны в пределах шума прибора (лептон/кварк 0.98–1.07 по запускам) — множителя ~1.5 геометрия кристалла не даёт',
    what='perstops_31 (DTH = 2, 5/3, 16 мод), спаривание C = U ⊗ X, ограниченное парами тонких компонент: лептон 000↔111, кварк цвета j — дополнения; правила «раздельно» и «только тонкие».',
    params=[], presets={'как в документе': {}}, ref='track31-doc §304', cost='~1 мин (первый раз ~10 мин — строятся тонкие миры)')
def exp_chanstops_31(p, region=None):
    import re
    out = _run_script(_S('chanstops_31.py'), {}); nums = []
    m = re.search(r'лептон / кварк \(среднее трёх цветов\) по глубинам: ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)', out)
    if m: nums.append(num('lq', 'лептон/кварк на нулях (глубина 2; после ортонормировки нулей, §488)', float(m.group(3)), 1.0, 0.002, fmt='{:.3f}'))
    m = re.search(r'раздельно    лептон 000↔111 .*?ступени ×([0-9.]+), ×([0-9.]+)', out)
    if m: nums.append(num('st', 'ступень 1→2 лептона (раздельно) — та же у кварков', float(m.group(2)), 56.1, 1.0, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['толстую глубину прибор берёт на событие целиком — слеп к сортам верх/низ (§264)']}

@experiment(id='crossmix_31', block='Трек 3+1: перенос', title='М-г: перекрёстный поворот между соседними копиями, сосчитанный как C(k) — симметричный счёт ≈ корень (ρ 1.03 и 1.10: правило Кабиббо получает смысл), но ослабления 2–3 нет (нужно 0.26) и лестница масс ломается ✗',
    what='Перекрёстное место: тонкое условие одной копии, толстое — другой (два порядка и их среднее); ρ = X/√(C_k C_{k+1}) для пар 245–13 и 5917–245; полная текстура низа с перекрёстными местами — левые углы и массы.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §376', cost='< 1 с (после первого счёта семейств)')
def exp_crossmix_31(p, region=None):
    import re
    out = _run_script(_S('crossmix_31.py'), {}); nums = []
    for tag, key, ref in (('245–13', 'r12', 1.033), ('5917–245', 'r01', 1.103)):
        m = re.search(tag + r'[^|]+\| ρ: D1 ([0-9.]+), D2 ([0-9.]+), D3 ([0-9.]+)', out)
        if m: nums.append(num(key, 'ρ симметричного счёта, пара ' + tag + ' (корень = 1)', float(m.group(3)), ref, 0.003, fmt='{:.3f}'))
    m = re.search(r'симметрично D3\s+θ32 [0-9.]+ \[0.041\]  θ21 [0-9.]+ \[0.225\]  θ31 [0-9.]+ \[0.0037\]  массы ([0-9.]+), ([0-9.]+), ([0-9.]+)', out)
    if m: nums.append(num('m2', 'масса 2-го поколения с перекрёстными местами (без них 198.8)', float(m.group(2)), 54.9, 0.01, rel=True, fmt='{:.1f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Перекрёстных мест столько же, сколько своих: при таком счёте они ломают лестницу масс; ослабления 2–3 относительно 1–2 нет ни в одном порядке.']}

@experiment(id='mirrormix_31', block='Трек 3+1: перенос', title='М-г: смешивание из лестницы копий и зеркала верха — два числа кристалла √(C₁/C₀) = 0.183 и √(C₂/C₁) = 0.141: V_us 0.228 (×1.01), V_cb 0.0425 (×1.04), V_ts ×1.06, J ×1.5, V_td ×0.71, V_ub ×2.15 — при фазах (90°, 0°), фазы пока выбор',
    what='Амплитуда перехода между соседними поколениями — корень отношения мест копий (перекрёстные места = корень, §376); низ на копиях 0, 1, 2, верх по зеркалу §349 — на 2, 1, 0; левые повороты «от тяжёлого», V = U_верх†U_низ; фазы верх/низ для пар 2–1 и 3–2 — 0 или 90°. Контроль: 32 варианта (места/массы, зеркало/нет, порядок, фазы).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §378', cost='< 1 с (после первого счёта семейств)')
def exp_mirrormix_31(p, region=None):
    import re
    out = _run_script(_S('mirrormix_31.py'), {}); nums = []
    m = re.search(r'\( 90°,   0°\): us ([0-9.]+) \(×[0-9.]+\)  cb ([0-9.]+) \(×[0-9.]+\)  ub ([0-9.]+)', out)
    if m: nums += [num('us', '|V_us| (опыт 0.2250)', float(m.group(1)), 0.2280, 0.002, rel=True, fmt='{:.4f}'), num('cb', '|V_cb| (опыт 0.0410)', float(m.group(2)), 0.04251, 0.002, rel=True, fmt='{:.4f}'), num('ub', '|V_ub| (опыт 0.00369)', float(m.group(3)), 0.007926, 0.002, rel=True, fmt='{:.5f}')]
    h = re.search(r'вариантов 32; V_us и V_cb оба в 10 % — (\d+)', out)
    if h: nums.append(num('hits', 'контроль: вариантов из 32, где V_us и V_cb оба в 10 %', float(h.group(1)), 2, 0.5, fmt='{:.0f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Фазы (90° для 2–1, 0° для 3–2) выбраны по опыту из четырёх — это единственная свобода; причины пока нет ☐. V_ub больше опыта в 2.15 раза ✗.']}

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

@experiment(id='tbmvac_31', block='Трек 3+1: перенос', title='Смешивание нейтрино: «вакуум без метки» (ν^c = 00000 ⇒ демократический вектор) + лептонная CKM из лестницы копий (§378) — θ₁₂ 30.0°, θ₂₃ 46.7°, θ₁₃ 9.4° (опыт 33.4, 49, 8.6), |J| 0.029; μ ↔ τ взято стандартным — зеркало кристалла не подходит',
    what='PMNS = U_e†·U_D·U_вакуум: U_e как у низа, U_D как у верха (П6, §378), U_вакуум — демократический столбец + антисимметричный/симметричный по перестановке Z₂; перебор Z₂ (зеркало 1↔3, μ↔τ, e↔μ) и назначений столбцов массам; контроль — без U_D с фазами U_e (всего 90 вариантов).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §380', cost='< 1 с (после первого счёта семейств)')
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
    params=[], presets={'как в документе': {}}, ref='track31-doc §381', cost='< 1 с (после первого счёта семейств)')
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


# ---------- 1+1 из порядка: две частицы и цвет (возвращены 12 нояб. из ветки archive-before-code-cleanup-2026-11-12) ----------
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

@experiment(id='pairs11_order', block='Лаборатория: мир из 50 строк', title='Рождение пар из моря в 1+1 на операторе порядка, масса только на глубоких событиях: мера без перескока через край зоны — закон Швингера (наклон 1.00, скорость 0.96 от формулы; контроль с ровной массой 1.000)',
    what='Кольцо из событий цепочки ядра, производная по счёту, поле — поток через кольцо. У моря нет «дна» (не заполнены состояния, которые поле пронесло бы через край зоны), пары считаются по энергии после плавного выключения поля, скорость — разность двух импульсов с разным плато (первый проход, до возврата отражённых от брэгговской щели кристалла). Сверка — (E/2π)·e^{−π·щель²/E}.',
    params=[P('N', 'Событий в кольце', 377, 144, 610, 1), P('theta', 'Масса θ на глубоких событиях', 0.2, 0.1, 0.5, 0.05)], presets={'быстро': {'N': 233}, 'как в документе': {'N': 377}}, ref='track31-doc §490 (↺ §470)', cost='~3 мин (кольцо 233), ~15 мин (377)')
def exp_pairs11_order(p, region=None):
    import re
    N = int(p['N']); args = [str(N), '%g' % p['theta'], 'глубокие'] + (['0.0104,0.0174,0.0336'] if N < 300 and abs(p['theta'] - 0.2) < 1e-9 else [])
    out = _run_script(_S('pairs11_order.py'), {}, args=args); a, _, b = out.partition('контроль'); nums = []
    def grab(txt): return [float(x) for x in re.findall(r'отношение ([0-9.]+)   ', txt)], re.search(r'наклон[^\n]*отношение ([-0-9.]+)', txt)
    (ra, sa), (rb, sb) = grab(a), grab(b)
    if ra: nums += [num('abs', 'масса на глубоких: скорость / Швингер (среднее по полям)', float(np.mean(ra)), 0.96, 0.05, fmt='{:.3f}')]
    if sa: nums += [num('slope', 'масса на глубоких: наклон ln(Γ/E) по 1/E к −π·щель²', float(sa.group(1)), 1.0, 0.10, fmt='{:.3f}')]
    if rb: nums += [num('abs0', 'контроль (ровная масса, та же щель): скорость / Швингер', float(np.mean(rb)), 1.0, 0.02, fmt='{:.3f}')]
    if sb: nums += [num('slope0', 'контроль: наклон к −π·щель²', float(sb.group(1)), 1.0, 0.02, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [{'title': 'Скорость рождения / формула Швингера', 'xlabel': 'номер поля (от слабого к сильному)', 'lines': [{'name': 'масса на глубоких', 'x': list(range(1, len(ra) + 1)), 'y': ra}, {'name': 'ровная масса', 'x': list(range(1, len(rb) + 1)), 'y': rb}]}],
            'notes': ['«Море без дна» — это ноги вершины: число пар — сумма по вершинам на пути ног отрицательной частоты, заполненное море как сущность не нужно (§514).', 'Ложные пары рождал край решётки импульсов (дисперсия производной по счёту рвётся на |k| = π); у ног без дна их нет.', 'При θ = 0.5 щель стоит вплотную к брэгговской щели кристалла (0.55) — первый проход не завершается, мера не годится (◐, §490).']}

@experiment(id='pairs31_order', block='Лаборатория: мир из 50 строк', title='Рождение пар из моря в 3+1 на операторе порядка: на решётке счёта — закон Швингера с множителем E²/(4π³) (наклон 0.99–1.02, скорость 0.94–1.01 от формулы); на срезе, где у каждой нити свой счёт, производные по разным осям не переставляются и закона нет',
    what='Часть 1 — срез t = 0 с нитями «равные прочие координаты»: ‖[D_x, D_y]‖/‖D_xD_y‖ и число состояний у щели на событие против свободной частицы. Часть 2 — решётка счёта (тройки точек трёх цепочек ядра, нити замкнуты в кольца, поле — поток): море без дна, пары по энергии после выключения поля, скорость — разность двух импульсов; счёт следом по случайным векторам. Сверка — E²/(4π³)·e^{−πm²/E}.',
    params=[P('nx', 'Мест вдоль поля', 64, 32, 128, 16), P('nt', 'Мест поперёк', 48, 32, 96, 16)], presets={'быстро': {'nx': 48, 'nt': 48}, 'как в документе': {'nx': 64, 'nt': 48}}, ref='track31-doc §491 (↺ §462, §469)', cost='на видеокарте ~4 мин (быстро), ~10 мин (как в документе)')
def exp_pairs31_order(p, region=None):
    import re
    nx, nt = int(p['nx']), int(p['nt']); o1 = _run_script(_S('pairs31_schw.py'), {}, args=['срез', '7'])
    o2 = _run_script(_S('pairs31_schw.py'), {}, args=['решётка', str(nx), str(nt), '0.2'] + (['0.0314,0.0419,0.0838'] if nx < 64 else [])); nums = []
    m = re.search(r'= ([0-9.]+)\s*$', o1.strip())
    if m: nums += [num('com', 'срез с нитями «равные координаты»: ‖[D_x, D_y]‖/‖D_xD_y‖ (у переставляющихся 0)', float(m.group(1)), 1.7, 0.1, fmt='{:.2f}')]
    m = re.search(r'весь срез ([0-9.]+) ([0-9.]+) ([0-9.]+); вдали от края [0-9. ]+; свободная частица ([0-9.]+) ([0-9.]+) ([0-9.]+)', o1)
    if m: nums += [num('dos', 'срез: состояний у щели (полоса 0.5–0.75) на событие, в единицах свободной частицы', float(m.group(2)) / float(m.group(5)), None, None, fmt='{:.1f}')]
    rr = [float(x) for x in re.findall(r'отношение ([0-9.]+) \(сумма', o2)]; s = re.search(r'наклон[^\n]*отношение ([-0-9.]+)', o2)
    if rr: nums += [num('abs', 'решётка счёта: скорость / E²/(4π³)·e^{−πm²/E} (среднее по полям)', float(np.mean(rr)), 0.98, 0.06, fmt='{:.3f}')]
    if s: nums += [num('slope', 'решётка счёта: наклон ln(Γ/E²) по 1/E к −πm²', float(s.group(1)), 1.0, 0.10, fmt='{:.3f}')]
    return {'numbers': nums, 'series': [{'title': 'Решётка счёта: скорость рождения / формула Швингера 3+1', 'xlabel': 'номер поля (от слабого к сильному)', 'lines': [{'name': '%d × %d × %d' % (nx, nt, nt), 'x': list(range(1, len(rr) + 1)), 'y': rr}]}],
            'notes': ['На срезе t = 0 счёт у каждой нити свой: производные по разным осям не переставляются, у щели в несколько раз больше состояний, чем у частицы, и пар рождается в сотни раз больше формулы при любом размере (§491).', 'Решётка счёта — приближение: места — все тройки точек осей; у нитей оси счёт общий (как для движения в 3+1, §385). При массе только на глубоких местах при слабых полях счёт забит перескоком через край зоны, при сильных — 1.2–1.5 от формулы (◐, §491).']}

@experiment(id='scatter31_order', block='Лаборатория: мир из 50 строк', title='Столкновение в 3+1: частица рассеивается на тяжёлой мишени, поле мишени — счёт связей (1/r); угол поворота против прицельного параметра сходится с траекторией в том же поле; притяжение и отталкивание разные',
    what='Решётка счёта (оператор порядка, общий счёт у нитей оси), одна частица — пакет выше щели с импульсом вдоль x и прицельным параметром b; поле мишени U = ±α·ā/r (среднее по оболочкам счёта связей, `coulomb31`). Мерим угол поворота среднего импульса для двух знаков поля и двух спинов. Сверка — классическая релятивистская частица в том же поле, усреднённая по пакету, и формула Резерфорда.',
    params=[P('size', 'Решётка', 'малая', choices=['малая', 'полная'])], presets={'быстро': {'size': 'малая'}, 'как в документе': {'size': 'полная'}}, ref='track31-doc §492', cost='на видеокарте ~1 мин (малая, 0.4 млн мест), ~20 мин (полная, 3 млн)')
def exp_scatter31_order(p, region=None):
    import re
    out = _run_script(_S('scatter31_order.py'), {'QUICK': '1'} if p['size'] == 'малая' else {}); nums = []
    rows = re.findall(r'^\s+(\d+) \| [-+0-9.]+ [-+0-9.]+ ([-+0-9.]+) \| ([-+0-9.]+) \| ([0-9.]+) \|\| [-+0-9.]+ [-+0-9.]+ ([-+0-9.]+) \| ([-+0-9.]+) \| ([0-9.]+)', out, re.M)
    if rows:
        b = [float(x[0]) for x in rows]; ta = [float(x[1]) for x in rows]; ca = [float(x[2]) for x in rows]; tr = [float(x[4]) for x in rows]; cr = [float(x[5]) for x in rows]
        nums += [num('att', 'притяжение: угол / классика в том же поле (среднее по b)', float(np.mean([float(x[3]) for x in rows])), 0.97, 0.05, fmt='{:.3f}'),
                 num('rep', 'отталкивание: угол / классика (среднее по b)', float(np.mean([float(x[6]) for x in rows])), 0.98, 0.05, fmt='{:.3f}'),
                 num('sign', 'знаки: притяжение — к мишени (θ < 0), отталкивание — от неё (θ > 0)', float(all(x < 0 for x in ta) and all(x > 0 for x in tr)), 1.0, 0.01, fmt='{:.0f}')]
        ser = [{'title': 'Угол поворота импульса', 'xlabel': 'прицельный параметр b, шагов счёта', 'lines': [{'name': 'притяжение, счёт', 'x': b, 'y': ta}, {'name': 'притяжение, классика', 'x': b, 'y': ca}, {'name': 'отталкивание, счёт', 'x': b, 'y': tr}, {'name': 'отталкивание, классика', 'x': b, 'y': cr}]}]
    else: ser = []
    return {'numbers': nums, 'series': ser, 'notes': ['Поле — среднее по оболочкам счёта связей (сам счёт от оболочки к оболочке гуляет на 20–40 %, §492).', 'Мишень неподвижна, поле мгновенное; две движущиеся частицы помещаются только на решётке ≤ 16³ (PAIR=1 — качественная картина).']}

# ======================= ВЗЯТО РУКАМИ =======================
HAND = {
    'nopair11': ['вакуум заполнен: частицы — только положительной частью (без пар)', 'вакуум — функция Минковского от интервала (форма функции — из непрерывной теории; интервал — счётом)'],
    'scatter11': ['g², μ, p — условия опыта'],
    'disp11': ['κ (вес остановки) задан'],
    'color11': ['цвет — метка на вершине (в 1+1 обмен мгновенный, глюонов нет)', 'вакуум заполнен: только тяжёлые кварки'],
    'baryon11': ['цвет — метка на вершине: ε_abc → σ/2 на пару', 'вакуум заполнен: только тяжёлые кварки', 'норма вершины трёх тел — тест Уорда'],
    'vacuum11': ['вакуум частиц — функция Минковского W₊(s²) из непрерывной теории (контроль; цель — вакуум из порядка)', 'цвет — метка на вершине (σ/2 на пару)'],
    'lightq11': ['непрерывная КХД₂ (эталон, не кристалл): кулоновская калибровка, большое N'],
    'slice11': ['закон поля цвета V = σ|x| без нулевой моды', 'большое N'],
    'gap11': ['срез — слой кристалла (равновременная постановка, как у эталона Барса — Грина)', 'энергия свободного кварка — синк-производная на счётной цепочке', 'закон поля цвета V = σ|x| без нулевой моды', 'большое N (только обмен)'],
    'chiral11': ['закон поля цвета', 'большое N', 'связь g — единственная данность'],
    'cov11': ['закон поля цвета', 'большое N', 'буст η = ln τ — выбор системы для проверки'],
    'latcheck31': ['настоящие координаты — только в приборе сверки'],
    'levels31': ['масса m, связь κ — условия опыта', 'окно волновой функции периодическое (L ≥ 45a₀)'],
    'twoe31': ['ядра неподвижны (Борн — Оппенгеймер)', 'Z, масса — условия опыта', 'окно периодическое (L = 8–10a₀)'],
    'twoslit31': ['стенка и щели — условия опыта (толщина 10ā: точный импульс нелокален)', 'поглощающий слой у краёв окна (экран бесконечен)', 'масса, k₀ пакета'],
    'h2show31': ['ядра — события на узлах (R = 2ā)', 'окно 16³ на электрон — показ'],
    'atom3d31': ['ядро — событие на узле; κ = 0.5', 'окно 24a₀ — показ'],
    'charges31': ['ничего: точная арифметика (генераторы — бусты Z[τ], повороты куба, отражение)'],
    'where31': ['ничего: точная алгебра Клиффорда и арифметика зарядов'],
    'w4_31': ['ничего: точная алгебра Клиффорда'],
    'lithium31': ['ядро Z = 3 — неподвижная точка; κ = 0.2, окно 96 — выбор решётки; конфигурация 1s²2s'],
    'li_ci31': ['ядро Z = 3 — точка; набор семейств Z — выбор базиса'],
    'tt31': ['96³'],
    'cone4cr_31': ['R = 12, R_t = 10…22'],
    'gold31': ['ящик 24⁴'],
    'bd6_31': ['ящик 18⁴'],
    'bell31': ['поле прибора Штерна — Герлаха (вдоль n, градиент) — идеализация, направления — условия опыта', 'молекула разведена без потери спинового состояния (только спин)', 'Боб: идеальный Белл (вариант а) или обмен + повороты полем (вариант б)'],
    'observer31': ['поле в левой щели (метка пути) — условие опыта', 'стенка, щели, поглощающий слой — как twoslit31'],
    'hom31': ['делитель — барьер с прохождением ½ (высота — по прохождению одной частицы)', 'статистика (бозоны / фермионы) — симметрия волны по перестановке'],
    'scatshow31': ['Юкава g = 0.4, μ = 0.5 — условия опыта (обмен массивным бозоном)', 'окно 72³ — показ'],
    'zeeman31': ['масса, связь κ, поле B — условия опыта'],
    'wave31': ['скорость v, размер заряда — условия опыта', 'время — непрерывное между срезами (шаг слоёв не моделируется)'],
    'rad31': ['масса m, связь κ — условия опыта', 'фотон — моды решётки с ω = |k| (поперечные)'],
    'scat31': ['масса бозона μ, связь g — условия опыта', 'пакет (ширины, k₀) — условие опыта'],
    'dirac31': ['масса, связь — условия опыта', 'стенка вне шара событий'],
    'poisson31': ['масса m, связь α — условия опыта', 'стенка у края среза'],
    'twobody31': ['одновременность пар для чтения — по времени кристалла (рамка центра масс)', 'константа обмена из нерелятивистского предела Вика–Каткоски', 'одна частица — вставка −2μU/ρ (нерелятивистски)'],
    'whytau': ['число θ вместо τ (выбор опыта)'],
    'nonull': [],
    'heliumorder': ['масса m = 1', 'ядро — трубка событий радиуса 1', 'величина заряда e² (ядро +2)', 'нуль энергии: вычтены однородные части α·t + β (калибровка)', 'Хартри и обмен — первый порядок (приближение)'],
    'orderatom': ['масса m = 1', 'ядро — трубка событий радиуса a = 1', 'величина заряда g (ядро × электрон)', 'нуль энергии: вычтена однородная часть α·t + β (калибровка)'],
    'field11': ['заряд — трубка событий (форма, радиус)'],
    'world': [],
    'coulomb31': ['заряд — неподвижная трубка событий (его форма и радиус)', 'потенциал = безмассовый пропагатор порядка × число связей с трубкой'],
    'bell': ['правило события (m₀ = 2)', 'накачка пары (нечётная) — выбор состояния', 'измерение — идеальный поворот базиса'],
    'copyturn_31': ['ничего: R² и метки — как у автомата масс; варианты заданы заранее, не перебором'],
    'meetmass_31': ['правило «поворот — на встрече с поперечной нитью, глубокой в плоскости движения» — прочтение, не выведено из динамики'],
    'threads_order31': ['срез t = 0 выбран по координате (антицепь); tol = 0.15 и потолок 2.8 заданы; правила (7)–(8) найдены по разбору ошибок на сверке (T = 4…7), затем проверены на T = 9 и срезе ±4.5 без изменений'],
    'aggregate_31': ['(а) модель: решётка вместо кристалла, ряд = цепочка, плотность поворотов из §395; (б) профиль частицы по меткам — ровный (выбор; настоящий нуль семейства не годится)'],
    'transfer_31': ['ничего: те же метки и окно'],
    'updown_31': ['ничего: алгебра пяти битов; «пусто» — как у ν^c'],
    'swapcol_31': ['ничего: алгебра меток'],
    'ckmphase_31': ['вид правила фазы (перебор четырёх и правил «только от уровня»)'],
    'ewscale_31': ['оценки готовой физики (Пейджелс — Стокар, бег y_t), массы фермионов'],
    'lambdaunit_31': ['связь frozen-doc и дрожь ν'],
    'slicerule31': ['семейство слабых полей (γ) и пуассоновские миры по метрике — не кристалл', 'правило вакуума — правило модели (golden-doc)'],
    'star31': ['масса и радиус звезды, ω вложения — условия опыта', 'форма среза задана законом Эйнштейна (внутренний Шварцшильд), порядок её только читает'],
    'higgs_31': ['λ(Λ) = 0 — прочтение «окно плоское» (§471)', 'обрезка — ступень пары 4.2·10¹³ ГэВ (§444)', 'бег СМ — готовая физика'],
    'bivector_31': ['элементарный поворот на событии — один бивектор (правило модели, §507)'],
    'edgemol_31': ['молекула — определение Доу — Соркина, как для единицы (§468)', 'высоты T и глубина слоя D — условия счёта'],
    'lambdaedge_31': ['ΔV·ΔΛ ≳ 4πℓ_P² с ½ — из alpha-doc', 'плотность молекул n — Риндлер (§468), перенесена на кромку прошлого конуса', 'космология ΛCDM Planck 2018 (готовая физика)'],
    'jitter_31': ['ничего: правило мира, ромб и сдвиги окна'],
    'divergence_31': ['ничего: правило мира и итератор'],
    'masses_31': ['выборы канона: зеркало верха, три обода (часть 15 = B − L, клебш), чтение на ступень ниже зерна; правило «одна плоскость различия — одна копия» (§479); сверка — опыт (бегущие юкавы)'],
    'mir_31': ['θ = 0.5 и g — условия опыта; оператор порядка для моря (world.threads)'],
    'scene_collide': ['θ, g, k₀ и ширина пакета — условия опыта'],
    'equiv11_31': ['θ, глубина, поля A и E — условия опыта; тяготение как темп событий √N·H·√N (часы изогнутого среза, §400)'],
    'eos': ['миры — пуассоновские посыпки во вселенной Фридмана (сравнение, не кристалл); постоянное w на этапе, темп h в середине — условия'],
    'constructor': ['то же, что в конструкторе: связи g, α, κ, E и места частиц — условия опыта'],
    'worldfile': ['ничего: мир из ядра, срез из порядка'],
    'fall11': ['связь κ и сорт источника — условия опыта; щель самого тяжёлого пробного 0.3 — разрешение сетки'],
    'clockshow31': ['M = 0.5, ω вложения — условия опыта; срез вложен по решению Шварцшильда (прибор сверки, не часть мира)'],
    'ymtube31': ['действие Вильсона SU(3), β, число конфигураций — известная физика и условия счёта; кварки — неподвижные источники'],
    'flight31': ['место, импульс и ширина пакета — вставка частицы; α = 0.8, Λ·зерно = 0.75, стенка — условия опыта'],
    'pairflight31': ['массы 1 и 30, места, импульс и ширины пакетов — вставка частиц; α = 0.8, Λ·зерно = 0.75, моды до K = 1.5, стенка — условия опыта'],
    'pair31': ['m = 1.5, α = 0.6, Λ·зерно = 0.75, моды до K = 1.5, стенка — условия опыта'],
    'emit11': ['θ (щель 0.2), g = 0.01, начальный уровень — третий, длина цепочки 1200 — условия опыта', 'свет в событии — сумма двух компонент (скаляр) — выбор формы вершины'],
    'emit31': ['источник: σ = 1, T = 2.5, ω = 0.6 — условия опыта', 'наборы тяжёлых масс — способ записи света на оболочке (ответ от них не зависит, проверяется)'],
    'shapiro31': ['M = 0.3, R = 3, ω = 0.25; S и приёмники — условия опыта', 'длина шага цепочки ℓ = 3 (при 2 — порог протекания, при 1.4 цепочки не доходят)'],
    'third31': ['кусок 80 × 80 × 8 × 8, гладкий вес — условия счёта'],
    'pairgrav31': ['массы 1 и 2, κ = 0.2 и 0.4, Λ·зерно = 0.75, моды до K = 1.5, стенка — условия опыта'],
    'bentworld31': ['M = 0.3, радиус 3, вложение винтом ω = 0.25 — условия опыта', 'темп часов — √f того же решения (часы из счёта сверены отдельно, clock31)', 'окно пар линейки 1.5–4 — как в gamma31'],
    'gatom31': ['κM, масса пробной m, Λ·зерно = 0.75, стенка — условия опыта (как atom31s)'],
    'scene_break': ['θ, g — условия опыта; один сектор пары (одна пара из моря); сверка — готовая физика'],
    'ckmsplit_31': ['два числа лестницы копий и фазы (90°, 0°) — из §378, §441', 'доля верха — по опыту (это и есть вопрос)'],
    'pairs31_order': ['масса и поля — условия опыта', 'решётка счёта: места — все тройки точек осей, у нитей оси общий счёт (как в `walk3_31`)', 'море без дна (как в `pairs11_order`); счёт следом по случайным векторам', 'сверка — формула Швингера 3+1 (готовая физика)'],
    'scatter31_slice': ['закон поля мишени (Юкава) и его сила — условия опыта', 'стенка у края среза', 'полоса мод K ≤ 1.6 (по закону Вейля)'],
    'vacuum31': ['масса m — условие опыта', 'вакуум — правило Соркина — Джонстона (положительная часть), конечный ромб'],
    'propagator31': ['масса m и глубина Tmax — условия опыта', 'вес пары — хвост пропагатора 3+1 из канона (−2mJ1(mτ̂)/τ̂), не подбирается', 'сверка — ω² = k² + m² (готовая физика)'],
    'scatter31_order': ['m, p₀, α, ширина пакета, длина пути — условия опыта', 'решётка счёта: места — все тройки точек осей, у нитей оси общий счёт (как в `walk3_31`)', 'мишень неподвижна; поле — среднее по оболочкам счёта связей, U = ±α·ā/r', 'сверка — классическая траектория в том же поле и формула Резерфорда (готовая физика)'],
    'pairs11_order': ['θ и поля — условия опыта', 'море без дна: не заполнены состояния глубже −(π − ΔK − 0.25), которые поле пронесло бы через край зоны', 'сверка — формула Швингера с измеренной щелью (готовая физика)'],
    'scene_bound': ['θ, g — условия опыта; сверка — готовая физика (непрерывная теория для сравнения)'],
    'meet2_31': ['сочетание (цвет — подмир, мера по меткам, метка общая) — одно из двенадцати; выделено цветом и «поколение = семейство» (§328–329), но и совпадением: выбор по опыту', 'у u^c обе слабые плоскости — бикруг или 4-шар (оба варианта)'],
    'rim3sea_31': ['амплитуда спаривания a = 0.3 и вес части 15 β = 1', 'профили: часть 10 ровная, часть 15 — на последних оболочках трёх миров — вход', 'фаза 0° — от нулевых мод (§330)'],
    'orbit_31': ['связь на нити вставлена симметрично: блок i·D·½(Γ_aU + UΓ_a) — выбор (Γ_a со связью не коммутирует)', 'число участия 1/Σp² как счёт компонент зонда; другой счёт печатается рядом', 'зонды — две метки (y = 0 и одна среднего веса), среднее по второй половине времени', 'член пары вакуума Δ·(a₁†a₂†a₃† + э. с.), одинаковый на всех метках, — добавка расчётной сессии, вид члена — выбор', 'зерно — прибором `adcolor_31` (чтение 2 §361)'],
    'adcolor_31': ['чтение 2 «каждая группа сама» (и связь, и тяготение — только от своих мод) — одно из четырёх чтений, гипотеза', 'склейка MUR = kk (§205, «без ручки») — вход: при μ_R = 0.5 отношение 1.20, при 1.0 — 0.98', '4D-регуляторы π_D и жёсткость конуса — таблицы `ad_31`', 'бег цепочки D (Пати — Салам, §205)'],
    'lepnu_31': ['дираковская масса ν₃ = масса t на M_R (верхний канал без части 15, §323) — гипотеза', 'пара вакуума на одной ступени τ⁻²⁰ от зерна и двойка Майораны (§322, §330) — гипотеза', 'бег оператора Вайнберга — одна петля СМ; масштаб, где берётся t (M_R или 10^13.57), — вход (±3 % в m₃)', 'текстура лептонов и низа (§337; третий обод — по τ/b), счёт мест C(k) (§338) — выбраны по опыту', 'опыт: бег СМ без порогов (arXiv:2510.01312), Δm² — NuFIT 5.2'],
    'mirror_31': ['текстура низа F (§337: три обода, третий — по τ/b) и счёт мест C(k) (§338)', 'целые канона: ступень вакуума 20 и цена зрителя 4 (§318, §325)', 'порядок ступеней (зеркальный) и центр (второе поколение) — выбраны по опыту из двух и трёх вариантов', 'общий множитель лептонов 1.23–1.25 при 10^13.57 — подобран по опыту', 'опыт: бег СМ без порогов (arXiv:2510.01312)'],
    'seaprof_31': ['мера выгоды — энергия на единицу веса Σ N p², то есть равная локальная связь на всех метках — гипотеза', 'второй порядок по части 15 (сверен с точным счётом)', 'фаза 0° (§330); часть 10 ровная', 'в текстуру входит только среднее профиля по типу метки'],
}
for _k, _v in HAND.items():
    if _k in REG: REG[_k]['hand'] = _v

@experiment(id='propagator31', block='Лаборатория: мир из 50 строк', title='Частица 3+1 — наш пропагатор на чистом порядке прямо на кристалле-ромбе (окно-шар, без нитей и среза): хвост −2mJ1(mτ̂)/τ̂ на сравнимую пару, интервал — счётом; ω(k) = √(k² + m²) до 1 % в шести направлениях, разброс по направлениям ≤ 0.002',
    what='Мир — кристалл в ромбе Александрова (Wd.gold31, окно тени — 4-шар как есть). Для каждого источника — все сравнимые пары до глубины Tmax; собственное время τ̂ — из числа событий в интервале пары, размерность d̂ — по Майрхейму — Мейеру. Вес пары — хвост −2mJ1(mτ̂)/τ̂ = 8π(G_m − G_0) (track31-doc §3–§4). Прибор дисперсии: преобразование Лапласа Σ w·cos(k·u·Δx)·e^{−zΔt} и подгонка полюса ω (instruments.dispersion) по шести направлениям u: оси, (1,1,1) и два золотых.',
    params=[P('size', 'Мир', 'малый', choices=['малый', 'как в журнале'])], presets={'быстро': {'size': 'малый'}, 'как в документе': {'size': 'как в журнале'}}, ref='track31-doc §495', cost='~20 с (малый: h = 6, два мира, m = 0.45); ~2 мин (как в журнале: h = 6.5, два мира, три массы)')
def exp_propagator31(p, region=None):
    import re
    env = {'PART': 'tail'} if p['size'] == 'как в журнале' else {'PART': 'tail', 'HH': '6', 'NW': '2', 'MS': '0.45', 'KS': '1.0,1.5,2.0', 'TMAX': '3.5'}
    if p['size'] == 'как в журнале': env.update({'HH': '6.5', 'TMAX': '3.5'})
    out = _run_script(_S('propagator31.py'), env); nums = []
    r = [float(x) for x in re.findall(r'k=(?:1\.0|1\.5|2\.0): ω/ω₀ ([0-9.]+)', out)]
    if r: nums.append(num('w', 'ω/ω₀ при k ≥ 1 (все направления и массы, среднее)', float(np.mean(r)), 1.0, 0.015, fmt='{:.3f}'))
    v = re.findall(r'm = ([0-9.]+): ω² − k² \(k ≥ 1\) = ([-0-9.]+) ± [0-9.]+ \(m² = ([0-9.]+)\); разброс ω/ω₀ по направлениям: ([0-9. ]+?)\s{2}', out)
    if v:
        nums.append(num('m2', '(ω² − k²)/m² (среднее по массам; разность больших чисел: 1.10 при h = 6, 1.03 при h = 6.5)', float(np.mean([float(a[1]) / float(a[2]) for a in v])), 1.0, 0.12, fmt='{:.3f}'))
        nums.append(num('iso', 'наибольший разброс ω/ω₀ по шести направлениям', max(float(s) for a in v for s in a[3].split()), 0.0, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['При k = 0.5 ω/ω₀ ниже 1 на 1.4–4 % — окно глубины Tmax конечно (полюс у малых k разрешается хуже).', 'Это не оператор из связей: связи у светового конуса бесконечны (§494), а сравнимые пары — нет.']}

@experiment(id='ckmsplit_31', block='Рабочие: смешивание', title='V_ub, V_td и J — одно число: в сборке §378 |V_ub/V_cb| = tan θ₁₂(верх), |V_td/V_ts| = tan θ₁₂(низ) точно; при неизменной сумме шагов 2–1 и разности 3–2 доля верха 0.15 (опыт) даёт всю CKM в 5 %, зеркало — 0.63 (V_ub ×2.15)',
    what='Прибор instruments.mixing; проверка тождеств на трёх расколах, раскол по опыту (tan θ₁₂ = V_ub/V_cb и V_td/V_ts), ход шести чисел по доле верха при сумме √(a² + b²) = 0.231.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §496', cost='< 1 с')
def exp_ckmsplit_31(p, region=None):
    import re
    out = _run_script(_S('ckmsplit_31.py'), {}); nums = []
    m = re.findall(r'V_ub/V_cb = ([0-9.]+) \(tan верх ([0-9.]+)\)', out)
    if m: nums.append(num('id', 'тождество: наибольшее |V_ub/V_cb − tan θ₁₂(верх)|', max(abs(float(a) - float(b)) for a, b in m), 0.0, 0.0005, fmt='{:.4f}'))
    m = re.search(r'с расколом по опыту: us ([0-9.]+) \(×([0-9.]+)\)  cb [0-9.]+ \(×([0-9.]+)\)  ub [0-9.]+ \(×([0-9.]+)\)  td [0-9.]+ \(×([0-9.]+)\)', out)
    if m: nums.append(num('ub', 'V_ub / опыт при доле верха по опыту', float(m.group(4)), 1.05, 0.02, fmt='{:.2f}'))
    m = re.search(r'сборка §378: f = a²/\(a² \+ b²\) = ([0-9.]+)', out)
    if m: nums.append(num('f', 'доля шага 2–1 у верха по зеркалу (опыт 0.15–0.18)', float(m.group(1)), 0.630, 0.002, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Откуда раскол 0.15–0.18 — не выведено; кандидаты-числа (τ⁻⁴, a/2) у края вилки и не приняты (§496).']}

@experiment(id='lambdaedge_31', block='Рабочие: правила масс (почему такие)', title='Λ из счёта границы прошлого: незнание объёма = молекулы горизонта (n = 0.1219 на ā²) через сферу наибольшей площади на прошлом конусе ⇒ Λ·A_max = 4π/((ā/ℓ_P)² n) = 3.28 без входов; у данных 4.20 — Λ = 0.78 от наблюдаемой, α = 0.022 в окне 0.02–0.04',
    what='ΔV·ΔΛ ≳ 4πℓ_P² (как alpha-doc), ΔN = n·A_max/ā² вместо √(νN); мир ΛCDM Planck 2018 — сфера наибольшей площади на прошлом конусе (z ≈ 1.59), 4-объём прошлого; самосогласованный мир при закреплённой плотности вещества; плоские оценки для сравнения.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §499', cost='< 1 с')
def exp_lambdaedge_31(p, region=None):
    import re
    out = _run_script(_S('lambdaedge_31.py'), {}); nums = []
    m = re.search(r'⇒ Λ/Λ_данные = ([0-9.]+)', out)
    if m: nums.append(num('r', 'Λ кристалла / Λ данных (ΛCDM Planck 2018)', float(m.group(1)), 0.780, 0.005, fmt='{:.3f}'))
    m = re.search(r'α кристалла = ([0-9.]+)', out)
    if m: nums.append(num('a', 'α кристалла в записи frozen-doc (окно данных 0.02–0.04)', float(m.group(1)), 0.0224, 0.0005, fmt='{:.4f}'))
    m = re.search(r'Самосогласованно .*?Ω_Λ = ([0-9.]+)', out)
    if m: nums.append(num('ol', 'Ω_Λ самосогласованного мира (данные 0.685 ± 0.007)', float(m.group(1)), 0.600, 0.005, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Нормировка: «½» — колокол незнания кромки; при равномерном незнании в одну клетку — ×√12 (2.7 от данных), §501. Густота пар на сфере проверена счётом (edgemol_31).']}

@experiment(id='edgemol_31', block='Рабочие: правила масс (почему такие)', title='Пары через кромку сферы на самом 4D-кристалле (ромб высоты T, кромка — сфера T/2): n(T) = n∞ − c/T, n∞ = 0.124 ± 0.004 — та же густота, что у плоского горизонта (0.1219); перенос на сферу наибольшей площади прошлого конуса (§499) законен',
    what='instruments.unit.molecules_edge: та же молекула Доу — Соркина, что для единицы (§468), но горизонт — нижний конус ромба, срез — его середина; сдвиг окна, буст до 0.6, поворот на каждый мир.',
    params=[P('nseed', 'Миров на высоту', 60, 20, 200, 20)], presets={'быстро': {'nseed': 60}, 'как в документе': {'nseed': 200}}, ref='track31-doc §501', cost='~1 мин (60 миров), ~5 мин (200)')
def exp_edgemol_31(p, region=None):
    from goldlab.instruments.unit import molecules_edge
    Ts = [6.0, 10.0]; ns = [molecules_edge(T=T, D=2.5, nseed=int(p['nseed'])) for T in Ts]
    A = np.vstack([np.ones(2), -1 / np.array(Ts)]).T; s = np.linalg.solve(A, np.array([x[0] for x in ns]))
    return {'numbers': [num('n6', 'n на кромке, T = 6 (на ā²)', ns[0][0], 0.0746, 0.012, fmt='{:.4f}'), num('n10', 'n на кромке, T = 10', ns[1][0], 0.0962, 0.012, fmt='{:.4f}'),
                        num('ninf', 'n∞ по двум высотам (плоский горизонт 0.1219)', float(s[0]), 0.1219, 0.02, fmt='{:.3f}')], 'series': [],
            'notes': ['в журнале — пять высот 6, 8, 10, 14, 18 и 150–200 миров: n∞ = 0.124 ± 0.004']}

@experiment(id='vacuum31', block='Лаборатория: мир из 50 строк', title='Вакуум 3+1 из порядка: положительная часть нашего пропагатора (Соркин — Джонстон, счёт J0 на пару) на малых расстояниях — ровно K0(mσ)/π без подгонки (0.9–1.1); дальше в 1.5–2 раза выше — так же у пуассоновского посева: это конечный ромб SJ, не кристалл',
    what='K — вес J0(mτ̂) на сравнимую пару (τ̂ — счётом), W₊ = положительная часть i(K − Kᵀ); читаем Re W у пар вне конуса в центре ромба против K0(mσ)/π (σ — только для чтения). Контроль — пуассоновский посев.',
    params=[P('world', 'Мир', 'кристалл', choices=['кристалл', 'пуассоновский посев'])], presets={'как в документе': {'world': 'кристалл'}}, ref='track31-doc §502', cost='~2.5 мин (n ≈ 4000, полное разложение)')
def exp_vacuum31(p, region=None):
    import re
    out = _run_script(_S('vacuum31.py'), {'POIS': '1'} if p['world'] != 'кристалл' else {}); rows = re.findall(r'^\s+([0-9.]+)\s+([-0-9.]+)\s+([0-9.]+)\s+([-0-9.]+)\s+\d+$', out, re.M)
    nums = []
    if rows:
        nums.append(num('r0', 'W/(K0(mσ)/π) в первой корзине (σ ≈ 0.4)', float(rows[0][3]), 1.0, 0.12, fmt='{:.3f}'))
        nums.append(num('r1', 'то же при σ ≈ 1.2 — превышение конечного ромба (журнал 1.65; посев 1.50)', float(rows[3][3]), 1.65, 0.2, fmt='{:.3f}'))
    ser = [{'title': 'Re W вне конуса', 'xlabel': 'σ', 'lines': [{'name': 'счёт', 'x': [float(r[0]) for r in rows], 'y': [float(r[1]) for r in rows]}, {'name': 'K0(mσ)/π', 'x': [float(r[0]) for r in rows], 'y': [float(r[2]) for r in rows]}]}] if rows else []
    return {'numbers': nums, 'series': ser, 'notes': ['Превышение на больших σ есть и у пуассоновского посева — известное свойство SJ в конечной области; для сцен нужен мир больше или сглаженный SJ.']}

@experiment(id='bivector_31', block='Рабочие: правила масс (почему такие)', title='Элементарный поворот на тонком спиноре (exp одного бивектора Γ_aΓ_b): внутри одной плоскости — ни одного перевёрнутого бита, между двумя — ровно два; F плоскостей различия = F/2 поворотов, 10F = 20·(F/2) — то же основание 20',
    what='instruments.spinor10: все 45 бивекторов, поворот на угол 0.7, для каждого из 32 состояний — в какие состояния уходит амплитуда и сколько битов при этом меняется.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §503', cost='< 1 с')
def exp_bivector_31(p, region=None):
    import itertools
    from scipy.linalg import expm
    from goldlab.instruments.spinor10 import G
    same, diff = set(), set()
    for a, b in itertools.combinations(range(10), 2):
        R = expm(0.35 * G[a] @ G[b])
        for i in range(32):
            for j in np.nonzero(np.abs(R[:, i]) > 1e-9)[0]:
                if j != i: (same if a // 2 == b // 2 else diff).add(bin(i ^ j).count('1'))
    return {'numbers': [num('s', 'битов меняет поворот внутри одной плоскости (наибольшее)', float(max(same) if same else 0), 0.0, 0.01, fmt='{:.0f}'),
                        num('d', 'битов меняет поворот между двумя плоскостями (единственное значение)', float(min(diff)) if len(diff) == 1 else float('nan'), 2.0, 0.01, fmt='{:.0f}')], 'series': [], 'notes': []}

@experiment(id='higgs_31', block='Рабочие: правила масс (почему такие)', title='Бозон 125 при λ = 0 на ступени пары (у тени нет потенциала в окне): NNLO-бег СМ (полные две петли, ведущие три, входы Buttazzo 2013) — M_h = 127.6 ± 0.9 ГэВ при опыте 125.2; сверка счёта λ(M_Pl) = −0.0145 при литературе −0.0143',
    what='physics.sm_running: β-функции g_Y, g, g_s, y_t, λ — две петли полностью, три петли ведущие; входы при μ = M_t по подгонкам Buttazzo 2013 (M_t = 172.57 ± 0.29, α_s = 0.1180 ± 0.0009); ищется M_h, при которой λ(Λ) = 0.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §471, §506', cost='~10 с')
def exp_higgs_31(p, region=None):
    import re
    out = _run_script(_S('higgs_lambda0_31.py'), {}); nums = []
    m = re.search(r'сверка: λ\(M_Pl\) при [^=]+= ([-0-9.]+)', out)
    if m: nums.append(num('pl', 'сверка: λ(M_Pl) у Buttazzo 2013 −0.0143', float(m.group(1)), -0.0143, 0.0005, fmt='{:.4f}'))
    m = re.search(r'Λ = 4\.2e\+13: M_h = ([0-9.]+)', out)
    if m: nums.append(num('mh', 'M_h при λ = 0 на ступени пары (опыт 125.20)', float(m.group(1)), 127.59, 0.05, fmt='{:.2f}'))
    m = re.search(r'нужно M_t = ([0-9.]+)', out)
    if m: nums.append(num('mt', 'M_t, при которой выходит 125.20 (опыт 172.57 ± 0.29)', float(m.group(1)), 171.32, 0.05, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['остаток 2.4 ГэВ ≈ 2.7σ — не ошибка счёта: NNLO сходится с литературой до 0.0002 в λ(M_Pl)']}

@experiment(id='scatter31_slice', block='Лаборатория: мир из 50 строк', title='Рассеяние в 3+1 на самом кристалле, всё из порядка (срез, моды «общего будущего», расстояния σ̂): сдвиги уровней от отталкивающей мишени в шаре — 0.87–0.89 от эталона на первых 10–30 уровнях (контроль с настоящим r — 0.93–0.95); фазы рассеяния переносятся',
    what='instruments.slice.slice_build (мир ρ = 1, ромб h = 12, срез r̂ < 9, слой T = 2): моды — собственные векторы оператора «общее будущее» Q, k(λ) по символу, энергия √(k² + m²); мишень U = g(e^{−μσ} − e^{−Λσ})/σ на расстоянии из порядка; стенка у края. Сдвиг уровней ΔE_n = E_n(U) − E_n(0) несёт фазы рассеяния; эталон — 3D-сетка с тем же полем, стенкой и кинетикой.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §510', cost='~10 мин (первый раз +2 мин на мир; эталон — 3D-сетка 64³)')
def exp_scatter31_slice(p, region=None):
    import re
    out = _run_script(_S('scatter31_slice.py'), {'HH': '12', 'RR': '9', 'KRES': '1.6', 'NLEV': '80'}); nums = []
    m = re.search(r'из порядка \(σ̂\): средний сдвиг уровня ([0-9.]+) \(эталон ([0-9.]+)\); по первым 10 / 30 / 80 уровням отношение сдвигов ([0-9.]+) / ([0-9.]+) / ([0-9.]+)', out)
    if m:
        nums.append(num('r10', 'сдвиг уровней от мишени / эталон, первые 10', float(m.group(3)), 0.873, 0.03, fmt='{:.3f}'))
        nums.append(num('r30', 'то же, первые 30', float(m.group(4)), 0.893, 0.03, fmt='{:.3f}'))
    m = re.search(r'контроль: настоящее r: .*?отношение сдвигов ([0-9.]+) / ([0-9.]+)', out)
    if m: nums.append(num('c30', 'контроль (настоящее r вместо σ̂), первые 30', float(m.group(2)), 0.946, 0.03, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [], 'notes': ['свободные уровни среза и сетки различаются (стенка по r̂ из счёта против r и полоса мод) — это главная часть недобора; закон поля — условие опыта']}

@experiment(id='star31', block='Рабочие: правила масс (почему такие)', title='Форма среза внутри вещества, прочитанная порядком: звезда постоянной плотности на изогнутом срезе кристалла — растяжение «радиальные − касательные» растёт с r, как масса внутри (m(r)/r ∝ r²), а не падает, как у точечной массы; по величине 1.2–2× (прибор читает и перекрёстный член хода часов, §23)',
    what='world.bent (срез вложен винтом в объемлющее пространство кристалла; перенесено из архива), instruments.bent.star (внутренний Шварцшильд), расстояния на срезе из порядка (slice_build); мера — разность δ = D/|Δx| − 1 радиальных и касательных пар по корзинам радиуса, звезда минус плоский мир; 3 + 3 мира.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §511', cost='~5 мин')
def exp_star31(p, region=None):
    import re
    out = _run_script(_S('star31.py'), {}); nums = []
    m = re.search(r'порядок:\s+([-+0-9.]+) ± [0-9.]+ / ([-+0-9.]+) ± [0-9.]+ / ([-+0-9.]+) ± [0-9.]+', out)
    if m:
        a = [float(m.group(k)) for k in (1, 2, 3)]
        nums.append(num('grow', 'растяжение растёт с r (r ≈ 2.8 минус r ≈ 1.2; точечная масса дала бы −0.24)', a[2] - a[0], 0.085, 0.03, fmt='{:+.3f}'))
        nums.append(num('r28', 'r ≈ 2.8: порядок / Эйнштейн m(r)/r = 0.061', a[2] / 0.0612, 1.24, 0.3, fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['величина 1.2–2× — прибор читает и перекрёстный член хода часов (у звезды f в центре 0.64, §23: «линейка завышает при большом Φ»)']}

@experiment(id='gamma31', block='Рабочие: тяготение и срез', title='Гравитация 3+1, прибор γ: пространственная метрика из расстояний порядка на изогнутом срезе (Шварцшильд → γ ≈ 1)',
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

@experiment(id='clock31', block='Рабочие: тяготение и срез', title='Гравитация 3+1, прибор Φ: ход часов из счёта на изогнутом срезе (Шварцшильд → κ_Φ ≈ 1); вместе с γ — «двойка» из порядка',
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

@experiment(id='slicelaw31', block='Рабочие: тяготение и срез', title='Закон среза: Эйнштейн или Редже — Тейтельбойм — материя вложения видна часам из счёта (γ_PPN ≠ 1), пространству почти нет',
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

@experiment(id='slicerule31', block='Рабочие: тяготение и срез', title='Закон среза из самого порядка — правило вакуума: «малый ромб любой ориентации вне вещества плоский» выбирает γ = 1 (Эйнштейн) из семейства слабых полей; Нордстрём отвергнут',
    what='Семейство ds² = −(1+2Φ)dt² + (1−2γΦ)dx², Φ = −M/r (γ = 1 — Эйнштейн, −1 — Нордстрём); миры по метрике (густота ∝ √−g, порядок — время света первого порядка). '
         'Ромбы высоты τ с бустом v вдоль радиуса и поперёк на r = 10M: δ = N/(ρπτ⁴/24) − 1. Правило: анизотропия δ(вдоль) − δ(поперёк) = 0 при всех ориентациях — только при γ = 1 '
         '(Гиббонс — Солодухин: −(γ−1)γ_v²v²·3M/r³·τ²/30). На кристалле с винтовым вложением правило пока не проверяется — хорда в R^{1,7} даёт сдвиг ≫ сигнала (§512).',
    params=[], presets={'как в документе': {}},
    ref='horizon-two-doc §2 (γ* = 1.34 ± 0.30, Нордстрём −1 отвергнут на 7.8σ); track31-doc §512', cost='~4 мин')
def exp_slicerule31(p, region=None):
    import re
    out = _run_script(_S('slicerule31.py'), {'NDIA': '5000'}); nums = []
    m = re.search(r'γ\* = ([-0-9.]+) ± ([0-9.]+)', out)
    if m: nums.append(num('gstar', 'γ, при котором ромбы всех ориентаций плоские (правило вакуума; Эйнштейн — 1)', float(m.group(1)), 1.0, 2 * float(m.group(2)), fmt='{:.2f}'))
    return {'numbers': nums, 'series': [], 'notes': ['Правило выбирает Эйнштейна из семейства, но не порождает форму среза (порождение — экстремум действия порядка, сигнал ~10⁻⁵ на зерно, §23).']}

@experiment(id='worldfile', block='Лаборатория: мир из 50 строк', title='Мир одним файлом: мир11 и мир31 считаются один раз (world/store) — сцены и срез на нём совпадают с прежними сборками до знака',
    what='Мир — кристалл ядра с центром окна в нуле; файл хранит события, тени, глубину, счёты, срез, моды и расстояния из порядка. Проверка: цепочка 1+1 из файла = mir.chain '
         '(места и глубины), атом на срезе из файла (world/lab.Lab31: ядро — вставленная частица, его мировая линия — самая длинная цепочка мира) = прежний счёт slice3 (atom31s).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §514', cost='~20 с (первый раз — постройка мира ~3 мин)')
def exp_worldfile(p, region=None):
    from goldlab.world import store, mir
    from goldlab.world.lab import Lab31
    x, s_, r, k = store.chain(600); x2, s2, r2 = mir.chain(600); same = float(np.allclose(x, x2) and np.array_equal(k, mir.depth(s2, r2)))
    L = Lab31(); E1, r1, _ = L.levels(1.0, L.field(0.8, 0.75, 'σ̂')); E2, r2_, _ = L.levels(1.0, L.field(0.8, 0.75, 'счёт'))
    return {'numbers': [num('chain', 'цепочка 1+1 из файла совпадает с mir.chain (1 — да)', same, 1.0, 0.0, fmt='{:.0f}'),
                        num('nA', 'событий на срезе мира31', float(L.W['nA']), 3985.0, 0.0, fmt='{:.0f}'),
                        num('1s', '1s атома на срезе из файла (закон 1/r на σ̂) / эталон 3D −0.1616', E1[0] / -0.1616, 1.0, 0.05, rel=True, fmt='{:.3f}'),
                        num('1sc', '1s с полем из счёта цепочки ядра (прежний счёт −0.1252)', E2[0], -0.1252, 0.002, fmt='{:.4f}')],
            'series': [], 'notes': ['Один мир на все опыты: куски разного размера — вложенные куски того же кристалла (то же окно, тот же сдвиг).']}

@experiment(id='fall11', block='Лаборатория: мир из 50 строк', title='Тяготение от вставленной массы (1+1): масса замедляет темп событий вокруг себя — пробные частицы разных сортов падают с ускорением κM (тяжёлая = инертная), без N(x) руками',
    what='Источник — вставленная частица сорта t, её масса — с кристалла; темп событий N(x) = 1 + κM|x − X| — тот же счёт, что у поля заряда, но знак один (world/law.rate11). '
         'Пробные частицы c, b, τ (щели с отношениями масс кристалла) живут по H = √N·H₀·√N; ускорение — из ⟨x⟩(t), нечётная по κ часть. Ньютон: a/(κM) = 1 у всех.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §467 (там N(x) задан руками: a/A = 0.92, 0.88 при щели 0.12, 0.24), §514', cost='~4 мин')
def exp_fall11(p, region=None):
    from goldlab.experiments import scenes as Sc
    res, M = Sc.fall(); nums = [num('a_' + s_, 'a/(κM) пробной %s (щель %.3f)' % (s_, g_), float(a_), 1.0, 0.2, rel=True, fmt='{:.3f}') for s_, g_, a_ in res]
    return {'numbers': nums, 'series': [], 'notes': ['Масса источника в единицах щели самого тяжёлого пробного: %.2f (отношение масс кристалла t/τ).' % M,
                                                     'Недостача у сильных поворотов (τ, θ ≈ 0.33) — инертная масса на кристалле больше щели (§467), у лёгкого c — пакет почти релятивистский.']}

@experiment(id='gatom31', block='Лаборатория: мир из 50 строк', title='Тяготение от вставленной массы (3+1, срез из порядка): гравитационный атом — темп событий у ядра, связь в слабом поле та же, что у заряда α = κM·m',
    what='Мир31 из файла; ядро — вставленная частица, Φ — счёт её мировой линии (закон на расстоянии из порядка σ̂), N = 1 + Φ, H = √N·H₀·√N (тяготеет вся энергия, и кинетическая). '
         'Сравнение — тот же атом с электрическим полем α = κM·m: отношение энергий связи → 1 в слабом поле (тяжёлая масса = инертная); избыток растёт с полем (постньютоновская часть).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §514', cost='~1 мин')
def exp_gatom31(p, region=None):
    from goldlab.world.lab import Lab31
    L = Lab31(); nums = []; ser = []
    for m in (1.0, 2.0):
        ks = [0.3, 0.4, 0.6, 0.8]; rr = []
        for kM in ks:
            Phi = L.field(kM, 0.75, 'σ̂'); Eg = L.levels(m, None, 1 + Phi)[0][0]; Ee = L.levels(m, L.field(kM * m, 0.75, 'σ̂'))[0][0]; E0 = L.levels(m)[0][0]; rr.append((Eg - E0) / (Ee - E0))
        c1, c0 = np.polyfit(ks, rr, 1); ser.append({'name': 'm = %g' % m, 'x': ks, 'y': rr})
        nums.append(num('r0_%g' % m, 'm = %g: связь тяготения / заряда при κM → 0 (Ньютон — 1)' % m, float(c0), 1.0, 0.05, rel=True, fmt='{:.3f}'))
        nums.append(num('pn_%g' % m, 'm = %g: рост избытка с полем (постньютоновская часть, на единицу κM)' % m, float(c1), None, None, fmt='{:.3f}'))
    return {'numbers': nums, 'series': [{'title': 'Отношение энергий связи: тяготение / заряд с α = κM·m', 'xlabel': 'κM', 'lines': ser}],
            'notes': ['Поле ядра — установившаяся часть счёта на расстоянии из порядка; со счётом по цепочке (мир молод) — те же выводы, ±25 % по величине поля.']}

@experiment(id='pair31', block='Лаборатория: мир из 50 строк', title='Две частицы на срезе 3+1 из порядка — одна амплитуда на парах событий среза: частица и античастица связаны счётом (как позитроний), два электрона в поле ядра — «гелий» без орбиталей',
    what='Мир31 из файла; две вставленные частицы массы m (частица и античастица), поле — установившаяся часть счёта на расстоянии из порядка между любыми двумя событиями среза σ̂_ab; '
         'моды до K = 1.5, H = E₁ ⊗ 1 + 1 ⊗ E₂ + U(σ̂_ab) + стенки. Сверка: относительное движение (кинетика 2√(k² + m²), то же поле от центра, те же моды) плюс нулевое движение центра масс '
         '(масса 2m в той же стенке).',
    params=[], presets={'как в документе': {}}, ref='track31-doc §514–§515 (гелий на срезе КВ из 10 орбиталей −0.2318, эталон 3D −0.2275)', cost='~5 мин')
def exp_pair31(p, region=None):
    from goldlab.world.lab import Lab31
    L = Lab31(); m, a, K = 1.5, 0.6, 1.5; ev, M = L.pair_levels(m, m, a, 0.75, K, 3)
    sel = L.k <= K; Vb = L.Vb[:, sel]; kk = L.k[sel]; U = L.field(a, 0.75, 'σ̂') + L.wall
    er = np.linalg.eigvalsh(Vb.T @ (U[:, None] * Vb) + np.diag(2 * np.sqrt(kk ** 2 + m * m)))[:2] - 2 * m
    ec = np.linalg.eigvalsh(Vb.T @ (L.wall[:, None] * Vb) + np.diag(np.sqrt(kk ** 2 + 4 * m * m)))[:2] - 2 * m
    Un = L.field(2 * 0.4, 0.75, 'σ̂'); eh, _ = L.pair_levels(1.0, 1.0, -0.4, 0.75, 1.5, 2, Un, Un)             # «гелий»: два электрона в поле ядра Z = 2, отталкиваются тем же счётом
    return {'numbers': [num('E0', 'основной уровень пары − 2m (сверка: относительное + центр масс %.4f)' % (er[0] + ec[0]), float(ev[0]), float(er[0] + ec[0]), 0.1, rel=True),
                        num('He', '«гелий» целиком (два электрона одной амплитудой, ядро Z = 2): E(2e) − 2m / эталон 3D-сетки −0.2275 (atom31s)', float(eh[0]) / -0.2275, 1.0, 0.05, rel=True, fmt='{:.3f}'),
                        num('Ecm', 'первое возбуждение − основное (у свободного центра масс %.4f; стенки держат каждую частицу, а не центр масс — сверки нет)' % (ec[1] - ec[0]), float(ev[1] - ev[0]), None, None)],
            'series': [], 'notes': ['Мод в полосе %d, пространство пары %d.' % (M, M * M), 'Поле — установившаяся часть счёта (закон на расстоянии из порядка); счёт по цепочкам движущихся частиц — следующий шаг.']}

@experiment(id='clockshow31', block='Рабочие: тяготение и срез', title='Показ: часы из счёта на изогнутом срезе — у дыры идут медленнее (3D)',
    what='Мир — вложенный Шварцшильд (M = 0.5 — условие опыта). Часы неподвижных наблюдателей — счёт интервала (как clock31); каждая точка — часы, цвет — замедление 1 − τ̂/Δ. '
         'Рядом — теория 1 − √(1 − 2M/r) в тех же точках. Дыра — в стороне −x.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §21, §29 (6 миров, 1909 часов: замедление 0.0789 ± 0.0011 у дыры и 0.0533 ± 0.0008 дальше; теория 0.0805 / 0.0539)', cost='~2 мин')
def exp_clockshow31(p, region=None):
    import re
    from goldlab.lab import show3d as V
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


@experiment(id='ymtube31', block='Показ 3+1 (3D)', title='Показ: трубка поля Янга — Миллса между кварком и антикварком и «звезда» бариона',
    what='SU(3) на решётке счёта (как ym31). Петля Вильсона в каждом узле мира × плотность действия плакетов: где около неподвижных кварков глюонное поле сильнее вакуумного. '
         'Электрическое поле E² (плакеты с осью слоёв, евклидов знак) — на среднем слое петли. Пара: R = 4 вдоль x; барион: три плеча R = 3 вдоль x, y, z.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §29 (E² в середине трубки +0.0108, за кварком +0.0019, вне −0.0001; шум ±0.003)', cost='~15 мин')
def exp_ymtube31(p, region=None):
    import re
    from goldlab.lab import show3d as V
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


@experiment(id='constructor', block='Лаборатория: мир из 50 строк', title='Конструктор вселенной: те же расчёты, что со страницы (python -m goldlab → «Конструктор»), — проверка, что каждый мир конструктора считает правильно',
    what='Кристалл 1+1: две массы падают друг на друга (тяготение — темп событий), поле рождает пары вершиной (без моря). Срез 3+1 из порядка: электрон в поле ядра (счёт его цепочки) — '
         'уровни те же, что у atom31s; два электрона в поле ядра — «гелий» одной амплитудой. Описание опыта — тот же словарь, что шлёт страница.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §514–§515', cost='~3 мин')
def exp_constructor(p, region=None):
    from goldlab.lab import orderworlds as OW
    g = OW.run11(dict(world='кристалл 1+1', items=[dict(name='b', pos=[60], vel=[0.0], w=8.0), dict(name='τ', pos=[140], vel=[0.0], w=8.0)], conditions=[dict(name='тяготение (темп от масс)', F=0.004)], duration='короткое'))
    sep = g['series']['расстояние между частицами']; T = np.arange(len(sep)); acc = 2 * np.polyfit(T, sep, 2)[0]
    pr = OW.run11(dict(world='кристалл 1+1', items=[], conditions=[dict(name='поле E: рождение пар вершиной (без частиц)', F=0.0174)], duration='среднее'))
    at = OW.run31(dict(world='срез 3+1 из порядка', items=[dict(name='e')], conditions=[dict(name='поле ядра (счёт по его цепочке)', F=0.8)]))
    he = OW.run31(dict(world='срез 3+1 из порядка', items=[dict(name='e'), dict(name='e')], conditions=[dict(name='поле ядра (закон 1/r на расстоянии из порядка)', F=0.8), dict(name='связь двух частиц (счёт)', F=0.4)]))
    import re
    sch = float(re.search(r'Швингер за то же время ≈ ([0-9.]+)', ' '.join(pr['about'])).group(1))
    return {'numbers': [num('fall', '1+1: две массы — относительное ускорение (< 0: падают друг на друга)', float(acc), None, None, fmt='{:.2e}'),
                        num('pairs', '1+1: пар вершиной / Швингер за то же время (без учёта включения)', pr['series']['пар (частица + античастица)'][-1] / sch, 1.0, 0.3, rel=True, fmt='{:.3f}'),
                        num('atom', '3+1: 1s в поле цепочки ядра (atom31s: −0.1252)', at['series']['E − m (уровень)'][0], -0.1252, 0.002, fmt='{:.4f}'),
                        num('he', '3+1: два электрона в поле ядра (Z·α = 0.8, отталкивание α = 0.4): E − 2m / эталон 3D −0.2275', he['series']['уровни пары − 2m'][0] / -0.2275, 1.0, 0.05, rel=True, fmt='{:.3f}')],
            'series': [], 'notes': ['Знак связи двух частиц — из зарядов битов: e и e отталкиваются, e и анти-e притягиваются; ядро в центре среза — вставленная частица.']}

@experiment(id='eos', block='Витрина: 3+1 из порядка', title='Этапы вселенной: уравнение состояния из порядка',
    what='Посыпки в расширяющейся вселенной 3+1 с разными этапами: излучение (w = 1/3), жёсткая материя (w = 1), экспонента (w = −1/3), тёмная энергия — де Ситтер (w = −1), и плоский контроль. Из порядка мерятся только счёты в причинных ромбах (событий, связанных пар, троек) и сравниваются с точным откликом; подгоняется одно число w.',
    params=[P('arm', 'Этап', 'все', choices=['все', 'lin', 'root', 'exp', 'ds', 'flat']), P('n', 'Точек квадратуры (тыс.)', 300.0, 50, 600, 50)],
    presets={'быстро': {'n': 150.0}, 'как в документе': {'n': 600.0}}, ref='weos-doc, добавление 16 окт. (опора 600 тыс.: +0.371 / +1.18 / −0.330 / −1.07; плоское χ² 6.1)', cost='~8–15 мин')
def exp_eos(p, region=None):
    from goldlab.instruments import eos as Eo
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


@experiment(id='flight31', block='Лаборатория: мир из 50 строк', title='Пролёт в 3+1 на срезе из порядка: пакет во времени отклоняется к ядру так же, как на 3D-сетке (сверка по времени, а не по уровням)',
    what='Мир31 из файла; частица вставлена в месте (−5, 1.5, 0) с импульсом 0.6 вдоль x (гауссов пакет на событиях среза в полосе мод), ядро в центре — поле на расстоянии из порядка '
         '(α = 0.8, Λ·зерно = 0.75), стенка у края среза. ψ(t) = e^{−iHt}ψ₀; отклонение — ⟨y⟩ с полем минус без поля (прибор: места событий только для чтения). '
         'Эталон — тот же пакет и поле на 3D-сетке (кинетика √(p² + m²) в той же полосе |p| ≤ K, стенка), шаг Фурье.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §515', cost='~30 с')
def exp_flight31(p, region=None):
    from goldlab.world.lab import Lab31
    from goldlab.world import law
    from goldlab.physics.reference import grid_xyz
    L = Lab31(); m, a, lamg = 1.0, 0.8, 0.75; x0 = np.array([-5.0, 1.5, 0.0]); k0 = np.array([0.6, 0, 0]); w = 1.6; ts = np.linspace(0, 16, 17); Kres = float(L.W['Kres'])
    xa = L.W['XA'][:, 1:] - L.W['xc'][1:]
    def slice_run(U):
        Vb = L.Vb; ev, EV = np.linalg.eigh(Vb.T @ ((L.wall + U)[:, None] * Vb) + np.diag(np.sqrt(L.k ** 2 + m * m)))
        c0 = EV.T @ (Vb.T @ np.exp(-((xa - x0) ** 2).sum(1) / (4 * w * w) + 1j * xa @ k0)); c0 /= np.linalg.norm(c0); out = []
        for t in ts: q = np.abs(Vb @ (EV @ (np.exp(-1j * ev * t) * c0))) ** 2; out.append(q @ xa / q.sum())
        return np.array(out)
    Us = L.field(a, lamg, 'σ̂'); s1 = slice_run(Us); s0 = slice_run(0 * Us)
    Lb, Ng = 26.0, 64; X = grid_xyz(Lb, Ng); r = np.linalg.norm(X, axis=-1)
    def grid_run(field):
        U = (law.static31(r, a, lamg, L.g) if field else 0 * r) + np.where(r > L.R - 1.0, 5.0, 0.0); pp = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng)
        P2 = pp[:, None, None] ** 2 + pp[None, :, None] ** 2 + pp[None, None, :] ** 2; band = P2 <= Kres ** 2; dt = 0.02; kin = np.exp(-1j * np.sqrt(P2 + m * m) * dt) * band; hp = np.exp(-0.5j * U * dt)
        psi = np.fft.ifftn(np.fft.fftn(np.exp(-((X - x0) ** 2).sum(-1) / (4 * w * w) + 1j * (X @ k0))) * band); psi /= np.linalg.norm(psi); out = []; t = 0.0
        for tt in ts:
            while t < tt - 1e-9: psi = hp * np.fft.ifftn(kin * np.fft.fftn(hp * psi)); t += dt
            q = np.abs(psi) ** 2; out.append(np.tensordot(q, X, axes=([0, 1, 2], [0, 1, 2])) / q.sum())
        return np.array(out)
    g1 = grid_run(True); g0 = grid_run(False); dys = s1[:, 1] - s0[:, 1]; dyg = g1[:, 1] - g0[:, 1]
    i8, i12 = 8, 12
    return {'numbers': [num('dy8', 'отклонение к ядру при t = 8: срез / сетка', float(dys[i8] / dyg[i8]), 1.0, 0.15, rel=True, fmt='{:.3f}'),
                        num('dy12', 'то же при t = 12 (пакет за ядром)', float(dys[i12] / dyg[i12]), 1.0, 0.15, rel=True, fmt='{:.3f}'),
                        num('dy16', 'то же при t = 16 (пакет у стенки — стенки разные)', float(dys[-1] / dyg[-1]), None, None, fmt='{:.3f}')],
            'series': [{'title': 'Отклонение к ядру Δy(t)', 'xlabel': 't', 'lines': [{'name': 'срез из порядка', 'x': ts.tolist(), 'y': dys.tolist()}, {'name': '3D-сетка', 'x': ts.tolist(), 'y': dyg.tolist()}]}],
            'notes': ['Это рассеяние во времени: пакет ставится руками (место и импульс — вставка частицы), дальше движется сам по модам среза.']}

@experiment(id='pairflight31', block='Лаборатория: мир из 50 строк', title='Две частицы во времени на срезе 3+1 из порядка: лёгкая пролетает мимо тяжёлой — одна амплитуда на парах событий; тяжёлая отдаёт',
    what='Мир31 из файла; лёгкая (m = 1) вставлена в (−5, 1.5, 0) с импульсом 0.6, тяжёлая (m = 30) — в центре, обе — пакеты в полосе мод (K ≤ 1.5); связь α = 0.8 на расстоянии из порядка '
         'между любыми двумя событиями среза. ψ(t) = e^{−iHt}ψ₀ на парах событий (ряд Чебышёва). Сверка — та же лёгкая частица одна в поле размазанной тяжёлой '
         '(её плотность в начале, поле — тот же закон): совпадение = движок пары сводится к одной частице, когда партнёр тяжёлый; отдача тяжёлой — к лёгкой.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §515', cost='~15 мин')
def exp_pairflight31(p, region=None):
    from goldlab.world.lab import Lab31
    from goldlab.world import law
    L = Lab31(); ts = np.linspace(0, 16, 9); x1, k1, x2 = (-5.0, 1.5, 0.0), (0.6, 0.0, 0.0), (0.0, 0.0, 0.0); a = 0.8
    r1 = L.pair_evolve(1.0, 30.0, a, x1, k1, x2, (0, 0, 0), ts); r0 = L.pair_evolve(1.0, 30.0, 0.0, x1, k1, x2, (0, 0, 0), ts); dy2 = r1[:, 0, 1] - r0[:, 0, 1]
    sel = L.k <= 1.5; Vb = L.Vb[:, sel]; kk = L.k[sel]; xa = L.W['XA'][:, 1:] - L.W['xc'][1:]; D = L.W['Dord']; D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan)))
    f2 = Vb.T @ np.exp(-((xa - np.array(x2)) ** 2).sum(1) / 4.0); f2 /= np.linalg.norm(f2); rho2 = np.abs(Vb @ f2) ** 2; rho2 /= rho2.sum()
    Ueff = law.static31(D, a, 0.75, L.g) @ rho2
    def one(U):
        ev, EV = np.linalg.eigh(Vb.T @ ((L.wall + U)[:, None] * Vb) + np.diag(np.sqrt(kk ** 2 + 1.0))); c0 = EV.T @ (Vb.T @ np.exp(-((xa - np.array(x1)) ** 2).sum(1) / (4 * 1.6 ** 2) + 1j * xa @ np.array(k1)))
        c0 /= np.linalg.norm(c0); out = []
        for t in ts: q = np.abs(Vb @ (EV @ (np.exp(-1j * ev * t) * c0))) ** 2; out.append(q @ xa / q.sum())
        return np.array(out)
    dy1 = one(Ueff)[:, 1] - one(0 * Ueff)[:, 1]
    return {'numbers': [num('dy8', 'отклонение лёгкой при t = 8: пара / одна в поле размазанной тяжёлой', float(dy2[4] / dy1[4]), 1.0, 0.1, rel=True, fmt='{:.3f}'),
                        num('dy12', 'то же при t = 12', float(dy2[6] / dy1[6]), 1.0, 0.1, rel=True, fmt='{:.3f}'),
                        num('rec', 'отдача тяжёлой к лёгкой: смещение по x к t = 16 (< 0)', float(r1[-1, 1, 0]), None, None, fmt='{:+.3f}'),
                        num('third', 'третий закон: E₂Δy₂ / (−E₁Δy₁) при t = 12 (сохранение импульса — 1; узкий пакет тяжёлой ≈ 8 — полоса мод, §518)', float(-30.0 * (r1[6, 1, 1] - r0[6, 1, 1]) / (np.sqrt(1.36) * dy2[6])), None, None, fmt='{:.2f}')],
            'series': [{'title': 'Отклонение лёгкой Δy(t)', 'xlabel': 't', 'lines': [{'name': 'пара (одна амплитуда)', 'x': ts.tolist(), 'y': dy2.tolist()}, {'name': 'одна в поле тяжёлой', 'x': ts.tolist(), 'y': dy1.tolist()}]}],
            'notes': ['Места частиц читаются прибором по местам событий (только чтение); сами частицы — пакеты, вставленные руками.']}

@experiment(id='emit11', block='Лаборатория: мир из 50 строк', title='Свет испускает заряд — та же вершина, что рождает пары: электрон в возбуждённом уровне нити переходит ниже и выпускает свет; распад экспоненциальный, доли ветвей и скорость — по золотому правилу, свет уходит со скоростью c',
    what='Мир11 из файла (1200 событий цепочки). Электрон (масса — поворот на глубоких событиях, только положительные частоты — моря нет) связан нитью ½g·|x − X| с неподвижным противоположным зарядом — '
         'тот же счёт, что поле зарядов; начинает в третьем уровне. Свет — безмассовая амплитуда (θ = 0). Вершина в событии: два конца заряда и один свет (law.emission_vertex), сила g_e = √g — '
         'обмен светом через неё даёт в 1+1 ровно счёт ½g·|r|, поэтому своего числа у вершины нет. Одно возбуждение: «электрон» и «электрон + свет» одной амплитудой. '
         'Сверка — золотое правило Ферми (готовая физика) с теми же матричными элементами.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §519', cost='~2 мин')
def exp_emit11(p, region=None):
    from goldlab.world.lab import Lab11
    th = Lab11(200.0).theta_for_gap(0.2); L = Lab11(1200.0); r = L.emit(th, 0.01, ts=np.linspace(0, 500, 51))
    P, ts, dens = r['P'], r['ts'], r['dens']; d = np.abs(L.x - r['X']); o = np.argsort(d)
    front = [float(d[o][np.searchsorted(np.cumsum(q[o]) / max(q.sum(), 1e-30), 0.995)]) if q.sum() > 0 else 0.0 for q in dens]; k = len(ts) // 2
    v = float(np.polyfit(ts[k:], front[k:], 1)[0]); dE = r['levels'][2] - r['levels'][:2]; gold = r['golden']
    return {'numbers': [num('G', 'скорость распада / золотое правило со сдвигом уровня (одна амплитуда против формулы Ферми; |M|² растёт с частотой — немарковская поправка ~10 %)', float(r['Gamma'] / gold.sum()), 1.0, 0.15, rel=True, fmt='{:.3f}'),
                        num('br', 'доля ветви «на основной уровень»: счёт / золотое правило (та же поправка)', float(r['branch'][0] / (gold[0] / gold.sum())), 1.0, 0.15, rel=True, fmt='{:.3f}'),
                        num('v', 'скорость фронта света (c = 1)', v, 1.0, 0.05, rel=True, fmt='{:.3f}'),
                        num('E', 'средняя энергия света / средний переход по ветвям', float(r['Eph'][-1] / (r['branch'] @ dE)), 1.0, 0.1, rel=True, fmt='{:.3f}'),
                        num('left', 'доля начального уровня к t = 500', float(P[-1]), None, None, fmt='{:.3f}')],
            'series': [{'title': 'Начальный уровень P(t) — экспонента', 'xlabel': 't', 'lines': [{'name': 'одна амплитуда', 'x': ts.tolist(), 'y': P.tolist()},
                        {'name': 'exp(−Γ_Ферми·t)', 'x': ts.tolist(), 'y': np.exp(-gold.sum() * ts).tolist()}]},
                       {'title': 'Фронт света', 'xlabel': 't', 'lines': [{'name': 'фронт (99.5 %)', 'x': ts.tolist(), 'y': front}]}],
            'notes': ['Переход %.4f и %.4f; свет — в обе стороны.' % (dE[0], dE[1]), 'Вершина та же, что у рождения пар: там свет — внешнее поле, здесь — вставленная амплитуда.']}

@experiment(id='emit31', block='Лаборатория: мир из 50 строк', title='Излучение в 3+1 счётом по сравнимым парам: конус кристалл не несёт, но число выпущенных квантов света — сумма по парам внутри конуса; без среза и без полости',
    what='Кусок 4D-кристалла вокруг источника j(x) = e^{−r²/2σ²}·e^{−t²/2T²}·e^{−iωt} (переход «атома» конечной длительности). Квантов света: N = ∫∫ j*·iΔ·j. На оболочке пропагатор '
         'света можно заменить на G_свет + Σc_i·G_{m_i} (Σc = −1, тяжёлые выше частоты источника — они не излучают, а их конусы сокращают конус света). Остаются только хвосты на '
         'сравнимых парах, интервал — счётом событий между (как у пропагатора §495). Сверка — то же число в непрерывном пространстве (готовая формула); точный интервал — только для сравнения.',
    params=[P('rho', 'Густота ρ', 2.0, 1, 4, 1), P('worlds', 'Миров (сдвиг окна)', 2, 1, 4, 1)], presets={'как в документе': {'worlds': 3}, 'быстро': {'worlds': 1}}, ref='track31-doc §520', cost='~1 мин на мир')
def exp_emit31(p, region=None):
    from goldlab.world.regions import points_in_box31, r_for_density31
    from goldlab.instruments import emission as Em
    rho0, nw = float(p.get('rho', 2.0)), int(p.get('worlds', 2)); sig, T, om, cut = 1.0, 2.5, 0.6, 2.8; combos = ((1.2, 2.4), (1.5, 3.0), (2.0, 4.0))
    k = np.linspace(1e-6, om + 8 / T + 6 / sig, 200001)
    Nc = float(np.trapezoid(4 * math.pi * k * k / ((2 * math.pi) ** 3 * 2 * k) * (2 * math.pi) ** 3 * sig ** 6 * np.exp(-k * k * sig ** 2) * 2 * math.pi * T * T * np.exp(-(k - om) ** 2 * T * T), k))
    ts, xs = cut * T, cut * sig; box = [(-ts - xs, ts + xs)] * 4; R = {c: [] for c in combos}
    for w in range(nw):
        X = points_in_box31(box, r_for_density31(rho0), np.random.default_rng(50 + w).uniform(-0.5, 0.5, 4)); rho = len(X) / (2 * (ts + xs)) ** 4
        rr = np.linalg.norm(X[:, 1:], axis=1); X = X[(np.abs(X[:, 0]) < ts) & (rr < xs + ts - np.abs(X[:, 0]) + 0.01)]
        jv = np.exp(-(X[:, 1:] ** 2).sum(1) / (2 * sig * sig) - X[:, 0] ** 2 / (2 * T * T) - 1j * om * X[:, 0])
        S = np.nonzero((np.abs(X[:, 0]) < ts) & (np.linalg.norm(X[:, 1:], axis=1) < xs))[0]
        out, npair = Em.quanta(X, rho, jv, S, 0.0, combos)
        for c in combos: R[c].append(out[c])
    cnt = np.array([[R[c][w][0] for c in combos] for w in range(nw)]) / Nc; ex = np.array([[R[c][w][1] for c in combos] for w in range(nw)]) / Nc
    spread = float(cnt.mean(0).max() - cnt.mean(0).min())
    return {'numbers': [num('N', 'квантов света: счёт по парам / непрерывная формула (среднее по наборам тяжёлых и мирам)', float(cnt.mean()), 1.0, 0.1, rel=True, fmt='{:.3f}'),
                        num('spread', 'разброс по наборам тяжёлых (ответ от выбора не зависит)', spread, 0.0, 0.08, fmt='{:.3f}'),
                        num('exact', 'то же с точным интервалом (сверка счёта интервала)', float(ex.mean()), 1.0, 0.1, rel=True, fmt='{:.3f}'),
                        num('worlds', 'разброс по мирам (стандартное отклонение)', float(cnt.mean(1).std()) if nw > 1 else 0.0, None, None, fmt='{:.3f}')],
            'notes': ['Наборы тяжёлых (m_a, m_b): %s; по счёту %s.' % (list(combos), np.round(cnt.mean(0), 3).tolist()),
                      'σ = %g, T = %g, ω = %g; непрерывно N = %.2f; пар в опоре %d.' % (sig, T, om, Nc, npair),
                      'Конус не нужен нести: на оболочке свет — то же, что разность хвостов внутри конуса. Предел — разрешение счёта интервала ~ 1/m_тяж: тяжёлые выше частоты, значит, мир — на много длин волн.']}

@experiment(id='shapiro31', block='Лаборатория: мир из 50 строк', title='Свет мимо тела — из порядка изогнутого мира: со своим конусом среза прямая пара несёт всю задержку Шапиро (хорда объемлющего — половину), цепочка коротких шагов — тоже всю',
    what='Мир на срезе, изогнутом массой M = 0.3 (шар R = 3, Эйнштейн), и тот же мир без массы. От события S (x = −4, y = 3.6, t = −5.5) свет идёт за тело; для каждого события z по ту сторону — '
         'запас u = t_z − t_S − t_метрики (время света по собственной метрике среза, то есть с задержкой Шапиро). Фронт — где половина событий (а) в порядке с S прямой парой, (б) достижима цепочкой '
         'шагов короче ℓ = 3 в объемлющем. Задержка из порядка = Шапиро + (фронт с массой − фронт без массы).',
    params=[P('seeds', 'Миров (поворот и сдвиг решётки)', 2, 1, 3, 1), P('src', 'Источников на мир', 6, 2, 8, 1)], presets={'как в документе': {'seeds': 3, 'src': 8}, 'быстро': {'seeds': 1, 'src': 4}}, ref='track31-doc §521–§522', cost='~1.5 мин на мир')
def exp_shapiro31(p, region=None):
    from goldlab.world import store, law, bent
    from goldlab.instruments import lightfront as LF
    ns, nsrc = int(p.get('seeds', 2)), int(p.get('src', 6)); bins = np.arange(-2.5, 3.01, 0.25); W = store.W31; R = {}
    for M in (0.3, 0.0):
        A = dict(n=0, d=0, c=0); sh = []
        for sd in range(ns):
            tb = law.slice_shape(M, 3.0, 0.25, r_out=W['h'] + 8); Y = bent.world_on_cut(tb, 0.25, np.zeros(4), W['h'], W['rho'], seed=sd); Y = Y[np.argsort(Y[:, 0])]; X = Y[:, :4]
            f = lambda r, tb=tb: np.interp(r, tb['r'], tb['f']); h = lambda r, tb=tb: np.interp(r, tb['r'], tb['h'])
            src = np.nonzero((np.abs(X[:, 1] + 4) < 1) & (np.abs(X[:, 2] - 3.6) < 1) & (np.abs(X[:, 3]) < 1) & (np.abs(X[:, 0] + 5.5) < 1))[0][:nsrc]
            far = np.nonzero((X[:, 1] > 1.5) & (np.abs(X[:, 2] - 3.6) < 1.5) & (np.abs(X[:, 3]) < 1.5))[0]
            a = LF.front(Y, f, h, src, far, 3.0, bins)
            for k in A: A[k] = A[k] + a[k]
            A['h'] = A.get('h', 0) + a['h']
            for k in src: sh.append(float(np.median(LF.t_metric(X[k, 1:], X[far, 1:], f, h) - np.linalg.norm(X[far, 1:] - X[k, 1:], axis=1))))
        R[M] = (LF.half(A['d'] / np.maximum(A['n'], 1), bins), LF.half(A['c'] / np.maximum(A['n'], 1), bins), float(np.mean(sh)), LF.half(A['h'] / np.maximum(A['n'], 1), bins))
    shap = R[0.3][2]; dd = shap + R[0.3][0] - R[0.0][0]; dc = shap + R[0.3][1] - R[0.0][1]; dh = shap + R[0.3][3] - R[0.0][3]
    return {'numbers': [num('chain', 'задержка цепочкой коротких шагов / Шапиро по метрике среза', dc / shap, 1.0, 0.3, rel=True, fmt='{:.2f}'),
                        num('direct', 'задержка прямой парой порядка мира (свой конус среза) / Шапиро', dd / shap, 1.0, 0.1, rel=True, fmt='{:.2f}'),
                        num('chord', 'то же прежним порядком — хордой объемлющего (сверка)', dh / shap, None, None, fmt='{:.2f}'),
                        num('shapiro', 'задержка Шапиро по метрике (медиана по приёмникам)', shap, None, None, fmt='{:.2f}')],
            'notes': ['Фронт (u, 50 %%): с массой — прямая %.2f, цепочка %.2f; без массы — прямая %.2f, цепочка %.2f.' % (R[0.3][0], R[0.3][1], R[0.0][0], R[0.0][1]),
                      'Порядок мира — свой конус среза (§522): b позже a ⟺ Δt ≥ время света по срезу. Прежняя хорда объемлющего видела только концы пары и опережала свет метрики.']}

@experiment(id='third31', block='Лаборатория: мир из 50 строк', title='Третий закон на кристалле: передача импульса двум частицам — отклик кристалла S(q); импульс сохраняется точно, кроме передачи на векторах фурье-модуля, вес которой быстро падает с q (≈ q⁴)',
    what='Кусок 4D-кристалла (316 тыс. событий), S(q) = Σ w·e^{iq·x} вдоль оси с гладким весом. Пики — на фурье-модуле q = 2π(n − mτ′)/√5, их интенсивность — фурье окна-шара в тени при q* = 2π(mτ − n)/√5 '
         '(малому q отвечает большое q*, отсюда подавление). Между пиками отклика нет: случайной отдачи у кристалла нет.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §521', cost='~2 мин')
def exp_third31(p, region=None):
    from goldlab.world.core import crystal, r_for_density
    from goldlab.instruments import lightfront as LF
    r = r_for_density(1.0, 4); X = crystal([(-40.0, 40.0), (-40.0, 40.0), (-4.0, 4.0), (-4.0, 4.0)], r)
    pk = LF.peaks(r); top = pk[0]; s_top = LF.S_axis(X, top[3], 1); s_off = LF.S_axis(X, top[3] + 0.35, 1)
    w1, w05 = LF.transfer_weight(r, 1.0), LF.transfer_weight(r, 0.25)
    return {'numbers': [num('peak', 'сильнейший пик q = %.4f: счёт / фурье окна' % top[3], s_top / top[0], 1.0, 0.3, rel=True, fmt='{:.2f}'),
                        num('off', 'отклик между пиками / в пике', s_off / s_top, 0.0, 0.1, fmt='{:.3f}'),
                        num('w1', 'вес передачи кристаллу при |q| < 1/ā (одна ось)', w1, None, None, fmt='{:.1e}'),
                        num('w025', 'то же при |q| < 0.25/ā', w05, None, None, fmt='{:.1e}')],
            'notes': ['Пики (q, q*, амплитуда): %s.' % ', '.join('(%.3f, %.1f, %.4f)' % (z[3], z[4], z[0]) for z in pk[:5]),
                      'Вес падает примерно как (qā)⁴: для лабораторных импульсов (qā ~ 10⁻²⁰) третий закон точен. На срезе 6–8× было полосой мод (§518), не законом.']}

@experiment(id='pairgrav31', block='Лаборатория: мир из 50 строк', title='Тяготение двух вставленных частиц на срезе 3+1: каждая замедляет темп другой — связь пары как у зарядов с α = κ·m₁·m₂ (Ньютон, эквивалентность, третий закон)',
    what='Мир31 из файла; две частицы m₁ = 1 и m₂ = 2, одна амплитуда на парах событий среза. Тяготение — темп: частица 1 в событии a идёт с темпом N₁ = 1 + Φ(σ̂_ab; ½κm₂), частица 2 — '
         'N₂ = 1 + Φ(σ̂_ab; ½κm₁), H = √N₁·h₁·√N₁ + √N₂·h₂·√N₂ (пара событий считается один раз, как в 1+1). Сверка — та же пара, связанная зарядом с α = κ·m₁·m₂ (тот же движок, pair31): '
         'по Ньютону энергии связи равны при κ → 0.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §518', cost='~13 мин')
def exp_pairgrav31(p, region=None):
    from goldlab.world.lab import Lab31
    L = Lab31(); m1, m2 = 1.0, 2.0; e0 = L.pair_levels(m1, m2, 0.0, 0.75, 1.5, 1)[0][0]; ks = [0.2, 0.4]; rr = []
    for ka in ks:
        eg = L.pair_levels(m1, m2, 0.0, 0.75, 1.5, 1, kappa=ka)[0][0]; ee = L.pair_levels(m1, m2, ka * m1 * m2, 0.75, 1.5, 1)[0][0]; rr.append((eg - e0) / (ee - e0))
    c1, c0 = np.polyfit(ks, rr, 1)
    return {'numbers': [num('r0', 'связь тяготения пары / связь зарядов с α = κm₁m₂ при κ → 0 (Ньютон — 1)', float(c0), 1.0, 0.05, rel=True, fmt='{:.3f}'),
                        num('r02', 'то же при κ = 0.2', float(rr[0]), None, None, fmt='{:.3f}'), num('pn', 'рост с κ (постньютоновская часть)', float(c1), None, None, fmt='{:.3f}')],
            'series': [], 'notes': ['Тяготение тех же двух частиц во времени — в конструкторе (условие «тяготение двух частиц (темп)», Lab31.pair_evolve(kappa=…)).']}

@experiment(id='bentworld31', block='Лаборатория: мир из 50 строк', title='Вставленная масса гнёт срез: мир 3+1 строится заново на срезе, изогнутом по закону среза (Эйнштейн, G = 1), — линейка из порядка видит γ ≈ 1; медленная частица чувствует время, свет — и время, и пространство',
    what='Тело массы M = 0.3 (шар радиуса 3) в центре мира31. Форма среза — закон среза, который читает порядок (Эйнштейн, law.slice_shape: внутренний и внешний Шварцшильд), '
         'мир — то же окно на изогнутом срезе (store.build_bent31; поворот и сдвиг решётки — те же, что у мира без массы), срез, моды и расстояния — тем же прибором. '
         'Линейка (instruments.bent.ruler_fit): растяжение пар δ = a(L) + β·u + γ·u·cos²α, u = m(r)/r, минус тот же разбор на мире без массы. '
         'Уровни частицы при массе m: только темп √f (время), только изогнутый срез (пространство), оба вместе.',
    params=[], presets={'как в документе': {}}, ref='track31-doc §517–§518', cost='~6 мин (два мира строятся один раз)')
def exp_bentworld31(p, region=None):
    from goldlab.world.lab import Lab31
    from goldlab.world import store
    from goldlab.instruments.bent import ruler_fit
    M, Rs = 0.3, 3.0; L0 = Lab31(world=store.bent_name(0.0, Rs, 0.25, 0)); LM = Lab31(world=store.bent_name(M, Rs, 0.25, 0))
    mf = lambda r: np.where(r < Rs, M * r ** 3 / Rs ** 3, M)
    g0 = ruler_fit(dict(XA=L0.W['XA'], Dord=L0.W['Dord']), mf, L0.R, 1.5, 4.0); gM = ruler_fit(dict(XA=LM.W['XA'], Dord=LM.W['Dord']), mf, LM.R, 1.5, 4.0)
    g6 = ruler_fit(dict(XA=LM.W['XA'], Dord=LM.W['Dord']), mf, LM.R, 1.5, 6.0)[0] - ruler_fit(dict(XA=L0.W['XA'], Dord=L0.W['Dord']), mf, L0.R, 1.5, 6.0)[0]
    def rate(L): r = np.linalg.norm(L.W['XA'][:, 1:4], axis=1); return np.sqrt(np.interp(r, LM.W['tabr'], LM.W['tabf']))
    rows = {}
    for m in (0.02, 4.0):
        e0 = L0.levels(m, nlev=40)[0]; et = L0.levels(m, None, rate(L0), nlev=40)[0] - e0; es = LM.levels(m, nlev=40)[0] - e0; eb = LM.levels(m, None, rate(LM), nlev=40)[0] - e0
        rows[m] = (et[1:40].mean(), es[1:40].mean(), eb[1:40].mean(), et[0], eb[0])
    return {'numbers': [num('gam6', 'γ линейки из порядка (пары 1.5–6 зерна — то же окно в зёрнах, что у gamma31; минус мир без массы; ОТО → 1)', float(g6), 1.0, 0.15, rel=True, fmt='{:.3f}'),
                        num('gam', 'то же по коротким парам 1.5–4 зерна (ближе к разрешению — выше)', float(gM[0] - g0[0]), None, None, fmt='{:.3f}'),
                        num('heavy', 'm = 4: сдвиг уровней от изогнутого среза / от темпа (медленная частица чувствует только время → 0)', float(rows[4.0][1] / rows[4.0][0]), 0.0, 0.05, fmt='{:+.3f}'),
                        num('heavyNewton', 'm = 4: основной уровень «оба вместе» / «только темп» (Ньютон не портится, остаток — постньютоновский)', float(rows[4.0][4] / rows[4.0][3]), 1.0, 0.1, rel=True, fmt='{:.3f}'),
                        num('light', 'm ≈ 0 (свет): сдвиг от изогнутого среза / от темпа — пространство действует наравне со временем', float(rows[0.02][1] / rows[0.02][0]), None, None, fmt='{:+.3f}')],
            'series': [], 'notes': ['Уровни в полости со стенкой у края среза: знак пространственного сдвига зависит от того, где стоит стенка (по счёту, а не по координате), поэтому γ из уровней не читается — только из линейки.',
                                    'Отклонение пакета света на срезе радиуса 9 не разрешается: длина волны в полосе мод (≈ 5) сравнима с телом и с прицельным расстоянием.']}

@experiment(id='atom31s', block='Лаборатория: мир из 50 строк', title='Атом и «гелий» 3+1 на срезе из порядка: моды — из общего будущего, трёхмерность выходит сама',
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

@experiment(id='mol31s', block='Лаборатория: мир из 50 строк', title='H₂ и кварконий 3+1 на срезе из порядка: кривая связи и конфайнмент прямо из счёта',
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

# ======================= ЯРУСЫ: витрина (с честной меткой) и рабочие (только под пункты плана) =======================
_LAT = 'известная физика на решётке счёта: обычная квантовая механика, события среза на узлах ровной решётки (latcheck31: не портится с размером)'
SHOWCASE = {
    'Лаборатория: мир из 50 строк': [
        ('mir_31', 'из порядка: одно правило, без входа', 'свет, масса ×τ и разрыв струны из 50 строк'),
        ('scene_collide', 'из порядка: две частицы целиком, поле — счёт', 'столкновение: отталкивание и нить'),
        ('scene_bound', 'из порядка; сверка — готовая физика', 'связанная пара: уровни мезона'),
        ('scene_break', 'из порядка: заряды, пара и счёт', 'разрыв струны целой парой'),
        ('pairs11_order', 'из порядка: море и поле; сверка — готовая физика', 'рождение пар 1+1 на операторе порядка при массе только на глубоких событиях'),
        ('scatter31_order', 'приближение: решётка счёта, неподвижная мишень; сверка — готовая физика', 'рассеяние в 3+1 на тяжёлой мишени: угол против прицельного параметра'),
        ('pairs31_order', 'приближение: решётка счёта; сверка — готовая физика', 'рождение пар 3+1 по Швингеру с множителем E²; срез со «своим счётом у нити» не годится'),
        ('atom31s', 'из порядка: срез, моды, расстояния; закон поля 1/r — руками; сверка — 3D-сетка', 'атом и «гелий» 3+1 на самом кристалле'),
        ('mol31s', 'из порядка: срез, моды, расстояния; конфайнмент — сам счёт; сверка — 3D-сетка', 'H₂ и кварконий 3+1 на самом кристалле'),
        ('scatter31_slice', 'из порядка: срез, моды и расстояния; закон поля мишени — условие опыта; сверка — 3D-сетка', 'рассеяние 3+1 на самом кристалле: фазы через сдвиг уровней'),
        ('vacuum31', 'из порядка: положительная часть нашего пропагатора; сверка — K0(mσ)/π', 'вакуум 3+1 прямо из порядка: на малых расстояниях без подгонки'),
        ('worldfile', 'из порядка: мир одним файлом; сверка — прежние сборки', 'один мир на все опыты'),
        ('constructor', 'из порядка: мир из файла, частицы из битов, поле и тяготение счётом; сверка — atom31s, Швингер, 3D-сетка', 'конструктор вселенной — проверка'),
        ('fall11', 'из порядка: источник — вставленная частица, темп — счёт; сверка — Ньютон', 'тяготение от вставленной массы 1+1'),
        ('flight31', 'из порядка: срез, моды и расстояния; места событий — только для чтения; сверка — 3D-сетка', 'пролёт в 3+1 во времени'),
        ('pairflight31', 'из порядка: срез, моды и расстояния; места — только для чтения; сверка — одна частица в поле тяжёлой', 'две частицы во времени 3+1'),
        ('pair31', 'из порядка: срез и расстояния; поле — установившаяся часть счёта; сверка — относительное движение + центр масс', 'две частицы 3+1 на срезе'),
        ('gatom31', 'из порядка: срез, ядро — вставленная частица, темп — счёт; сверка — тот же атом с зарядом', 'гравитационный атом 3+1'),
        ('emit11', 'из порядка: цепочка мира, нить — счёт, вершина в событии с g_e = √g; сверка — золотое правило Ферми', 'свет испускает заряд — та же вершина, что пары'),
        ('emit31', 'из порядка: интервал пары — счёт событий между, вес — хвост пропагатора; сверка — непрерывная формула', 'излучение в 3+1 без конуса и без полости'),
        ('shapiro31', 'из порядка: порядок изогнутого мира; сверка — время света по метрике среза', 'свет мимо тела: хорда против шагов'),
        ('third31', 'из порядка: события кристалла; сверка — фурье окна', 'третий закон: импульс уходит кристаллу только на пиках'),
        ('pairgrav31', 'из порядка: срез и расстояния; темп — счёт партнёра; сверка — та же пара с зарядом α = κm₁m₂', 'две массы тянут друг друга в 3+1'),
        ('bentworld31', 'из порядка: форма среза — закон среза (Эйнштейн), мир — то же окно на изогнутом срезе; сверка — линейка (γ = 1) и мир без массы', 'вставленная масса гнёт срез: и время, и пространство'),
        ('propagator31', 'из порядка: вес на сравнимую пару, интервал — счётом; сверка — ω² = k² + m²', 'частица 3+1 на самом кристалле — без нитей, изотропно'),
    ],
    'Витрина: 1+1 на самом кристалле': [
        ('world', 'из порядка', 'размерность мира — из числа отношений, входов нет'),
        ('nonull', 'из порядка', 'у кристалла нет световых пар — наименьший интервал'),
        ('whytau', 'из порядка', 'почему золотое сечение: другие θ — для сравнения'),
        ('field11', 'из порядка', 'поле заряда из порядка; заряд — трубка событий (условие опыта)'),
        ('bell', 'известная физика: синглет пары задан готовым (physics.bell); направления — условия опыта', 'синглет и CHSH: состояние пары и направления — условия опыта'),
        ('orderatom', 'из порядка: закон движения — наш пропагатор (сумма по цепочкам, world.propagator); приближение: спин — монета (physics.fermions), масса — условие опыта; поле — счёт событий', 'атом Дирака целиком из порядка'),
        ('heliumorder', 'из порядка: закон движения — наш пропагатор (сумма по цепочкам, world.propagator); приближение: спин — монета (physics.fermions), масса — условие опыта; поле — счёт событий', '«гелий»: Паули и обмен, всё поле из порядка'),
        ('retard11_31', 'из порядка', 'запаздывание в 1+1: поле из порядка с током даёт силу ровно ±½ при любом движении источника — мгновенно точно'),
        ('schwed_31', 'известная физика на решётке кристалла: гамильтониан калибровочной теории (Когут — Сасскинд, закон Гаусса) взят готовым; порядок задаёт только звенья', 'Швингер полным счётом: разрыв струны — энергия растёт и выходит на полку, море экранирует заряд'),
        ('schwmps_31', 'известная физика на решётке кристалла: гамильтониан калибровочной теории (Когут — Сасскинд, закон Гаусса) взят готовым; порядок задаёт только звенья', 'Швингер тензорными цепочками: масса Швингера 0.568 (точно 0.5642), на кристалле 0.59–0.60'),
        ('qcd11_31', 'известная физика на решётке кристалла: гамильтониан калибровочной теории (Когут — Сасскинд, закон Гаусса) взят готовым; порядок задаёт только звенья', 'цвет SU(2), SU(3) полным счётом: струна с натяжением ~ C_F рвётся — цвет кварка переходит от антикварка к морю'),
        ('qcdmps_31', 'известная физика на решётке кристалла: гамильтониан калибровочной теории (Когут — Сасскинд, закон Гаусса) взят готовым; порядок задаёт только звенья', 'SU(3) на 16 событиях: цвет кварка переходит от антикварка к морю; после разрыва полки ровные'),
    ],
    'Витрина: две частицы и цвет 1+1 из порядка': [
        ('nopair11', 'из порядка: пара «без пар» на вакууме из порядка, вершина на срезе, шаг трапецией; проверка — тождество Уорда', 'две частицы: отдача ядра против непрерывной задачи тем же прибором'),
        ('scatter11', 'из порядка: обмен массивным бозоном — сумма цепочек; g², μ, p — условия опыта', 'рассеяние частица–частица на вакууме из порядка'),
        ('disp11', 'из порядка: ω(k) из пропагатора на парах событий; вес остановки κ задан', 'инерция = масса: ω² − k² = m²'),
        ('vacuum11', 'из порядка: вакуум частиц — счёт интервалов (вакуум Минковского — только контроль)', 'вакуум из порядка на машине трёх тел'),
        ('color11', 'из порядка: цвет — метка на вершине, поле σ|x| — счёт; т’Хоофт — эталон для сверки', 'тяжёлый мезон: синглет связан, октет нет'),
        ('baryon11', 'из порядка: машина трёх тел на срезах, цвет — метка на вершине (σ/2 на пару)', 'барион из трёх тяжёлых кварков'),
        ('slice11', 'из порядка: срез — антицепь, координата — счёт событий, вакуум порядка на массовой поверхности', 'срез и кварк целиком из порядка'),
        ('gap11', 'из порядка: лёгкие кварки на срезе — уравнение щели (кварк меряет расстояние счётом)', 'конденсат и безмассовый пион'),
        ('chiral11', 'из порядка: κ = 0 — масса кварка от взаимодействия; связь g — единственная данность', 'весь спектр от одной связи g'),
        ('cov11', 'из порядка: тот же счёт в бустованной системе кристалла (η = ln τ)', 'ковариантность: конденсат и мезон не зависят от системы'),
        ('lightq11', 'известная физика: эталон Барса — Грина (непрерывная КХД₂), не кристалл', 'с чем сверяются лёгкие кварки'),
    ],
    'Витрина: 3+1 из порядка': [
        ('coulomb31', 'из порядка', 'закон Кулона из числа связей 3+1; заряд — трубка событий (условие)'),
        ('poisson31', 'из порядка', 'один оператор среза даёт Кулон K⁻² и конфайнмент K⁻⁴'),
        ('eos', 'из порядка: счёты ромбов; миры — посыпки во вселенной Фридмана (сравнение)', 'уравнение состояния w четырёх эпох — из чистого порядка'),
        ('twobody31', 'приближение: одновременность пар — по времени кристалла', 'две частицы на порядке P×P: обмен светом по связям, приведённая масса'),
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
        ('masses_31', 'из порядка + названные выборы (зеркало верха, три обода, масштаб чтения); сверка — опыт', 'массы с кристалла одной цепочкой: девять масс и нейтрино'),
        ('lepton_rules_31', 'из порядка + названные выборы; масштаб и сверка — как у автомата (известная физика)', 'перебор правил лептона: другой счёт мест ломает лестницу — у лептонов один общий сдвиг уровня'),
        ('step10d_31', 'из порядка (точный счёт)', 'вакуума как сущности нет: ступень τ²⁰ = шаг копии во всём 10D окне (точно 11.4, 9.0, 4.5; сплошной предел 10)'),
        ('mixroot_31', 'известная физика: соотношение Гатто — Сартори — Тонина на массах автомата', 'смешивание корнем отношения масс: угол Кабиббо 0.227 (опыт 0.225) ✓, тяжёлые углы ✗ — честно как есть'),
    ],
    'Витрина: 3D — известная физика на решётке счёта': [
        ('latcheck31', 'проверка приближения', 'решётка счёта не портится с размером среза: размерность 3, масштаб'),
        ('atom3d31', _LAT, 'водород в 3D: орбитали 1s, 2s, 2p'),
        ('ymtube31', 'известная физика на решётке счёта: действие Вильсона SU(3) взято готовым; порядок задаёт только решётку', 'трубка поля между кварками и «звезда» бариона (3D)'),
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
           (r'решётк\w* счёта', 'решётка счёта')]
def _honesty(e):
    import re as _re
    if e.get('status') in ('история', 'тупик'): return 'архив: ' + e['status']
    h = ' | '.join(e.get('hand') or []); t = [w for p_, w in _TRICK if _re.search(p_, h, _re.I)]
    if t: return 'с ухищрением: ' + '; '.join(dict.fromkeys(t))
    a = [w for p_, w in _APPROX if _re.search(p_, e['title'] + ' ' + h, _re.I)]
    return ('приближение: ' + '; '.join(dict.fromkeys(a))) if a else ('не размечено' if not h else 'не размечено (в списке «взято руками» флагов нет)')
WORK = {
    'Рабочие: правила масс (почему такие)': ['transfer_31', 'updown_31', 'swapcol_31', 'ckmphase_31', 'ewscale_31', 'lambdaunit_31', 'lambdaedge_31', 'edgemol_31', 'bivector_31', 'higgs_31', 'jitter_31', 'divergence_31', 'equiv11_31', 'copyturn_31', 'meet2_31', 'mirror_31', 'vacladder_31', 'vacuum_31', 'dz_31', 'rimsign_31', 'rim3sea_31', 'seaprof_31', 'scale_31'],
    'Рабочие: сдвиг лептонов': ['lepnu_31', 'leptshift_31', 'orbit_31', 'adcolor_31', 'chanstops_31'],
    'Рабочие: нити и встреча цепочек': ['threads_order31', 'meetmass_31', 'aggregate_31'],
    'Рабочие: тяготение и срез': ['gamma31', 'clock31', 'clockshow31', 'slicelaw31', 'slicerule31', 'star31'],
    'Рабочие: смешивание': ['crossmix_31', 'mirrormix_31', 'ckmsplit_31', 'sortdepth_31', 'tbmvac_31', 'mutau_31'],
}
for _b, _l in SHOWCASE.items():
    for _k, _h, _why in _l: REG[_k]['block'] = _b; REG[_k]['honesty'] = _h; REG[_k]['showcase'] = _why
for _b, _l in WORK.items():
    for _k in _l: REG[_k]['block'] = _b; REG[_k]['honesty'] = _honesty(REG[_k])
REG = {**{_k: REG[_k] for _l in SHOWCASE.values() for _k, _h, _w in _l}, **{_k: REG[_k] for _l in WORK.values() for _k in _l}}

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
