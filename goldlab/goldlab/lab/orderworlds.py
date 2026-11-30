"""КОНСТРУКТОР НА САМОМ ПОРЯДКЕ (журнал track31-doc §514): два куска мира из файла (world/store.py), частицы вставляются по сорту из битов (world/particle.py),
движутся и взаимодействуют одним движком (world/lab.py). Руками — только что положить, куда и с каким импульсом, и связи g, α, κ.
  «кристалл 1+1» — цепочка мира11 (200 событий), оператор порядка, масса — поворот на глубоких событиях с отношением масс кристалла; одна или две частицы
    (одна амплитуда на парах мест); поле зарядов — счёт (½·g·|r|), тяготение — темп событий от масс (H = √N·H₀·√N). Кадр — пространство-время: строки — время.
  «срез 3+1 из порядка» — мир31: моды «общего будущего», энергия √(k² + m²); ядро — вставленная частица, её мировая линия — самая длинная цепочка мира;
    его поле — счёт событий цепочки; тяготение ядра — темп. Кадры — уровни (плотность на срезе, вид сверху)."""
import base64
import numpy as np
from goldlab.world.particle import Particle, SORTS, crystal_mass, from_bits, FAMILY
from goldlab.instruments.masses import use_in_world as _masses, dark_mass
_masses()

WORLDS = [dict(name='кристалл 1+1', what='цепочка мира, точный порядок: любые сорта из битов с массами кристалла; столкновения, связь, тяготение'),
          dict(name='срез 3+1 из порядка', what='мир 3+1 из порядка: все 14 сортов из битов (цвет/античастица, 1–3 тела) + готовые/собираемые адроны и атомы (протон, нейтрон, мезон, H, He, H₂); EM, цвет/КХД (Такер 3q), слабое V−A, тяготение темпом, рождение пар 3+1')]

COMPOSITES31 = [
    dict(name='протон (uud)', what='3 кварка u(R)+u(G)+d(B), заряд +1, цветовой синглет · 3-тельный марш Такера', Q='+1', kind='барион',
         parts=[dict(name='u', anti=False, color='R', pos=[0.8, 0.0, 0.0], vel=[0.0, 0.0, 0.0]),
                dict(name='u', anti=False, color='G', pos=[-0.4, 0.7, 0.0], vel=[0.0, 0.0, 0.0]),
                dict(name='d', anti=False, color='B', pos=[-0.4, -0.7, 0.0], vel=[0.0, 0.0, 0.0])]),
    dict(name='нейтрон (udd)', what='3 кварка u(R)+d(G)+d(B), заряд 0, цветовой синглет · 3-тельный марш Такера', Q='0', kind='барион',
         parts=[dict(name='u', anti=False, color='R', pos=[0.8, 0.0, 0.0], vel=[0.0, 0.0, 0.0]),
                dict(name='d', anti=False, color='G', pos=[-0.4, 0.7, 0.0], vel=[0.0, 0.0, 0.0]),
                dict(name='d', anti=False, color='B', pos=[-0.4, -0.7, 0.0], vel=[0.0, 0.0, 0.0])]),
    dict(name='мезон (uū)', what='кварк u(R) + антикварк ū(R̄), заряд 0, синглет C_F=4/3 · парный марш', Q='0', kind='мезон',
         parts=[dict(name='u', anti=False, color='R', pos=[-0.6, 0.0, 0.0], vel=[0.0, 0.0, 0.0]),
                dict(name='u', anti=True, color='R', pos=[0.6, 0.0, 0.0], vel=[0.0, 0.0, 0.0])]),
    dict(name='атом H', what='протон-ядро (Z=1) + электрон на антицепи 3+1 (резольвента K⁻²)', Q='0', kind='атом'),
    dict(name='гелий He', what='ядро Z=2 + 2 электрона (полная КВ FCI на антицепи 3+1, resolvent.atom_fci)', Q='0', kind='атом'),
    dict(name='молекула H₂', what='2 ядра + 2 электрона (полная КВ FCI на антицепи 3+1, resolvent.h2_states)', Q='0', kind='молекула'),
]

def composites31():
    return [dict(name=c['name'], what=c['what'], Q=c['Q'], kind=c['kind'], parts=c.get('parts')) for c in COMPOSITES31]

def sorts():
    out = []
    for s, (fam, gen) in SORTS.items():
        q = from_bits(FAMILY[fam]); out.append(dict(name=s, gen=gen, Q=str(q['Q']), colour=q['colour'], kind=q['kind'], mass=crystal_mass(s), bits=''.join(map(str, FAMILY[fam]))))
    out.append(dict(name='γ', gen=0, Q='0', colour=False, kind='свет', mass=0.0, bits='—'))          # свет — поворот кадра тени, не набор битов
    out.append(dict(name='D', gen=0, Q='0', colour=False, kind='тёмное', mass=dark_mass(), bits='—'))  # D — вне спинорных 16, без индекса тени
    return out

COND11 = {'поле зарядов (счёт)': dict(what='каждое событие заряда даёт ±½ точке: энергия пары −½·g·q₁q₂·|r| (одноимённые расталкиваются, разноимённые стянуты нитью)', param=('g', 'связь g', 0.02)),
          'цвет (нить счётом)': dict(what='цвет — метка на вершине: кварк и антикварк (синглет) стянуты нитью ½g²·4/3·|r|, два кварка (антитриплет) — ½g²·2/3·|r|, бесцветные — нет', param=('gs', 'связь цвета g', 0.15)),
          'тяготение (темп от масс)': dict(what='масса другой частицы замедляет темп событий: H = √N·H₀·√N, N = 1 + ½κM|r| — один знак у всех', param=('k', 'связь κ', 0.002)),
          'излучение: заряд в нити выпускает свет': dict(what='первая частица — в третьем уровне нити ½g·|x − X| с неподвижным противоположным зарядом в центре; вершина в событии (два конца заряда и свет, g_e = √g) — '
                                                          'та же, что рождает пары; свет — безмассовая амплитуда. Кадр — где свет', param=('g', 'связь нити g', 0.01)),
          'поле E: рождение пар вершиной (без частиц)': dict(what='кольцо цепочки мира, поле — поток через кольцо; пара — вершина: событие забирает квант поля и выпускает частицу и античастицу (сумма по вершинам на пути ноги); моря нет', param=('E', 'поле E', 0.02))}
COND31 = {'поле ядра (счёт по его цепочке)': dict(what='поле ядра в центре (резольвента K⁻² из порядка): электрон/лептон притягивается, позитрон отталкивается', param=('alpha', 'связь α', 0.8)),
          'связь двух частиц (счёт)': dict(what='2 вставленные частицы видят друг друга резольвентой K⁻² на антицепи (GPU); знак — из зарядов битов', param=('alpha', 'связь α', 0.6)),
          'цвет / сильное (КХД: мезон 2q / барион 3q)': dict(what='единый цветной марш ExchangeWorld: 2 кварка → pair_sparse (C_F из цветов R/G/B); 3 кварка → 3-тельный марш Такера без N³ (R+G+B синглет связывается, R+R+R отталкивается!)', param=('alpha_s', 'связь α_s', 0.4)),
          'слабое V−A (W/Z обмен, киральный марш)': dict(what='4-канальный киральный марш ExchangeWorld.pair_weak_chiral (GPU): массивный W/Z обмен действует строго на левый канал LL (асимметрия 1.000), при смешивании — спиральное подавление LR/LL', param=('mw', 'масса m_W', 1.0)),
          'тяготение ядра (темп)': dict(what='масса ядра замедляет темп событий: N = 1 + Φ (резольвента K⁻²), один знак у всех сортов (включая свет γ и тёмную D)', param=('kM', 'κ·M ядра', 0.4)),
          'тяготение двух частиц (темп)': dict(what='две вставленные частицы замедляют темп друг другу: N₁ = 1 + ½κm₂Φ, N₂ = 1 + ½κm₁Φ (resolvent GPU)', param=('kappa', 'κ', 0.3)),
          'рождение пар 3+1 вершиной (PV-3 GPU)': dict(what='переменный источник частоты ω=0.6 в 4D-кристалле: массово-согласованный PV-3 на GPU (~8 с) — резкий порог при 2m = ω (спад >1000×)', param=('omega', 'частота ω', 0.6))}

def _cond(d, table):
    out = {}
    for cd in d.get('conditions', []):
        if cd['name'] in table: k, _, v0 = table[cd['name']]['param']; out[cd['name']] = float(cd.get('F', v0) if cd.get('F') not in (None, 0) else v0)
    return out

def _b64(a): return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

# ---------------- 1+1 ----------------
def describe11(d):
    its = d.get('items', []); c = _cond(d, COND11)
    parts = ['%s%s в месте %g, импульс %g' % ('анти-' if it.get('anti') else '', it['name'], float(it.get('pos', [100])[0]), float(it.get('vel', [0])[0])) for it in its]
    return ['Кусок мира: цепочка кристалла 1+1 из файла (200 событий, точное τ); оператор порядка, масса — поворот на глубоких событиях с отношением масс кристалла (тяжёлому — щель 0.2).',
            'Что лежит: ' + ('; '.join(parts) if parts else 'ничего') + '.',
            'Связи: ' + (', '.join('%s = %g' % (k, v) for k, v in c.items()) if c else 'нет — частицы свободны') + '. ' + ('Две частицы — одна амплитуда на парах мест.' if len(its) == 2 else ''),
            'Кадр — пространство-время: место → вправо, время ↑ (строка на шаг).']

def run11(d, progress=None):
    if 'поле E: рождение пар вершиной (без частиц)' in _cond(d, COND11): return pairs11(d, progress)
    if 'излучение: заряд в нити выпускает свет' in _cond(d, COND11): return emit11(d, progress)
    from goldlab.world.lab import Lab11
    from goldlab.world import law
    its = d.get('items', [])[:2]
    if not its: raise ValueError('положите частицу')
    L = Lab11(200.0); c = _cond(d, COND11); g = c.get('поле зарядов (счёт)', 0.0); kap = c.get('тяготение (темп от масс)', 0.0)
    P = [Particle(it['name'], float(it.get('pos', [100])[0]), float(it.get('vel', [0])[0]), anti=bool(it.get('anti')), width=float(it.get('w', 6.0))) for it in its]
    q = L.insert(P, 0.2); T = {'короткое': 60, 'среднее': 120, 'длинное': 200}[d.get('duration', 'короткое')]; X2 = L.X2; nb = 100; edges = np.linspace(L.x.min(), L.x.max() + 1e-9, nb + 1)
    rows, sep, x1s, x2s, tm = [], [], [], [], []
    def hist(w): return np.histogram(X2, edges, weights=w)[0]
    if len(q) == 1:
        a = q[0]; f = a['f']; e, W = a['e'], a['W']; c0 = W.conj().T @ f
        for t in range(T):
            ps = W @ (np.exp(-1j * e * t) * c0); w = np.abs(ps) ** 2; rows.append(hist(w)); x1s.append(float((w * X2).sum())); tm.append(t)
            if progress and progress((t + 1) / T) is False: break
        series = {'место частицы': x1s}
    else:
        a, b = q; psi = L.pair(a, b); V = L.field(a, b, g) if g else np.zeros((2 * L.n, 2 * L.n)); gs = c.get('цвет (нить счётом)', 0.0)
        if gs and a['p'].colour and b['p'].colour: V = V + law.colour11(L.x, 4 / 3 if a['p'].anti != b['p'].anti else 2 / 3, gs)
        g = g or gs
        if kap:
            mul, R = L.gravity_op(a, b, kap, V if g else None); from goldlab.world.mir import cheb, c_exp; cc = c_exp(R, 1.0)
            step = lambda p: cheb(mul, R, cc, p)
        else: step = lambda p: L.step(p, a, b, V, 1.0)
        for t in range(T):
            w = np.abs(psi) ** 2; w1, w2 = w.sum(1), w.sum(0); rows.append(hist(w1) + hist(w2)); x1s.append(float((w1 * X2).sum())); x2s.append(float((w2 * X2).sum()))
            sep.append(L.separation(psi)); tm.append(t)
            if progress and progress((t + 1) / T) is False: break
            psi = step(psi)
        series = {'расстояние между частицами': sep, 'место первой': x1s, 'место второй': x2s}
    img = np.array(rows); nt = len(rows); mx = max(float(img.max()), 1e-30); F = np.zeros((nt, nb, nt), np.uint8)
    for k in range(nt): F[k, :, :k + 1] = np.round(255 * np.sqrt(img[:k + 1] / mx)).T
    about = describe11(d) + ['Щели на сетке: ' + ', '.join('%s %.4f (θ = %.3f)' % (p.sort, x['m'], x['theta']) for p, x in zip(P, q)) + '; заряды из битов: ' + ', '.join('%s %+g' % (p.sort, p.charge) for p in P) + '.']
    return dict(name='кристалл 1+1', N=nb, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[] for _ in tm], series=series, about=about,
                note='пространство-время: место → вправо, время ↑')

# ---------------- 3+1 ----------------
_COMP_NAMES = {c['name'] for c in COMPOSITES31}

def _fmt_item31(it):
    nm = it['name']
    if nm in _COMP_NAMES: return nm
    col = f'[{it["color"]}]' if it.get('color') else ''
    return ('анти-' if it.get('anti') else '') + nm + col

def describe31(d):
    its = d.get('items', []); c = _cond(d, COND31)
    if 'рождение пар 3+1 вершиной (PV-3 GPU)' in c:
        return ['Мир 3+1: 4D-кристалл (ρ=4, H=10, R=3.5), переменный источник частоты ω=%g.' % c['рождение пар 3+1 вершиной (PV-3 GPU)'],
                'Прибор: массово-согласованная Паули–Вилларс регуляризация 3-го порядка (emission.pair_spectrum_pv, GPU) — резкий порог при 2m = ω.']
    parts = [_fmt_item31(it) for it in its]
    if its and its[0]['name'] in ('атом H', 'гелий He', 'молекула H₂'):
        mode = 'Готовый составной объект на антицепи 3+1 (резольвента K⁻² / полная КВ FCI).'
    elif len(its) == 3 and all(Particle(it['name']).colour for it in its):
        cols = [it.get('color', 'RGB'[i]) for i, it in enumerate(its)]
        mode = '3-тельный цветной марш Такера (ExchangeWorld.baryon_tucker, без N³): цвета %s (%s).' % (
            '+'.join(cols), 'синглет → связывается в барион!' if len(set(cols)) == 3 else 'не синглет → слабее или отталкивание!')
    elif 'слабое V−A (W/Z обмен, киральный марш)' in c:
        mode = '4-канальный киральный слабый марш (ExchangeWorld.pair_weak_chiral, GPU): левая вершина P_L⊗P_L и спиральное подавление.'
    elif len(its) == 2 and all(Particle(it['name']).colour for it in its) and 'цвет / сильное (КХД: мезон 2q / барион 3q)' in c:
        mode = 'Цветной 2-тельный марш (ExchangeWorld.pair_sparse, GPU): фактор SU(3) из выбранных цветов и знака частица/античастица.'
    else:
        mode = 'Мир 3+1: антицепь порядка (resolvent K⁻² GPU) — уровни или динамика пакетов во времени.'
    return [mode, 'Что лежит: ' + (', '.join(parts) if parts else 'ничего') + '.',
            'Условия: ' + (', '.join('%s = %g' % (k, v) for k, v in c.items()) if c else 'свободно / по умолчанию') + '.']

_W31_CACHE = {}; _EW31_CACHE = {}
def _load_w31(world_name=None):
    key = world_name or 'мир31'
    if key not in _W31_CACHE:
        if world_name:
            from goldlab.world import store
            _W31_CACHE[key] = store.load(world_name)
        else:
            import os
            from goldlab.world.slice import slice_build, slice_cache
            work = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')
            _W31_CACHE[key] = slice_build(1.0, 12.0, 9.0, 3.0, cache=slice_cache(work, 1.0, 12.0, 9.0, 3.0), dist=False)
    return _W31_CACHE[key]

def _load_ew31(rho=1.0, H=10.0, R=3.8):
    key = (rho, H, R)
    if key not in _EW31_CACHE:
        from goldlab.world import rules31 as R31
        _EW31_CACHE[key] = R31.launch(R31.Run(rho=rho, al=0.8, H=H, R=R, LS=1.0, Dl=0.4, m=1.0, field=False))
    return _EW31_CACHE[key]

def _grid_from_points(xa, R, weights_list, ng=32):
    idx = np.clip(((xa[:, [0, 2]] + R) / (2 * R) * ng).astype(int), 0, ng - 1); F = []
    for w in weights_list:
        gimg = np.zeros((ng, ng)); np.add.at(gimg, (idx[:, 0], idx[:, 1]), w)
        F.append(gimg / max(gimg.max(), 1e-30))
    return np.round(255 * np.sqrt(np.array(F))).astype(np.uint8)

def _run_composite31(kind, c, progress=None):
    from goldlab.instruments import resolvent
    from goldlab.instruments.slice import gC_mean
    W = _load_w31(); R = float(W['R']); xa = W['XA'][:, 1:4] - W['xc'][1:4]
    al = c.get('поле ядра (счёт по его цепочке)', 0.8)
    if progress: progress(0.2)
    if kind == 'атом H':
        m0 = gC_mean(float(W['Kres']), R); U = resolvent.field(W, al) - 4 * np.pi * al * m0
        E, r, S = resolvent.levels(W, 1.0, U, nlev=6); B = resolvent.binding(W, 1.0, al)[0]
        F = _grid_from_points(xa, R, [S[:, k] ** 2 for k in range(S.shape[1])]); tm = list(range(len(E)))
        return dict(name='кристалл 3+1: атом H', N=32, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape),
                    nuclei=[[[0, 0, 0]] for _ in tm], series={'E − m (уровень)': [float(e) for e in E], '⟨r⟩ (уровень)': [float(v) for v in r]},
                    about=['Составной объект: атом водорода H (Z=1, 1 электрон, α=%g) на антицепи порядка (resolvent K⁻²).' % al,
                           'Энергия связи B(1s) = %.4f; уровни E−m: %s.' % (B, ' '.join('%.4f' % e for e in E))],
                    note='уровень → кадр; антицепь через ядро, вид сверху')
    if kind == 'гелий He':
        B, Es = resolvent.atom_fci(W, 1.0, al, Z=2, N=2, nb=8, nroots=4)
        _, _, S = resolvent.levels(W, 1.0, 2.0 * resolvent.field(W, al), nlev=4)
        F = _grid_from_points(xa, R, [S[:, k] ** 2 for k in range(S.shape[1])]); tm = list(range(len(Es)))
        return dict(name='кристалл 3+1: гелий He (FCI 2e)', N=32, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape),
                    nuclei=[[[0, 0, 0]] for _ in tm], series={'уровни He − 2m (FCI)': [float(e) for e in Es]},
                    about=['Составной объект: атом гелия He (Z=2, 2 электрона, α=%g) — полная КВ FCI (resolvent.atom_fci).' % al,
                           'Энергия связи B(He) = %.4f; уровни E−2m: %s.' % (B, ' '.join('%.4f' % e for e in Es))],
                    note='орбитали гелия на антицепи, вид сверху')
    if kind == 'молекула H₂':
        s = resolvent.h2_states(W, 1.0, al, Rsep=1.4, nb=8, nroots=3)
        Orb = s['Orb']; c0 = s['c2'][:, 0]; occ = np.zeros(Orb.shape[1])
        for coef, det in zip(c0, s['dets']):
            w2 = float(abs(coef) ** 2)
            for os_ in det: occ[os_ // 2] += w2
        rho_mol = (Orb ** 2) @ occ; rho_A = s['oA'] ** 2; rho_B = s['oB'] ** 2
        F = _grid_from_points(xa, R, [rho_mol, np.maximum(rho_mol - rho_A - rho_B, 0.0), rho_A, rho_B])
        xB = W['XA'][s['b'], 1:4] - W['xc'][1:4]
        nucs = [[[0, 0, 0], [float(xB[0] / R * 16), float(xB[1] / R * 16), float(xB[2] / R * 16)]] for _ in range(4)]
        De = float(s['w2'][0] + s['Vnn'] - 2 * s['eA']); st = float(s['w2'][1] - s['w2'][0])
        return dict(name='кристалл 3+1: молекула H₂ (FCI)', N=32, a0=None, t=[0, 1, 2, 3], tm=[0, 1, 2],
                    frames=_b64(F), shape=list(F.shape), nuclei=nucs,
                    series={'уровни H₂ + Vnn': [float(v + s['Vnn']) for v in s['w2']]},
                    about=['Составной объект: молекула H₂ (R=%.2f, 2 электрона, α=%g) — полная КВ FCI (resolvent.h2_states).' % (s['Rsep'], al),
                           'Синглет E(H₂)+V_nn = %.4f, триплет−синглет = %+.4f, D_e = %+.4f.' % (s['w2'][0] + s['Vnn'], st, De),
                           'Кадры: 1) ρ(H₂); 2) связь (ρ_H₂−ρ_A−ρ_B)₊; 3) атом A; 4) атом B.'],
                    note='кадр 1: ρ(H₂), кадр 2: связь, кадры 3–4: атомы A, B')
    raise ValueError('неизвестный составной объект: ' + kind)


def _run_baryon31(its, alpha_s, progress=None):
    from goldlab.world.engine.fast import color_pair_factor
    if progress: progress(0.1)
    ew = _load_ew31(rho=1.0, H=10.0, R=3.8)
    P3 = [Particle(it['name'], anti=bool(it.get('anti'))) for it in its[:3]]
    cols = [it.get('color') or 'RGB'[i] for i, it in enumerate(its[:3])]
    antis = [bool(it.get('anti')) for it in its[:3]]
    pos = [np.array([float(x) for x in (it.get('pos') or [0, 0, 0])][:3]) for it in its[:3]]
    use_pos = any(np.any(p != 0) for p in pos)
    if progress: progress(0.25)
    o_free = ew.baryon_tucker((1.0, 1.0, 1.0), cols, antis=antis, alpha_s=0.0, positions=(pos if use_pos else None), width=1.2, rmax=14, niter=1)
    wf = float(o_free['w'])
    if progress: progress(0.55)
    o_col = ew.baryon_tucker((1.0, 1.0, 1.0), cols, antis=antis, alpha_s=alpha_s, positions=(pos if use_pos else None), width=1.2, rmax=14, niter=5, target=wf)
    if progress: progress(0.9)
    B = float(wf - o_col['w']) if (np.isfinite(wf) and np.isfinite(o_col['w'])) else float('nan')
    cfs = [color_pair_factor(cols[i], antis[i], cols[j], antis[j]) for i, j in ((0, 1), (1, 2), (0, 2))]
    q_tot = sum(p.charge for p in P3); sing = (len(set(cols)) == 3 and len(set(antis)) == 1)
    psi_d = np.abs(o_col['psi_diag']) ** 2; ts_edges = np.linspace(0.5, float(ew.t.max()), 15)
    ng = 32; xa = ew.X[:, 1:]; idx = np.clip(((xa[:, [0, 2]] + 3.8) / 7.6 * ng).astype(int), 0, ng - 1)
    F = []; tm_f = []
    for k in range(len(ts_edges) - 1):
        m = (ew.t >= ts_edges[k]) & (ew.t < ts_edges[k + 1]); gimg = np.zeros((ng, ng))
        if m.any(): np.add.at(gimg, (idx[m, 0], idx[m, 1]), psi_d[m])
        F.append(gimg); tm_f.append(float(0.5 * (ts_edges[k] + ts_edges[k + 1])))
    F = np.round(255 * np.sqrt(np.array(F) / max(float(np.max(F)), 1e-30))).astype(np.uint8)
    valid = np.isfinite(o_col['r12']) & np.isfinite(o_free['r12'])
    ts_s = [float(v) for v in o_col['ts'][valid]]; r12_c = [float(v) for v in o_col['r12'][valid]]; r12_f = [float(v) for v in o_free['r12'][valid]]
    dr = float(np.mean(np.array(r12_c)[3:] - np.array(r12_f)[3:])) if len(r12_c) > 4 else 0.0
    label = ' + '.join(_fmt_item31(it) for it in its[:3])
    verdict = 'ЦВЕТОВОЙ СИНГЛЕТ → СВЯЗАННЫЙ БАРИОН!' if (sing and B > 0) else ('ОТТАЛКИВАНИЕ (цвет не нейтрален!)' if B < 0 else 'ЧАСТИЧНОЕ ПРИТЯЖЕНИЕ (не чистый синглет)')
    return dict(name=f'кристалл 3+1: 3q марш Такера ({label})', N=ng, a0=None, t=tm_f, tm=ts_s,
                frames=_b64(F), shape=list(F.shape), nuclei=[[] for _ in tm_f],
                series={'⟨r₁₂⟩(t) с цветным обменом': r12_c, '⟨r₁₂⟩(t) свободные кварки': r12_f},
                about=[f'3-тельный цветной марш Такера (без тензора N³, N={ew.n}): {label}, Q = {q_tot:+.2g}, α_s = {alpha_s:g}.',
                       f'Факторы SU(3) пар (12, 23, 13): ({cfs[0]:+.2f}, {cfs[1]:+.2f}, {cfs[2]:+.2f}). Итог: {verdict}',
                       f'Частота 3q: свободно ω₀ = {wf:.4f}, с обменом ω = {o_col["w"]:.4f} ⇒ связь B = {B:+.4f}; Δ⟨r₁₂⟩ = {dr:+.3f}.',
                       'Кадр — плотность совпадения 3 кварков |ψ(x,x,x)|² на срезах времени кристалла.'],
                note='3-тельный марш Такера |ψ(x,x,x)|², вид сверху; время → кадр')


def _run_weak31(its, mw, progress=None):
    if progress: progress(0.15)
    ew = _load_ew31(rho=1.0, H=10.0, R=3.8); m = 1.0; gw = 1.2
    o_ll0 = ew.pair_weak_chiral(m, mw, gw=0.0, chirality='LL', chiral_mix=0.0)
    if progress: progress(0.40)
    o_ll = ew.pair_weak_chiral(m, mw, gw=gw, chirality='LL', chiral_mix=0.0)
    if progress: progress(0.65)
    o_rr = ew.pair_weak_chiral(m, mw, gw=gw, chirality='RR', chiral_mix=0.0)
    o_lr_m = ew.pair_weak_chiral(m, mw, gw=gw, chirality='LR', chiral_mix=0.15)
    o_lr0 = ew.pair_weak_chiral(m, mw, gw=0.0, chirality='LR', chiral_mix=0.15)
    if progress: progress(0.90)
    r_ll = float(np.linalg.norm(o_ll['Y'] - o_ll0['Y']) / max(np.linalg.norm(o_ll0['Y']), 1e-30))
    r_rr = float(np.linalg.norm(o_rr['Y'] - o_ll0['Y']) / max(np.linalg.norm(o_ll0['Y']), 1e-30))
    r_lr = float(np.linalg.norm(o_lr_m['Y'] - o_lr0['Y']) / max(np.linalg.norm(o_lr0['Y']), 1e-30))
    asym = (r_ll - r_rr) / max(r_ll + r_rr, 1e-30)
    y_ll = np.abs(o_ll['Y'] - o_ll0['Y']).mean(0); y_lr = np.abs(o_lr_m['Y'] - o_lr0['Y']).mean(0)
    tm = [float(i * o_ll['dtb']) for i in range(len(y_ll))]
    label = ' + '.join(_fmt_item31(it) for it in its[:2]) if its else 'пара фермионов'
    return dict(name=f'кристалл 3+1: слабое V−A ({label})', N=1, a0=None, t=[0], tm=tm,
                frames=_b64(np.zeros((1, 1, 1), np.uint8)), shape=[1, 1, 1], nuclei=[[]],
                series={'отклик LL (левый V−A)': [float(v) for v in y_ll], 'отклик LR (mix=0.15)': [float(v) for v in y_lr]},
                about=[f'Киральный V−A марш ExchangeWorld.pair_weak_chiral (GPU, m_W={mw:g}): {label}.',
                       f'mix=0: LL = {r_ll:.4f}, RR = {r_rr:.5f} ⇒ асимметрия = {asym:.4f} (строго V−A).',
                       f'mix=0.15: LR = {r_lr:.5f} (спиральное подавление LR/LL = {r_lr/max(r_ll,1e-30):.4f}).'],
                note='киральный V−A марш: отклик по времени')


def _run_pairs31(omega, progress=None):
    import math
    from goldlab.world.core import crystal, r_for_density
    from goldlab.instruments import emission
    if progress: progress(0.15)
    rho0 = 2.5; T = 6.0; sig = 1.4; cut = 2.8
    ts, xs = cut * T, cut * sig
    box_s = [(-ts, ts), (-xs, xs), (-xs, xs), (-xs, xs)]
    vol_sph = (2 * ts) * (4 / 3 * math.pi * xs ** 3)
    X_s = crystal(box_s, r_for_density(rho0, 4))
    X_s = X_s[np.linalg.norm(X_s[:, 1:], axis=1) < xs]
    rho_s = len(X_s) / vol_sph
    jv = np.exp(-(X_s[:, 1:] ** 2).sum(1) / (2 * sig * sig) - X_s[:, 0] ** 2 / (2 * T * T) - 1j * omega * X_s[:, 0])
    if progress: progress(0.45)
    Ms = np.linspace(0.0, 2.0 * omega, 33)
    N1, npairs = emission.pair_spectrum_pv(X_s, rho_s, jv, Ms)
    if progress: progress(0.95)
    ms = np.linspace(0.05, 0.80 * omega, 10)
    def _npairs(m_):
        rho2 = np.where(Ms > 2 * m_, np.sqrt(np.clip(1 - 4 * m_ * m_ / np.maximum(Ms, 1e-9) ** 2, 0, 1)) / (16 * math.pi ** 2), 0.0)
        return float(np.trapezoid(2 * Ms * rho2 * N1, Ms))
    spec = [_npairs(float(m_)) for m_ in ms]
    drop = float(spec[1] / max(abs(spec[-1]), 1e-12))
    return dict(name='кристалл 3+1: рождение пар PV-3 (GPU)', N=1, a0=None, t=[0], tm=[float(v) for v in ms],
                frames=_b64(np.zeros((1, 1, 1), np.uint8)), shape=[1, 1, 1], nuclei=[[]],
                series={'число рождённых пар N(m) (порог m = ω/2 = %.2f)' % (omega / 2): spec},
                about=[f'Рождение пар 3+1 вершиной на 4D-кристалле (ρ={rho0:g}, {npairs:,} причинных пар, GPU PV-3, D1 §900).',
                       f'Частота ω = {omega:g} ⇒ порог m = ω/2 = {omega/2:.3f}; ниже порога N = {spec[1]:.3e}, выше N = {spec[-1]:.3e} (перепад {drop:.0f}×).'],
                note='ось x — масса m; резкий порог при 2m = ω')


def _run_color_pair31(its, alpha_s, progress=None):
    from goldlab.world.engine.fast import color_pair_factor
    from goldlab.world.engine.gauge import gluon_vtx
    cf = color_pair_factor(its[0].get('color') or 'R', bool(its[0].get('anti')), its[1].get('color') or 'R', bool(its[1].get('anti')))
    ew = _load_ew31(rho=1.0, H=10.0, R=4.0); mq = 1.0
    if progress: progress(0.2)
    wp0 = ew.pair_sparse(mq, mq, coupled=False)
    wp1 = ew.pair_sparse(mq, mq, coupled=True, vtx=gluon_vtx(mq, alpha_s, CF=cf) / ew.al, ref=(wp0 if cf > 0 else None))
    if progress: progress(0.95)
    B = float(wp0 - wp1) if (np.isfinite(wp0) and np.isfinite(wp1)) else float('nan')
    label = ' + '.join(_fmt_item31(it) for it in its[:2])
    kind_s = 'синглет q+q̄ (мезон, сильное притяжение)' if cf > 1.0 else ('антитриплет qq (притяжение)' if cf > 0 else 'цветное отталкивание!')
    return dict(name=f'кристалл 3+1: цветная пара ({label})', N=1, a0=None, t=[0], tm=[0, 1],
                frames=_b64(np.zeros((1, 1, 1), np.uint8)), shape=[1, 1, 1], nuclei=[[]],
                series={'ω пары (0: свободно, 1: с глюонным обменом)': [float(wp0), float(wp1)]},
                about=[f'Цветной 2-тельный марш ExchangeWorld.pair_sparse (GPU): {label}, α_s = {alpha_s:g}, C_F = {cf:+.2f} — {kind_s}.',
                       f'Частота пары: свободно ω₀ = {wp0:.4f}, с обменом ω₁ = {wp1:.4f} ⇒ сдвиг B = {B:+.4f}.'],
                note='цветной обмен на связях кристалла')


def run31(d, progress=None):
    from goldlab.instruments import resolvent
    from goldlab.instruments.slice import gC_mean
    c = _cond(d, COND31); its = d.get('items', [])
    if 'рождение пар 3+1 вершиной (PV-3 GPU)' in c: return _run_pairs31(c['рождение пар 3+1 вершиной (PV-3 GPU)'], progress)
    if its and its[0].get('name') in ('атом H', 'гелий He', 'молекула H₂'): return _run_composite31(its[0]['name'], c, progress)
    if 'слабое V−A (W/Z обмен, киральный марш)' in c: return _run_weak31(its, c['слабое V−A (W/Z обмен, киральный марш)'], progress)
    if len(its) == 3 and all(Particle(it['name']).colour for it in its): return _run_baryon31(its, c.get('цвет / сильное (КХД: мезон 2q / барион 3q)', 0.4), progress)
    if len(its) == 2 and all(Particle(it['name']).colour for it in its) and 'цвет / сильное (КХД: мезон 2q / барион 3q)' in c:
        return _run_color_pair31(its, c['цвет / сильное (КХД: мезон 2q / барион 3q)'], progress)

    W = _load_w31(); R = float(W['R']); Kres = float(W['Kres']); m0 = gC_mean(Kres, R)
    xa = W['XA'][:, 1:4] - W['xc'][1:4]
    def _uc(al): return resolvent.field(W, al) - 4 * np.pi * al * m0
    m = 1.0; U = 0.0; rate = None
    p0 = Particle(its[0]['name'], anti=bool(its[0].get('anti'))) if its else Particle('e')
    if len(its) == 1 and p0.sort == 'γ': m = 0.02
    if progress: progress(0.15)
    if 'поле ядра (счёт по его цепочке)' in c and len(its) <= 1:
        q_eff = -p0.charge if its else 1.0
        if q_eff != 0: U = U + _uc(q_eff * c['поле ядра (счёт по его цепочке)'])
    if 'тяготение ядра (темп)' in c: rate = 1.0 + _uc(c['тяготение ядра (темп)'])
    if progress: progress(0.55)
    if len(its) >= 2:
        P2 = [Particle(it['name'], anti=bool(it.get('anti'))) for it in its[:2]]; q1, q2 = P2[0].charge, P2[1].charge
        an = c.get('поле ядра (счёт по его цепочке)', 0.0); a = c.get('связь двух частиц (счёт)', 0.6)
        Un = [_uc(-q * an) if (an and q != 0) else None for q in (q1, q2)]
        nm = lambda p_: ('анти-' if p_.anti else '') + p_.sort
        what = ('%s и %s%s: заряды %+g и %+g из битов — %s' % (nm(P2[0]), nm(P2[1]), ' в поле ядра' if an else '', q1, q2, 'притягиваются' if q1 * q2 < 0 else ('отталкиваются' if q1 * q2 > 0 else 'нейтральны')))
        m1 = 0.02 if P2[0].sort == 'γ' else 1.0; m2 = 0.02 if P2[1].sort == 'γ' else 1.0
        if any(any(float(v) != 0 for v in (it.get('vel') or [0])) for it in its[:2]):
            ts = np.linspace(0, {'короткое': 8.0, 'среднее': 16.0, 'длинное': 24.0}[d.get('duration', 'короткое')], 13)
            P_ = [np.array([float(x) for x in (it.get('pos') or [0, 0, 0])][:3]) for it in its[:2]]
            K_ = [np.array([float(x) for x in (it.get('vel') or [0, 0, 0])][:3]) for it in its[:2]]
            cen, Dn = resolvent.pair_evolve(W, m1, m2, -q1 * q2 * a, P_[0], K_[0], P_[1], K_[1], ts, w2=1.6, U1=Un[0], U2=Un[1], dens=True, progress=progress, kappa=c.get('тяготение двух частиц (темп)'))
            ng = 32; idx = np.clip(((xa[:, [0, 2]] + R) / (2 * R) * ng).astype(int), 0, ng - 1); F = []
            for d1, d2 in Dn:
                g_ = np.zeros((ng, ng)); np.add.at(g_, (idx[:, 0], idx[:, 1]), d1 + d2); F.append(g_)
            F = np.round(255 * np.sqrt(np.array(F) / max(float(np.max(F)), 1e-30))).astype(np.uint8); tm = [float(t) for t in ts[:len(F)]]
            sep = [float(np.linalg.norm(c_[0] - c_[1])) for c_ in cen]
            return dict(name='кристалл 3+1: две частицы во времени', N=ng, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[] for _ in tm],
                        series={'расстояние между центрами': sep, 'x первой': [float(c_[0][0]) for c_ in cen], 'x второй': [float(c_[1][0]) for c_ in cen]},
                        about=['Две вставленные частицы во времени (resolvent GPU): ' + what + '; связь α = %g%s.' % (a, (', ядро %g' % an) if an else ''),
                               'Кадр — обе частицы на антицепи (вид сверху).'], note='антицепь, вид сверху; время → кадр')
        ev, M = resolvent.pair_levels(W, m1, m2, -q1 * q2 * a, kappa=c.get('тяготение двух частиц (темп)') or 0.0, Kmax=1.5, nlev=4, U1=Un[0], U2=Un[1])
        return dict(name='кристалл 3+1: две частицы', N=1, a0=None, t=[0], tm=list(range(len(ev))), frames=_b64(np.zeros((1, 1, 1), np.uint8)), shape=[1, 1, 1], nuclei=[[]],
                    series={'уровни пары − (m₁+m₂)': [float(e) for e in ev]}, about=['Две вставленные частицы (resolvent GPU): ' + what + '; поле K⁻², α = %g%s; мод %d.' % (a, (', ядро %g' % an) if an else '', M),
                    'Уровни пары − (m₁+m₂): ' + ' '.join('%.4f' % e for e in ev) + '.'])
    it = its[0] if its else {}; v = np.array([float(x) for x in (it.get('vel') or [0, 0, 0])][:3]); x0 = np.array([float(x) for x in (it.get('pos') or [0, 0, 0])][:3])
    if np.any(v != 0): return _flight31(d, W, m, U, rate, x0, v, progress)
    E, r, S = resolvent.levels(W, m, U if np.ndim(U) else None, nlev=6, rate=rate)
    F = _grid_from_points(xa, R, [S[:, k] ** 2 for k in range(S.shape[1])]); tm = list(range(len(E)))
    about = describe31(d) + [f'Сорт: {_fmt_item31(it) if its else "e"} (Q={p0.charge:+.2g}, m_крист={p0.mass:.3g} ГэВ).',
                             'Уровни E − m: ' + ' '.join('%.4f' % e for e in E) + '; ⟨r⟩: ' + ' '.join('%.2f' % v for v in r) + '.']
    return dict(name='кристалл 3+1 из порядка', N=32, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[[0, 0, 0]] for _ in tm],
                series={'E − m (уровень)': [float(e) for e in E], '⟨r⟩ (уровень)': [float(v) for v in r]}, about=about, note='уровень → кадр; антицепь через ядро, вид сверху')

def _flight31(d, W, m, U, rate, x0, k0, progress=None, w=1.6, frames=40):
    """пакет во времени на антицепи 3+1 (resolvent.evolve без Lab31, G28 §902)."""
    from goldlab.instruments import resolvent
    R = float(W['R']); xa = W['XA'][:, 1:4] - W['xc'][1:4]; rA = np.linalg.norm(xa, axis=1)
    Vb = W['V'][:, W['kk'] <= float(W['Kres'])]
    psi_raw = np.exp(-((xa - x0) ** 2).sum(1) / (4 * w * w) + 1j * (xa @ k0))
    c_proj = Vb.T @ psi_raw; nrm = float(np.linalg.norm(c_proj)); psi0 = (Vb @ c_proj) / nrm
    Tm = float({'короткое': 12.0, 'среднее': 24.0, 'длинное': 48.0}[d.get('duration', 'короткое')]); ts = np.linspace(0, Tm, frames)
    ps_all = resolvent.evolve(W, m, psi0, ts, U=U if np.ndim(U) else None, nlev=None, rate=rate)
    ng = 32; idx = np.clip(((xa[:, [0, 2]] + R) / (2 * R) * ng).astype(int), 0, ng - 1); F = []; dist = []
    for i, ps in enumerate(ps_all):
        w2 = np.abs(ps) ** 2; w2 /= w2.sum(); dist.append(float((w2 * rA).sum()))
        gimg = np.zeros((ng, ng)); np.add.at(gimg, (idx[:, 0], idx[:, 1]), w2); F.append(gimg)
        if progress: progress((i + 1) / frames)
    F = np.array(F); F = np.round(255 * np.sqrt(F / max(F.max(), 1e-30))).astype(np.uint8); tm = [float(t) for t in ts]
    about = describe31(d) + ['Пакет: место (%s), импульс (%s), ширина %.1f; в полосе мод — %.0f %% пакета.' % (', '.join('%g' % a for a in x0), ', '.join('%g' % a for a in k0), w, 100 * nrm ** 2 / float(np.linalg.norm(psi_raw)) ** 2)]
    return dict(name='кристалл 3+1: пакет во времени', N=ng, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[[0, 0, 0]] for _ in tm],
                series={'расстояние до ядра ⟨r⟩': dist}, about=about, note='антицепь через ядро, вид сверху; время → кадр')

def emit11(d, progress=None, L=1200.0, frames=50):
    """излучение: заряд в нити (третий уровень) выпускает свет вершиной (Lab11.emit). Кадр — пространство-время света."""
    from goldlab.world.lab import Lab11
    from goldlab.world.particle import Particle as _P
    its = d.get('items') or [{'name': 'e'}]; p = _P(its[0]['name'])
    if p.charge == 0: raise ValueError('излучает только заряд: положите заряженную частицу')
    g = _cond(d, COND11)['излучение: заряд в нити выпускает свет']; th = Lab11(200.0).theta_for_gap(0.2); lab = Lab11(L)
    Tm = {'короткое': 250.0, 'среднее': 500.0, 'длинное': 800.0}[d.get('duration', 'короткое')]; ts = np.linspace(0, Tm, frames)
    if progress: progress(0.2)
    r = lab.emit(th, g, ts=ts); nb = 120; edges = np.linspace(lab.x.min(), lab.x.max() + 1e-9, nb + 1); rows = [np.histogram(lab.x, edges, weights=q)[0] for q in r['dens']]
    img = np.array(rows); nt = len(rows); mx = max(float(img.max()), 1e-30); F = np.zeros((nt, nb, nt), np.uint8)
    for k in range(nt): F[k, :, :k + 1] = np.round(255 * np.sqrt(img[:k + 1] / mx)).T
    dE = r['levels'][2] - r['levels'][:2]; tm = [float(t) for t in ts]
    about = ['Цепочка мира 1+1 (%d событий). %s в третьем уровне нити ½g·|x − X|, g = %g, с неподвижным противоположным зарядом в центре; моря нет.' % (len(lab.x), p.sort, g),
             'Вершина в событии — два конца заряда и свет (та же, что рождает пары), сила g_e = √g = %.3f. Переходы %.4f и %.4f.' % (r['ge'], dE[0], dE[1]),
             'Распад Γ = %.5f (золотое правило %.5f); ветви %.2f / %.2f; средняя энергия света %.4f.' % (r['Gamma'], r['golden'].sum(), r['branch'][0], r['branch'][1], r['Eph'][-1]),
             'Кадр — пространство-время: место → вправо, время ↑; яркость — где свет.']
    return dict(name='излучение', N=nb, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[] for _ in tm],
                series={'начальный уровень P(t)': [float(v) for v in r['P']], 'энергия света': [float(v) for v in r['Eph']]}, about=about, note='пространство-время света: место → вправо, время ↑')

def pairs11(d, progress=None, N=233, theta=0.2, frames=60):
    """рождение пар вершиной на кольце цепочки мира (как pairs11_order, §490): масса на глубоких событиях, поле — поток, ноги — отрицательные частоты без «дна»."""
    from goldlab.world.mir import chain_ring
    E = _cond(d, COND11)['поле E: рождение пар вершиной (без частиц)']; ring, deep = chain_ring(N, theta); dt = 0.25
    T = {'короткое': 0.5, 'среднее': 1.0, 'длинное': 1.6}[d.get('duration', 'короткое')]                 # полный сдвиг импульса за импульс поля ΔK
    nst = int(round(T / E / dt)); R = max(4, nst // 5); prof = np.ones(nst); prof[:R] = np.sin(np.pi / 2 * (np.arange(R) + 0.5) / R) ** 2; prof[-R:] = prof[:R][::-1]
    e0, W0 = np.linalg.eigh(ring.dense(0.0)); gap = float(np.abs(e0).min()); DK = T; keep = (e0 < 0) & (e0 > -(np.pi - DK - 0.25)); legs = W0[:, keep].reshape(N, 2, -1)
    window = gap + DK + 0.25; phis = []; ph = 0.0
    for k in range(nst): phis.append(ph + prof[k] * E * dt * N / 2); ph += prof[k] * E * dt * N
    from goldlab.world.law import pair_vertex
    res = pair_vertex(ring.step, ring.dense, legs, phis, window, every=max(1, nst // frames), progress=progress)
    tm = [k * dt for k, _, _ in res]; counts = [c_ for _, c_, _ in res]; rows = [r_ for _, _, r_ in res]
    sch = E / (2 * np.pi) * np.exp(-np.pi * gap * gap / E) * N
    img = np.array(rows); nt = len(rows); mx = max(float(img.max()), 1e-30); F = np.zeros((nt, N, nt), np.uint8)
    for k in range(nt): F[k, :, :k + 1] = np.round(255 * np.sqrt(img[:k + 1] / mx)).T
    about = ['Кольцо из %d событий цепочки мира, масса на глубоких событиях (θ = %g, щель %.4f); поле E = %g — поток через кольцо, импульс поля сдвигает импульсы на ΔK = %g.' % (N, theta, gap, E, DK),
             'Пара — вершина: событие забирает квант поля и выпускает частицу и античастицу; амплитуда — сумма по вершинам на пути ноги (состояния отрицательной частоты, которые поле может перевернуть). Заполненного моря нет.',
             'Пар в конце: %.4f; Швингер за то же время ≈ %.4f (формула для плато, без включения).' % (counts[-1], sch * nst * dt * float(prof.mean())),
             'Кадр — пространство-время: событие кольца → вправо, время ↑; яркость — где частицы.']
    return dict(name='рождение пар вершиной', N=N, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[] for _ in tm], series={'пар (частица + античастица)': counts}, about=about,
                note='пространство-время кольца: событие → вправо, время ↑')
