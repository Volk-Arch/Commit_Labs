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
          dict(name='срез 3+1 из порядка', what='мир 3+1 из файла: моды из порядка, ядро — вставленная частица (её цепочка); уровни, поле и тяготение счётом')]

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
COND31 = {'поле ядра (счёт по его цепочке)': dict(what='поле — счёт событий мировой линии ядра с весом пропагатора, Λ·зерно = 0.75', param=('alpha', 'связь α', 0.8)),
          'поле ядра (закон 1/r на расстоянии из порядка)': dict(what='установившаяся часть того же счёта, расстояние σ̂ — из общего будущего', param=('alpha', 'связь α', 0.8)),
          'связь двух частиц (счёт)': dict(what='две вставленные частицы видят друг друга тем же счётом на расстоянии из порядка; знак — из зарядов битов', param=('alpha', 'связь α', 0.6)),
          'тяготение ядра (темп)': dict(what='масса ядра замедляет темп событий: N = 1 + Φ, Φ — тот же счёт его цепочки, один знак; H = √N·H₀·√N', param=('kM', 'κ·M ядра', 0.8)),
          'тяготение тела: темп и форма среза': dict(what='тело массы M (шар радиуса 3, G = 1) в центре: мир строится заново на срезе, изогнутом телом (law.slice_shape: темп — счёт тела, каждая сфера — по массе внутри неё, §541) — '
                                                     'пространство; часы идут с темпом √f того же решения — время. Новый мир — ~3 мин один раз на массу', param=('M', 'масса тела M (G = 1)', 0.3)),
          'тяготение двух частиц (темп)': dict(what='две вставленные частицы замедляют темп друг другу: N₁ = 1 + Φ(σ̂; ½κm₂), N₂ = 1 + Φ(σ̂; ½κm₁) — пара событий считается один раз', param=('kappa', 'κ', 0.3))}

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
def describe31(d):
    its = d.get('items', []); c = _cond(d, COND31)
    return ['Кусок мира: мир31 из файла — ромб 3+1 (44 тыс. событий), срез — антицепь из порядка (≈4 тыс. событий в r̂ < 9), моды — «общее будущее» в слое 3.',
            'Ядро — вставленная частица в центре среза: её мировая линия — самая длинная цепочка мира. Пробная частица — %s.' % ((('свет γ (масса ≈ 0, без заряда — видит только тяготение)' if its[0]['name'] == 'γ' else its[0]['name'] + ' (масса на срезе 1)')) if its else 'e (масса на срезе 1)'),
            'Поле: ' + (', '.join('%s, %g' % (k, v) for k, v in c.items()) if c else 'нет') + '. Кадры — уровни частицы (плотность на срезе, вид сверху).']

def run31(d, progress=None):
    from goldlab.world.lab import Lab31
    c = _cond(d, COND31); m = 1.0; U = 0.0; rate = None
    light = bool(d.get('items')) and d['items'][0].get('name') == 'γ' and len(d['items']) == 1
    if light: m = 0.02; c = {k: v for k, v in c.items() if k.startswith('тяготение')}        # свет: масса ≈ 0, зарядов нет — чувствует только тяготение
    body = c.get('тяготение тела: темп и форма среза')
    if body:                                                           # масса гнёт срез: мир — заново на изогнутом срезе (форма — из счёта тела, law.slice_shape, §541)
        from goldlab.world import store
        L = Lab31(world=store.bent_name(body, 3.0, 0.25, 0)); rr = np.linalg.norm(L.W['XA'][:, 1:4], axis=1); rate = np.sqrt(np.interp(rr, L.W['tabr'], L.W['tabf']))
    else: L = Lab31()
    if progress: progress(0.1)
    if 'поле ядра (счёт по его цепочке)' in c: U = U + L.field(c['поле ядра (счёт по его цепочке)'], 0.75, 'счёт')
    if 'поле ядра (закон 1/r на расстоянии из порядка)' in c: U = U + L.field(c['поле ядра (закон 1/r на расстоянии из порядка)'], 0.75, 'σ̂')
    if 'тяготение ядра (темп)' in c: rate = (1.0 if rate is None else rate) + L.field(c['тяготение ядра (темп)'], 0.75, 'счёт')
    if progress: progress(0.6)
    if len(d.get('items', [])) >= 2:                                   # две вставленные частицы: одна амплитуда на парах событий среза; знак связи — из зарядов битов
        its = d['items'][:2]; P2 = [Particle(it['name'], anti=bool(it.get('anti'))) for it in its]; q1, q2 = P2[0].charge, P2[1].charge
        nuc = [k for k in c if k.startswith('поле ядра')]; an = c[nuc[0]] if nuc else 0.0; a = c.get('связь двух частиц (счёт)', 0.6)
        Un = [L.field(-q * an, 0.75, 'σ̂') if nuc else None for q in (q1, q2)]                 # ядро (заряд +) притягивает отрицательные, отталкивает положительные
        nm = lambda p_: ('анти-' if p_.anti else '') + p_.sort
        what = ('%s и %s%s: заряды %+g и %+g из битов — %s' % (nm(P2[0]), nm(P2[1]), ' в поле ядра' if nuc else '', q1, q2, 'притягиваются' if q1 * q2 < 0 else ('отталкиваются' if q1 * q2 > 0 else 'не видят друг друга')))
        if any(any(float(v) != 0 for v in (it.get('vel') or [0])) for it in its):        # две частицы во времени (одна амплитуда на парах событий, ~5–10 мин)
            ts = np.linspace(0, {'короткое': 8.0, 'среднее': 16.0, 'длинное': 24.0}[d.get('duration', 'короткое')], 13)
            P_ = [np.array([float(x) for x in (it.get('pos') or [0, 0, 0])][:3]) for it in its]; K_ = [np.array([float(x) for x in (it.get('vel') or [0, 0, 0])][:3]) for it in its]
            cen, Dn = L.pair_evolve(m, m, -q1 * q2 * a, P_[0], K_[0], P_[1], K_[1], ts, w2=1.6, U1=Un[0], U2=Un[1], dens=True, progress=progress, kappa=c.get('тяготение двух частиц (темп)'))
            xa = L.W['XA'][:, 1:] - L.W['xc'][1:]; ng = 32; idx = np.clip(((xa[:, [0, 2]] + L.R) / (2 * L.R) * ng).astype(int), 0, ng - 1); F = []
            for d1, d2 in Dn:
                g_ = np.zeros((ng, ng)); np.add.at(g_, (idx[:, 0], idx[:, 1]), d1 + d2); F.append(g_)
            F = np.array(F); F = np.round(255 * np.sqrt(F / max(F.max(), 1e-30))).astype(np.uint8); tm = [float(t) for t in ts[:len(F)]]
            sep = [float(np.linalg.norm(c_[0] - c_[1])) for c_ in cen]
            return dict(name='срез 3+1: две частицы во времени', N=ng, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[] for _ in tm],
                        series={'расстояние между центрами': sep, 'x первой': [float(c_[0][0]) for c_ in cen], 'x второй': [float(c_[1][0]) for c_ in cen]},
                        about=describe31(d)[:1] + ['Две вставленные частицы во времени: ' + what + '; одна амплитуда на парах событий среза, связь α = %g на расстоянии из порядка%s.' % (a, (', ядро %g' % an) if nuc else ''),
                               'Кадр — обе частицы на срезе (вид сверху).'], note='срез, вид сверху; время → кадр')
        ev, M = L.pair_levels(m, m, -q1 * q2 * a, 0.75, 1.5, 4, Un[0], Un[1], kappa=c.get('тяготение двух частиц (темп)'))
        return dict(name='срез 3+1: две частицы', N=1, a0=None, t=[0], tm=list(range(len(ev))), frames=_b64(np.zeros((1, 1, 1), np.uint8)), shape=[1, 1, 1], nuclei=[[]],
                    series={'уровни пары − 2m': [float(e) for e in ev]}, about=describe31(d)[:1] + ['Две вставленные частицы (масса на срезе 1), одна амплитуда на парах событий среза: ' + what + '; поле — установившаяся часть счёта на расстоянии из порядка, α = %g%s; мод %d.' % (a, (', ядро %g' % an) if nuc else '', M),
                    'Уровни пары − 2m: ' + ' '.join('%.4f' % e for e in ev) + '.'])
    it = (d.get('items') or [{}])[0]; v = np.array([float(x) for x in (it.get('vel') or [0, 0, 0])][:3]); x0 = np.array([float(x) for x in (it.get('pos') or [0, 0, 0])][:3])
    if np.any(v != 0): return _flight31(d, L, m, U, rate, x0, v, progress)
    E, r, S = L.levels(m, U if np.ndim(U) else None, rate, nlev=6)
    xa = L.W['XA'][:, 1:] - L.W['xc'][1:]; ng = 32; Rg = L.R; idx = np.clip(((xa[:, [0, 2]] + Rg) / (2 * Rg) * ng).astype(int), 0, ng - 1); F = []
    for k in range(S.shape[1]):
        gimg = np.zeros((ng, ng)); np.add.at(gimg, (idx[:, 0], idx[:, 1]), S[:, k] ** 2); F.append(gimg / max(gimg.max(), 1e-30))
    F = np.round(255 * np.sqrt(np.array(F))).astype(np.uint8); tm = list(range(len(E)))
    about = describe31(d) + ['Уровни E − m: ' + ' '.join('%.4f' % e for e in E) + '; ⟨r⟩: ' + ' '.join('%.2f' % v for v in r) + '.']
    return dict(name='срез 3+1 из порядка', N=ng, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[[0, 0, 0]] for _ in tm],
                series={'E − m (уровень)': [float(e) for e in E], '⟨r⟩ (уровень)': [float(v) for v in r]}, about=about, note='уровень → кадр; срез через ядро, вид сверху')

def _flight31(d, L, m, U, rate, x0, k0, progress=None, w=1.6, frames=40):
    """пакет во времени на срезе 3+1: частица вставлена в месте x0 (относительно ядра) с импульсом k0 — гауссов пакет на событиях среза, спроецированный на полосу мод;
    ψ(t) = e^{−iHt}ψ₀, H — та же, что для уровней (поле, тяготение, стенка). Кадры — плотность на срезе (вид сверху), ряды — расстояние до ядра и доля в полосе."""
    Vb = L.Vb; E = np.sqrt(L.k ** 2 + m * m); Uw = L.wall + (U if np.ndim(U) else 0.0)
    if rate is None: Hb = Vb.T @ (Uw[:, None] * Vb) + np.diag(E)
    else: S = Vb.T @ (np.sqrt(rate)[:, None] * Vb); Hb = S @ (E[:, None] * S) + Vb.T @ (Uw[:, None] * Vb)
    ev, EV = np.linalg.eigh(Hb); xa = L.W['XA'][:, 1:] - L.W['xc'][1:]
    psi0 = np.exp(-((xa - x0) ** 2).sum(1) / (4 * w * w) + 1j * xa @ k0); c0 = EV.T @ (Vb.T @ psi0); nrm = float(np.linalg.norm(c0)); c0 = c0 / nrm
    Tm = float({'короткое': 12.0, 'среднее': 24.0, 'длинное': 48.0}[d.get('duration', 'короткое')]); ts = np.linspace(0, Tm, frames)
    ng = 32; Rg = L.R; idx = np.clip(((xa[:, [0, 2]] + Rg) / (2 * Rg) * ng).astype(int), 0, ng - 1); F = []; dist = []
    for i, t in enumerate(ts):
        ps = Vb @ (EV @ (np.exp(-1j * ev * t) * c0)); w2 = np.abs(ps) ** 2; w2 /= w2.sum(); dist.append(float((w2 * L.rA).sum()))
        gimg = np.zeros((ng, ng)); np.add.at(gimg, (idx[:, 0], idx[:, 1]), w2); F.append(gimg)
        if progress: progress((i + 1) / frames)
    F = np.array(F); F = np.round(255 * np.sqrt(F / max(F.max(), 1e-30))).astype(np.uint8); tm = [float(t) for t in ts]
    about = describe31(d) + ['Пакет: место (%s), импульс (%s), ширина %.1f; в полосе мод — %.0f %% пакета (остальное — мельче разрешения среза).' % (', '.join('%g' % a for a in x0), ', '.join('%g' % a for a in k0), w, 100 * nrm ** 2 / float(np.linalg.norm(psi0)) ** 2)]
    return dict(name='срез 3+1: пакет во времени', N=ng, a0=None, t=tm, tm=tm, frames=_b64(F), shape=list(F.shape), nuclei=[[[0, 0, 0]] for _ in tm],
                series={'расстояние до ядра ⟨r⟩': dist}, about=about, note='срез через ядро, вид сверху; время → кадр')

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
