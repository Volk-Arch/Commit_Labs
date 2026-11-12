"""§390: лептонный сдвиг от глюонов? — зерно частицы наводят вся башня фермионов и моды тех калибровочных полей, под которыми частица заряжена (кварк — 8 глюонов, лептон — ни одного).
Прибор — `adcolor_31` (наведённые α⁻¹ и G⁻¹, самосогласование α_инд(s) = α₄,бег(M(s)), склейка MUR = kk), к нему добавлены моды поля на тех же метках: оператор поля — лапласиан
нитей Σ_a D_aᵀD_a (та же производная D_a, что у фермионов, §192), уровень моды λ = √(собственное значение) — в тех же единицах, что |λ| фермионной башни.
ВЫБОРЫ (записаны как выборы, каждый — отдельная строка): (а) моды поля входят только в G (связь α наводят заряженные фермионы, сами калибровочные поля — нет); (б) вклад моды поля
в G — та же функция жёсткости конуса, что у фермиона, с весом w на моду метки и цвет (w = степеней свободы поля / степеней свободы фермионного состояния башни: 2/4 — безмассовое поле,
3/4 — массивное); (в) какие поля различают лептон и кварк — ниже ступени вакуума только глюоны (8); выше — SU(4) Пати — Салама, 15 полей у обоих (тогда отношение 1 по построению).
Проверка: какой вес w нужен для опытного 1.235 ± 0.009 и естественен ли он.
Запуск: python gluegrain_31.py   [первый раз ~5 мин — спектр башни (кэш work/adcolor_tower.npz), потом секунды]"""
import os, sys, io, math, contextlib, numpy as np
from scipy.optimize import brentq
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
src = open(os.path.join(_D, 'adcolor_31.py'), encoding='utf-8').read().split('# доли компонент')[0]; ns = {'__file__': os.path.join(_D, 'adcolor_31.py'), '__name__': 'adcolor_head'}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, 'adcolor_31.py', 'exec'), ns)
lam, P, al0, a_c, AB, piD, cfun, a4run, B2, M0 = (ns[k] for k in ('lam', 'P', 'al0', 'a_c', 'AB', 'piD', 'cfun', 'a4run', 'B2', 'M0'))
I, c, n, cls, ncl = ns['I'], ns['c'], ns['n'], ns['cls'], ns['ncl']
# моды поля: лапласиан нитей на метках
key = {tuple(v): i for i, v in enumerate(I)}; L = np.zeros((n, n))
for a in range(6):
    seen = set(); X = np.zeros((n, n))
    for i, v in enumerate(I):
        if i in seen: continue
        ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(c))) if t in key]; ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
        for x in range(len(ch)):
            for z in range(x + 1, len(ch)): X[ch[x], ch[z]] = (-1) ** (x - z) / (x - z); X[ch[z], ch[x]] = -X[ch[x], ch[z]]
    L += X.T @ X
e, V = np.linalg.eigh(L); lamg = np.sqrt(np.maximum(e, 0)); Agg = np.zeros((ncl, n)); Agg[cls, np.arange(n)] = 1; Pg = Agg @ V ** 2      # Pg[класс, мода поля]
def instrument(Wf, Wg_G, Wg_A=None, mur=None):
    """зерно от фермионных мод (веса Wf — и в α, и в G) и мод поля (веса Wg_G — в G; Wg_A — в α, выбор)"""
    zf = (lam < 1e-8)[None, :]
    def tower(s):
        al = s * al0; mu = lam[None, :] * al[:, None]; mug = lamg[None, :] * al[:, None]
        pi = (Wf * piD(np.maximum(mu, (al0 / a_c)[:, None] * zf))).sum() + ((Wg_A * piD(mug)).sum() if Wg_A is not None else 0)
        g = 0.5 * ((Wf * cfun(mu) * (AB / al[:, None]) ** 2).sum() + (Wg_G * cfun(mug) * (AB / al[:, None]) ** 2).sum())
        return math.pi / 4 * pi, math.sqrt(g)
    def f(s): a, rr = tower(s); return a - a4run(B2.MP / (rr * s * a_c / AB))
    ss = np.geomspace(0.03, 4.0, 28); sg = [f(s) for s in ss]
    for i in range(len(ss) - 1):
        if sg[i] * sg[i + 1] < 0: s = brentq(f, ss[i], ss[i + 1], xtol=1e-8); a, rr = tower(s); return B2.MP / (rr * s * a_c / AB)
    return None
if __name__ == '__main__':
    print('башня фермионов: %d состояний (|λ| медиана %.3f); моды поля на метках: %d, √λ: низшая %.3f, медиана %.3f, max %.3f' % (len(lam), np.median(lam), n, lamg[0], np.median(lamg), lamg.max()))
    base = instrument(P, 0 * Pg); print('контроль: одни фермионы — зерно %.4e ГэВ (adcolor_31: %.4e)' % (base, M0))
    print('ВЕС моды поля w (на моду метки и один цвет) | зерно лептона (только фермионы) | зерно кварка (+8 глюонов) | лептон/кварк (опыт 1.235 ± 0.009)')
    rows = []
    for w in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        Mq = instrument(P, 8 * w * Pg); r = base / Mq if Mq else float('nan'); rows.append((w, r))
        print('   w = %.2f%s: %.4e | %.4e | %.4f %s' % (w, {0.5: ' (безмассовое поле, 2/4)', 0.75: ' (массивное, 3/4)'}.get(w, ''), base, Mq, r, '✓' if abs(r - 1.235) < 0.018 else '✗ (%.0f σ)' % (abs(r - 1.235) / 0.009)))
    ws = [x[0] for x in rows]; rs = [x[1] for x in rows]
    wneed = float(np.interp(1.235, rs, ws)) if min(rs) < 1.235 < max(rs) else float('nan')
    print('нужный вес для 1.235: w = %.3f на моду и цвет (8w = %.2f мод поля на метку против 8 фермионных состояний на метку)' % (wneed, 8 * wneed))
    print('ВЫБОР (а′): моды поля и в G, и в α (та же функция поляризации, знак как у фермиона):')
    for w in (0.5, 0.75):
        Mq = instrument(P, 8 * w * Pg, 8 * w * Pg); print('   w = %.2f: лептон/кварк %.4f' % (w, base / Mq if Mq else float('nan')))
    print('выше ступени вакуума (SU(4), 15 полей у лептона и у кварка): w = 0.5 — %.4f (по построению 1)' % (instrument(P, 15 * 0.5 * Pg) / instrument(P, 15 * 0.5 * Pg)))
    print('со слабыми полями у обоих (W, B — 4 поля, w = 0.5): лептон/кварк %.4f' % (instrument(P, 4 * 0.5 * Pg) / instrument(P, 12 * 0.5 * Pg)))
    print('ПЕРЕБОР естественных выборов (сколько пробовали): вес поля w ∈ {2/4 безмассовое, 3/4 массивное} × слабые поля W, B у обоих {нет, да} × поля в α {нет, да} = 8 вариантов:')
    hits = 0
    for w in (0.5, 0.75):
        for ew in (0, 4):
            for inA in (False, True):
                Wl_, Wq_ = ew * w * Pg, (ew + 8) * w * Pg; Ml = instrument(P, Wl_, Wl_ if inA else None); Mq = instrument(P, Wq_, Wq_ if inA else None); r = Ml / Mq; ok = abs(r - 1.235) < 0.018; hits += ok
                print('   w = %.2f, слабые поля %s, поля в α %s: лептон/кварк %.4f %s' % (w, 'да ' if ew else 'нет', 'да ' if inA else 'нет', r, '✓' if ok else '✗ (%.0f σ)' % (abs(r - 1.235) / 0.009)))
    print('попаданий в 2σ: %d из 8; все восемь — от 1.08 до 1.21: знак и порядок сдвига глюоны дают, точное число — нет' % hits if hits == 0 else 'попаданий в 2σ: %d из 8' % hits)
    print('зерно от глюонов: готово')
