"""Таблицы для «прибора связей» на странице лаборатории (журнал `track31-doc` §107): по семействам окна тонких — отношение α_тонк/α_толст, алфавит, ⟨y′²⟩, шаги ā₄ и a как функции ρ
(`g1_31.ratio`, `g3_31.stats`-подобно); отображение «отношение на шаге → sin²θ_W(M_Z), M_R, масштаб ломки, α₄⁻¹» по цепочке Ц2 (дублет и триплет, `b2_31`). Пишет work/couplings.json."""
import os, sys, json, math, numpy as np
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_31 as B
from b3_31 import numbers
from g2_31 import r_of_rho

def fam_stats(rho, fam, w=None, k=6):
    r = r_of_rho(rho)
    if fam == 'K1': c, cp = numbers(-w / 2, w / 2, -r, r)
    elif fam in ('K2', 'S1'): c, cp = numbers(-r, r, -r, r)
    else:
        c, cp = numbers(-r, r, -r, r); keep = cp ** 2 + c ** 2 <= r * r; c, cp = c[keep], cp[keep]
    m = len(c)
    if m ** k > 2.5e7 or m < 2: return None
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1)
    if fam == 'S2': Q = Q + (c[I] ** 2).sum(1)
    ok = Q < r * r
    if fam == 'S1': ok &= (c[I] ** 2).sum(1) <= r * r
    I = I[ok]; R2 = r * r - Q[ok]; V = R2 ** 2; Z = V.sum()
    if len(I) < 2: return None
    x2 = (V * R2).sum() / 6 / Z; y2 = (V[:, None] * cp[I] ** 2).sum() / k / Z
    rho4 = (math.pi ** 2 / 2) * Z / 25; rho_l = (math.pi ** 2 / 2) * r ** 4 / 25
    return dict(rho=round(float(rho), 5), alph=int(m), ratio=round(float(x2 / y2), 5), y2=round(float(y2), 5), a4=round(float(rho4 ** -0.25), 5), a=round(float(rho_l ** -0.25), 5))

def chain_map(brk):
    out = []; ainv, a3 = 127.951, 0.1180
    for s2 in np.linspace(0.15, 0.27, 41):
        B.A0 = np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3]); M = 8e17; ok = True
        for it in range(40):
            r = B.chain_ps(math.log(M / B.MZ), brk, Fr(1, 2))
            if r is None: ok = False; break
            MR, x = r; Mn = B.MP / (2 * math.sqrt(x[0]))
            if abs(Mn / M - 1) < 1e-7: break
            M = Mn
        if ok: out.append(dict(s2=round(float(s2), 5), ratio=round(float(x[1] / x[0]), 5), MR=float('%.3e' % MR), M=float('%.3e' % M), a4inv=round(float(x[0]), 3)))
    B.A0 = np.array([0.6 * (1 - 0.23122) * ainv, 0.23122 * ainv, 1 / a3]); return out

if __name__ == '__main__':
    rhos = np.geomspace(0.1, 20, 70)
    fams = {'K2': ('самодуальный куб', None), 'K1a': ('слой-куб w = 2', 2.0), 'K1b': ('слой-куб w = 3.4', 3.4), 'S1': ('самодуальный шар в мире', None), 'S2': ('один шар R¹⁶', None)}
    data = {'families': {}, 'chain': {}, 'target': dict(s2=0.23122, ratio=0.8615, rho_star=1.126), 'ref': '§96–105'}
    for key, (nm, w) in fams.items():
        fam = 'K1' if key.startswith('K1') else key; pts = [p for p in (fam_stats(r_, fam, w) for r_ in rhos) if p]
        data['families'][key] = dict(name=nm, pts=pts); print('таблица: %s — %d точек' % (nm, len(pts)), flush=True)
    for brk in ('дублет', 'триплет'):
        data['chain'][brk] = chain_map(brk); print('цепочка Ц2, %s: %d точек' % (brk, len(data['chain'][brk])), flush=True)
    import b7_31 as B7                                                          # пара ν^cν^c P-симметрично (§113)
    pts = []; ainv, a3 = 127.951, 0.1180
    for s2 in np.linspace(0.15, 0.30, 46):
        B.A0 = np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3]); r = B7.chain(B7.SETS['D'])
        if r: pts.append(dict(s2=round(float(s2), 5), ratio=round(float(r[2][1] / r[2][0]), 5), MR=float('%.3e' % r[0]), M=float('%.3e' % r[1]), a4inv=round(float(r[2][0]), 3)))
    B.A0 = np.array([0.6 * (1 - 0.23122) * ainv, 0.23122 * ainv, 1 / a3]); data['chain']['пара'] = pts; print('цепочка Ц2, пара: %d точек' % len(pts), flush=True)
    data['targets'] = {'дублет': dict(ratio=0.8615, rho=1.126), 'триплет': dict(ratio=0.939, rho=None), 'пара': dict(ratio=0.793, rho=0.24)}
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'couplings.json')
    json.dump(data, open(fn, 'w', encoding='utf-8'), ensure_ascii=False); print('записано:', os.path.abspath(fn), os.path.getsize(fn), 'байт', flush=True)
