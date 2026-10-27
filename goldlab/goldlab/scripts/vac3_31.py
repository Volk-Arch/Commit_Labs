"""К7м: нелинейный вакуум спаривания по плоскостям — точная энергия моря −½Σ|λ| тонкого фермиона (6 осей, 64 сектора) как функция сил спаривания ε₀, ε₁, ε₂ далеко за
линейным порядком §138 (журнал `track31-doc` §150). Общий ε имеет огромный «головастик» (линейный член от всей башни ~ −5700 на единицу ε) — поэтому
среднее фиксируется (0.01, точка тройки), а изучаются направления расщепления; минимум V с ценой Σε²/(2G) печатается только при заданном GS (по умолчанию нет — он уходит в головастик). Член ε_j·(y²_{2j}y²_{2j+1} − ср.)·Γ₇ цветобезопасен (§138, §141) и сохраняет повороты на 90° ⇒ сектора. Масса стенки — точка тройки
M = 11.7195 (при ε = 0.01 во всех плоскостях). Печать: энергия по общему ε и по направлениям расщепления (1,1,−2) и (1,−1,0); массы трёх видов; затем минимум
V(ε) = E(ε) + Σε_j²/(2G) по ε при разных G (связь четырёхфермионного взаимодействия, порождающего конденсат) и узор масс в минимуме."""
import os, sys, math, time, json, numpy as np, scipy.linalg as la
from scipy.optimize import minimize
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
T0 = time.time()
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
Mw = float(os.environ.get('MW', '11.7195'))
Pj = []
for j in range(3):
    p_ = Y[:, 2*j]**2 * Y[:, 2*j+1]**2; Pj.append((sp.kron(sp.diags(p_ - p_.mean()), sp.identity(d)) @ G7).tocsr())
blkP = {kk: [(B.conj().T @ (P_ @ B)).toarray() for P_ in Pj] for kk, B in Bs.items()}
for kk in list(blk): blk[kk] = (blk[kk][0], blk[kk][1], None)                                  # память: член спаривания — через blkP
spec_of = {kk: [j for j in range(3) if kk[j] in (3, 5)] for kk in blk}
cache = {}
def evalE(eps):
    key = tuple(np.round(eps, 7))
    if key in cache: return cache[key]
    E = 0.0; low = {0: 1e9, 1: 1e9, 2: 1e9}
    for kk, (h0, g7, _) in blk.items():
        Hs = h0 - Mw * g7 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); ev = la.eigvalsh((Hs + Hs.conj().T) / 2)
        E += -0.5 * np.abs(ev).sum(); s_ = spec_of[kk]
        if len(s_) == 1: low[s_[0]] = min(low[s_[0]], np.abs(ev).min())
    cache[key] = (E, [low[0], low[1], low[2]]); return cache[key]
E0, m0 = evalE(np.array([0.01, 0.01, 0.01])); print('опора ε = 0.01·(1,1,1): массы видов %s   %.0f с' % (' '.join('%.1e' % x for x in m0), time.time() - T0), flush=True)
out = {'common': [], 'split112': [], 'split110': []}
for eb_ in [float(x) for x in os.environ.get('EBS', '-0.2,-0.1,0,0.01,0.05,0.1,0.2,0.4').split(',')]:
    E, m = evalE(np.array([eb_] * 3)); out['common'].append((eb_, E - E0, m))
    print('общее ε = %+.3f: ΔE = %+.5f; массы видов %s   %.0f с' % (eb_, E - E0, ' '.join('%.2e' % x for x in m), time.time() - T0), flush=True)
for nm, u in (('split112', np.array([1, 1, -2]) / math.sqrt(6)), ('split110', np.array([1, -1, 0]) / math.sqrt(2))):
    for dl in [float(x) for x in os.environ.get('DLS', '0.005,0.02,0.05,0.1,0.2,0.3').split(',')]:
        E, m = evalE(0.01 + dl * u); out[nm].append((dl, E - E0, m))
        print('%s: |Δ| = %.3f: ΔE = %+.5f; массы видов %s   %.0f с' % (nm, dl, E - E0, ' '.join('%.2e' % x for x in m), time.time() - T0), flush=True)
json.dump(out, open(os.path.join(_D, '..', '..', 'work', 'vac3_scan.json'), 'w'))
# минимум V = E + Σε²/(2G)
for Gc in [float(x) for x in os.environ.get('GS', '').split(',') if x]:
    best = None
    for start in (np.array([0.05, 0.05, 0.05]), np.array([0.1, 0.0, 0.0]), np.array([0.08, 0.08, -0.02]), np.array([0.12, 0.04, 0.0])):
        f = lambda e: evalE(e)[0] - E0 + (e ** 2).sum() / (2 * Gc)
        r_ = minimize(f, start, method='Nelder-Mead', options={'xatol': 2e-3, 'fatol': 1e-5, 'maxfev': 60})
        if best is None or r_.fun < best.fun: best = r_
    e = best.x; m = evalE(e)[1]; ms = np.sort(m)
    print('G = %.3f: минимум V при ε = (%.4f, %.4f, %.4f), V = %+.5f; массы видов %s; отношения крайних %.1f   %.0f с'
          % (Gc, *e, best.fun, ' '.join('%.2e' % x for x in m), ms[-1] / max(ms[0], 1e-12), time.time() - T0), flush=True)
print('К7м-итог. готово')
