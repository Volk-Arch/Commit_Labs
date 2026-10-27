"""АД (журнал `track31-doc` §205): башня Калуцы — Клейна из **оператора из порядка** (§192: счётная координата вдоль нити, синк-производная, без Вильсона и без M) вместо башни Вильсона с массой стенки
(§144–148). Тот же расчёт, что `alpha2_31`: заряды по модам (α_L, α_R), наведённые α и G одной метрологией, нелинейная самосогласованность α_инд(s) = α₄,бег(M(s)) ⇒ обрезка в ГэВ (A1), α (A3), ā₄/ℓ_P (Д2)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
from scipy.optimize import brentq
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
T0 = time.time(); AB = 0.178; SS = tuple(float(x) for x in os.environ.get('SS', '0.12,0.18,0.25,0.35,0.5,0.7,1.0,1.4,2.0,2.8').split(','))
MV = np.array([0.4, 0.5, 0.8, 1, 1.5, 2, 3, 4, 6, 10]); PV = np.array([0.01510, 0.01141, 0.00683, 0.00495, 0.00259, 0.00154, 0.00067, 0.00035, 0.00012, 0.00003])
def piD(mu):
    mu = np.asarray(mu, float); lo = PV[0] + np.log(MV[0] / np.maximum(mu, 1e-9)) / (6 * math.pi ** 2)
    hi = np.exp(np.interp(np.minimum(mu, 10), MV, np.log(PV))) * np.where(mu > 10, (10 / np.maximum(mu, 1e-9)) ** 2, 1)
    return np.where(mu < MV[0], lo, hi)
MF = np.array([0.05, 0.5, 1, 1.5, 2, 3, 4, 6, 10]); CF = np.array([0.362, 0.2353, 0.1492, 0.1019, 0.0733, 0.0422, 0.0267, 0.0128, 0.0044])
def cfun(mu): mu = np.asarray(mu, float); return np.where(mu <= 10, np.exp(np.interp(mu, MF, np.log(CF))), CF[-1] * (10 / np.maximum(mu, 1e-9)) ** 2)
from k10_31 import thin_set
r, c, cp, I, w = thin_set(0.24); n = len(I); a_c = AB * (w.sum() / w.max()) ** 0.25
wk, cls = np.unique(np.round(w / w.max(), 10), return_inverse=True); al0 = a_c * (1 / wk) ** 0.25          # классы меток по весу: шаг слоя зависит только от веса
Agg = np.zeros((len(wk), n)); Agg[cls, np.arange(n)] = 1.0
# бег цепочки D (Пати — Салам с парой (10,1,3)+(10,3,1)): связи на шаге и коэффициенты
import b7_31 as B7, b2_31 as B2
from fractions import Fraction as Fr
from k5b_31 import coeffs
MR, Mst, xst = B7.chain(B7.SETS['D'])
G_ = [('SU', 4), ('SU', 2), ('SU', 2)]; F_ = [(3, ['F', 'F', '1']), (3, ['F', '1', 'F'])]; S_ = [(Fr(1, 2), ['1', 'F', 'F'])] + [(1, B7.R[f]) for f in B7.SETS['D']]
bPS, BPS = coeffs(G_, F_, S_)
def a4run(M):
    x = B2.run(np.array(xst), math.log(Mst / B2.MZ), math.log(M / B2.MZ), bPS, BPS); return x[0], x[1]
print('цепочка D: M_R = %.2e, шаг Калуцы — Клейна %.2e ГэВ, α₄⁻¹ = %.2f, α_L⁻¹ = %.2f; α₄⁻¹ при 10¹⁷ / 10¹⁸ / 10¹⁹ ГэВ: %.2f / %.2f / %.2f'
      % (MR, Mst, xst[0], xst[1], a4run(1e17)[0], a4run(1e18)[0], a4run(1e19)[0]), flush=True)
if os.environ.get('LOAD'):
    z_ = np.load(os.path.join(_D, '..', '..', 'work', 'ad_tower.npz')); lam, chi, P = z_['lam'], z_['chi'], z_['P']; Pp = (1 + chi) / 2; Pm = (1 - chi) / 2
else:
    exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
    TAU = (1 + 5 ** 0.5) / 2; ab = np.abs(Y)
    key = {tuple(v): i for i, v in enumerate(I)}; Ds = []
    for a in range(6):
        rows, cols, vals = [], [], []; seen = set()
        for i, v in enumerate(I):
            if i in seen: continue
            ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for z, q in enumerate(ch):
                    if x != z: rows.append(p); cols.append(q); vals.append((-1) ** (x - z) / (x - z))
        Ds.append(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))
    Hn = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); Hn = (Hn + Hn.conj().T) / 2
    print('оператор из порядка: ненулевых %d   %.0f с' % (Hn.nnz, time.time() - T0), flush=True)
    lamL = []; PP = []; PL = []; nz = 0
    for kk, B in Bs.items():
        h = (B.conj().T @ (Hn @ B)).toarray(); g = (B.conj().T @ (G7 @ B)).toarray(); h = (h + h.conj().T) / 2
        e, Us = la.eigh(h); nz += int((np.abs(e) < 1e-8).sum())
        chi = np.real(np.einsum('ik,ij,jk->k', Us.conj(), g, Us))
        for c0 in range(0, Us.shape[1], 128):
            V = B @ Us[:, c0:c0 + 128]; PP.append(Agg @ (np.abs(V) ** 2).reshape(n, d, -1).sum(1)); lamL.append(np.abs(e[c0:c0 + 128])); PL.append(chi[c0:c0 + 128])
    P = np.hstack(PP); lam = np.concatenate(lamL); chi = np.concatenate(PL); Pp = (1 + chi) / 2; Pm = (1 - chi) / 2
    print('спектр: состояний %d, нулей %d; |λ|: медиана %.3f, max %.3f; доли |λ| < 0.5 / 1 / 2: %.3f / %.3f / %.3f; Σ⟨Γ₇⟩ = %.1f   %.0f с'
          % (len(lam), nz, np.median(lam), lam.max(), (lam < 0.5).mean(), (lam < 1).mean(), (lam < 2).mean(), chi.sum(), time.time() - T0), flush=True)
    np.savez(os.path.join(_D, '..', '..', 'work', 'ad_tower.npz'), lam=lam, chi=chi, P=P, wk=wk)
_mr = os.environ.get('MUR', 'kk')
# MUR=auto: склейка «башня сверху / бег СМ снизу» на том же масштабе, где читается α₄,бег, — на обрезке M(s) = 1/(s·a_c); в единицах шага класса al = s·al0 это μ_R = al0/a_c = (w_max/w_k)^¼ — не ручка
MUR = (al0 / a_c)[:, None] if _mr == 'auto' else (None if _mr == 'kk' else float(_mr))
# MUR=kk: склейку на обрезке проходят только нулевые моды (их бег ниже обрезки — бег СМ); массивные моды башни входят со своей массой (порог сам), без ручки
if _mr == 'kk': MUR = (al0 / a_c)[:, None] * (lam < 1e-8)[None, :]          # по умолчанию
def tower(s, muR=MUR):
    al = s * al0; mu = lam[None, :] * al[:, None]
    pi = (P * piD(np.maximum(mu, muR))).sum(0)
    aL = math.pi / 4 * (2 * Pp * pi).sum(); aR = math.pi / 4 * (2 * Pm * pi).sum(); aA = math.pi / 4 * pi.sum()
    g = 0.5 * (P * cfun(mu) * (AB / al[:, None]) ** 2).sum(); return aA, aL, aR, math.sqrt(g)
for s in SS:
    aA, aL, aR, rr = tower(s); Mcut = B2.MP / (rr * s * a_c / AB); a4b, aLb = a4run(Mcut)
    print('  s = %.2f: α⁻¹ (среднее/L/R) = %.1f / %.1f / %.1f; ā₄/ℓ_P = %.2f; обрезка M = %.2e ГэВ; бег даёт там α₄⁻¹ = %.2f' % (s, aA, aL, aR, rr, Mcut, a4b), flush=True)
f = lambda s: (lambda t: t[0] - a4run(B2.MP / (t[3] * s * a_c / AB))[0])(tower(s))
sg = [f(s) for s in SS]; sol = None
for i in range(len(SS) - 1):
    if sg[i] * sg[i + 1] < 0: sol = brentq(f, SS[i], SS[i + 1], xtol=1e-4); break
if sol:
    aA, aL, aR, rr = tower(sol); Mc = B2.MP / (rr * sol * a_c / AB)
    print('АД-итог: самосогласование s* = %.3f ⇒ ā₄/ℓ_P = %.2f (Калуца — Клейн 4.43), обрезка %.2e ГэВ, α⁻¹ = %.1f (L %.1f, R %.1f; L/R = %.3f)' % (sol, rr, Mc, aA, aL, aR, aL / aR), flush=True)
else:
    print('АД-итог: самосогласованного s на %.2f…%.1f нет (разности: %s)' % (SS[0], SS[-1], ' '.join('%.1f' % x for x in sg)), flush=True)
print('готово   %.0f с' % (time.time() - T0))
