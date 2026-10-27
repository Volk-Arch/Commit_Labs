"""Д1-связь-2: (1) заряды по модам точно — SU(2)_L видит только тонкую киральность «+» каждой моды (16 из 32: (4,2,1) — Γ₇ = +), SU(2)_R — «−»: α_L⁻¹, α_R⁻¹ по ⟨P±⟩
каждой моды; P-симметрия на шаге требует α_L = α_R; (2) α и G из одного варианта метрологии; (3) нелинейная самосогласованность вместо линейки: масштаб решётки башни s·a_ℓ —
неизвестный; при каждом s башня даёт α_инд(s) (на масштабе обрезки) и ā₄/ℓ_P(s) ⇒ масштаб обрезки в ГэВ M(s) = M_P·ℓ_P/(s·a_c); условие α_инд(s) = α₄,бег(M(s)) (бег цепочки D
от M_R вверх, две петли) — одно уравнение на s, без Калуцы — Клейна; проверка — шаг ā₄/ℓ_P(s*) против 4.43 (Калуца — Клейн) (журнал `track31-doc` §148)."""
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
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
G7d = None
for M in [float(x) for x in os.environ.get('MS', '11.7195,4.7653').split(',')]:
    lamL = []; PP = []; PL = []
    for kk, (h0, g7, vp) in blk.items():
        Hs = h0 - M * g7 - eb * vp; e, Us = la.eigh((Hs + Hs.conj().T) / 2); Bk = Bs[kk]
        chi = np.real(np.einsum('ik,ij,jk->k', Us.conj(), g7, Us))                      # ⟨Γ₇⟩ каждой моды (Γ₇ сохраняет сектор)
        for c0 in range(0, Us.shape[1], 128):
            V = Bk @ Us[:, c0:c0 + 128]; PP.append(Agg @ (np.abs(V) ** 2).reshape(n, d, -1).sum(1)); lamL.append(np.abs(e[c0:c0 + 128])); PL.append(chi[c0:c0 + 128])
    P = np.hstack(PP); lam = np.concatenate(lamL); chi = np.concatenate(PL); Pp = (1 + chi) / 2; Pm = (1 - chi) / 2
    def tower(s, muR=1.0):
        al = s * al0; mu = lam[None, :] * al[:, None]
        pi = (P * piD(np.maximum(mu, muR))).sum(0)                                       # на состояние
        aL = math.pi / 4 * (2 * Pp * pi).sum(); aR = math.pi / 4 * (2 * Pm * pi).sum(); aA = math.pi / 4 * pi.sum()
        g = 0.5 * (P * cfun(mu) * (AB / al[:, None]) ** 2).sum(); return aA, aL, aR, math.sqrt(g)
    print('M = %.4f: Σ⟨Γ₇⟩ = %.1f (из %d); средняя |⟨Γ₇⟩| = %.3f' % (M, chi.sum(), len(chi), np.abs(chi).mean()), flush=True)
    rows = []
    for s in SS:
        aA, aL, aR, rr = tower(s); Mcut = B2.MP * (AB / rr) / (s * a_c) if False else B2.MP / (rr * s * a_c / AB)
        a4b, aLb = a4run(Mcut); rows.append((s, aA, aL, aR, rr, Mcut, a4b))
        print('  s = %.1f: α⁻¹ (среднее/L/R) = %.1f / %.1f / %.1f; ā₄/ℓ_P = %.2f; обрезка M = %.2e ГэВ; бег даёт там α₄⁻¹ = %.2f' % (s, aA, aL, aR, rr, Mcut, a4b), flush=True)
    f = lambda s: (lambda t: t[0] - a4run(B2.MP / (t[3] * s * a_c / AB))[0])(tower(s))
    sg = [f(s) for s in SS]; ss = SS; sol = None
    for i in range(len(ss) - 1):
        if sg[i] * sg[i + 1] < 0: sol = brentq(f, ss[i], ss[i + 1], xtol=1e-4); break
    if sol:
        aA, aL, aR, rr = tower(sol); Mc = B2.MP / (rr * sol * a_c / AB)
        print('Д1-связь-2-итог. M = %.4f: самосогласование s* = %.3f ⇒ ā₄/ℓ_P = %.2f (Калуца — Клейн 4.43), обрезка %.2e ГэВ, α⁻¹ = %.1f (L %.1f, R %.1f; P-симметрия: L/R = %.3f)'
              % (M, sol, rr, Mc, aA, aL, aR, aL / aR), flush=True)
    else:
        print('Д1-связь-2-итог. M = %.4f: самосогласованного s на %.2f…%.1f нет (разности: %s)' % (M, SS[0], SS[-1], ' '.join('%.1f' % x for x in sg)), flush=True)
