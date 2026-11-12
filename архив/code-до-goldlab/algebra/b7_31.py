"""Б7: нейтрино и m_b вместе — какие поля ломки дают майорановскую массу на нужном масштабе (журнал `track31-doc` §113).
Цепочка Ц2 (`b2_31`): Пати — Салам от M_R до масштаба ломки M = M_P/(2√α₄⁻¹) (Калуца — Клейн, самосогласованно), условие α_L = α_R на шаге (P-симметрия ядра).
Составы полей между M_R и шагом (3 поколения, вещественный бидублет — тень x*):
 A — дублет (4,1,2) (состояние бита); B — триплет (10,1,3) (пара ν^cν^c); C — дублеты (4,1,2)+(4,2,1) (P-симметрично); D — триплеты (10,1,3)+(10,3,1) (P-симметрично);
 E — дублет + триплет; F — D + (15,2,2) (лёгкая часть 126, расщепляет m_b и m_t).
Майорановская масса ν^c: при триплете M_ν = f·M_R (f ≤ 1); без триплета — только размерность 5: M_R²/M_ломки. Качели m_ν = m_D²/M_ν (m_D = m_t — соотношение Пати — Салама).
Для каждого состава — нужное отношение связей на шаге и плотность ρ* самодуального куба (`g3_31`), которая его даёт."""
import os, sys, math, numpy as np
from fractions import Fraction as Fr
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_31 as B
from k5b_31 import coeffs
from g3_31 import stats
from g2_31 import rho_of_r

R = {'(4,1,2)': ['F', '1', 'F'], '(4,2,1)': ['F', 'F', '1'], '(10,1,3)': ['S2', '1', 'A'], '(10,3,1)': ['S2', 'A', '1'], '(15,2,2)': ['A', 'F', 'F']}
SETS = {'A': ['(4,1,2)'], 'B': ['(10,1,3)'], 'C': ['(4,1,2)', '(4,2,1)'], 'D': ['(10,1,3)', '(10,3,1)'], 'E': ['(4,1,2)', '(10,1,3)'], 'F': ['(10,1,3)', '(10,3,1)', '(15,2,2)']}

def chain(fields):
    G = [('SU', 4), ('SU', 2), ('SU', 2)]; F = [(3, ['F', 'F', '1']), (3, ['F', '1', 'F'])]
    S = [(Fr(1, 2), ['1', 'F', 'F'])] + [(1, R[f]) for f in fields]; b, Bm = coeffs(G, F, S); M = 8e17
    for it in range(60):
        tS = math.log(M / B.MZ)
        def at(tR):
            a = B.run(B.A0, 0, tR, B.bSM, B.BSM); a4 = a[2]; aL = a[1]; aR = (a[0] - 0.4 * a4) / 0.6
            return B.run(np.array([a4, aL, aR]), tR, tS, b, Bm)
        ts = np.linspace(4, tS - 0.5, 50); v = [at(t)[1] - at(t)[2] for t in ts]; tR = None
        for i in range(len(ts) - 1):
            if v[i] * v[i + 1] <= 0: tR = brentq(lambda t: at(t)[1] - at(t)[2], ts[i], ts[i + 1]); break
        if tR is None: return None
        x = at(tR); Mn = B.MP / (2 * math.sqrt(x[0]))
        if abs(Mn / M - 1) < 1e-7: break
        M = Mn
    return B.MZ * math.exp(tR), M, x

def rho_for(t):
    edges = [(1 + 5 ** 0.5) / 2, 2.0, 5 ** 0.5, (3 + 5 ** 0.5) / 2]
    for e0, e1 in zip(edges[:-1], edges[1:]):
        a, b = rho_of_r(e0) * 1.0005, rho_of_r(e1) * 0.9995; f = lambda r: stats(r)['ratio'] - t
        if f(a) * f(b) <= 0: return brentq(f, a, b, xtol=1e-5)
    return float('nan')

if __name__ == '__main__':
    mt = 172.7
    for k, fs in SETS.items():
        r = chain(fs)
        if r is None: print('Б7. %s (%s): условие α_L = α_R на шаге не выполняется ни при каком M_R' % (k, ' + '.join(fs)), flush=True); continue
        MR, M, x = r; trip = any(f.startswith('(10') for f in fs); Mnu = MR if trip else MR ** 2 / M; mnu = mt ** 2 / Mnu * 1e9; t = x[1] / x[0]
        print('Б7. %s (%s): M_R = %.2e ГэВ, масштаб ломки %.2e ГэВ, α₄⁻¹ = %.1f; майорановская масса ν^c %s ≈ %.1e ГэВ ⇒ m_ν(m_D = m_t) ≈ %.2g эВ (опыт ~0.05); '
              'нужное отношение связей %.3f ⇒ ρ* = %.2f' % (k, ' + '.join(fs), MR, M, x[0], 'f·M_R (f = 1)' if trip else 'M_R²/M_ломки', Mnu, mnu, t, rho_for(t)), flush=True)
    print('Б7-итог. Нужно M_ν ~ 6·10¹⁴ ГэВ при m_D = m_t. Смотрим, какой состав (если какой-то) даёт его без подгонки, и согласован ли он с окном и плотностью; m_b ≠ m_t возможен только с (15,2,2) (состав F) — '
          'тогда его величина — вторая юкава (руками)', flush=True)

def s2_map(fields, s2s):
    ainv, a3 = 127.951, 0.1180; out = []
    for s2 in s2s:
        B.A0 = np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3]); r = chain(fields)
        if r: out.append((s2, r[2][1] / r[2][0], r[0]))
    B.A0 = np.array([0.6 * (1 - 0.23122) * ainv, 0.23122 * ainv, 1 / a3]); return out

if __name__ == '__main__':
    from ytop31 import gauge_at, rge
    from scipy.integrate import solve_ivp
    # дираковская масса третьего нейтрино на масштабе M_R: m_t, поднятая бегом СМ (одна петля), ×(соотношение Пати — Салама)
    g0 = gauge_at(172.7); yt0 = 0.94
    for k in ('C', 'D'):
        MR = chain(SETS[k])[0]
        sol = solve_ivp(rge, (math.log(172.7 / B.MZ), math.log(MR / B.MZ)), [*g0, yt0, 0.0], rtol=1e-9); ytR = sol.y[3, -1]; mD = ytR * 246.22 / math.sqrt(2)
        Mnu = MR if k == 'D' else MR ** 2 / chain(SETS[k])[1]
        print('Б7-нейтрино. %s: на M_R = %.1e ГэВ y_t = %.3f ⇒ m_D(ν₃) = %.0f ГэВ ⇒ m_ν ≈ %.2g эВ (f = 1; опыт ≥ 0.05 эВ — нужно f ≈ %.1f или поправки бега оператора)'
              % (k, MR, ytR, mD, mD ** 2 / Mnu * 1e9, mD ** 2 / Mnu * 1e9 / 0.05), flush=True)
    # золотой алфавит для состава D: отношение 0.786–0.845 ⇒ какой sin²θ_W
    mp = s2_map(SETS['D'], np.linspace(0.20, 0.27, 15)); rr = np.array([m[1] for m in mp]); ss = np.array([m[0] for m in mp]); o = np.argsort(rr)
    lo, hi = np.interp(0.786, rr[o], ss[o]), np.interp(0.845, rr[o], ss[o])
    print('Б7-золотой. состав D: отношение связей на шаге от sin²θ_W: %s ⇒ золотой алфавит (0.786–0.845) предсказывает sin²θ_W(M_Z) = %.4f…%.4f (опыт 0.2312)'
          % ('; '.join('%.3f→%.3f' % (s, r) for s, r, _ in mp[::3]), min(lo, hi), max(lo, hi)), flush=True)
