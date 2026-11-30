"""БЕГ СТАНДАРТНОЙ МОДЕЛИ И ПАТИ — САЛАМА — готовая физика одним модулем (вместо копий в k5b_31, b2_31, b7_31, running_31, higgs_lambda0_31, ewscale_31, ytop31, lepnu_31 и таблицы physics/reference).
Здесь нет ни одного числа кристалла: только известные уравнения бега и опытные входы. Кристалл приходит снаружи — масштабом обрезки или составом полей.
  1. Коэффициенты бета-функций из состава полей (Мачачек — Вон; вейлевские фермионы и комплексные скаляры): coeffs.
  2. Калибровочные связи, две петли: СМ от M_Z (A0), цепочки лево-правая и Пати — Салама с условиями на шаге (chain_lr, chain_ps, meet_lr, meet_ps) и цепочка
     Пати — Салама с самосогласованным масштабом Калуцы — Клейна M = M_P/(2√α₄⁻¹) (ps_chain; составы полей ломки PS_FIELDS, PS_SETS — §113).
  3. Юкавы трёх поколений, одна петля, диагонально (yukawa_masses — m(μ) = y(μ)·v/√2, §299).
  4. Топ и самодействие λ: полные две петли и ведущие три (NNLO), входы при μ = M_t — подгонки Buttazzo и др. 2013 (beta_sm, run_sm, lam_at, mh_pole, lam_zero_scale; §471, §506).
  5. Топ на одной петле в одношаговых калибровочных связях (yt_down) и две оценки масштаба слабой ломки от обрезки Λ (weak_scale; §444).
  6. Оператор Вайнберга от M_R до M_Z (weinberg_ratio; §483).
  7. Опытная таблица бегущих юкав СМ (две петли, M_Z … 10¹⁶ ГэВ — Antusch, Maurer 2013): lg, T, err, Y, Yx, vMZ, mMZ."""
import math
import numpy as np
from fractions import Fraction as Fr
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve, brentq

# ---------- 1. коэффициенты из состава полей ----------
def casimir_su(N, rep):
    return {'1': (0, 0), 'F': (Fr(N * N - 1, 2 * N), Fr(1, 2)), 'A': (Fr(N), Fr(N)), 'S2': (Fr((N - 1) * (N + 2), N), Fr(N + 2, 2))}[rep]   # (C2, индекс Дынкина)

def coeffs(groups, fermions, scalars):
    """groups: [('SU', N) | ('U1', норм)]; поле: (кратность, [rep_i или заряд для U1]); возвращает b, B (dα⁻¹/dt = −b/2π − Σ B_ij α_j/8π²)."""
    n = len(groups); b = np.zeros(n); B = np.zeros((n, n))
    def CS(i, r):
        kind, N = groups[i]
        if kind == 'U1': y2 = Fr(r) * Fr(r) * N; return y2, y2
        return casimir_su(N, r)
    def dim(i, r):
        kind, N = groups[i]
        if kind == 'U1': return 1
        return {'1': 1, 'F': N, 'A': N * N - 1, 'S2': N * (N + 1) // 2}[r]
    CG = [Fr(0) if g[0] == 'U1' else Fr(g[1]) for g in groups]
    for i in range(n): b[i] += float(Fr(-11, 3) * CG[i]); B[i, i] += float(Fr(-34, 3) * CG[i] ** 2)
    for mult, reps, w in [(m, r, 'f') for m, r in fermions] + [(m, r, 's') for m, r in scalars]:
        for i in range(n):
            C_i, S_i = CS(i, reps[i]); Sfull = S_i * np.prod([dim(j, reps[j]) for j in range(n) if j != i])
            if w == 'f': b[i] += float(Fr(2, 3) * Sfull * mult); B[i, i] += float(Fr(10, 3) * CG[i] * Sfull * mult)
            else: b[i] += float(Fr(1, 3) * Sfull * mult); B[i, i] += float(Fr(2, 3) * CG[i] * Sfull * mult)
            for j in range(n):
                C_j, _ = CS(j, reps[j]); B[i, j] += float((2 if w == 'f' else 4) * C_j * Sfull * mult)
    return b, B
SM = [('U1', Fr(3, 5)), ('SU', 2), ('SU', 3)]                                             # заряд Y в обычной нормировке; √(3/5) — в группе
SMf = [(3, [Fr(1, 6), 'F', 'F']), (3, [Fr(-2, 3), '1', 'F']), (3, [Fr(1, 3), '1', 'F']), (3, [Fr(-1, 2), 'F', '1']), (3, [Fr(1), '1', '1'])]
SMs = [(1, [Fr(1, 2), 'F', '1'])]

# ---------- 2. калибровочные связи, две петли ----------
MZ, ainv, s2, a3 = 91.1876, 127.951, 0.23122, 0.1180
A0 = np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3])                               # α₁⁻¹ (норм. 5/3), α₂⁻¹, α₃⁻¹ при M_Z
bSM = np.array([41 / 10, -19 / 6, -7]); BSM = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12], [11 / 10, 9 / 2, -26]])
MP = 1.22089e19

def run(ai0, t0, t1, b, B):
    """α⁻¹ от t0 до t1 (t = ln(μ/M_Z)), две петли."""
    f = lambda t, ai: -(b + B @ (1 / ai) / (4 * math.pi)) / (2 * math.pi)
    return solve_ivp(f, (t0, t1), ai0, rtol=1e-10, atol=1e-12).y[:, -1]

def lr_coeffs(breaker, bidoublet):
    """лево-правая ступень: группы [U(1)_{B−L} (норм. 3/8), SU(2)_L, SU(2)_R, SU(3)]; поле ломки SU(2)_R — дублет или триплет."""
    G = [('U1', Fr(1)), ('SU', 2), ('SU', 2), ('SU', 3)]
    F = [(3, [Fr(1, 3), 'F', '1', 'F']), (3, [Fr(-1, 3), '1', 'F', 'F']), (3, [Fr(-1), 'F', '1', '1']), (3, [Fr(1), '1', 'F', '1'])]
    S = [(bidoublet, [Fr(0), 'F', 'F', '1'])]
    S.append((1, [Fr(1), '1', 'F', '1']) if breaker == 'дублет' else (1, [Fr(2), '1', 'A', '1']))
    b, B = coeffs(G, F, S); k = 3 / 8; b[0] *= k; B[0, :] *= k; B[:, 0] *= k
    return b, B

def ps_coeffs(breaker, bidoublet):
    G = [('SU', 4), ('SU', 2), ('SU', 2)]; F = [(3, ['F', 'F', '1']), (3, ['F', '1', 'F'])]
    S = [(bidoublet, ['1', 'F', 'F'])] + ([(1, ['F', '1', 'F'])] if breaker == 'дублет' else [(1, ['S2', '1', 'A'])])
    return coeffs(G, F, S)

def chain_lr(tS, breaker, bid):
    """СМ до M_R, лево-правая до шага tS; условия на шаге α_L = α_R и α₃ = α̃_BL ⇒ (M_R, [α̃_BL⁻¹, α_L⁻¹, α_R⁻¹, α₃⁻¹] на шаге)."""
    b, B = lr_coeffs(breaker, bid)
    def eqs(v):
        tR, aR = v; a = run(A0, 0, tR, bSM, BSM); aBL = (a[0] - 0.6 * aR) / 0.4
        x = run(np.array([aBL, a[1], aR, a[2]]), tR, tS, b, B); return [x[1] - x[2], x[3] - x[0]]
    best = None
    for tR0 in np.linspace(5, tS - 1, 12):
        for aR0 in (20.0, 40.0, 60.0):
            sol, info, ier, msg = fsolve(eqs, [tR0, aR0], full_output=True)
            if ier == 1 and 0 < sol[0] < tS and np.max(np.abs(eqs(sol))) < 1e-6: best = sol; break
        if best is not None: break
    if best is None: return None
    tR, aR = best; a = run(A0, 0, tR, bSM, BSM); aBL = (a[0] - 0.6 * aR) / 0.4; x = run(np.array([aBL, a[1], aR, a[2]]), tR, tS, b, B)
    return MZ * math.exp(tR), x

def chain_ps(tS, breaker, bid):
    """СМ до M_R, Пати — Салам до шага tS; условие α_L = α_R на шаге ⇒ (M_R, [α₄⁻¹, α_L⁻¹, α_R⁻¹] на шаге)."""
    b, B = ps_coeffs(breaker, bid)
    def at(tR):
        a = run(A0, 0, tR, bSM, BSM); a4 = a[2]; aL = a[1]; aR = (a[0] - 0.4 * a4) / 0.6
        return run(np.array([a4, aL, aR]), tR, tS, b, B)
    ts = np.linspace(2, tS - 0.5, 60); v = [at(t)[1] - at(t)[2] for t in ts]
    for i in range(len(ts) - 1):
        if v[i] * v[i + 1] <= 0:
            tR = brentq(lambda t: at(t)[1] - at(t)[2], ts[i], ts[i + 1]); return MZ * math.exp(tR), at(tR)
    return None

def meet_lr(breaker, bid):
    """лево-правая, три условия на шаге (α_L = α_R, α₃ = α̃_BL, α₃ = α_L) ⇒ (M_R, M_шаг, α⁻¹ на шаге) — без входов, кроме опыта при M_Z."""
    b, B = lr_coeffs(breaker, bid)
    def eqs(v):
        tR, aR, tS = v; a = run(A0, 0, tR, bSM, BSM); aBL = (a[0] - 0.6 * aR) / 0.4
        x = run(np.array([aBL, a[1], aR, a[2]]), tR, tS, b, B); return [x[1] - x[2], x[3] - x[0], x[3] - x[1]]
    for tR0 in np.linspace(5, 35, 13):
        for tS0 in (30.0, 34.0, 38.0):
            for aR0 in (30.0, 50.0):
                sol, info, ier, msg = fsolve(eqs, [tR0, aR0, tS0], full_output=True)
                if ier == 1 and 0 < sol[0] < sol[2] < 50 and max(abs(e) for e in eqs(sol)) < 1e-6:
                    tR, aR, tS = sol; a = run(A0, 0, tR, bSM, BSM); aBL = (a[0] - 0.6 * aR) / 0.4; x = run(np.array([aBL, a[1], aR, a[2]]), tR, tS, b, B)
                    return MZ * math.exp(tR), MZ * math.exp(tS), x[1]
    return None

def meet_ps(breaker, bid):
    b, B = ps_coeffs(breaker, bid)
    def at(tR, tS):
        a = run(A0, 0, tR, bSM, BSM); a4 = a[2]; aL = a[1]; aR = (a[0] - 0.4 * a4) / 0.6; return run(np.array([a4, aL, aR]), tR, tS, b, B)
    def eqs(v): x = at(*v); return [x[1] - x[2], x[0] - x[1]]
    for tR0 in np.linspace(5, 35, 13):
        for tS0 in (30.0, 34.0, 38.0):
            sol, info, ier, msg = fsolve(eqs, [tR0, tS0], full_output=True)
            if ier == 1 and 0 < sol[0] < sol[1] < 50 and max(abs(e) for e in eqs(sol)) < 1e-6:
                return MZ * math.exp(sol[0]), MZ * math.exp(sol[1]), at(*sol)[0]
    return None

PS_FIELDS = {'(4,1,2)': ['F', '1', 'F'], '(4,2,1)': ['F', 'F', '1'], '(10,1,3)': ['S2', '1', 'A'], '(10,3,1)': ['S2', 'A', '1'], '(15,2,2)': ['A', 'F', 'F']}
PS_SETS = {'A': ['(4,1,2)'], 'B': ['(10,1,3)'], 'C': ['(4,1,2)', '(4,2,1)'], 'D': ['(10,1,3)', '(10,3,1)'], 'E': ['(4,1,2)', '(10,1,3)'], 'F': ['(10,1,3)', '(10,3,1)', '(15,2,2)']}
PS_GROUPS = [('SU', 4), ('SU', 2), ('SU', 2)]; PS_FERMIONS = [(3, ['F', 'F', '1']), (3, ['F', '1', 'F'])]
def ps_scalars(fields): return [(Fr(1, 2), ['1', 'F', 'F'])] + [(1, PS_FIELDS[f]) for f in fields]      # вещественный бидублет (тень x*) + поля ломки

def ps_chain(fields):
    """Пати — Салам от M_R до масштаба ломки M = M_P/(2√α₄⁻¹) (Калуца — Клейн, самосогласованно), условие α_L = α_R на шаге ⇒ (M_R, M, [α₄⁻¹, α_L⁻¹, α_R⁻¹] на шаге)."""
    b, Bm = coeffs(PS_GROUPS, PS_FERMIONS, ps_scalars(fields)); M = 8e17
    for it in range(60):
        tS = math.log(M / MZ)
        def at(tR):
            a = run(A0, 0, tR, bSM, BSM); a4 = a[2]; aL = a[1]; aR = (a[0] - 0.4 * a4) / 0.6
            return run(np.array([a4, aL, aR]), tR, tS, b, Bm)
        ts = np.linspace(4, tS - 0.5, 50); v = [at(t)[1] - at(t)[2] for t in ts]; tR = None
        for i in range(len(ts) - 1):
            if v[i] * v[i + 1] <= 0: tR = brentq(lambda t: at(t)[1] - at(t)[2], ts[i], ts[i + 1]); break
        if tR is None: return None
        x = at(tR); Mn = MP / (2 * math.sqrt(x[0]))
        if abs(Mn / M - 1) < 1e-7: break
        M = Mn
    return MZ * math.exp(tR), M, x

def ps_runner(fields=PS_SETS['D']):
    """α₄⁻¹(μ) и α_L⁻¹(μ) выше M_R по цепочке ps_chain (две петли): функции a4(μ), aL(μ) и (M_R, M_шаг)."""
    MR, Mst, xst = ps_chain(fields); b, B = coeffs(PS_GROUPS, PS_FERMIONS, ps_scalars(fields))
    a4 = lambda M: run(np.array(xst), math.log(Mst / MZ), math.log(M / MZ), b, B)[0]
    aL = lambda M: run(np.array(xst), math.log(Mst / MZ), math.log(M / MZ), b, B)[1]
    return a4, aL, (MR, Mst)

# ---------- 3. юкавы трёх поколений, одна петля ----------
V_EW = 246.22
M_MZ = {'u': 1.38e-3, 'c': 0.638, 't': 172.1, 'd': 2.82e-3, 's': 0.057, 'b': 2.86, 'e': 0.4866e-3, 'μ': 0.1027, 'τ': 1.746}   # бегущие массы при M_Z, ГэВ (Син, Чжан, Чжоу 2012)
# ПЕРЕВЫВОД (A9): M_MZ — опытные MS-bar массы на M_Z; получаются из полюсных масс (physics/pdg) прогоном QCD+QED-бега СМ вниз/вверх к M_Z
# (обратный ход — qed_mass_to_pole, §644). Источник — Син 2012; это опытный вход бега юкав (y0 = √2·M_MZ/V_EW), не вывод кристалла.
UQ, DQ, EL = ['u', 'c', 't'], ['d', 's', 'b'], ['e', 'μ', 'τ']
_g1loop = [np.sqrt(4 * np.pi * a) for a in (1 / 59.0, 1 / 29.6, 0.1181)]                 # α₁ (норма 5/3), α₂, α_s при M_Z
_b1 = np.array([41 / 10, -19 / 6, -7.0])
def _rhs_yuk(t, y):
    g = y[:3]; yu, yd, ye = y[3:6], y[6:9], y[9:12]; k = 1 / (16 * np.pi ** 2)
    Y2 = 3 * (yu ** 2).sum() + 3 * (yd ** 2).sum() + (ye ** 2).sum(); g1, g2, g3 = g
    dyu = k * yu * (1.5 * (yu ** 2 - yd ** 2) + Y2 - (17 / 20 * g1 ** 2 + 9 / 4 * g2 ** 2 + 8 * g3 ** 2))
    dyd = k * yd * (1.5 * (yd ** 2 - yu ** 2) + Y2 - (1 / 4 * g1 ** 2 + 9 / 4 * g2 ** 2 + 8 * g3 ** 2))
    dye = k * ye * (1.5 * ye ** 2 + Y2 - (9 / 4 * g1 ** 2 + 9 / 4 * g2 ** 2))
    return np.concatenate([k * _b1 * g ** 3, dyu, dyd, dye])
def yukawa_masses(mu):
    """бегущие массы девяти фермионов при μ, ГэВ (одна петля от M_Z)."""
    y0 = np.concatenate([_g1loop, [np.sqrt(2) * M_MZ[q] / V_EW for q in UQ + DQ + EL]])
    y = solve_ivp(_rhs_yuk, (0, np.log(mu / MZ)), y0, rtol=1e-10, atol=1e-14).y[:, -1]
    return dict(zip(UQ + DQ + EL, y[3:] * V_EW / np.sqrt(2)))

# ---------- 4. топ и λ: полные две петли и ведущие три (NNLO, Buttazzo и др. 2013) ----------
# V = λ|H|⁴, m_h² = 2λv². Переменные: g′ (= g_Y), g, g_s, y_t, λ. Две петли — полностью (Machacek — Vaughn; запись arXiv:1210.3624, прил.),
# три петли — члены с g_s, y_t, λ и чисто калибровочная g_s (Chetyrkin — Zoller 2012; числа — Buttazzo 2013, прил. B). Входы при μ = M_t — подгонки Buttazzo 2013
# (опорные M_t = 173.34, α_s = 0.1184, M_W = 80.384); прежняя версия брала опору 173.10 и неполные две петли (§471 → §506).
_K = 1 / (16 * np.pi ** 2); MT_REF = 172.57; AS_REF = 0.1180; MW_REF = 80.369
def inputs_mt(Mh=125.20, Mt=MT_REF, a_s=AS_REF, Mw=MW_REF):
    """MS-bar g_Y, g, g_s, y_t, λ при μ = M_t (Buttazzo 2013, ур. 55–60)."""
    dt, da, dw = Mt - 173.34, (a_s - 0.1184) / 0.0007, (Mw - 80.384) / 0.014
    return [0.35830 + 0.00011 * dt - 0.00020 * dw, 0.64779 + 0.00004 * dt + 0.00011 * dw, 1.1666 + 0.00314 * da - 0.00046 * dt,
            0.93690 + 0.00556 * dt - 0.00042 * da, 0.12604 + 0.00206 * (Mh - 125.15) - 0.00004 * dt]
def beta_sm(t, y, loops=3):
    gp, g, gs, yt, l = y; K = _K; gp2, g2, gs2, yt2 = gp * gp, g * g, gs * gs, yt * yt
    bgp = K * 41 / 6 * gp ** 3; bg = -K * 19 / 6 * g ** 3; bgs = -K * 7 * gs ** 3
    byt = K * yt * (9 / 2 * yt2 - 8 * gs2 - 9 / 4 * g2 - 17 / 12 * gp2)
    bl = K * (24 * l * l - 6 * yt2 ** 2 + 3 / 8 * (2 * g2 * g2 + (g2 + gp2) ** 2) + l * (12 * yt2 - 9 * g2 - 3 * gp2))
    if loops >= 2:
        K2 = K * K
        bgp += K2 * gp ** 3 * (199 / 18 * gp2 + 9 / 2 * g2 + 44 / 3 * gs2 - 17 / 6 * yt2)
        bg += K2 * g ** 3 * (3 / 2 * gp2 + 35 / 6 * g2 + 12 * gs2 - 3 / 2 * yt2)
        bgs += K2 * gs ** 3 * (11 / 6 * gp2 + 9 / 2 * g2 - 26 * gs2 - 2 * yt2)
        byt += K2 * yt * (-23 / 4 * g2 * g2 - 3 / 4 * g2 * gp2 + 1187 / 216 * gp2 * gp2 + 9 * g2 * gs2 + 19 / 9 * gp2 * gs2 - 108 * gs2 * gs2
                          + (225 / 16 * g2 + 131 / 16 * gp2 + 36 * gs2) * yt2 + 6 * (-2 * yt2 * yt2 - 2 * yt2 * l + l * l))
        bl += K2 * (1 / 48 * (915 * g2 ** 3 - 289 * g2 * g2 * gp2 - 559 * g2 * gp2 * gp2 - 379 * gp2 ** 3) + 30 * yt2 ** 3 - yt2 * yt2 * (8 / 3 * gp2 + 32 * gs2 + 3 * l)
                    + l * (-73 / 8 * g2 * g2 + 39 / 4 * g2 * gp2 + 629 / 24 * gp2 * gp2 + 108 * g2 * l + 36 * gp2 * l - 312 * l * l)
                    + yt2 * (-9 / 4 * g2 * g2 + 21 / 2 * g2 * gp2 - 19 / 4 * gp2 * gp2 + l * (45 / 2 * g2 + 85 / 6 * gp2 + 80 * gs2 - 144 * l)))
    if loops >= 3:
        K3 = K ** 3
        bgs += K3 * gs ** 3 * (65 / 2 * gs2 * gs2 + yt2 * (15 * yt2 - 40 * gs2))
        byt += K3 * yt * (-619.35 * gs2 ** 3 + 363.764 * gs2 * gs2 * yt2 - 157 * gs2 * yt2 * yt2 + 58.6028 * yt2 ** 3 + 198 * l * yt2 * yt2 + 16 * gs2 * l * yt2 + 15 / 4 * l * l * yt2 - 36 * l ** 3)
        bl += K3 * (6011.35 * l ** 4 + 873 * l ** 3 * yt2 + l * l * yt2 * (1768.26 * yt2 + 160.77 * gs2) + l * yt2 * yt2 * (-223.382 * yt2 - 662.866 * gs2)
                    + yt2 ** 3 * (-243.149 * yt2 + 250.494 * gs2) - 50.201 * gs2 * gs2 * yt2 * yt2)
    return [bgp, bg, bgs, byt, bl]
def run_sm(y0, mu0, mu1, loops=3):
    return solve_ivp(beta_sm, [np.log(mu0), np.log(mu1)], y0, args=(loops,), rtol=1e-10, atol=1e-13, dense_output=True)
def lam_at(L, Mh=125.20, Mt=MT_REF, a_s=AS_REF, loops=3):
    """λ(μ = L) при полюсных M_h, M_t."""
    return run_sm(inputs_mt(Mh, Mt, a_s), Mt, L, loops).y[4][-1]
def lam_zero_scale(Mh=125.20, Mt=MT_REF, a_s=AS_REF, loops=3):
    """масштаб, где λ впервые проходит через ноль (ГэВ) или None."""
    s = run_sm(inputs_mt(Mh, Mt, a_s), Mt, 1e19, loops); ts = np.linspace(np.log(Mt), np.log(1e19), 6000); l = s.sol(ts)[4]
    i = np.where(l < 0)[0]; return float(np.exp(ts[i[0]])) if len(i) else None
def mh_pole(L, Mt=MT_REF, a_s=AS_REF, loops=3):
    """полюсная M_h, при которой λ(L) = 0 (входы и переводы — Buttazzo 2013, NNLO)."""
    from scipy.optimize import brentq
    return brentq(lambda Mh: lam_at(L, Mh, Mt, a_s, loops), 100.0, 160.0, xtol=1e-4)
def mh_for(L, loops=2):
    """то же без перевода в полюсную: m_h = √(2λ(M_t))·v при λ(L) = 0 (для сравнения с прежней записью)."""
    from scipy.optimize import brentq
    Mh = mh_pole(L, loops=loops); return float(np.sqrt(2 * inputs_mt(Mh)[4]) * V_EW)


def mh_pole_ps(M_uv=None, fields=PS_SETS['D'], Mt=MT_REF, a_s=AS_REF):
    """Полюсная M_h из условия λ(M_UV) = 0 на шаге кристалла с полным бегом Пати–Салама PS-D выше M_R (G15 §906):
    от M_t до M_R — 3-петлевой NNLO бег СМ; выше M_R до M_UV — 2-петлевой калибровочный + 1-петлевой юкава/квартика
    бег Пати–Салама SU(4)×SU(2)_L×SU(2)_R с бидублетом ранга 1 (⟨Φ⟩=diag(0,h/√2) → 2W_L + 2W_R + Z_LR, N_c=4: t+ν_τ).
    По умолчанию M_uv = M_P/(π√2) (каноническая единица зерна кристалла §553/§873); возвращает (M_h, lam_MR, MR, M_uv)."""
    from scipy.optimize import brentq
    b_ps, B_ps = coeffs(PS_GROUPS, PS_FERMIONS, ps_scalars(fields))
    MR, Mst, xst = ps_chain(fields)
    if M_uv is None:
        M_uv = MP / (math.pi * math.sqrt(2))
    tR, tS, tUV = math.log(MR), math.log(Mst), math.log(M_uv)
    a_MR = run(np.array(xst), tS, tR, b_ps, B_ps)
    K = _K

    def rhs_ps(t, y):
        a4, aL, aR, yt, lam = y
        g4_2 = 4 * math.pi / a4; gL_2 = 4 * math.pi / aL; gR_2 = 4 * math.pi / aR
        inv_a = np.array([a4, aL, aR])
        da = -b_ps / (2 * math.pi) - (B_ps @ (1.0 / inv_a)) / (8 * math.pi ** 2)
        dyt = K * yt * (5.5 * yt ** 2 - 11.25 * g4_2 - 2.25 * gL_2 - 2.25 * gR_2)
        dlam = K * (24 * lam ** 2 + lam * (16 * yt ** 2 - 9 * gL_2 - 9 * gR_2)
                    - 8 * yt ** 4 + (3 / 8) * (3 * gL_2 ** 2 + 2 * gL_2 * gR_2 + 3 * gR_2 ** 2))
        return [da[0], da[1], da[2], dyt, dlam]

    def _run_up(Mh):
        ymr = run_sm(inputs_mt(Mh, Mt, a_s), Mt, MR, loops=3).y[:, -1]
        sol = solve_ivp(rhs_ps, [tR, tUV], [a_MR[0], a_MR[1], a_MR[2], ymr[3], ymr[4]], rtol=1e-10, atol=1e-13)
        return float(sol.y[4, -1]), float(ymr[4])

    mh = brentq(lambda m: _run_up(m)[0], 110.0, 145.0, xtol=1e-4)
    _, lam_mr = _run_up(mh)
    return float(mh), float(lam_mr), float(MR), float(M_uv)


def pagels_stokar_running(L, Mt=MT_REF, a_s=AS_REF):
    """Уточнённый интеграл Пейджелса–Стокара для v с 3-петлевым бегущим m_t(p) (G15 §906):
    v² = (N_c / 4π²) ∫ dp² · p² [Σ(p)² − (p²/4) d(Σ²)/dp²] / (p² + Σ(p)²)².
    Возвращает (v_msbar, v_pole) — от бегущей MS-bar массы m_t(M_t) и от полюсной M_t."""
    y0 = inputs_mt(125.20, Mt, a_s, MW_REF)
    sol = run_sm(y0, Mt, L, loops=3)
    p = np.geomspace(1.0, L, 20000); lnp = np.log(p); p2 = p * p
    yt_p = np.where(p > Mt, sol.sol(np.log(np.maximum(p, Mt)))[3] / y0[3], 1.0)
    mt_ms = y0[3] * V_EW / math.sqrt(2)
    def _integ(m0):
        S2 = (m0 * yt_p) ** 2
        dS2 = 0.5 * np.gradient(S2, lnp)
        return math.sqrt(float(np.trapezoid((3.0 / (4 * math.pi ** 2)) * 2.0 * (p2 * p2) * (S2 - 0.25 * dS2) / ((p2 + S2) ** 2), lnp)))
    return _integ(mt_ms), _integ(Mt)


# ---------- 5. топ на одной петле и масштаб слабой ломки ----------
_g0_ew = np.array([np.sqrt(4 * np.pi / 127.95 / (1 - s2)), np.sqrt(4 * np.pi / 127.95 / s2), np.sqrt(4 * np.pi * 0.1180)]); _B_ew = np.array([41 / 6, -19 / 6, -7.0])
def gauge_1loop(t): return 1 / np.sqrt(1 / _g0_ew ** 2 - 2 * _B_ew * t / (16 * np.pi ** 2))  # g′, g, g_s при t = ln(μ/M_Z)
def _rhs_yt(t, y):
    G1, G2, G3 = gauge_1loop(t); return [y[0] / (16 * np.pi ** 2) * (4.5 * y[0] ** 2 - 8 * G3 ** 2 - 2.25 * G2 ** 2 - 17 / 12 * G1 ** 2)]
def yt_down(L, yt_L, mt=163.0):
    """y_t(m_t) при y_t(L) = yt_L (одна петля)."""
    return solve_ivp(_rhs_yt, [np.log(L / MZ), np.log(mt / MZ)], [yt_L], rtol=1e-9, atol=1e-12).y[0, -1]
MS_EW = {'t': (172.7, 3), 'b': (4.18, 3), 'c': (1.27, 3), 'τ': (1.777, 1), 's': (0.093, 3), 'μ': (0.1057, 1)}   # массы и число цветов
def weak_scale(L):
    """две оценки v от обрезки L: (а) главный логарифм v² = Σ N_c m² ln(L²/m²)/4π²; (б) составность y_t(L) → ∞, v = √2·m_t/y_t(m_t). Возвращает (v_а, v_б, доля топа в (а), g₂)."""
    v2 = {k: N * m * m * np.log(L * L / m / m) / (4 * np.pi ** 2) for k, (m, N) in MS_EW.items()}; va = np.sqrt(sum(v2.values()))
    mt = 163.0; vb = np.sqrt(2) * mt / yt_down(L, 30.0, mt)
    return va, vb, v2['t'] / sum(v2.values()), _g0_ew[1]

# ---------- 7. опыт: бегущие юкавы СМ (MS-bar, две петли) при M_Z … 10¹⁶ ГэВ — Antusch, Maurer 2013 ----------
# ПЕРЕВЫВОД (A9, §646): T — опубликованная двухпетлевая таблица; без внешнего источника её воспроизводит явный бег юкав СМ
# от граничных значений T[0] на M_Z — функция yukawa_rge ниже (одна петля, ~1% на высоких масштабах; двухпетлевой вариант — beta_sm/run_sm).
# Таблица оставлена как канонический опытный эталон (сверка кристалла идёт против неё), перевывод — контроль, не замена.
lg = np.array([np.log10(MZ), 3, np.log10(3e3), 4, 5, 7, 9, 12, 16])                    # масштабы таблицы (первый = MZ, единый источник); столбцы: y_u y_c y_t y_d y_s y_b y_e y_μ y_τ
T = np.array([[7.04e-6, 3.56e-3, 0.967, 1.54e-5, 3.06e-4, 1.630e-2, 2.77713e-6, 5.85042e-4, 0.99378e-2], [6.15e-6, 3.11e-3, 0.8616, 1.35e-5, 2.68e-4, 1.401e-2, 2.8227e-6, 5.9465e-4, 1.0101e-2],
              [5.84e-6, 2.95e-3, 0.8242, 1.28e-5, 2.54e-4, 1.321e-2, 2.8402e-6, 5.9833e-4, 1.0163e-2], [5.54e-6, 2.80e-3, 0.7880, 1.22e-5, 2.42e-4, 1.246e-2, 2.8492e-6, 6.0022e-4, 1.0196e-2],
              [5.07e-6, 2.57e-3, 0.7309, 1.12e-5, 2.22e-4, 1.130e-2, 2.8637e-6, 6.0327e-4, 1.0248e-2], [4.39e-6, 2.22e-3, 0.6462, 0.97e-5, 1.93e-4, 0.961e-2, 2.8681e-6, 6.0421e-4, 1.0264e-2],
              [3.90e-6, 1.98e-3, 0.5838, 0.87e-5, 1.72e-4, 0.844e-2, 2.8508e-6, 6.0056e-4, 1.0201e-2], [3.37e-6, 1.71e-3, 0.5138, 0.75e-5, 1.50e-4, 0.719e-2, 2.7978e-6, 5.8939e-4, 1.0012e-2],
              [2.87e-6, 1.45e-3, 0.4454, 0.65e-5, 1.29e-4, 0.606e-2, 2.6935e-6, 5.6745e-4, 0.9639e-2]])
err = np.array([0.023, 0.018, 0.009, 0.015, 0.014, 0.009, 0.005, 0.005, 0.005])       # относительные ошибки (у лептонов — порог точности модели 0.5 %)
Y = lambda lm: np.exp(np.array([np.interp(lm, lg, np.log(T[:, j])) for j in range(9)]))
vMZ = 248.401; mMZ = T[0] * vMZ / np.sqrt(2) * 1e3                                      # бегущие массы при M_Z, МэВ
def Yx(lm):
    """таблица юкав при 10^lm; выше 10¹⁶ — по последнему отрезку таблицы."""
    return Y(lm) if lm <= 16 else np.exp(np.log(T[-1]) + (lm - 16) / 4 * np.log(T[-1] / T[-2]))
def yukawa_rge(lm):
    """ПЕРЕВЫВОД таблицы T (A9): 9 бегущих юкав СМ при 10^lm явным интегрированием _rhs_yuk от граничных значений T[0] на M_Z (одна петля).
    Способ перевывести T без внешнего источника: взять юкавы T[0] на M_Z и прогнать бег СМ до 10^lm (на M_Z совпадает с T точно).
    T — двухпетлевая (Antusch 2013), однопетлевой перевывод расходится с ней на ~1% на высоких масштабах (контроль таблицы, не замена).
    Порядок столбцов: u c t d s b e μ τ. (От входов M_MZ другой компиляции — Син 2012 — расхождение больше, ~4%: разные входные массы.)"""
    y0 = np.concatenate([_g1loop, T[0]])
    y = solve_ivp(_rhs_yuk, (0, np.log(10 ** lm / MZ)), y0, rtol=1e-10, atol=1e-14).y[:, -1]
    return y[3:]

# ---------- 6. оператор Вайнберга ----------
_bb = np.array([41 / 10, -19 / 6, -7.0]); _ai = np.array([59.0, 29.6, 1 / 0.1181]); LAM_MZ = 0.5 * (125.25 / V_EW) ** 2
def g2_oneloop(t): return 4 * np.pi / (_ai - _bb / (2 * np.pi) * t)                          # g_i² при t = ln(μ/M_Z), одна петля
def weinberg_ratio(MR, lam=LAM_MZ, c4=4.0):
    """κ(M_Z)/κ(M_R) оператора Вайнберга: 16π²·dlnκ/dt = −3g₂² + 4λ + 2·(3y_t² + 3y_b² + y_τ²), V = λ(H†H)²; юкавы — по таблице."""
    k16 = _K
    def rhs(t, z):
        y = Yx((t + np.log(MZ)) / np.log(10)); yt, yb, yl = y[2], y[5], y[8]; g1, g2, g3 = g2_oneloop(t); gp = 3 / 5 * g1; Tr = 3 * yt ** 2 + 3 * yb ** 2 + yl ** 2
        return [k16 * (24 * z[0] ** 2 - 6 * yt ** 4 + 12 * z[0] * yt ** 2 - 3 * z[0] * (3 * g2 + gp) + 3 / 8 * (2 * g2 ** 2 + (g2 + gp) ** 2)), k16 * (-3 * g2 + c4 * z[0] + 2 * Tr)]
    return np.exp(-solve_ivp(rhs, (0, np.log(MR / MZ)), [lam, 0.0], rtol=1e-9, atol=1e-12).y[1, -1])

# ---------- 8. бег выведенных масс к полюсу: пороги ниже M_Z (§643, план A4) ----------
_LEP_THR = [(1.777, 1.0), (0.1057, 1.0)]   # (масса, Q^2): tau, mu; e активен всегда
def qed_mass_to_pole(m_MZ, m_pole_scale, ai_MZ=ainv, alpha_pole=1 / 137.036):
    """QED-бег массы лептона M_Z → полюсный масштаб: dm/dlnμ = −(3α/2π)·m, α бежит по QED с лептонными
    порогами (W/Z/топ интегрированы на M_Z — одна петля СМ ниже M_Z без порогов невалидна, §643); перевод
    MS-bar → полюс множителем (1+α_pole/π). Схема vMZ на M_Z (согласована с mMZ, устраняет ~0.9% нормировки v)."""
    def rhs(t, y):
        m, ai = y; mu = MZ * math.exp(t)
        nq = 1.0 + sum(q2 for mt, q2 in _LEP_THR if mu > mt)
        return [-(3 / (2 * math.pi)) * (1 / ai) * m, -(2 / (3 * math.pi)) * nq]
    m_low = solve_ivp(rhs, (0, math.log(m_pole_scale / MZ)), [m_MZ, ai_MZ], rtol=1e-10, atol=1e-13).y[0, -1]
    return m_low * (1 + alpha_pole / math.pi)
def lepton_pole_from_lread(y_idx, m_pole_phys, lread):
    """явный бег СМ-массы лептона с масштаба чтения LREAD до полюса: юкавы Yx LREAD→M_Z (две петли, схема
    vMZ), ниже M_Z — QED с порогами (qed_mass_to_pole). Возвращает m_SM_pole_explicit; самосогласованность
    ≈ m_pole_phys подтверждает фактор бега. Предсказание кристалла = spectrum_ratio · m_pole_phys (бег сохраняет
    отношение юкавы; §643): для e ratio=0.99742 → E_1s=−13.57 эВ (−0.26%), явный бег воспроизводит полюс до 0.007%."""
    yL = Yx(lread)[y_idx]; yZ = Yx(math.log10(MZ))[y_idx]
    m_sm_L = yL * vMZ / math.sqrt(2)
    m_sm_Z = m_sm_L * (yZ / yL)
    return qed_mass_to_pole(m_sm_Z, m_pole_phys)
