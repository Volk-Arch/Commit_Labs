"""Б2: мишень — какие связи на шаге кристалла обязан дать кристалл (журнал `track31-doc` §96).
Правило: условия на шаге — только из геометрии (10 = 4 толстых + 6 тонких; P-симметрия ядра; круглое окно), хиггсы не выбираются (кроме честно названных вариантов).
Цепочки (две петли, Мачачек — Вон, `k5b_31.coeffs`; пороги на M_R и шаге — без поправок):
 Ц0. только СМ от M_Z до шага — три числа α⁻¹(шаг).
 Ц1. «лево-правая» (геометрическая): на шаге SO(10) → SO(4) × SO(6) (толстые/тонкие) и SU(4) → SU(3) × U(1)_{B−L} (комплексная структура тонких, Б4), ниже —
     SU(3) × SU(2)_L × SU(2)_R × U(1)_{B−L} до M_R, ниже — СМ. Условия на шаге из геометрии: α_L = α_R (ядро P-симметрично, обе SU(2) — из одной круглой тени R⁴) и
     α₃ = α̃_{B−L} (обе — из одной SU(4)). Два условия — два неизвестных (M_R и доля α_R в α_Y) ⇒ без подгонки. Выход: отношение α₃/α_L на шаге (круглое окно B¹⁰ требовало бы 1).
 Ц2. Пати — Салам до M_R (SU(4) цела до M_R): условие α_L = α_R на шаге ⇒ M_R; выход α₄/α_L на шаге.
Поля между M_R и шагом: 3 поколения 16; тень x* — вещественный бидублет (1,2,2) (вариант: комплексный); поле ломки SU(2)_R — с квантовыми числами ν^c: дублет (состояние бита) или триплет (пара)."""
import os, sys, math, numpy as np
from fractions import Fraction as Fr
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve, brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k5b_31 import coeffs

MZ, ainv, s2, a3 = 91.1876, 127.951, 0.23122, 0.1180
A0 = np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3])               # α₁⁻¹ (норм. 5/3), α₂⁻¹, α₃⁻¹
bSM = np.array([41 / 10, -19 / 6, -7]); BSM = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12], [11 / 10, 9 / 2, -26]])
MP = 1.22089e19; STEPS = {'0.71 ℓ_P (молекулы горизонта)': MP / 0.707, '4.9 ℓ_P (запутанность полей)': MP / 4.89}

def run(ai0, t0, t1, b, B):
    f = lambda t, ai: -(b + B @ (1 / ai) / (4 * math.pi)) / (2 * math.pi)
    return solve_ivp(f, (t0, t1), ai0, rtol=1e-10, atol=1e-12).y[:, -1]

def lr_coeffs(breaker, bidoublet):
    """группы [U(1)_{B−L} (заряд B−L; норм. 3/8 ниже), SU(2)_L, SU(2)_R, SU(3)]."""
    G = [('U1', Fr(1)), ('SU', 2), ('SU', 2), ('SU', 3)]
    F = [(3, [Fr(1, 3), 'F', '1', 'F']), (3, [Fr(-1, 3), '1', 'F', 'F']), (3, [Fr(-1), 'F', '1', '1']), (3, [Fr(1), '1', 'F', '1'])]
    S = [(bidoublet, [Fr(0), 'F', 'F', '1'])]
    S.append((1, [Fr(1), '1', 'F', '1']) if breaker == 'дублет' else (1, [Fr(2), '1', 'A', '1']))
    b, B = coeffs(G, F, S); k = 3 / 8; b[0] *= k; B[0, :] *= k; B[:, 0] *= k   # α̃_{B−L}: заряд √(3/8)(B − L) (как генератор SU(4))
    return b, B

def ps_coeffs(breaker, bidoublet):
    G = [('SU', 4), ('SU', 2), ('SU', 2)]; F = [(3, ['F', 'F', '1']), (3, ['F', '1', 'F'])]
    S = [(bidoublet, ['1', 'F', 'F'])] + ([(1, ['F', '1', 'F'])] if breaker == 'дублет' else [(1, ['S2', '1', 'A'])])
    return coeffs(G, F, S)

def chain_lr(tS, breaker, bid):
    b, B = lr_coeffs(breaker, bid)
    def eqs(v):
        tR, aR = v; a = run(A0, 0, tR, bSM, BSM); aBL = (a[0] - 0.6 * aR) / 0.4     # α₁⁻¹ = (3/5)α_R⁻¹ + (2/5)α̃_BL⁻¹
        x = run(np.array([aBL, a[1], aR, a[2]]), tR, tS, b, B); return [x[1] - x[2], x[3] - x[0]]
    best = None
    for tR0 in np.linspace(5, tS - 1, 12):
        for aR0 in (20.0, 40.0, 60.0):
            sol, info, ier, msg = fsolve(eqs, [tR0, aR0], full_output=True)
            if ier == 1 and 0 < sol[0] < tS and np.max(np.abs(eqs(sol))) < 1e-6:
                best = sol; break
        if best is not None: break
    if best is None: return None
    tR, aR = best; a = run(A0, 0, tR, bSM, BSM); aBL = (a[0] - 0.6 * aR) / 0.4; x = run(np.array([aBL, a[1], aR, a[2]]), tR, tS, b, B)
    return MZ * math.exp(tR), x                                           # x = [α̃_BL⁻¹, α_L⁻¹, α_R⁻¹, α₃⁻¹] на шаге

def chain_ps(tS, breaker, bid):
    b, B = ps_coeffs(breaker, bid)
    def at(tR):
        a = run(A0, 0, tR, bSM, BSM); a4 = a[2]; aL = a[1]; aR = (a[0] - 0.4 * a4) / 0.6
        return run(np.array([a4, aL, aR]), tR, tS, b, B)
    ts = np.linspace(2, tS - 0.5, 60); v = [at(t)[1] - at(t)[2] for t in ts]
    for i in range(len(ts) - 1):
        if v[i] * v[i + 1] <= 0:
            tR = brentq(lambda t: at(t)[1] - at(t)[2], ts[i], ts[i + 1]); return MZ * math.exp(tR), at(tR)
    return None

if __name__ == '__main__':
    for nm, MS in STEPS.items():
        tS = math.log(MS / MZ); x1 = run(A0, 0, tS, bSM, BSM)
        print('Б2-Ц0. шаг %s, M_шаг = %.2e ГэВ: только СМ — α₁⁻¹ = %.2f, α₂⁻¹ = %.2f, α₃⁻¹ = %.2f (α_Y⁻¹ = %.2f) — три числа, которые кристалл должен дать, если между Z и шагом ничего нет; '
              'α₂/α₃ на шаге = %.3f' % (nm, MS, x1[0], x1[1], x1[2], 0.6 * x1[0], x1[2] / x1[1]), flush=True)
    for nm, MS in STEPS.items():
        tS = math.log(MS / MZ)
        for bid, bnm in ((Fr(1, 2), 'вещественный бидублет (тень x*)'), (Fr(1), 'комплексный бидублет')):
            for brk in ('дублет', 'триплет'):
                r = chain_lr(tS, brk, bid)
                if r is None: print('Б2-Ц1. шаг %s, %s, поле ломки — %s: решения нет' % (nm, bnm, brk), flush=True); continue
                MR, x = r
                print('Б2-Ц1. шаг %s, %s, поле ломки SU(2)_R — %s: из условий α_L = α_R и α₃ = α̃_{B−L} на шаге M_R = %.2e ГэВ; на шаге α_L⁻¹ = α_R⁻¹ = %.2f, α₃⁻¹ = α̃_BL⁻¹ = %.2f ⇒ '
                      'α₃/α_L на шаге = %.3f (круглое окно B¹⁰ ⇒ 1)' % (nm, bnm, brk, MR, x[1], x[3], x[1] / x[3]), flush=True)
                r2 = chain_ps(tS, brk, bid)
                if r2: MR2, y = r2; print('Б2-Ц2. то же, но SU(4) цела до M_R (Пати — Салам): α_L = α_R на шаге ⇒ M_R = %.2e ГэВ; α₄⁻¹ = %.2f, α_L⁻¹ = α_R⁻¹ = %.2f ⇒ α₄/α_L = %.3f' % (MR2, y[0], y[1], y[1] / y[0]), flush=True)
                else: print('Б2-Ц2. то же, Пати — Салам: условие α_L = α_R на шаге не выполняется ни при каком M_R', flush=True)

def meet_lr(breaker, bid):
    """Ц1, три условия на шаге (α_L = α_R, α₃ = α̃_BL, α₃ = α_L) ⇒ M_R, доля, M_шаг — без входов, кроме опыта при M_Z."""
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

if __name__ == '__main__':
    for bid, bnm in ((Fr(1, 2), 'вещественный бидублет'), (Fr(1), 'комплексный бидублет')):
        for brk in ('дублет', 'триплет'):
            r = meet_lr(brk, bid); q = meet_ps(brk, bid)
            s1 = ('M_R = %.2e ГэВ, шаг M = %.2e ГэВ (ā = %.0f ℓ_P), α⁻¹ = %.2f' % (r[0], r[1], MP / r[1], r[2])) if r else 'решения нет'
            s2 = ('M_R = %.2e ГэВ, шаг M = %.2e ГэВ (ā = %.0f ℓ_P), α⁻¹ = %.2f' % (q[0], q[1], MP / q[1], q[2])) if q else 'решения нет'
            print('Б2-В. все связи равны на шаге (круглое окно, жёсткость тени изотропна), %s, поле ломки — %s: Ц1 (SU(4) → SU(3) × U(1) на шаге): %s; Ц2 (Пати — Салам до M_R): %s' % (bnm, brk, s1, s2), flush=True)
