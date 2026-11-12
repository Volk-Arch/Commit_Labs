"""К5б: бег связей в две петли — от sin²θ_W = 3/8 (окно) до масштаба Z, со ступенью Пати — Салама (журнал `track31-doc` §86).
Двухпетлевые коэффициенты считаются общей формулой (Мачачек — Вон, вейлевские фермионы и комплексные скаляры) из состава полей; формула проверяется на СМ
(известная матрица 199/50, 27/10, 44/5 / 9/10, 35/6, 12 / 11/10, 9/2, −26). Затем: СМ (две петли) до M_R, сшивка, Пати — Салам (две петли) до M_G; M_R и M_G из двух условий.
Пороги (массы тяжёлых полей не точно на M_R, M_G) оцениваются разбросом: сдвиг сшивки на множитель 1/3…3."""
import math, itertools, numpy as np
from fractions import Fraction as Fr
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def casimir_su(N, rep):
    return {'1': (0, 0), 'F': (Fr(N * N - 1, 2 * N), Fr(1, 2)), 'A': (Fr(N), Fr(N)), 'S2': (Fr((N - 1) * (N + 2), N), Fr(N + 2, 2))}[rep]   # (C2, индекс Дынкина)

def coeffs(groups, fermions, scalars):
    """groups: [('SU', N) | ('U1', норм)]; поле: (кратность, [rep_i или заряд для U1]); возвращает b (dα⁻¹/dt = −b/2π − Σ b_ij α_j/8π²)."""
    n = len(groups); b = np.zeros(n); B = np.zeros((n, n))
    def CS(i, r):
        kind, N = groups[i]
        if kind == 'U1': y = Fr(r) * N; return y * y, y * y               # C2 = S2 = Y² (норм. sqrt(3/5))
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
                C_j, _ = CS(j, reps[j])
                B[i, j] += float((2 if w == 'f' else 4) * C_j * Sfull * mult)
    return b, B

g5 = math.sqrt(3 / 5)
def robust_root(F, lo=1.0, hi=40.0, n=40):
    ts = np.linspace(lo, hi, n); vs = [F(t) for t in ts]
    for a, b, fa, fb in zip(ts[:-1], ts[1:], vs[:-1], vs[1:]):
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0: return brentq(F, a, b)
    raise ValueError('нет корня')
SM = [('U1', Fr(3, 5)), ('SU', 2), ('SU', 3)]
def U1(y): return y                                                       # заряд Y (обычная нормировка); множитель sqrt(3/5) — в группе
SMf = [(3, [Fr(1, 6), 'F', 'F']), (3, [Fr(-2, 3), '1', 'F']), (3, [Fr(1, 3), '1', 'F']), (3, [Fr(-1, 2), 'F', '1']), (3, [Fr(1), '1', '1'])]
SMs = [(1, [Fr(1, 2), 'F', '1'])]

def fix_u1(groups):                                                     # нормировка U(1): Y_GUT = sqrt(3/5)·Y ⇒ Y² → (3/5)Y²
    return [(k, (Fr(1) if k == 'SU' else None)) for k, _ in groups]

if __name__ == '__main__':
    # проверка формулы на СМ (U(1) с множителем 3/5 на Y²: передаём заряд и умножаем внутри)
    def coeffs_sm():
        gr = [('U1', 1), ('SU', 2), ('SU', 3)]
        sc = lambda m, r: (m, [r[0] * Fr(1), r[1], r[2]])
        b, B = coeffs([('U1', Fr(1)), ('SU', 2), ('SU', 3)], [(m, [r[0] * Fr(1), r[1], r[2]]) for m, r in SMf], [(m, [r[0], r[1], r[2]]) for m, r in SMs])
        # пересчёт U(1) в нормировку ВОО: b₁ × 3/5, B₁ⱼ × 3/5, Bᵢ₁ × 3/5
        b[0] *= 3 / 5; B[0, :] *= 3 / 5; B[:, 0] *= 3 / 5; return b, B
    b, B = coeffs_sm(); Bref = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12], [11 / 10, 9 / 2, -26]]); bref = np.array([41 / 10, -19 / 6, -7])
    print('К5б-0. проверка общей формулы на СМ: b = %s (эталон 41/10, −19/6, −7), max|B − B_эт| = %.1e' % (np.round(b, 4), np.abs(B - Bref).max()), flush=True)
    # Пати — Салам: SU(4) × SU(2)_L × SU(2)_R; 3 поколения (4,2,1) + (4̄,1,2); скаляры: бидублет (1,2,2) (тень x*), поле ломки (4,1,2) (пустое состояние битов) или (10,1,3)
    PS = [('SU', 4), ('SU', 2), ('SU', 2)]
    PSf = [(3, ['F', 'F', '1']), (3, ['F', '1', 'F'])]
    var = {'(4,1,2)': [(1, ['1', 'F', 'F']), (1, ['F', '1', 'F'])], '(10,1,3)': [(1, ['1', 'F', 'F']), (1, ['S2', '1', 'A'])]}
    MZ, ainv, s2, a3 = 91.1876, 127.951, 0.23122, 0.1180; A0 = np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3])
    def run(ai0, t0, t1, b, B):
        f = lambda t, ai: -(b + B @ (1 / ai) / (4 * math.pi)) / (2 * math.pi)
        return solve_ivp(f, (t0, t1), ai0, rtol=1e-10, atol=1e-12).y[:, -1]
    out = []
    for name, sc in var.items():
        bP, BP = coeffs(PS, PSf, sc)
        for loops in (1, 2):
            Bs = Bref if loops == 2 else 0 * Bref; BPs = BP if loops == 2 else 0 * BP
            def at(tR, thr=1.0):
                a = run(A0, 0, tR, bref, Bs); a4 = a[2]; aL = a[1]; aR = (a[0] - 0.4 * a4) / 0.6
                tRm = tR + math.log(thr)                                            # порог: тяжёлые поля ступени чуть выше/ниже M_R
                def gap(tG): x = run(np.array([a4, aL, aR]), tR, tG, bP, BPs); return x[0] - x[1]
                g0, g1 = gap(tR + 1e-3), gap(min(tR + 60, 90))
                if g0 * g1 > 0: return None, None
                tG = brentq(gap, tR + 1e-3, min(tR + 60, 90)); x = run(np.array([a4, aL, aR]), tR, tG, bP, BPs); return tG, x
            tR = robust_root(lambda t: (lambda r: (r[1][1] - r[1][2]) if r[0] is not None else float('nan'))(at(t))); tG, x = at(tR)
            out.append((name, loops, MZ * math.exp(tR), MZ * math.exp(tG), x[0]))
    print('К5б-1. коэффициенты Пати — Салама (SU(4), SU(2)_L, SU(2)_R): с полем (4,1,2) b = %s; с (10,1,3) b = %s' % (np.round(coeffs(PS, PSf, var['(4,1,2)'])[0], 3), np.round(coeffs(PS, PSf, var['(10,1,3)'])[0], 3)), flush=True)
    print('К5б-2. ступень Пати — Салама, условие объединения трёх связей: ' + '; '.join('%s, %d петл%s: M_R = %.2e, M_G = %.2e ГэВ, α_G⁻¹ = %.1f' % (n, l, 'я' if l == 1 else 'и', mr, mg, ag) for n, l, mr, mg, ag in out), flush=True)
    # пороги: тяжёлые поля ступени на M_R·k, k = 1/3…3 — сдвиг сшивки на ln k в α⁻¹ ~ (Δb/2π) ln k; оценка разброса M_G
    spread = []
    for name, sc in var.items():
        bP, BP = coeffs(PS, PSf, sc); vals = []
        for k in (1 / 3, 3):
            dA = (bP - np.array([bref[2], bref[1], 0.6 * 0 + bref[1]])) * math.log(k) / (2 * math.pi)
            def at2(tR):
                a = run(A0, 0, tR, bref, Bref); a4 = a[2] + dA[0]; aL = a[1] + dA[1]; aR = (a[0] - 0.4 * a4) / 0.6 + dA[2]
                gap = lambda tG: (lambda x: x[0] - x[1])(run(np.array([a4, aL, aR]), tR, tG, bP, BP))
                if gap(tR + 1e-3) * gap(min(tR + 60, 90)) > 0: return None, None
                tG = brentq(gap, tR + 1e-3, min(tR + 60, 90)); x = run(np.array([a4, aL, aR]), tR, tG, bP, BP); return tG, x
            try: tR = robust_root(lambda t: (lambda r: (r[1][1] - r[1][2]) if r[0] is not None else float('nan'))(at2(t))); vals.append(MZ * math.exp(at2(tR)[0]))
            except Exception: vals.append(float('nan'))
        spread.append('%s: M_G от %.1e до %.1e' % (name, min(vals), max(vals)))
    print('К5б-3. пороги (тяжёлые поля в 3 раза легче/тяжелее масштаба ступени), две петли: ' + '; '.join(spread) + '; граница распада протона ~(3–5)·10¹⁵ ГэВ', flush=True)
