"""Хиггс счётом (журнал `track31-doc` §218): модель 1 + K — события (t ∈ Z[τ], тонкая метка ℓ), окно (t′ − δ·φ(ℓ))² + |y′_ℓ|² < R². Подмир метки ℓ — 1D-квазикристалл с окном длины 2a_ℓ,
a_ℓ = √(R² − |y′_ℓ|²), центр δ·φ(ℓ). Перекрёстный счёт — сколько событий метки B в прошлом слое глубины D события метки A (Δt ∈ (0, D], Δt² > |y_A − y_B|²), в среднем по событиям A,
считается точно (бесконечное время, равнораспределение теней): C_AB = Σ_{s ∈ Z[τ], |Δy| < s ≤ D} |W_A ∩ (W_B + s′)| / |W_A|. Однородный сдвиг (φ = const) ничего не меняет; профиль —
меняет перекрёстные счёты. Печать: полный счёт пар по классам и его изменение при δ, линейная и квадратичная части; полный «счёт пар» мира как функция δ."""
import os, sys, math, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
TAU = (1 + 5 ** 0.5) / 2; TB = (1 - 5 ** 0.5) / 2; K = int(os.environ.get('K', '6')); R = r_of_rho(0.24); DEP = float(os.environ.get('DEP', '3'))
_, c, cp, I, w = thin_set_r(R, k=K, rax=R); Y = c[I]; Yp = cp[I]; n = len(I); ab = np.abs(Y)
a_l = np.sqrt(np.maximum(R * R - (Yp ** 2).sum(1), 0))
def typ(r_): return (int((r_ < 1e-6).sum()), int((np.abs(r_ - 1 / TAU) < 1e-6).sum()), int((np.abs(r_ - 1) < 1e-6).sum()), int((np.abs(r_ - TAU) < 1e-6).sum()))
def cls(t_):
    n0, ni, n1, nt_ = t_
    if nt_ == K: return 0                     # вершины
    if n0 == 1 and nt_ == K - 1: return 1     # середины рёбер
    if ni > 0: return 3                       # обод
    if n1 == 1: return 2                      # стена
    return 4                                  # прочее
CN = ['вершины', 'сер.рёбер', 'стена', 'обод', 'прочее']
tcl = np.array([cls(typ(r_)) for r_ in ab]); ncl = np.bincount(tcl, minlength=5)
# s ∈ Z[τ], 0 < s ≤ D, |s′| ≤ 2R
S = sorted({(round(m + q * TAU, 12), round(m + q * TB, 12)) for m in range(-40, 41) for q in range(-40, 41) if 1e-9 < m + q * TAU <= DEP + 1e-9 and abs(m + q * TB) <= 2 * R + 1e-9})
S = np.array(S); s_w, s_p = S[:, 0], S[:, 1]
print('K = %d, меток %d (по классам %s), слой D = %g: чисел s %d' % (K, n, ' '.join('%s %d' % (CN[i], ncl[i]) for i in range(5)), DEP, len(S)), flush=True)
def overlap(aA, aB, x): return np.clip(np.minimum(aA, x + aB) - np.maximum(-aA, x - aB), 0, None)
# группы пар (метка A, класс B, |Δy|²): для каждой A — сумма по меткам B
d2_all = None
def cross(delta_by_class):
    """C[a, b] = Σ_{A ∈ a} (2a_A)·Σ_{B ∈ b} P(B в слое A) / Σ_{A ∈ a} 2a_A — средний счёт на событие класса a; delta_by_class — δ·φ по классам."""
    C = np.zeros((5, 5)); Wa = np.zeros(5)
    sh = delta_by_class[tcl]
    for i in range(n):
        d2 = ((Y - Y[i]) ** 2).sum(1); ok = s_w[None, :] ** 2 > d2[:, None]                     # s > |Δy|
        x = (sh - sh[i])[:, None] + s_p[None, :]                                                     # смещение окна B (+s′) относительно окна A
        P = (overlap(a_l[i], a_l[:, None], x) * ok).sum(1) / (2 * a_l[i])
        C[tcl[i]] += 2 * a_l[i] * np.bincount(tcl, weights=P, minlength=5); Wa[tcl[i]] += 2 * a_l[i]
    return C / Wa[:, None]
step = int(os.environ.get('STEP', '1'))
if step:
    sel = np.arange(0, n, step)
    def cross_s(dbc):                                                                            # прореживание по A для скорости (B — все)
        C = np.zeros((5, 5)); Wa = np.zeros(5); sh = dbc[tcl]
        for i in sel:
            d2 = ((Y - Y[i]) ** 2).sum(1); ok = s_w[None, :] ** 2 > d2[:, None]; x = (sh - sh[i])[:, None] + s_p[None, :]
            P = (overlap(a_l[i], a_l[:, None], x) * ok).sum(1) / (2 * a_l[i])
            C[tcl[i]] += 2 * a_l[i] * np.bincount(tcl, weights=P, minlength=5); Wa[tcl[i]] += 2 * a_l[i]
        return C / Wa[:, None]
    cross = cross_s
C0 = cross(np.zeros(5)); np.set_printoptions(precision=4, suppress=True)
print('перекрёстные счёты C0 (строка — класс A, столбец — класс B):\n', C0, flush=True)
Cu = cross(np.full(5, 0.3)); print('однородный сдвиг 0.3: max|ΔC| = %.2e (должно быть 0)' % np.abs(Cu - C0).max(), flush=True)
dels = [float(x) for x in os.environ.get('DELS', '0.05,0.1,0.2').split(',')]
for k in range(5):
    phi = np.zeros(5); phi[k] = 1.0
    rows = []
    for d in dels:
        Cp = cross(d * phi); Cm = cross(-d * phi); lin = (Cp - Cm) / (2 * d); quad = (Cp + Cm - 2 * C0) / (2 * d * d)
        tot0 = (ncl[:, None] * C0).sum(); totp = (ncl[:, None] * Cp).sum(); totm = (ncl[:, None] * Cm).sum()
        rows.append((d, lin, quad, (totp + totm - 2 * tot0) / (2 * d * d) / tot0, (totp - totm) / (2 * d) / tot0))
    d, lin, quad, qt, lt = rows[-1]
    print('профиль «сдвинут класс %s»: при δ = %s — полный счёт пар: линейно %s, квадратично %s (доли на δ, δ²); строка A = %s: лин. %s, квадр. %s' % (CN[k], ' / '.join('%g' % r_[0] for r_ in rows),
          ' / '.join('%+.2e' % r_[4] for r_ in rows), ' / '.join('%+.3f' % r_[3] for r_ in rows), CN[k], np.array2string(lin[k], precision=3), np.array2string(quad[k], precision=3)), flush=True)
print('Хиггс счётом: готово')
