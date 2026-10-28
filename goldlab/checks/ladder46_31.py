"""Лестница первого порядка парного правила в 4 + 6 (Ц2 + Ц3): m_k = κ · Σ_{глубокие пары (событие, метка)} |ψ|². Состояние k = 0 частицы = (однородно по толстой тени — точный
нуль периодического среза, dirac3p_31) ⊗ (семейство тонкого мира события). Событие с толстой тенью s = |x′|² (равномерно в 4-шаре: мера ∝ s ds на [0, R²]) имеет тонкий мир
w(s) = метки с |y′|² < R² − s (один из 18 миров событий, §235); глубокие пары слоя k — метки с |y′|² < r_k² − s, r_k² = R²τ^{−2k}.
  A_k = ∫₀^{R²} s ds · Σ_y P_{w(s)}(y) · 1(y < r_k² − s) / (R⁴/2),  A_0 = 1 (всё семейство в окне своего мира).
Три прочтения тонкого состояния: семейство СВОЕГО мира (главное); однородное по меткам мира (= счёт shift_31 / §256 с единичным весом); семейство мира 5917 у всех событий (полюс §230).
Печать: профили семейств 18 миров по оболочкам (вес на оболочках, доступных глубине 1 и 2); A_k, ступени, вклад событий по мирам в A_1 и A_2.
Запуск из goldlab: PYTHONUTF8=1 python checks/ladder46_31.py"""
import os, sys, time, numpy as np, scipy.linalg as la
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, R2, TAU, sh = g['n'], g['d'], g['y2'], g['edges'], g['R2'], g['TAU'], g['sh']
ys, cnt = np.unique(np.round(y2, 9), return_counts=True); NW = len(sh)                       # миры: wi = 0..NW−1, мир wi = метки с y2 < (edges[wi] + edges[wi+1])/2
rk2 = [R2 * TAU ** (-2 * k) for k in range(3)]
prof = {}; sizes = {}
for wi in range(NW):
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; Zw, gap = g['zeros_world'](ls); Zw = np.asarray(Zw, dtype=complex)
    pl = (np.abs(Zw) ** 2).reshape(n, d, -1).sum(axis=(1, 2)); pl /= pl.sum(); prof[wi] = {float(y): float(pl[np.abs(y2 - y) < 1e-9].sum()) for y in ys}; sizes[wi] = len(ls)
    inner1 = sum(v for y, v in prof[wi].items() if y < rk2[1]); inner2 = sum(v for y, v in prof[wi].items() if y < rk2[2]); cnt1 = sum(c for y, c in zip(ys, cnt) if y < rk2[1] and y < (lo + hi) / 2); cnt2 = sum(c for y, c in zip(ys, cnt) if y < rk2[2] and y < (lo + hi) / 2)
    print('мир %2d: %4d меток, нулей %d, щель %.3f; вес семейства на метках |y′|² < r_1² = %.3f (доля меток %.3f), < r_2² = %.4f (доля %.4f); %.0f с' % (
        wi, len(ls), Zw.shape[1], gap, inner1, cnt1 / len(ls), inner2, cnt2 / len(ls), time.time() - t0), flush=True)
def world_of(s): return int(np.searchsorted(np.array(edges[1:]), R2 - s, side='left'))      # число оболочек с y < R² − s, минус 1 → индекс мира
def ladder(reading):
    S = np.linspace(0, R2, 20001)[:-1] + R2 / 40000; ds = R2 / 20000; A = np.zeros(3); contrib = [np.zeros(NW) for _ in range(3)]
    for s in S:
        wi = min(world_of(s), NW - 1); lo, hi = edges[wi], edges[wi + 1]
        if reading == 'own': P = prof[wi]
        elif reading == 'uniform': P = {float(y): c / sizes[wi] for y, c in zip(ys, cnt) if y < (lo + hi) / 2}
        else: P = prof[NW - 1]
        for k in range(3):
            w = sum(v for y, v in P.items() if y < rk2[k] - s); A[k] += s * ds * w; contrib[k][wi] += s * ds * w
    A /= R2 ** 2 / 2
    for k in range(3): contrib[k] /= contrib[k].sum() if contrib[k].sum() > 0 else 1
    return A, contrib
for reading, nm in (('own', 'семейство своего мира'), ('uniform', 'однородно по меткам мира (счёт)'), ('pole', 'семейство мира 5917 у всех (полюс)')):
    A, C = ladder(reading)
    print('%-38s A = 1 : %.3e : %.3e (A_0 = %.3f); ступени ×%.0f, ×%.0f; вклад миров в A_1: %s; в A_2: %s' % (nm + ':', A[1] / A[0], A[2] / A[0], A[0], A[0] / A[1], A[1] / A[2],
          ' '.join('%d:%.2f' % (wi, C[1][wi]) for wi in range(NW) if C[1][wi] > 0.02), ' '.join('%d:%.2f' % (wi, C[2][wi]) for wi in range(NW) if C[2][wi] > 0.02)), flush=True)
print('опыт (ступени 3→2, 2→1): верх ×136, ×588; низ ×45, ×20; лептоны ×17, ×207; счёт shift_31 (единичный вес): ×241, ×77; τ¹⁰ = %.0f' % TAU ** 10)
print('готово, %.0f с' % (time.time() - t0), flush=True)
