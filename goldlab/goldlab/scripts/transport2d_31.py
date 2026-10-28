"""М2, шаг 1б: перенос по событиям в модели 2 + 6 (журнал `track31-doc` §249) — проверка, не артефакт ли одной толстой оси §246 (в 2D частица может обходить «неудобные» события).
События — точки (x₁, x₂), x_i = a_i + b_iτ, тень x′ = (a₁ − b₁/τ, a₂ − b₂/τ), |x′|² < R²; тонкий мир — метки с |y′|² < R² − |x′|². Спинор 16 = тонкий 8 ⊗ C²:
тонкие Γ_a ⊗ 1, толстые Γ₇ ⊗ σ₁ и Γ₇ ⊗ σ₂ (все антикоммутируют). Толстая нить оси μ для оболочки s — события одного ряда (x другой оси тот же), в мир которых s входит,
по порядку x_μ; синк по номеру. Только семейства (NLEV = 1; башня — 2–6 %, §246). Выход — как §246: N(E), участие, состав по мирам."""
import os, sys, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
os.environ['NLEV'] = '1'
src = open(os.path.join(_D, 'transport_31.py'), encoding='utf-8').read(); src = src[:src.index('# цепочка событий')]
g = {'__file__': os.path.join(_D, 'transport_31.py'), '__name__': 'tr'}; exec(compile(src, 'transport_31.py', 'exec'), g)
WS, O, sh, edges, NW, R0, R2, TAU, y2 = (g[k] for k in ('WS', 'O', 'sh', 'edges', 'NW', 'R0', 'R2', 'TAU', 'y2'))
S1 = np.array([[0, 1], [1, 0]], complex); S2 = np.array([[0, -1j], [1j, 0]], complex)
XM = float(os.environ.get('XM2', '18'))
def chain(lo, hi):
    out = []
    for b_ in range(int(-hi / TAU) - 4, int(hi / TAU) + 5):
        for a_ in range(int(np.floor(b_ / TAU - R0)) - 1, int(np.ceil(b_ / TAU + R0)) + 2):
            xp = a_ - b_ / TAU; x = a_ + b_ * TAU
            if abs(xp) < R0 and lo <= x <= hi: out.append((x, xp))
    return sorted(out)
C1 = chain(0, XM)
ev = []
for x1, p1 in C1:
    for x2, p2 in C1:
        if p1 * p1 + p2 * p2 < R2: ev.append((x1, x2, p1, p2))
L = len(ev); rb2 = np.array([R2 - e[2] ** 2 - e[3] ** 2 for e in ev]); wid = np.array([max(i for i in range(NW) if edges[i] < r) for r in rb2]); cnt = np.bincount(wid, minlength=NW)
print('событий %d в квадрате [0, %g]²; доли миров: %s' % (L, XM, ', '.join('%d: %.3f' % (int((y2 <= sh[i] + 1e-9).sum()), cnt[i] / L) for i in range(NW) if cnt[i])), flush=True)
dd = 16; N = dd * L; H = np.zeros((N, N), complex)
for mu, Sg in ((0, S1), (1, S2)):
    other = 1 - mu; rows = {}
    for i, e in enumerate(ev): rows.setdefault(round(e[other], 9), []).append(i)
    for r_, idx in rows.items():
        idx = sorted(idx, key=lambda i: ev[i][mu])
        for s in range(NW):
            thr = [i for i in idx if wid[i] >= s]
            for p_, i in enumerate(thr):
                for q_, j in enumerate(thr):
                    if p_ != q_: H[dd * i:dd * i + dd, dd * j:dd * j + dd] += 1j * ((-1) ** (p_ - q_) / (p_ - q_)) * np.kron(O[wid[i], wid[j]][s], Sg)
H = (H + H.conj().T) / 2
e, V = la.eigh(H, subset_by_value=(-0.3, 0.3), driver='evr'); print('оператор 2 + 6: размер %d; собственные числа готовы   %.0f с' % (N, time.time() - T0), flush=True)
side = np.sqrt(L)
print('N(|E| < E) на событие, в единицах свободного 16-плета в 2D (16·πE²/(4π²)·(площадь на событие) — грубо, по отношению к 1D не сравнивать); сами числа:')
for E_ in (0.02, 0.05, 0.1, 0.2): print('   E = %.2f: состояний %d (на событие %.4f)' % (E_, (np.abs(e) < E_).sum(), (np.abs(e) < E_).sum() / L), flush=True)
o = np.argsort(np.abs(e))[:min(80, len(e))]
site = np.array([[np.sum(np.abs(V[dd * i:dd * i + dd, k]) ** 2) for i in range(L)] for k in o]); PN = 1 / (site ** 2).sum(1)
comp = np.array([[site[k][wid == w].sum() for w in range(NW)] for k in range(len(o))])
print('низшие %d мод: |E| от %.4f до %.4f; число участвующих событий: медиана %.0f из %d (мин %.0f, макс %.0f)' % (len(o), abs(e[o[0]]), abs(e[o[-1]]), np.median(PN), L, PN.min(), PN.max()))
print('состав низших мод по мирам (средний вес) против доли событий:')
for w in range(NW):
    if cnt[w]: print('   мир %5d меток: вес %.3f, доля событий %.3f' % (int((y2 <= sh[w] + 1e-9).sum()), comp[:, w].mean(), cnt[w] / L))
print('перенос 2 + 6: готово   %.0f с' % (time.time() - T0))
