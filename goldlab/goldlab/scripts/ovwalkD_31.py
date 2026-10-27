"""Д1.2, точный спектр блуждания на малых окнах (журнал `track31-doc` §185): то же блуждание, что `ovwalk_31.py` (нити, отражение R_a = Γ₇Γ_a, без Вильсона и без M),
но окно тени меньше (RTHIN = 1.2 / 1.3 / 1.4 — 365 / 605 / 1277 меток) — спектр U целиком, плотной диагонализацией.
Печать: ω ближе всего к 0 и к π (с кратностями), где живут лёгкие (вершины/рёбра), их Γ₇; гипотеза «углов зоны»: у бесконечной решётки U(p) = Π(P_a⁺e^{−ip_a} + P_a⁻e^{ip_a})
даёт ω = 0 в 32 углах (чётное число π) и ω = π в 32 (нечётное) — 8 · 32 состояний на каждый; на кубе с отражениями — что от них остаётся."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'ovwalk_31.py'), encoding='utf-8').read().split("for order in")[0])
for order in os.environ.get('ORDERS', '012345').split(','):
    U = np.eye(n * d, dtype=complex)
    for ch in order: U = Ts[int(ch)] @ U
    U = np.asarray(U)
    ev, V = la.eig(U); om = np.angle(ev)                                       # U = e^{−iω}: ω = −arg
    om = -om; a0 = np.abs(om); api = np.pi - np.abs(om); o0 = np.argsort(a0); op = np.argsort(api)
    def grp(x, tol=1e-6):
        x = np.sort(x); g = []; i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[j + 1] - x[i] < tol: j += 1
            g.append('%.4f×%d' % (x[i], j - i + 1)); i = j + 1
        return ' '.join(g)
    print('окно %d меток, порядок %s: |ω| у нуля: %s' % (n, order, grp(a0[o0[:80]])), flush=True)
    print('   π − |ω|: %s' % grp(api[op[:80]]), flush=True)
    for nm, oo in (('0', o0), ('π', op)):
        loc = [where(V[:, q] / np.linalg.norm(V[:, q])) for q in oo[:8]]
        g7 = [float(np.real(V[:, q].conj() @ (G7 @ V[:, q])) / np.linalg.norm(V[:, q]) ** 2) for q in oo[:8]]
        print('   у %s: вершины/рёбра %s; Γ₇ %s' % (nm, ' '.join('%.2f/%.2f' % l for l in loc), ' '.join('%+.2f' % x for x in g7)), flush=True)
    # плотность состояний по |ω|: гистограмма
    h, e = np.histogram(a0, bins=12, range=(0, np.pi)); print('   гистограмма |ω| (12 корзин 0…π): %s   %.0f с' % (' '.join(str(x) for x in h), time.time() - T0), flush=True)
print('блуждание (точно): готово   %.0f с' % (time.time() - T0))
