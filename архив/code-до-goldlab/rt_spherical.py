#!/usr/bin/env python3
"""ГРАВИТАЦИЯ КАК ИЗГИБ СРЕЗА = ГРАВИТАЦИЯ ВЛОЖЕНИЯ (Редже–Тейтельбойм). Уравнения среза для статического сферического
«винтового» среза золотого мира 3+1 (bentcut-doc): T = t, x⃗ = r n⃗, y₅ + i y₆ = A(r) e^{iωt}, y₇ = B(r) в R^{1,7}.
Индуцированная метрика: g_tt = 1 − ω²A², g_rr = −(1 + A'² + B'²), угловая −r².
Если динамика среза — экстремум действия Эйнштейна–Гильберта по форме среза (у нас действие = счёт событий/БД), то
уравнения — Редже–Тейтельбойм: ∂_μ(√−g G^{μν} ∂_ν y^A) = 0 для каждой координаты объемлющего пространства (вакуум).
Выводим их символьно и проверяем: (1) Шварцшильд — решение; (2) какие ещё есть (эффективная «материя вложения»)."""
import sympy as sp
t, r, th, ph, w = sp.symbols('t r theta phi omega', positive=True)
A = sp.Function('A')(r); B = sp.Function('B')(r)
xs = [t, r, th, ph]
Y = [t, r*sp.sin(th)*sp.cos(ph), r*sp.sin(th)*sp.sin(ph), r*sp.cos(th), A*sp.cos(w*t), A*sp.sin(w*t), B]
eta = sp.diag(1, -1, -1, -1, -1, -1, -1)
J = sp.Matrix([[sp.diff(y, x) for x in xs] for y in Y])
g = sp.simplify(J.T * eta * J)
print('g =', g)
ginv = sp.simplify(g.inv())
# Эйнштейн
def christ(g, ginv):
    G = [[[0]*4 for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                G[a][b][c] = sp.simplify(sum(ginv[a, d]*(sp.diff(g[d, b], xs[c]) + sp.diff(g[d, c], xs[b]) - sp.diff(g[b, c], xs[d])) for d in range(4))/2)
    return G
Gm = christ(g, ginv)
def ricci():
    R = sp.zeros(4, 4)
    for b in range(4):
        for c in range(4):
            R[b, c] = sp.simplify(sum(sp.diff(Gm[a][b][c], xs[a]) - sp.diff(Gm[a][b][a], xs[c]) +
                       sum(Gm[a][a][d]*Gm[d][b][c] - Gm[a][c][d]*Gm[d][b][a] for d in range(4)) for a in range(4)))
    return R
Ric = ricci(); Rs = sp.simplify(sum(ginv[a, b]*Ric[a, b] for a in range(4) for b in range(4)))
Gdn = sp.simplify(Ric - Rs*g/2); Gup = sp.simplify(ginv*Gdn*ginv)
sq = sp.sqrt(sp.simplify(-g.det()))
eqs = []
for k, y in enumerate(Y):
    expr = sum(sp.diff(sq*sum(Gup[m, n]*sp.diff(y, xs[n]) for n in range(4)), xs[m]) for m in range(4))
    eqs.append(sp.simplify(expr))
for k, e in enumerate(eqs): print(f'уравнение для y{k}:', sp.simplify(e) == 0 or sp.count_ops(e))
# Шварцшильд: ω²A² = 2M/r, A'² + B'² = 2M/(r − 2M)
M = sp.symbols('M', positive=True)
Asch = sp.sqrt(2*M/r)/w
Bp2 = sp.simplify(2*M/(r - 2*M) - sp.diff(Asch, r)**2)
Bsch = sp.Function('Bs')(r)
subs = {A: Asch}
ok = []
for k, e in enumerate(eqs):
    ee = e.subs(A, Asch).doit()
    ee = ee.subs(sp.Derivative(B, (r, 2)), sp.diff(sp.sqrt(Bp2), r)).subs(sp.Derivative(B, r), sp.sqrt(Bp2))
    ok.append(sp.simplify(ee))
print('Шварцшильд в уравнениях среза:', ok)
import pickle; pickle.dump((g, Gup, sq, eqs), open('/tmp/claude-0/-home-claude/8f20417e-eecf-5054-8071-09c440210416/scratchpad/rt.pkl', 'wb'))
