#!/usr/bin/env python3
"""Есть ли у среза «материя вложения» (тёмная материя Редже–Тейтельбойма) при сферической симметрии?
Уравнения среза: G^{μν} b^a_{μν} = 0 по каждой нормали a. Запишем G = 8π τ, τ = diag(ε, p_r, p_t, p_t) (статика, сфера).
Тогда τ^{μν} b^a_{μν} = 0 — линейная система на (ε, p_r, p_t) с матрицей из второй фундаментальной формы b.
Если матрица невырождена — τ = 0, и срез подчиняется ровно Эйнштейну (без тёмной материи) в этом классе срезов."""
import sympy as sp, numpy as np
t, r, th, ph, w, M = sp.symbols('t r theta phi omega M', positive=True)
Af = sp.sqrt(2*M/r)/w
Bp = sp.sqrt(2*M/(r - 2*M) - sp.diff(Af, r)**2)
Bf = sp.Function('Bf')(r)
xs = [t, r, th, ph]
Y = sp.Matrix([t, r*sp.sin(th)*sp.cos(ph), r*sp.sin(th)*sp.sin(ph), r*sp.cos(th), Af*sp.cos(w*t), Af*sp.sin(w*t), Bf])
eta = sp.diag(1, -1, -1, -1, -1, -1, -1)
Tan = [Y.diff(x) for x in xs]
H = [[Y.diff(a).diff(b) for b in xs] for a in xs]
def num(e, vals):
    e = e.subs(sp.Derivative(Bf, (r, 2)), sp.diff(Bp, r)).subs(sp.Derivative(Bf, r), Bp)
    return float(sp.N(e.subs(vals)))
import sys
CASES = [(1, 1.0, rv) for rv in (4.0, 6.0, 10.0, 20.0, 40.0)] + [(1, wv, 10.0) for wv in (0.5, 2.0, 4.0)]
for (Mv, wv, rv) in CASES:
    vals = {M: Mv, w: wv, r: rv, t: 0.3, th: 1.1, ph: 0.4}
    T = np.array([[num(c, vals) for c in v] for v in Tan])            # 4 касательных
    Hn = np.array([[[num(c, vals) for c in H[a][b]] for b in range(4)] for a in range(4)])
    E = np.diag([1, -1, -1, -1, -1, -1, -1.0])
    # нормали: ортогональное дополнение касательных в метрике η
    Mx = T @ E; _, s, Vt = np.linalg.svd(Mx); Nb = Vt[4:]                # 3 вектора, η-ортогональные касательным
    gq = T @ E @ T.T; ginv = np.linalg.inv(gq)
    f = gq[0, 0]; h = -gq[1, 1]
    rows = []
    for nvec in Nb:
        b = np.einsum('abk,k->ab', Hn @ E, nvec) if False else np.array([[Hn[a, c] @ E @ nvec for c in range(4)] for a in range(4)])
        # τ^{μν} = g^{μα} τ_α^β g^{βν}... для диагонального τ^μ_ν = diag(ε, p_r, p_t, p_t): τ^{μν} = τ^μ_α g^{αν}
        cols = []
        for comp in (np.diag([1, 0, 0, 0]), np.diag([0, 1, 0, 0]), np.diag([0, 0, 1, 1])):
            tup = comp @ ginv; cols.append(np.sum(tup * b))
        rows.append(cols)
    Mat = np.array(rows); sv = np.linalg.svd(Mat, compute_uv=False)
    print(f'M = {Mv}, ω = {wv}, r = {rv}: f = {f:.4f} (Шварцшильд {1 - 2*Mv/rv:.4f}); сингулярные числа матрицы (нормали × (ε, p_r, p_t)): '
          f'{np.round(sv, 5)} ⇒ {"τ = 0: только Эйнштейн" if sv.min() > 1e-8 * sv.max() else "ВЫРОЖДЕНА: есть материя вложения"}')
    nv = np.linalg.svd(Mat)[2][-1]; nv = nv / (nv[0] if abs(nv[0]) > 1e-12 else 1)
    zero_rows = [np.abs(rw).max() < 1e-10 for rw in rows]
    print(f'      допустимое направление τ: ε : p_r : p_t = 1 : {nv[1]:+.4f} : {nv[2]:+.4f}; нулевых строк (нормалей без изгиба): {sum(zero_rows)}')
