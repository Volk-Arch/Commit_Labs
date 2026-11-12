#!/usr/bin/env python3
"""КРИСТАЛЛ С ТЕНЬЮ ИЗ ДВУХ КОПИЙ (8 направлений в 3+1, 4 в 1+1) — быстрая проверка существования.
Рецепт золотого кристалла: координаты в Z[τ], форма τt² − x² лоренцева у нас и определённая у сопряжённой (τ' < 0).
Обобщение: вполне вещественное кубическое поле K = Q(θ), θ = 2cos(2π/7) (x³ + x² − 2x − 1 = 0), корни
θ₁ ≈ 1.247 > 0, θ₂ ≈ −0.445, θ₃ ≈ −1.802 < 0. Форма θt² − x²: у нас лоренцева, у ОБЕИХ сопряжённых — определённая.
Тень = две плоскости (по одной на сопряжение) ⇒ в 1+1 четыре направления, в 3+1 — восемь (4·(степень − 1)).
Буст: t' = p t + q x, x' = θ q t + p x, где p² − θq² = 1 (p, q ∈ Z[θ]); в тени он — поворот (форма там определённая)."""
import itertools, math, numpy as np
R3 = np.roots([1, 1, -2, -1]).real; R3 = np.sort(R3)[::-1]          # θ₁, θ₂, θ₃
TH = R3[0]
def ev(c):                      # координаты (a0, a1, a2) -> значения при трёх вложениях
    c = np.asarray(c, float); return c[..., 0, None] + c[..., 1, None] * R3 + c[..., 2, None] * R3 ** 2
def mul(a, b):                  # умножение в Z[θ] с θ³ = −θ² + 2θ + 1
    a0, a1, a2 = a; b0, b1, b2 = b
    c = [a0 * b0, a0 * b1 + a1 * b0, a0 * b2 + a1 * b1 + a2 * b0, a1 * b2 + a2 * b1, a2 * b2]
    # θ³ = 1 + 2θ − θ²;  θ⁴ = θ·θ³ = θ + 2θ² − θ³ = −1 − θ + 3θ²
    return (c[0] + c[3] - c[4], c[1] + 2 * c[3] - c[4], c[2] - c[3] + 3 * c[4])
TH_EL = (0, 1, 0)
# 1) ищем буст: p² − θ q² = 1, p ≠ ±1
N = 4; rng = range(-N, N + 1); best = None
P = np.array(list(itertools.product(rng, repeat=3))); vP = ev(P)
for q in itertools.product(rng, repeat=3):
    if q == (0, 0, 0): continue
    vq = ev(np.array(q))
    need = 1 + R3 * vq ** 2                                        # p² должно быть равно этому при всех вложениях
    if np.any(need < 0): continue
    ok = np.all(np.abs(vP ** 2 - need) < 1e-9, axis=1) & (vP[:, 0] > 1)
    for i in np.nonzero(ok)[0]:
        p = tuple(int(v) for v in P[i]); pv = vP[i]
        if best is None or pv[0] < best[2][0]: best = (p, q, pv, vq)
p, q, pv, vq = best
exact = tuple(int(v) for v in np.subtract(mul(p, p), mul(TH_EL, mul(q, q))))
print(f'буст найден: p = {p}, q = {q} (коэффициенты при 1, θ, θ²); p² − θq² = {exact} (точно 1 = (1,0,0))')
eta = math.acosh(pv[0]); ang = [math.degrees(math.acos(max(-1, min(1, pv[j])))) for j in (1, 2)]
print(f'   в мире — буст с быстротой η = {eta:.4f} (скорость {math.tanh(eta):.4f}); в тени — повороты на {ang[0]:.2f}° и {ang[1]:.2f}° (две плоскости)')
# 2) строим 1+1-кристалл: (t, x) ∈ Z[θ]², тень (√|θ_j| t_j, x_j), j = 2, 3 — в 4-шаре радиуса Rw; мир в ящике
Rw, L = 1.6, 9.0
def coords(lo, hi, R):
    out = []
    for c in itertools.product(range(-60, 61), range(-14, 15), range(-14, 15)):
        pass
    return out
# перебор: коэффициенты (a0, a1, a2) с ограниченными тремя значениями — через обратную матрицу Вандермонда
V = np.vstack([np.ones(3), R3, R3 ** 2]).T                         # значения = V @ a
Vi = np.linalg.inv(V)
def elements(box1, box23):
    corners = np.array(list(itertools.product(box1, box23[0], box23[1])))
    A = corners @ Vi.T; lo = np.floor(A.min(0)).astype(int); hi = np.ceil(A.max(0)).astype(int)
    G = np.array(list(itertools.product(*[range(l, h + 1) for l, h in zip(lo, hi)])))
    vals = G @ V.T
    m = (vals[:, 0] >= box1[0]) & (vals[:, 0] <= box1[1]) & (np.abs(vals[:, 1]) <= box23[0][1]) & (np.abs(vals[:, 2]) <= box23[1][1])
    return G[m], vals[m]
s2, s3 = math.sqrt(-R3[1]), math.sqrt(-R3[2])
Gt, Vt = elements((-L, L), ((-Rw / s2, Rw / s2), (-Rw / s3, Rw / s3)))
Gx, Vx = elements((-L, L), ((-Rw, Rw), (-Rw, Rw)))
print(f'значений координаты: t — {len(Gt)}, x — {len(Gx)}')
T1 = Vt[:, None, :]; X1 = Vx[None, :, :]
sh = (s2 * T1[..., 1]) ** 2 + X1[..., 1] ** 2 + (s3 * T1[..., 2]) ** 2 + X1[..., 2] ** 2
it, ix = np.nonzero(sh <= Rw ** 2)
W = np.c_[math.sqrt(TH) * Vt[it, 0], Vx[ix, 0]]                    # физические T = √θ t, x
ints = {tuple(Gt[a]) + tuple(Gx[b]) for a, b in zip(it, ix)}
print(f'точек мира в ящике: {len(W)}')
# 3) точная инвариантность: образ каждой точки под бустом — снова точка кристалла (проверяем в центральной части)
def boost(tc, xc): return tuple(np.add(mul(p, tc), mul(q, xc))), tuple(np.add(mul(TH_EL, mul(q, tc)), mul(p, xc)))
inside = 0; hit = 0
for a, b in zip(it, ix):
    tc, xc = tuple(Gt[a]), tuple(Gx[b])
    t2, x2 = boost(tc, xc); tv, xv = ev(np.array(t2)), ev(np.array(x2))
    if abs(tv[0]) < L * 0.9 and abs(xv[0]) < L * 0.9:
        inside += 1; hit += (t2 + x2) in ints
print(f'буст переводит точки кристалла в точки кристалла: {hit} из {inside} (внутри ящика)')
# 4) плотность одинакова в любой системе отсчёта: число точек в ромбе и в его бусте
def diamond(c, half, eta_):                                         # ромб с полудиагональю half в системе с быстротой eta_
    ch, shh = math.cosh(eta_), math.sinh(eta_); d = W - c
    u = ch * d[:, 0] - shh * d[:, 1]; v = -shh * d[:, 0] + ch * d[:, 1]
    return int(((np.abs(u) + np.abs(v)) <= half).sum())
dens = len(W) / 1.0
for e_ in (0.0, eta, -eta):   # 2η уже не влезает в ящик
    print(f'   ромб площади {2 * 3.0 ** 2:.0f} в системе η = {e_:+.3f}: {diamond(np.zeros(2), 3.0, e_)} точек')
