#!/usr/bin/env python3
"""ПОЛНАЯ СИСТЕМА УРАВНЕНИЙ СРЕЗА (Редже–Тейтельбойм, вакуум) для статического сферического винтового среза.
Состояние (A, A', B'); на каждом r неизвестные (A'', B'') находятся из условий τ^{μν} b^a_{μν} = 0 (3 нормали),
где τ = G/8π индуцированной метрики (f = 1 − ω²A², h = 1 + A'² + B'²). Интегрируем наружу.
Проверки: (1) шварцшильдовы начальные данные остаются Шварцшильдом; (2) малое отклонение — что делает «материя
вложения»: эффективная масса m_eff(r) = r(1 − 1/h)/2 и скорость на круговой орбите v² = r f'/(2f)."""
import math, numpy as np
from scipy.optimize import least_squares
E = np.diag([1, -1, -1, -1, -1, -1, -1.0])
def geom(r, A, Ap, Bp, App, Bpp, w):
    f = 1 - w * w * A * A; h = 1 + Ap * Ap + Bp * Bp
    fp = -2 * w * w * A * Ap; fpp = -2 * w * w * (Ap * Ap + A * App); hp = 2 * (Ap * App + Bp * Bpp)
    Gtt = (1 - 1 / h) / r ** 2 + hp / (r * h * h)
    Grr = (1 - 1 / h) / r ** 2 - fp / (r * f * h)
    Gthth = -(fpp / (2 * f * h) - fp * fp / (4 * f * f * h) - fp * hp / (4 * f * h * h) + (fp / f - hp / h) / (2 * r * h))
    eps, pr, pt = Gtt, -Grr, -Gthth
    T = np.array([[1, 0, 0, 0, 0, A * w, 0], [0, 1, 0, 0, Ap, 0, Bp], [0, 0, 0, -r, 0, 0, 0], [0, 0, r, 0, 0, 0, 0.]])
    _, _, Vt = np.linalg.svd(T @ E); N = Vt[4:]
    d2 = {'tt': np.array([0, 0, 0, 0, -A * w * w, 0, 0]), 'rr': np.array([0, 0, 0, 0, App, 0, Bpp]),
          'th': np.array([0, -r, 0, 0, 0, 0, 0.]), 'ph': np.array([0, -r, 0, 0, 0, 0, 0.])}
    res = []
    for n in N:
        b = {k: v @ E @ n for k, v in d2.items()}
        res.append((eps / f) * b['tt'] + (pr / h) * b['rr'] + (pt / r ** 2) * (b['th'] + b['ph']))
    return np.array(res), (eps, pr, pt, f, h, fp)

def step_acc(r, s, w, guess):
    A, Ap, Bp = s
    sol = least_squares(lambda x: geom(r, A, Ap, Bp, x[0], x[1], w)[0] * 1e3, guess, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return sol.x, np.abs(geom(r, A, Ap, Bp, sol.x[0], sol.x[1], w)[0]).max()

def schw(r, M, w):
    A = math.sqrt(2 * M / r) / w; Ap = -0.5 * A / r
    Bp = math.sqrt(2 * M / (r - 2 * M) - Ap * Ap); App = 0.75 * A / r ** 2
    # B'' из производной B'² = 2M/(r−2M) − A'²
    d = (-2 * M / (r - 2 * M) ** 2 - 2 * Ap * App) / (2 * Bp)
    return A, Ap, Bp, App, d

def integrate(M, w, r0, r1, dA=0.0, dAp=0.0, n=4000):
    A, Ap, Bp, App, Bpp = schw(r0, M, w); s = np.array([A * (1 + dA), Ap * (1 + dAp), Bp]); guess = np.array([App, Bpp])
    rs = np.linspace(r0, r1, n); h_ = rs[1] - rs[0]; out = []; worst = 0
    for r in rs[:-1]:
        def deriv(rr, ss, g):
            acc, rres = step_acc(rr, ss, w, g); return np.array([ss[1], acc[0], acc[1]]), acc, rres
        k1, acc, e1 = deriv(r, s, guess); guess = acc
        k2, _, e2 = deriv(r + h_ / 2, s + h_ / 2 * k1, guess); k3, _, e3 = deriv(r + h_ / 2, s + h_ / 2 * k2, guess); k4, _, e4 = deriv(r + h_, s + h_ * k3, guess)
        worst = max(worst, e1, e2, e3, e4)
        s = s + h_ / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        _, (eps, pr, pt, f, h, fp) = geom(r, s[0], s[1], s[2], acc[0], acc[1], w)
        out.append((r, f, h, 0.5 * r * (1 - 1 / h), r * fp / (2 * f) if f > 0 else np.nan, eps, pr, pt))
    return np.array(out), worst

if __name__ == '__main__':
    M, w = 1.0, 1.0
    A, Ap, Bp, App, Bpp = schw(10.0, M, w)
    r_, (eps, pr, pt, f, h, fp) = geom(10.0, A, Ap, Bp, App, Bpp, w)
    print(f'проверка формул: Шварцшильд при r = 10 — ε, p_r, p_t = {eps:.1e}, {pr:.1e}, {pt:.1e}; f = {f:.4f}, 1/h = {1 / h:.4f}; невязка {np.abs(r_).max():.1e}')
    for dA in (0.0, 0.02, -0.02, 0.1):
        o, worst = integrate(M, w, 10.0, 60.0, dA=dA, n=1500)
        sel = [0, len(o) // 5, 2 * len(o) // 5, 3 * len(o) // 5, len(o) - 1]
        print(f'δA/A = {dA:+.2f}: невязка условий ≤ {worst:.1e}; r: ' + ' '.join(f'{o[i, 0]:.0f}' for i in sel))
        print(f'   m_eff = r(1 − 1/h)/2: ' + ' '.join(f'{o[i, 3]:.3f}' for i in sel) + '   (Шварцшильд: 1.000)')
        print(f'   v² = r f′/(2f):        ' + ' '.join(f'{o[i, 4]:.4f}' for i in sel) + '   (Шварцшильд: ' + ' '.join(f'{M / (o[i, 0] - 2 * M):.4f}' for i in sel) + ')')
        print(f'   ε, p_r (×1e4) при r = {o[sel[2], 0]:.0f}: {o[sel[2], 5] * 1e4:+.3f}, {o[sel[2], 6] * 1e4:+.3f}; p_r/p_t = {o[sel[2], 6] / o[sel[2], 7] if o[sel[2], 7] else float("nan"):.3f}')
