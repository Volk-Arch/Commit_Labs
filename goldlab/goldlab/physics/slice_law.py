"""ЗАКОН СРЕЗА — уравнения Редже — Тейтельбойма (экстремум действия по форме вложения) для статического сферического винтового среза (журнал slice-doc §5–6,
track31-doc §23, §512; перенесено из архива, ext/rt_ode.py). Состояние (A, A′, B′); на каждом r (A″, B″) — из условий τ^{μν}b^a_{μν} = 0 по трём нормалям,
τ = G/8π индуцированной метрики (f = 1 − ω²A², h = 1 + A′² + B′²). Шварцшильдовы начальные данные остаются Шварцшильдом; отклонение δA — «материя вложения».
rt_cut — таблица среза для world.bent.Cut."""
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


def rt_cut(M, omega, dA, r_in=1.8, r_out=16.0, n=700):
    """срез по закону Р — Т: начальные данные Шварцшильда при r_in с отклонением δA/A, интегрирование наружу (РК4). Таблица r, A, A′, B′, B, f, h."""
    A, Ap, Bp, App, Bpp = schw(r_in, M, omega); st = np.array([A * (1 + dA), Ap, Bp]); guess = np.array([App, Bpp])
    rs = np.linspace(r_in, r_out, n); hh = rs[1] - rs[0]; tab = [(r_in, *st)]
    for r in rs[:-1]:
        def der(rr, ss, g):
            acc, _ = step_acc(rr, ss, omega, g); return np.array([ss[1], acc[0], acc[1]]), acc
        k1, acc = der(r, st, guess); guess = acc; k2, _ = der(r + hh / 2, st + hh / 2 * k1, guess); k3, _ = der(r + hh / 2, st + hh / 2 * k2, guess); k4, _ = der(r + hh, st + hh * k3, guess)
        st = st + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4); tab.append((r + hh, *st))
    T = np.array(tab); Bc = np.concatenate([[0.0], np.cumsum(0.5 * (T[1:, 3] + T[:-1, 3]) * np.diff(T[:, 0]))])
    f = 1 - omega ** 2 * T[:, 1] ** 2; h = 1 + T[:, 2] ** 2 + T[:, 3] ** 2
    return dict(r=T[:, 0], A=T[:, 1], Ap=T[:, 2], Bp=T[:, 3], B=Bc, f=f, h=h, M=M, dA=dA)
