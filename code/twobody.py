#!/usr/bin/env python3
"""ДВА ПОДВИЖНЫХ ТЕЛА НА ЗОЛОТОМ КРИСТАЛЛЕ 1+1 (самосогласованно, «среднее поле»).
Частицы a (m_a, заряд q) и b (m_b, заряд −q). Поле частицы b в 1+1: A⁰ = −(Q/2)|x − X_b(t)|, следует за центром b; a видит
U_a(t, x) = (|qQ|/2)|x − X_b(t)| (притяжение), и наоборот. Связь — световой уголок (∫U dt по двум световым отрезкам — квадратура
Гаусса с разбиением на изломе) + вставка −iU′; частица — ветвь SJ, пакет покоя. Итерации: траектории → поля → пакеты → центры.
Проверка: смещения обратно массам (третий закон), центр масс неподвижен."""
import os, sys, math, numpy as np
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
sys.argv = _a
rho, Lw = 4.0, float(os.environ.get('LW', 18))
X = CH.sym_world(rho, Lw).X; t, x = X[:, 0], X[:, 1]; n = len(X)
d = X[None, :, :] - X[:, None, :]; Cm = d[..., 0] > np.abs(d[..., 1]) + 1e-12; del d
ma, mb = float(os.environ.get('MA', 1.0)), float(os.environ.get('MB', 2.0)); qQ = 0.16; F = qQ / 2
t0, xa0, xb0 = -8.0, 2.0, -2.0; steps = np.arange(1.0, 9.5, 1.0)
gx, gw = np.polynomial.legendre.leggauss(8)
def seg_integral(ta, xa_, tb, dirn, Xo):
    """∫ F|x(t) − Xo(t)| dt по световому отрезку от (ta, xa_) до времени tb, x(t) = xa_ + dirn·(t − ta); разбиение на изломе."""
    g = lambda tt: (xa_ + dirn * (tt - ta)) - Xo(tt)
    ga, gb = g(ta), g(tb); tm = np.where(ga * gb < 0, ta + (tb - ta) * ga / (ga - gb + 1e-300), tb)
    tot = np.zeros_like(ta)
    for lo, hi in ((ta, tm), (tm, tb)):
        h = 0.5 * (hi - lo)
        for xg, wg in zip(gx, gw):
            tt = lo + h * (xg + 1); tot += wg * h * F * np.abs(g(tt))
    return tot
def W_for(m, Xo):
    """SJ-ветвь частицы массы m в поле партнёра с траекторией Xo(t)."""
    I, J = np.nonzero(Cm); ty, xy, tx, xx = t[I], x[I], t[J], x[J]
    tc = 0.5 * ((ty - xy) + (tx + xx)); xc = 0.5 * ((ty + xy) - (tx - xx))      # угол (u_x, v_y): t_c, x_c
    tot = np.empty(len(I))
    for s in range(0, len(I), 400000):
        sl = slice(s, s + 400000)
        tot[sl] = seg_integral(ty[sl], xy[sl], tc[sl], -1.0, Xo) + seg_integral(tc[sl], xc[sl], tx[sl], +1.0, Xo)
    Phi = np.zeros((n, n), complex); Phi[I, J] = 0.5 * np.exp(1j * tot)
    dU = F * np.sign(x - Xo(t)); B = -(m * m - 1j * dU) / rho
    K = np.linalg.solve((np.eye(n) - Phi * B[None, :]).T, Phi.T).T
    lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    return (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
def track(W, xs, Xguess):
    f = np.where(np.abs(t - t0) < 0.45, np.exp(-(x - xs) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex); psi = W.T @ f
    out = []
    for s in steps:
        S = np.abs(t - (t0 + s)) < 0.5; c = Xguess(t0 + s); S = S & (np.abs(x - c) < 4.0)
        p = np.abs(psi[S]) ** 2; out.append((p * x[S]).sum() / p.sum())
    return np.array(out)
def interp(vals, x_init):
    ts = np.r_[t0, t0 + steps]; vs = np.r_[x_init, vals]
    return lambda tt: np.interp(tt, ts, vs)
if __name__ == '__main__':
    print(f'событий {n}; m_a = {ma}, m_b = {mb}; сила F = {F}; старт: a в {xa0}, b в {xb0}')
    Xa = lambda tt: np.full_like(np.asarray(tt, float), xa0); Xb = lambda tt: np.full_like(np.asarray(tt, float), xb0)
    for it in range(4):
        Wa = W_for(ma, Xb); Wb = W_for(mb, Xa)
        ca = track(Wa, xa0, Xa); cb = track(Wb, xb0, Xb)
        Xa, Xb = interp(ca, xa0), interp(cb, xb0)
        print(f'итерация {it + 1}: a ' + ' '.join(f'{v:+.2f}' for v in ca[1::2]) + ' | b ' + ' '.join(f'{v:+.2f}' for v in cb[1::2])); sys.stdout.flush()
    # свободные (без поля) — вычесть дрейф пакета от края
    Wa0 = W_for(ma, lambda tt: np.full_like(np.asarray(tt, float), 1e6)); Wb0 = W_for(mb, lambda tt: np.full_like(np.asarray(tt, float), 1e6))
    fa = track(Wa0, xa0, lambda tt: np.full_like(np.asarray(tt, float), xa0)); fb = track(Wb0, xb0, lambda tt: np.full_like(np.asarray(tt, float), xb0))
    da, db = ca - fa, cb - fb
    print('t − t₀:            ' + ' '.join(f'{s:6.0f}' for s in steps))
    print('сдвиг a (лёгкая):  ' + ' '.join(f'{v:+6.3f}' for v in da))
    print('сдвиг b (тяжёлая): ' + ' '.join(f'{v:+6.3f}' for v in db))
    print('−Δa/Δb:            ' + ' '.join(f'{-a / b:6.2f}' if abs(b) > 0.02 else '     —' for a, b in zip(da, db)) + f'   (ожидание m_b/m_a = {mb / ma:.2f})')
    print('центр масс:        ' + ' '.join(f'{(ma * a + mb * b) / (ma + mb):+6.3f}' for a, b in zip(da, db)))
    mu = ma * mb / (ma + mb)
    print('классика, сближение Δ(x_a − x_b): ' + ' '.join(f'{-F / mu * s * s / 2:+.3f}' for s in steps) + '; кристалл: ' + ' '.join(f'{a - b:+.3f}' for a, b in zip(da, db)))
