"""Трек 1+1, шаг А2: ядро — не трубка, а частица. Две частицы с массой «из глубины окна» при ОДНОМ κ: ядро — k = 0 (останавливается на всех событиях),
«электрон» — k = 2 (только на глубоких): массы 1 и τ^{−2} = 0.382. Притяжение — ковариантная вершина из порядка (F/2)·[события несравнимы]·4m₁m₂/ρ²
(maxwell-doc §26; в статике — потенциал F|x₁ − x₂|). Пара — на P×P лестницей по слоям (как «гелий» 1+1). Сверка тем же кристаллом и прибором:
одна частица массы m_e и одна частица приведённой массы μ в поле F|x| — сдвиг пары должен лечь у μ (отдача ядра)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, time, numpy as np
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
from goldlab import worlds as Wd, propagate as Pr
from goldlab.core import numbers, ST, SI, TAU, r_for_density
from scipy.linalg import solve_triangular
from slices import fit_modes
L = float(os.environ.get('LL', '26')); rho = 4.0; kap = 0.25; F = float(os.environ.get('FF', '0.06')); kE = int(os.environ.get('KE', '2')); MODE = os.environ.get('MODE', 'geo'); T0 = time.time()
w = Wd.gold11(rho, L); X = w.X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
r = r_for_density(rho, 2); c, cp = numbers(-L / ST, L / ST, -r / SI, r / SI); d, dp = numbers(-L, L, -r, r)
tw = {round(a, 9): (b * SI) ** 2 for a, b in zip(c * ST, cp)}; xw = {round(a, 9): b ** 2 for a, b in zip(d, dp)}
Wsh = np.array([tw[round(a, 9)] + xw[round(b, 9)] for a, b in zip(t, x)])
deepE = Wsh <= (r * TAU ** (-kE)) ** 2
mN, mE = math.sqrt(kap * rho), math.sqrt(kap * rho * deepE.mean()); mu = mN * mE / (mN + mE)
if MODE == 'geo':  bN, bE = -kap * np.ones(n), np.where(deepE, -kap, 0.0)
else:              bN, bE = -mN ** 2 / rho * np.ones(n), -mE ** 2 / rho * np.ones(n)
Phi = np.zeros((n, n))
for i0 in range(0, n, 1000):
    dt = t[None, :] - t[i0:i0 + 1000, None]; dx = x[None, :] - x[i0:i0 + 1000, None]; Phi[i0:i0 + 1000] = 0.5 * ((dt > 1e-12) & (dt * dt - dx * dx > 1e-12))
inc = (Phi == 0) & (Phi.T == 0); np.fill_diagonal(inc, False)
def Kof(b):  # K[источник, цель] = Φ + ΦbΦ + … = (I − Φ·b)⁻¹Φ;  Φ строго верхнетреугольная (по времени)
    return solve_triangular(np.eye(n) - Phi * b[None, :], Phi, lower=False, unit_diagonal=True, check_finite=False)
KN, KE = Kof(bN), Kof(bE)
print('мир 1+1 L=%g, %d событий; режим %s; m_N = %.3f (k=0), m_e = %.3f (k=%d), μ = %.3f; F = %.3f   %.0f с' % (L, n, MODE, mN, mE, kE, mu, F, time.time() - T0), flush=True)
lv, inv = np.unique(np.round(t, 9), return_inverse=True); layers = [np.nonzero(inv == j)[0] for j in range(len(lv))]
ts = -L + 6; src = np.abs(t - ts) < 0.45; gN = np.exp(-(x / 2.5) ** 2); gE = np.exp(-(x / 3.0) ** 2)
fN, fE = np.where(src, gN, 0.0), np.where(src, gE, 0.0)
rd = (t > ts + 2) & (t < L - 5) & (np.abs(x) < L - 8)
def read1(phi, g, guess):
    ok = [j for j in range(len(lv)) if (rd[layers[j]]).any()]; tt = lv[ok]; s = np.array([(g[layers[j]] * phi[layers[j]] * rd[layers[j]]).sum() for j in ok])
    om, ga, amp, rel = fit_modes(tt, s[None, :], [guess, -guess, 0.0], bound_g=0.3); i = int(np.argmax(np.where(np.abs(om) > 0.05, amp, 0))); return abs(om[i]), rel
wN, _ = read1(KN.T @ fN, gN, mN); wE, _ = read1(KE.T @ fE, gE, mE)
print('свободные частоты покоя (тот же прибор): ядро %.4f, электрон %.4f' % (wN, wE), flush=True)
# одна частица в статическом поле F|x| (уголок + вставка −iU′ = КГ, канон 1+1) — массы m_e и μ (масса — обычная на всех событиях, для эталона)
Uf = lambda tt, xx: F * np.abs(xx); dU = F * np.sign(x)
def one_body(m_):
    phi = Pr.corner_respond_general(X, Uf, dU, m_, rho, fE, 1, 1.0); return read1(phi, gE, m_ + 0.2)
eE, _ = one_body(mE); eM, _ = one_body(mu); fE0, _ = read1(KE.T @ fE, gE, mE); fM0, _ = read1(Kof(-mu ** 2 / rho * np.ones(n)).T @ fE, gE, mu)
print('одна частица в F|x|: масса m_e — уровень %.4f (над массой %.4f); масса μ — %.4f (над массой %.4f)   %.0f с' % (eE, eE - fE0, eM, eM - fM0, time.time() - T0), flush=True)
Wv = 4 * mN * mE * (F / 2) / rho ** 2
def pair(on):
    A = np.zeros((n, n)); H = np.zeros((n, n)); ss = []
    for j, Zl in enumerate(layers):
        A[Zl] = KN[:, Zl].T @ H
        G = np.outer(fN[Zl], fE)
        if on: G = G - Wv * inc[Zl] * A[Zl]          # КГ (второй порядок): вставка вещественная, как −2EU у одной частицы
        if np.any(G): H[Zl] = G @ KE
        if rd[Zl].any(): ss.append((lv[j], (np.outer(gN[Zl] * rd[Zl], gE * rd) * A[Zl]).sum()))
    return np.array([a for a, b in ss]), np.array([b for a, b in ss])
def scanfit(tt, s, known, lo, hi):
    best = None
    for Om in np.linspace(lo, hi, 1401):
        fr = [Om, -Om] + [v for k_ in known for v in (k_, -k_)] + [0.0]; A_ = np.c_[np.exp(-1j * np.outer(tt, fr)), tt]
        cf = np.linalg.lstsq(A_, s, rcond=None)[0]; rr = np.linalg.norm(A_ @ cf - s) / np.linalg.norm(s)
        if best is None or rr < best[0]: best = (rr, Om, abs(cf[0]) + abs(cf[1]))
    return best
for on in (0, 1):
    tt, s = pair(on); M0 = wN + wE; np.save('pair_geo11_%s_on%d.npy' % (MODE, on), np.c_[tt, s.real, s.imag])
    rr, Om, am = scanfit(tt, s.astype(complex), [wN, wE, wN - wE], M0 - 0.25, M0 + 0.6)
    print('пара %s: частота пары %.4f (невязка %.3f, амплитуда %.3g) → над суммой свободных масс %+.4f   %.0f с' % ('с притяжением' if on else 'без взаимодействия', Om, rr, am, Om - M0, time.time() - T0), flush=True)
print('ИТОГ (%s): сдвиг пары против одной частицы μ (%.4f) и m_e (%.4f)' % (MODE, eM - fM0, eE - fE0), flush=True)
