"""Трек 1+1, п. Б5: молекула H₂ на золотом кристалле 1+1 — ковалентная связь из обмена.
Два неподвижных ядра (Борн — Оппенгеймер) в x = ±R/2: поле каждого — из порядка, ½ за каждое событие трубки ядра в прошлом конусе (как orderatom).
Два электрона — компоненты Дирака по световому уголку (канон 1+1), пара — лестница по слоям с вершиной i(e²/ρ²)(Ē − U₁)(Ē − U₂)·[несравнимы]
(«гелий» 1+1, fermions.pair_vector, §15–17). Каналы: синглет — оба на связывающей σ_g; триплет — σ_g ∧ σ_u. Полная энергия E(R) = E_пары + V_яд, V_яд = −(e²/2)R.
Сверка: та же машина для атома H (одно ядро) → 2E_H; непрерывная КВ двух тел (Дирак, положительные орбитали) — тем же смыслом, что в pair_vector."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, time, numpy as np
sys.path.insert(0, _ROOT)
from goldlab import worlds as Wd, observe as Ob, fermions as Fe
from goldlab.causal import causal
from goldlab.propagate import GridField
L = float(os.environ.get('LL', '30')); rho = 4.0; e2 = float(os.environ.get('E2', '0.2')); m = 1.0; at = float(os.environ.get('AT', '0.5')); T0 = time.time()
RS = [float(v) for v in os.environ.get('RS', '2').split(',')]; MODE = os.environ.get('MODE', 'crystal')
w = Wd.gold11(rho, L); t, x, n = w.t, w.x, w.n; ts = -L + 10; C = causal(w.X)
def field(centers, g):
    """U = Σ_j c_j·N_j: N_j — число событий трубки j (|x − x_j| < at) в прошлом конусе; c_j = −(g/2)/(события трубки на единицу времени).
    Вычитается однородная часть αt + β (калибровка: точка отсчёта энергии) при известной форме (g/2)·Σ|x − x_j|; возвращает поле на сетке и в событиях."""
    tg = np.arange(-L - 0.5, L + 0.51, 0.05); xg = np.arange(-L - 0.5, L + 0.51, 0.05); Tm, Xm = np.meshgrid(tg, xg, indexing='ij'); V = np.zeros(Tm.shape); Uev = np.zeros(n)
    for xc in centers:
        tube = np.nonzero(np.abs(x - xc) < at)[0]; te, xe = t[tube], x[tube]; rate = len(tube) / np.ptp(t[tube]); c = -(g / 2) / rate
        Uev += c * C[tube].sum(0)
        for r0 in range(0, len(tg), 40):
            tt, xx = Tm[r0:r0 + 40], Xm[r0:r0 + 40]; acc = np.zeros(tt.shape)
            for s0 in range(0, len(te), 64): acc += ((tt[..., None] - te[s0:s0 + 64]) > np.abs(xx[..., None] - xe[s0:s0 + 64])).sum(-1)
            V[r0:r0 + 40] += c * acc
    shape = sum(np.abs(x - xc) for xc in centers); S = (t > ts) & (t < L - 4) & (np.min([np.abs(x - xc) for xc in centers], 0) > at + 0.3) & (np.abs(x) < 10)
    (al, be, F), *_ = np.linalg.lstsq(np.c_[t[S], np.ones(S.sum()), shape[S]], Uev[S], rcond=None)
    V = V - al * Tm - be; Uf = GridField(tg, xg, V); return Uf, Uev - al * t - be, F
gs = lambda s: (1 + s) * np.exp(-s * s / 2); gu = lambda s: s * np.exp(-s * s / 8); src = np.abs(t - ts) < 0.45
fa, fb = np.where(src, gs(x), 0), np.where(src, gu(x), 0); sel = (t > ts + 1.5) & (t < L - 8) & (np.abs(x) < 8)
inc = ~(C | C.T); np.fill_diagonal(inc, False)
lv = np.unique(np.round(t, 9)); layers = [np.nonzero(np.abs(t - v_) < 1e-9)[0] for v_ in lv]
R_ = np.nonzero(sel)[0]; tR = np.unique(np.round(t[R_], 9)); layR = [R_[np.abs(t[R_] - v_) < 1e-9] for v_ in tR]
def one_body(Uf):
    K, _ = Fe.dirac_component_K(w, Uf, m); pa, pb = K.T @ fa, K.T @ fb; om = np.linspace(0.8, 2.0, 2401); out = []
    for g_, p_ in ((gs, pa), (gu, pb)):
        S = Ob.spectrum(t[sel], g_(x[sel]) * p_[sel], om); out.append(max(Ob.peaks(om, S / S.max(), 0.05), key=lambda z: z[1])[0])
    return K, pa, pb, out
def hfun(xc, a_):
    tab = dict(zip(np.round(xc, 6), np.conj(a_))); return np.array([tab.get(v_, 0) for v_ in np.round(x, 6)])
def pair_level(K, Fm, P1, P2, sgn, Eb, Uev, guess, on):
    A = np.zeros((n, n), complex); H = np.zeros((n, n), complex); nz = Eb - Uev; Wv = (math.sqrt(e2) / rho) * nz
    for Zl in layers:
        A[Zl] = K[:, Zl].T @ H; G = Fm[Zl] + (1j * (Wv[Zl, None] * Wv[None, :]) * inc[Zl] * A[Zl] if on else 0)
        if np.any(G): H[Zl] = G @ K
    s = np.array([(np.outer(P1[Z_], P2[Z_]) * A[np.ix_(Z_, Z_)]).sum() + (sgn * (np.outer(P2[Z_], P1[Z_]) * A[np.ix_(Z_, Z_)]).sum() if sgn else 0) for Z_ in layR]); del A, H
    ow = np.linspace(1.8, 3.8, 4001); S = Ob.spectrum(tR, s, ow); S /= S.max(); pk = Ob.peaks(ow, S, 0.05); print('      пики:', [(round(a, 3), round(b, 2)) for a, b in pk], flush=True); return min(pk, key=lambda z: abs(z[0] - guess))[0]
# атом H той же машиной (одно ядро, та же трубка)
UfH, UevH, FH = field([0.0], e2); _, _, _, (EH, EH1) = one_body(UfH)
print('мир 1+1 L=%g, %d событий, e² = %.2f; атом H на кристалле: наклон поля %.4f (цель %.3f), уровень %.4f (нечётный %.4f); 2E_H = %.4f   %.0f с' % (L, n, e2, FH, e2 / 2, EH, EH1, 2 * EH, time.time() - T0), flush=True)
for R in RS:
    Uf, Uev, F = field([0.0], 2 * e2) if R == 0 else field([-R / 2, R / 2], e2); K, pa, pb, (Eg, Eu) = one_body(Uf)
    xc, amp = Fe.crystal_orbitals(w, pa + pb, [Eg, Eu], ts + 1.5, L - 4); hg, hu = hfun(xc, amp[0]), hfun(xc, amp[1])
    Vnn = -(e2 / 2) * R; res = {}
    for key, Fm, P1, P2, sgn, Eb, guess in (('синглет σg²', np.outer(fa, fa), hg, hg, 0, Eg, 2 * Eg), ('триплет σg∧σu', np.outer(fa, fb) - np.outer(fb, fa), hg, hu, -1, 0.5 * (Eg + Eu), Eg + Eu)):
        e0 = pair_level(K, Fm, P1, P2, sgn, Eb, Uev, guess, 0); e1 = pair_level(K, Fm, P1, P2, sgn, Eb, Uev, e0 - 0.15, 1); res[key] = (e0, e1)
    print('R = %.1f: наклон %.4f; σg = %.4f, σu = %.4f; синглет %.4f → %.4f, триплет %.4f → %.4f; E(R) − 2E_H: синглет %+.4f, триплет %+.4f   %.0f с' % (
        R, F, Eg, Eu, *res['синглет σg²'], *res['триплет σg∧σu'], res['синглет σg²'][1] + Vnn - 2 * EH, res['триплет σg∧σu'][1] + Vnn - 2 * EH, time.time() - T0), flush=True)
