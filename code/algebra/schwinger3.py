"""Модель Швингера, шаг 3 (кристалл): поляризация моря, считанная на ДАЛЬНИХ парах (точечное расщепление Швингера), а не по диагонали.
Море = знак спектра SJ: P₊ = Σ_{λ>0} v v† (schwinger2/sea_free: дальняя часть P₊ = −(1/2πρL)(1/Δu + 1/Δv) — коэффициент 1/2π на киральность
выходит сам, без подгонки; диагональ же забита мелкими модами-шумом).
В статическом V(x) мода правой киральности получает фазу e^{∓iW(x)}, W′ = V, левой — обратную; тогда на дальних парах
  δP₊(i, j) = a·ΔW/Δu + b·ΔW/Δv,  ΔW = W(x_i) − W(x_j),  эталон |a| = |b| = 1/(2πρL), a = −b.
Это и есть аномалия: плотность моря δn = −(|a| + |b|)·ρL·V = −V/π на две киральности → масса бозона² = e²·(|a| + |b|)ρL, эталон e²/π.
Меряем a, b для кристалла (без подгонки формы: шаблон задан), и массу μ² = e²·(|a| + |b|)ρL в единицах e²/π."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.causal import causal
from goldlab.propagate import GridField, corner_phase_general
rho = float(os.environ.get('RHO', '4')); v0 = float(os.environ.get('V0', '0.02')); WID = float(os.environ.get('WID', '3')); DMIN = float(os.environ.get('DMIN', '1.5'))
LS = [float(s) for s in os.environ.get('LS', '8,10,12').split(',')]; CUTF = [float(s) for s in os.environ.get('CUTS', '0,1,2').split(',')]
T0 = time.time()
Vf = lambda xx: v0 * np.exp(-xx * xx / (2 * WID * WID))
Wf = lambda xx: v0 * WID * math.sqrt(math.pi / 2) * np.vectorize(math.erf)(xx / (WID * math.sqrt(2)))
for L in LS:
    w = Wd.gold11(rho, L); t, x, n = w.t, w.x, w.n; C = causal(w.X); I, J = np.nonzero(C)
    tg = np.arange(-L - 0.5, L + 0.51, 0.05); xg = np.arange(-L - 0.5, L + 0.51, 0.05); Tm, Xm = np.meshgrid(tg, xg, indexing='ij')
    def Pplus(vv, side=1, ins=0.0):
        Uf = GridField(tg, xg, vv * Vf(Xm)); Phi = np.zeros((n, n), complex)
        Phi[I, J] = 0.5 * np.exp(1j * corner_phase_general(Uf, t[I], x[I], t[J], x[J], side))
        B = 1j * ins * side * vv * (-x / WID ** 2) * Vf(x) / rho
        K = np.linalg.solve((np.eye(n) - B[:, None] * Phi).T, Phi.T).T
        lam, V = np.linalg.eigh(1j * (K - K.conj().T)); return {cf: V[:, lam > cf * math.sqrt(n) / (4 * math.pi)] @ V[:, lam > cf * math.sqrt(n) / (4 * math.pi)].conj().T for cf in CUTF}
    u, v = t - x, t + x; du = u[:, None] - u[None, :]; dv = v[:, None] - v[None, :]
    ok = (np.abs(du) > DMIN) & (np.abs(dv) > DMIN) & (np.abs(x[:, None]) < L - 2) & (np.abs(x[None, :]) < L - 2)
    dW = (Wf(x)[:, None] - Wf(x)[None, :])[ok]; f1 = dW / du[ok]; f2 = dW / dv[ok]; A = np.c_[f1, f2]
    P0 = Pplus(0.0); ref = 1 / (2 * math.pi * rho * L)
    for side, ins in ((1, 0.0), (1, 1.0), (-1, 1.0)):
        P1 = Pplus(1.0, side, ins)
        for cf in CUTF:
          dP = (P1[cf] - P0[cf])[ok]
          for part, y in (('Re', dP.real),):
            c, *_ = np.linalg.lstsq(A, y, rcond=None); r = np.linalg.norm(A @ c - y) / np.linalg.norm(y)
            print('отсечка %g·√n/4π  L=%g n=%d сторона %+d вставка %g, %s δP₊: a = %+.5f, b = %+.5f (эталон ±%.5f); остаток %.2f;  μ²/(e²/π) = %.3f   %.0f с' % (
                cf, L, n, side, ins, part, c[0], c[1], ref, r, (abs(c[0]) + abs(c[1])) * rho * L * math.pi, time.time() - T0), flush=True)
