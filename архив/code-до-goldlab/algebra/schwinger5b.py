"""Модель Швингера, шаг 5 (кристалл): правильный шаблон фазы моря. В поле A_t = V(x) уголок K₊ = (D_uD_v)⁻¹: правые моды — свободные,
«одетые» линией Вильсона вдоль своего светового луча от края ромба: F_R(u, v) = ½∫_{−L}^{v} V((v′ − u)/2) dv′ (луч u = const), левые —
F_L(u, v) = ½∫_{−L}^{u} V((v − u′)/2) du′ (луч v = const). Тогда на дальних парах
  δP₊(i, j) ≈ a·ΔF_R/Δu + b·ΔF_L/Δv,  эталон |a| = |b| = 1/(2πρL)  (контроль: c·ΔF_R/Δv + d·ΔF_L/Δu ≈ 0).
Точечное расщепление на равном времени: ∂_x F_R = ∂_x F_L = V(x) (край далеко) → плотность моря δn = −(|a| + |b|)ρL·V = −V/π → μ² = e²/π.
Шаг 3 брал фазу W(x) = ∫V dx (верно только для пар на одном срезе) — отсюда «остаток 1.0»."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.causal import causal
from goldlab.propagate import GridField, corner_phase_general
rho = float(os.environ.get('RHO', '4')); v0 = float(os.environ.get('V0', '0.02')); WID = float(os.environ.get('WID', '3')); DMIN = float(os.environ.get('DMIN', '1.5'))
LS = [float(s) for s in os.environ.get('LS', '8,10,12').split(',')]; CUTF = [float(s) for s in os.environ.get('CUTS', '0,1').split(',')]
T0 = time.time(); gx, gw = np.polynomial.legendre.leggauss(24)
Vf = lambda xx: v0 * np.exp(-xx * xx / (2 * WID * WID))
def ray(u, v, L, right):
    """½∫ V вдоль луча от края ромба до события: right — луч u = const (по v), иначе v = const (по u)."""
    a, b = -L, (v if right else u); q = 0.5 * (gx[None, :] + 1) * (b - a)[:, None] + a; wq = 0.5 * gw[None, :] * (b - a)[:, None]
    xx = (q - u[:, None]) / 2 if right else (v[:, None] - q) / 2
    return 0.5 * (Vf(xx) * wq).sum(1)
for L in LS:
    if os.environ.get('LAT'):
        h = math.sqrt(2 / rho); g = np.arange(-math.floor(L / h), math.floor(L / h) + 1) * h + float(os.environ.get('SH', '0')) * h
        UU, VV = np.meshgrid(g, g, indexing='ij'); UU, VV = UU.ravel(), VV.ravel(); t, x = (UU + VV) / 2, (VV - UU) / 2; n = len(t)
        NULL = float(os.environ.get('NULL', '0'))
        C = ((UU[:, None] > UU[None, :] + 1e-9) & (VV[:, None] > VV[None, :] + 1e-9)).astype(float) + NULL * (((np.abs(UU[:, None] - UU[None, :]) < 1e-9) & (VV[:, None] > VV[None, :] + 1e-9)) | ((np.abs(VV[:, None] - VV[None, :]) < 1e-9) & (UU[:, None] > UU[None, :] + 1e-9)))
        I, J = np.nonzero(C); CW = C[I, J]
    else:
        w = Wd.gold11(rho, L); t, x, n = w.t, w.x, w.n; C = causal(w.X); I, J = np.nonzero(C); CW = 1.0
    tg = np.arange(-L - 0.5, L + 0.51, 0.05); xg = np.arange(-L - 0.5, L + 0.51, 0.05); Tm, Xm = np.meshgrid(tg, xg, indexing='ij')
    def H(vv, side=1):
        Uf = GridField(tg, xg, vv * Vf(Xm)); Phi = np.zeros((n, n), complex)
        Phi[I, J] = 0.5 * CW * np.exp(1j * corner_phase_general(Uf, t[I], x[I], t[J], x[J], side)); return 1j * (Phi - Phi.conj().T)
    H0 = H(0.0); lam0, V0m = np.linalg.eigh(H0); lc = math.sqrt(n) / (4 * math.pi)
    def dPpert(side, cf):
        """первый порядок δP₊ только по «настоящим» модам (|λ| > cf·λc): мелкие моды — шаг дискретности, в море не входят."""
        dH = V0m.conj().T @ (H(1.0, side) - H0) @ V0m; a = lam0 > cf * lc; b = lam0 < -cf * lc
        M = dH[np.ix_(a, b)] / (lam0[a][:, None] - lam0[b][None, :]); X = V0m[:, a] @ M @ V0m[:, b].conj().T; return X + X.conj().T
    u, v = t - x, t + x; FR, FL = ray(u, v, L, True), ray(u, v, L, False)
    du = u[:, None] - u[None, :]; dv = v[:, None] - v[None, :]
    ok = (np.abs(du) > DMIN) & (np.abs(dv) > DMIN) & (np.abs(x[:, None]) < L - 2) & (np.abs(x[None, :]) < L - 2)
    dFR = (FR[:, None] - FR[None, :])[ok]; dFL = (FL[:, None] - FL[None, :])[ok]; Du, Dv = du[ok], dv[ok]
    A = np.c_[dFR / Du, dFL / Dv, dFR / Dv, dFL / Du]; ref = 1 / (2 * math.pi * rho * L)
    for side in (1, -1):
        for cf in CUTF:
            y = dPpert(side, cf)[ok].real; c, *_ = np.linalg.lstsq(A, y, rcond=None); r = np.linalg.norm(A @ c - y) / np.linalg.norm(y)
            c2, *_ = np.linalg.lstsq(A[:, :2], y, rcond=None); r2 = np.linalg.norm(A[:, :2] @ c2 - y) / np.linalg.norm(y)
            print('L=%g n=%d сторона %+d отсечка %g: a·2πρL = %+.3f, b·2πρL = %+.3f (контроль %+.3f, %+.3f); остаток %.2f (только a, b: %.2f); μ²/(e²/π) = %.3f   %.0f с' % (
                L, n, side, cf, c[0] / ref, c[1] / ref, c[2] / ref, c[3] / ref, r, r2, (abs(c2[0]) + abs(c2[1])) / ref / 2, time.time() - T0), flush=True)
