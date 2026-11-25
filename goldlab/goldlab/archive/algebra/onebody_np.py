"""А2, калибровка: одна частица без пар (K₊ = −iW₊θ) в статическом F|x| — вставка B = 2m·F|x|/ρ (вещественная: у одного K₊ сдвиг Ω = ω + ρB/2ω).
Тот же кристалл, источник, чтение и подгонка, что в pair_nopair11; эмуляция тем же прибором в непрерывной среде (√(p² + m²) + F|x|)."""
import sys, os, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab'); sys.path.insert(0, '/home/claude/code/algebra')
from goldlab import worlds as Wd
from scipy.linalg import solve_triangular
L = float(os.environ.get('LL', '20')); rho = 4.0; F = float(os.environ.get('FF', '0.03')); m = float(os.environ.get('MM', '0.382'))
w = Wd.gold11(rho, L); X = w.X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; Phi = 0.5 * ((dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)); del dt_, dx_
K = solve_triangular(np.eye(n) + (m * m / rho) * Phi, Phi, lower=False, unit_diagonal=True)
lam, V = np.linalg.eigh(1j * (K - K.T)); s = lam > float(os.environ.get('CUT', '0')) * math.sqrt(n) / (4 * math.pi); Wp = (V[:, s] * lam[s]) @ V[:, s].conj().T; del V
TH = float(os.environ.get('TH0', '0'))   # θ(0): вес пар одного слоя (0 — исключены, ½ — середина ступеньки)
same = np.abs(t[None, :] - t[:, None]) < 1e-12; np.fill_diagonal(same, False)
Kp = -1j * Wp * ((t[None, :] > t[:, None] + 1e-12) + TH * same)
ts = -L + 6; g = np.exp(-(x / 3.0) ** 2); f = np.where(np.abs(t - ts) < 0.45, g, 0.0); rd = (t > ts + 2) & (t < L - 5) & (np.abs(x) < L - 8)
lv, inv = np.unique(np.round(t, 9), return_inverse=True)
def read(phi):
    tt, ss = [], []
    for j in range(len(lv)):
        Z = (inv == j) & rd
        if Z.any(): tt.append(lv[j]); ss.append((g[Z] * phi[Z]).sum() / g[Z].sum())
    tt, ss = np.array(tt), np.array(ss); best = None
    for Om in np.linspace(0.5 * m, 2.0 * m + 0.3, 1401):
        A_ = np.c_[np.exp(-1j * np.outer(tt, [Om, -Om])), tt]; cf = np.linalg.lstsq(A_, ss, rcond=None)[0]; rr = np.linalg.norm(A_ @ cf - ss) / np.linalg.norm(ss)
        if best is None or rr < best[0]: best = (rr, Om)
    return best[1]
if os.environ.get('RET'): Kp = K.astype(complex)   # контроль: полный запаздывающий K вместо положительной части
w0 = read(Kp.T @ f)
B = 2 * m * ((float(os.environ['CONST']) + 0 * x) if os.environ.get('CONST') else F * np.abs(x)) / rho
phi = np.linalg.solve(np.eye(n) - Kp.T * B[None, :], Kp.T @ f); w1 = read(phi); print('отсечка %s·√n/4π: мод %d; сдвиг/(V0·m/ω) = %.3f' % (os.environ.get('CUT', '0'), s.sum(), abs(w1 - w0) / (float(os.environ.get('CONST', 'nan')) * m / w0), ), flush=True)
if os.environ.get('RET') and os.environ.get('CONST'):
    V0 = float(os.environ['CONST']); mp = math.sqrt(m * m - 2 * m * V0); K2 = solve_triangular(np.eye(n) + (mp * mp / rho) * Phi, Phi, lower=False, unit_diagonal=True)
    print('контроль: Джонстон с m′ = √(m² − 2mV0) = %.4f — частота %.4f (сдвиг %+.4f); вставкой — %.4f (сдвиг %+.4f)' % (mp, read(K2.T @ f), read(K2.T @ f) - w0, w1, w1 - w0))
# эмуляция тем же прибором
N = 1024; Bx = 70.0; xx = (np.arange(N) - N // 2) * Bx / N; p = 2 * np.pi * np.fft.fftfreq(N, Bx / N); om = np.sqrt(p * p + m * m); gg = np.exp(-(xx / 3.0) ** 2)
def emu(F_):
    psi = np.fft.ifft(np.fft.fft(gg) / (2 * om)); d = 0.05; eV = np.exp(-0.5j * F_ * np.abs(xx) * d); eT = np.exp(-1j * om * d); tt, ss = [], []
    for k in range(int(round((L - 5 - ts) / d)) + 1):
        tk = ts + k * d
        if tk >= ts + 2 and k % 4 == 0: tt.append(tk); ss.append((gg * psi).sum())
        psi = eV * np.fft.ifft(eT * np.fft.fft(eV * psi))
    tt, ss = np.array(tt), np.array(ss); best = None
    for Om in np.linspace(0.5 * m, 2.0 * m + 0.3, 1401):
        A_ = np.c_[np.exp(-1j * np.outer(tt, [Om, -Om])), tt]; cf = np.linalg.lstsq(A_, ss, rcond=None)[0]; rr = np.linalg.norm(A_ @ cf - ss) / np.linalg.norm(ss)
        if best is None or rr < best[0]: best = (rr, Om)
    return best[1]
e0, e1 = emu(0.0), emu(F)
from salpeter_ref import levels
print('одна частица m = %g, F = %g, L = %g: кристалл (K₊ + вставка) %+.4f [свободная %.4f]; эмуляция тем же прибором %+.4f [свободная %.4f]; истинный уровень %+.4f' % (
    m, F, L, w1 - w0, w0, e1 - e0, e0, levels(F, [m], N=1024, Lb=80.0)[0] - m), flush=True)
