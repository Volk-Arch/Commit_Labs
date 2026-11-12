"""Г9, прибор на непрерывной тройке: тот же источник (e^{−(x/3)²}, вес 1/2ω), то же окно и та же одномодовая подгонка, что в baryon11.py; точная эволюция
Σ√(p_i² + m²) + V. Режимы: free, baryon ((σ/2)·Σ|x_i − x_j|), meson2 (σ|x₁ − x₂|, третий свободен). Использование: python baryon_emulate.py m g L [N] [ящик]"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, numpy as np
m, g, L = map(float, sys.argv[1:4]); NG = int(sys.argv[4]) if len(sys.argv) > 4 else 64; B = float(sys.argv[5]) if len(sys.argv) > 5 else 40.0
import os; TS = np.load(os.environ['TSF'])[:, 0] if os.environ.get('TSF') else None
sig = math.pi / 2 * g * g; dx = B / NG; x = (np.arange(NG) - NG // 2) * dx; p = 2 * np.pi * np.fft.fftfreq(NG, dx); w = np.sqrt(p * p + m * m)
X1, X2, X3 = np.meshgrid(x, x, x, indexing='ij'); W = sum(np.meshgrid(w, w, w, indexing='ij'))
gs = np.exp(-(x / 3.0) ** 2); ph1 = np.fft.ifft(np.fft.fft(gs) / (2 * w)); psi0 = np.einsum('i,j,k->ijk', ph1, ph1, ph1); G3 = np.einsum('i,j,k->ijk', gs, gs, gs)
ts = -L + 6; t0, t1 = ts + 2, L - 5; dt = 0.05; RUNS = []
def run(V):
    psi = psi0.copy(); eV = np.exp(-0.5j * V * dt); eT = np.exp(-1j * W * dt); tt, ss = [], []
    for k in range(int(round((t1 - ts) / dt)) + 1):
        tk = ts + k * dt
        if tk >= t0 - 0.1 and (TS is not None or k % 4 == 0): tt.append(tk); ss.append((G3 * psi).sum())
        psi = eV * np.fft.ifftn(eT * np.fft.fftn(eV * psi))
    tt, ss = np.array(tt), np.array(ss)
    if TS is not None:   # чтение в те же моменты, что слои кристалла (ближайший шаг)
        idx = np.array([np.argmin(np.abs(tt - q)) for q in TS]); tt, ss = tt[idx], ss[idx]
    RUNS.append((tt.copy(), ss.copy()))
    best = None
    for Om in np.linspace(3 * m - 0.3, 3 * m + 0.8, 2201):
        A_ = np.c_[np.exp(-1j * Om * tt), np.ones_like(tt)]; cf = np.linalg.lstsq(A_, ss, rcond=None)[0]; r_ = np.linalg.norm(A_ @ cf - ss) / np.linalg.norm(ss)
        if best is None or r_ < best[0]: best = (r_, Om)
    return best[1]
MODES = os.environ.get('MODES')
if MODES:
    f0 = run(0 * X1); VV = {'b12': 0.5 * sig * np.abs(X1 - X2), 'b2': 0.5 * sig * (np.abs(X1 - X2) + np.abs(X2 - X3)), 'baryon': 0.5 * sig * (np.abs(X1 - X2) + np.abs(X2 - X3) + np.abs(X1 - X3)), 'meson2': sig * np.abs(X1 - X2), 'b13': 0.5 * sig * np.abs(X1 - X3), 'b13x': 0.5 * sig * (np.abs(X1 - X2) + np.abs(X1 - X3))}
    for md in MODES.split(','):
        print('эмуляция %s: %+.4f над свободной тройкой' % (md, run(VV[md]) - f0), flush=True); np.save('emu_%s.npy' % md, np.c_[RUNS[-1][0], RUNS[-1][1].real, RUNS[-1][1].imag])
    np.save('emu_free.npy', np.c_[RUNS[0][0], RUNS[0][1].real, RUNS[0][1].imag])
    sys.exit()
f0 = run(0 * X1); fb = run(0.5 * sig * (np.abs(X1 - X2) + np.abs(X2 - X3) + np.abs(X1 - X3))); fm = run(sig * np.abs(X1 - X2))
print('прибор на непрерывной тройке (m = %g, g = %g, L = %g): свободная %+.4f над 3m; барион %+.4f, мезон+свободный %+.4f над свободной тройкой' % (m, g, L, f0 - 3 * m, fb - f0, fm - f0), flush=True)
