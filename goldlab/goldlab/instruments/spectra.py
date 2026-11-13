"""СПЕКТРЫ — чтение сигнала по событиям: спектр с окном Тьюки, пики."""
import math
import numpy as np
from scipy.optimize import least_squares

def tukey(tt, frac=0.15):
    u = (tt - tt.min()) / max(np.ptp(tt), 1e-12)
    return np.where(u < frac, np.sin(np.pi * u / (2 * frac)) ** 2, np.where(u > 1 - frac, np.sin(np.pi * (1 - u) / (2 * frac)) ** 2, 1.0))

def spectrum(tt, sig, om, window='tukey'):
    w = tukey(tt) if window == 'tukey' else np.sin(np.pi * (tt - tt.min()) / np.ptp(tt)) ** 2
    E = np.exp(-1j * np.outer(om, tt)); return np.abs(E @ (w * sig)) ** 2

def peaks(om, S, thr=0.05):
    out = []
    for i in range(1, len(om) - 1):
        if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > thr * S.max():
            a, b, c = S[i - 1], S[i], S[i + 1]; out.append((float(om[i] + 0.5 * (a - c) / (a - 2 * b + c) * (om[1] - om[0])), float(S[i] / S.max())))
    return out


# ---------- сигнал по собственным срезам времени кристалла (бывший сценарий slices) ----------
def slice_index(t, nd=3):
    ts, inv = np.unique(np.round(t, nd), return_inverse=True); return ts, inv

def channel_signals(t, vals, chan, nchan, mask, nd=3):
    """среднее значения по каждому каналу на каждом срезе (только mask)."""
    ts, inv = slice_index(t[mask], nd); S = len(ts); Y = np.zeros((nchan, S), complex); N = np.zeros((nchan, S))
    np.add.at(Y, (chan[mask], inv), vals[mask]); np.add.at(N, (chan[mask], inv), 1)
    good = (N > 0).all(1); return ts, Y[good] / N[good], good

def _resid(p, ts, Y, K):
    z = p[:K] - 1j * p[K:]; A = np.exp(-1j * np.outer(ts, z))                     # S × K, мода e^{−i(ω − iγ)t}
    C = np.linalg.lstsq(A, Y.T, rcond=None)[0]; R = (A @ C - Y.T).ravel(); return np.r_[R.real, R.imag]

def fit_modes(ts, Y, w0, g0=None, bound_g=0.5):
    """Y — каналы × срезы; w0 — начальные частоты (знак важен: e^{−iωt}). Возвращает ω, γ, амплитуды (норма по каналам), относительную невязку."""
    Y = np.atleast_2d(Y); K = len(w0); g0 = np.zeros(K) if g0 is None else np.asarray(g0)
    p0 = np.r_[np.asarray(w0, float), g0]; lo = np.r_[np.asarray(w0) - 0.6, -bound_g * np.ones(K)]; hi = np.r_[np.asarray(w0) + 0.6, bound_g * np.ones(K)]
    sol = least_squares(_resid, p0, args=(ts, Y, K), bounds=(lo, hi), x_scale=0.1)
    z = sol.x[:K] - 1j * sol.x[K:]; A = np.exp(-1j * np.outer(ts, z)); C = np.linalg.lstsq(A, Y.T, rcond=None)[0]
    amp = np.linalg.norm(C, axis=1); rel = np.linalg.norm(A @ C - Y.T) / np.linalg.norm(Y)
    return sol.x[:K], sol.x[K:], amp, rel
