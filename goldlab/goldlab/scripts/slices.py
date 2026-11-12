"""Прибор на собственных срезах времени кристалла. Время золотого кристалла 3+1 (ρ = 1) — цепочка Фибоначчи: события живут на немногих срезах
(шаги 0.786 / 0.486 / 1.272 — отношения φ). Сигнал берётся ровно на срезах (не в равномерных корзинах — пустые корзины дают гребёнку-паразитов),
частоты — разделением переменных (VARPRO): при заданных комплексных частотах амплитуды каналов находятся МНК, частоты — минимизацией невязки.
Это та же гармоническая инверсия (§29), только на неравномерной сетке, которую задаёт сам кристалл."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.optimize import least_squares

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
