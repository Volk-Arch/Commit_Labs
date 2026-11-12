"""СПЕКТРЫ — чтение сигнала по событиям: спектр с окном Тьюки, пики."""
import math
import numpy as np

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
