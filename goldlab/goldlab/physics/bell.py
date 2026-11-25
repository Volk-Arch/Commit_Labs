"""БЕЛЛ — известная квантовая механика: синглет пары и корреляции CHSH; состояние пары и направления заданы как условия опыта."""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

class PolarLight:
    def __init__(self, X, la, lb, m0=2.0, kernel='mink'):
        self.X, self.la, self.lb = X, la, lb; n = len(X); E = len(la); self.E = E
        self.inL = [[] for _ in range(n)]; self.outL = [[] for _ in range(n)]
        for e in range(E): self.outL[la[e]].append(e); self.inL[lb[e]].append(e)
        dv = X[lb] - X[la]; self.mats = []
        for k in range(n):
            li, lo = self.inL[k], self.outL[k]
            if not li or not lo: self.mats.append(None); continue
            o, i = dv[lo], dv[li]
            if kernel == 'mink': K = np.exp(-(np.outer(o[:, 0], i[:, 0]) - np.outer(o[:, 1], i[:, 1])) / m0)
            else:
                tau = lambda a: np.sqrt(np.maximum(a[..., 0] ** 2 - a[..., 1] ** 2, 0)); s = o[:, None, :] + i[None, :, :]
                K = np.exp(-(tau(s) - tau(o)[:, None] - tau(i)[None, :]) / m0)
            lam, Q = np.linalg.eigh(K.T @ K); keep = lam > 1e-11 * lam.max()
            S = (Q[:, keep] / np.sqrt(lam[keep])) @ Q[:, keep].T; self.mats.append(K @ S)
    def run(self, src):
        amp = np.zeros(self.E); shadow = 0.0
        for k in range(len(self.X)):
            li, lo = self.inL[k], self.outL[k]
            if not lo: continue
            vin = amp[li] if li else np.zeros(0)
            vout = self.mats[k] @ vin if li else np.zeros(len(lo))
            shadow += (vin ** 2).sum() - (vout ** 2).sum()
            if k == src: vout = vout + 1 / math.sqrt(len(lo))
            amp[lo] = vout
        return amp, shadow
    def arrival(self, amp, k): return float(sum(amp[e] for e in self.inL[k]))

def chsh_max(psi):
    """наибольшее S для вещественной двухкубитной ψ = (ψ00, ψ01, ψ10, ψ11): 2√(λ₁ + λ₂), λ — собств. числа TᵀT."""
    a, b, c, d = psi
    T = np.array([[2 * (a * d + b * c), 0, a * a - b * b + c * c - d * d], [0, -2 * (a * d - b * c), 0], [2 * (a * c - b * d), 0, a * a - b * b - c * c + d * d]])
    lam = np.sort(np.linalg.eigvalsh(T.T @ T))[::-1]; return float(2 * math.sqrt(max(lam[0] + lam[1], 0)))

def correlation(psi, al, be):
    ra, rb = math.radians(al), math.radians(be)
    va = [(math.cos(ra), math.sin(ra)), (-math.sin(ra), math.cos(ra))]; vb = [(math.cos(rb), math.sin(rb)), (-math.sin(rb), math.cos(rb))]; e = 0.0
    for xx in range(2):
        for yy in range(2):
            amp = va[xx][0] * (vb[yy][0] * psi[0] + vb[yy][1] * psi[1]) + va[xx][1] * (vb[yy][0] * psi[2] + vb[yy][1] * psi[3]); e += (1 if xx == yy else -1) * amp * amp
    return e
