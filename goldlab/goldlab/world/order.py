"""ПОРЯДОК И СВЯЗИ — только из ядра. i ≺ j, если j − i во внутреннем световом конусе; связь i ⋖ j — пара, между которой нет событий.
Слои времени — world.core.layers."""
import math
import numpy as np
from goldlab.world.core import precedes

def causal(X):
    """C[i, j] = True, если i ≺ j — отношение порядка из ядра (core.precedes)."""
    return precedes(X)

def links_dense(X, block=1500):
    """все связи плотно: C и (C·C) = 0. Возвращает (I, J) i → j."""
    C = causal(X).astype(np.float32); n = len(X); I_, J_ = [], []
    for s in range(0, n, block):
        B = C @ C[:, s:s + block]; li, lj = np.nonzero((C[:, s:s + block] > 0) & (B == 0)); I_.append(li); J_.append(lj + s)
    I, J = np.concatenate(I_), np.concatenate(J_); o = np.argsort(J, kind='stable'); return I[o], J[o]

def staircase11(X):
    """связи 1+1 как «лестница» минимумов (песочница): j — непосредственный последователь i. Возвращает список (i, j)."""
    U = X[:, 0] + X[:, 1]; V = X[:, 0] - X[:, 1]; idx = np.argsort(U, kind='stable'); la, lb = [], []
    for i in range(len(X)):
        cand = idx[(U[idx] > U[i] + 1e-9) & (V[idx] > V[i] + 1e-9)]; minV = np.inf
        for j in cand:
            if V[j] < minV - 1e-9: la.append(i); lb.append(j); minV = V[j]
    return np.array(la), np.array(lb)

def mm_dim_from_fraction(r):
    """размерность Майрхейма–Мейера из доли сравнимых пар r = C.sum()/(n(n−1)/2): решить Γ(d+1)Γ(d/2)/(2Γ(3d/2)) = r.
    Единый читатель размерности; order.mm_dimension / propagator.mm_dim / slice.mm_dim_from делегируют сюда (прежние 3 копии формулы удалены, уборка H)."""
    from scipy.optimize import brentq
    f = lambda d: math.exp(math.lgamma(d + 1) + math.lgamma(d / 2) - math.lgamma(1.5 * d)) / 2 - r
    try: return brentq(f, 1.2, 8.0)
    except ValueError: return float('nan')

def mm_dimension(X):
    """размерность Майрхейма–Мейера причинного интервала: f = R/(N(N−1)) (доля упорядоченных пар), f(d) = Γ(d+1)Γ(d/2)/(4Γ(3d/2));
    в 2D f = 1/4, в 4D f = 1/20. Возвращает (d̂, f); d̂ — единый mm_dim_from_fraction(2f) (r = 2f — доля сравнимых пар)."""
    n = len(X); C = causal(X); f = C.sum() / (n * (n - 1))
    return mm_dim_from_fraction(2 * f), f
