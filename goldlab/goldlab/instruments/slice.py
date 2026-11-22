"""СРЕЗ — приборы чтения и сверки (решётка счёта, эталоны шара). Сам срез — часть мира: world/slice.py (§514); его функции здесь реэкспортируются для старых сценариев."""
import os, sys, math, numpy as np
import scipy.fft as sf
from scipy.special import jv, j1, sici
from scipy.optimize import brentq
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh, minres, cg
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn, spherical_yn, eval_legendre, gamma
from numpy.polynomial.legendre import leggauss

from goldlab.world.slice import *            # срез — часть мира (world/slice.py)
from goldlab.world.slice import _Wd

def ball_mean(f, R):
    """[эталон] шар Неймана — только сверка."""
    r = np.linspace(1e-6, R, 20001); return np.trapezoid(f(r) * r * r, r) / np.trapezoid(r * r, r)

def _gC_f(K, R):
    return lambda r: sici(K * r)[0] / (2 * math.pi ** 2 * np.maximum(r, 1e-9)) + r * r / (8 * math.pi * R ** 3)

def gC_mean(K, R):
    """[эталон] среднее по шару ДО вычитания — константа нулевой моды m0 (резольвента K⁻² нулевую моду исключает).
    Вычитание делает потенциал нуль-средним, то есть прибавляет ко ВСЕМУ потенциалу +4πα·m0: уровни и порог ионизации
    сдвинуты на неё одинаково, поэтому энергии связи — E − 4πα·m0, а не E (§668; m0 ~ 0.1432/R, сдвиг ~ 1.44/R)."""
    return ball_mean(_gC_f(K, R), R)

def gC_ref(K, R):
    """[эталон] шар Неймана — только сверка."""
    f = _gC_f(K, R); m0 = ball_mean(f, R)
    return lambda r: np.where(r > 1e-9, f(np.maximum(r, 1e-9)), K / (2 * math.pi ** 2)) - m0

def g2_ref(R):
    """[эталон] шар Неймана — только сверка."""
    f = lambda r: -r / (8 * math.pi) - r ** 4 / (160 * math.pi * R ** 3) + 3 * r * r / (40 * math.pi * R)
    m0 = ball_mean(f, R); return lambda r: f(r) - m0
