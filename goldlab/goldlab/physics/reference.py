"""ЭТАЛОНЫ — непрерывные формулы известной физики, только для сверки (в счёт опыта не входят)."""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def kg_levels_linear(F, m=1.0, parity='odd', Emax=2.6, n=1500):
    """Уровни КГ для U = F|x| (spectro1d.py). Линейный векторный потенциал не запирает навсегда (парадокс Клейна):
    уровни — квазисвязанные, стрельба до середины «щели Клейна» между точками поворота (E − m)/F и (E + m)/F."""
    def tail(E):
        x1, x2 = (E - m) / F, (E + m) / F; xm = min(0.5 * (x1 + x2), x1 + 7)
        y0 = [0.0, 1.0] if parity == 'odd' else [1.0, 0.0]
        sol = solve_ivp(lambda s, y: [y[1], (m * m - (E - F * s) ** 2) * y[0]], (0, xm), y0, rtol=1e-10, atol=1e-12)
        return sol.y[0, -1]
    Es = np.linspace(m + 1e-4, Emax, n); v = [tail(e) for e in Es]
    return [float(brentq(tail, Es[i], Es[i + 1])) for i in range(len(Es) - 1) if np.sign(v[i]) != np.sign(v[i + 1])]

def pair_on_string(g, m, n=6, N=2048, box=400.0, m2=None):
    """две частицы масс m и m2 (по умолчанию равных) на нити σ|r| в непрерывном пространстве, H = √(p² + m²) + √(p² + m2²) + σ|r|, σ = g/2.
    Уровни по очереди: чётный, нечётный, … (начальное состояние без сдвига будит только чётные)."""
    r = (np.arange(N) - N // 2) * box / N; k = 2 * np.pi * np.fft.fftfreq(N, box / N); F = np.fft.fft(np.eye(N), axis=0)
    m2 = m if m2 is None else m2
    H = np.fft.ifft((np.sqrt(k ** 2 + m * m) + np.sqrt(k ** 2 + m2 * m2))[:, None] * F, axis=0).real + np.diag(0.5 * g * np.abs(r)); return np.linalg.eigvalsh((H + H.T) / 2)[:n]

def one_on_string(g, m, n=3, N=2048, box=400.0):
    """одна частица массы m у неподвижного заряда на нити σ|x|, H = √(p² + m²) + σ|x|, σ = g/2 (непрерывно, только сверка)."""
    r = (np.arange(N) - N // 2) * box / N; k = 2 * np.pi * np.fft.fftfreq(N, box / N); F = np.fft.fft(np.eye(N), axis=0)
    H = np.fft.ifft(np.sqrt(k ** 2 + m * m)[:, None] * F, axis=0).real + np.diag(0.5 * g * np.abs(r)); return np.linalg.eigvalsh((H + H.T) / 2)[:n]

# ---------- опыт: бегущие юкавы СМ (MS-bar, две петли) при M_Z … 10¹⁶ ГэВ — Antusch, Hinze, Saad, arXiv:2510.01312v2, табл. 2 и ур. 4 (ПДГ 2024); между узлами — по логарифму масштаба ----------
lg = np.array([np.log10(91.188), 3, np.log10(3e3), 4, 5, 7, 9, 12, 16])                 # масштабы таблицы; столбцы: y_u y_c y_t y_d y_s y_b y_e y_μ y_τ
T = np.array([[7.04e-6, 3.56e-3, 0.967, 1.54e-5, 3.06e-4, 1.630e-2, 2.77713e-6, 5.85042e-4, 0.99378e-2], [6.15e-6, 3.11e-3, 0.8616, 1.35e-5, 2.68e-4, 1.401e-2, 2.8227e-6, 5.9465e-4, 1.0101e-2],
              [5.84e-6, 2.95e-3, 0.8242, 1.28e-5, 2.54e-4, 1.321e-2, 2.8402e-6, 5.9833e-4, 1.0163e-2], [5.54e-6, 2.80e-3, 0.7880, 1.22e-5, 2.42e-4, 1.246e-2, 2.8492e-6, 6.0022e-4, 1.0196e-2],
              [5.07e-6, 2.57e-3, 0.7309, 1.12e-5, 2.22e-4, 1.130e-2, 2.8637e-6, 6.0327e-4, 1.0248e-2], [4.39e-6, 2.22e-3, 0.6462, 0.97e-5, 1.93e-4, 0.961e-2, 2.8681e-6, 6.0421e-4, 1.0264e-2],
              [3.90e-6, 1.98e-3, 0.5838, 0.87e-5, 1.72e-4, 0.844e-2, 2.8508e-6, 6.0056e-4, 1.0201e-2], [3.37e-6, 1.71e-3, 0.5138, 0.75e-5, 1.50e-4, 0.719e-2, 2.7978e-6, 5.8939e-4, 1.0012e-2],
              [2.87e-6, 1.45e-3, 0.4454, 0.65e-5, 1.29e-4, 0.606e-2, 2.6935e-6, 5.6745e-4, 0.9639e-2]])
err = np.array([0.023, 0.018, 0.009, 0.015, 0.014, 0.009, 0.005, 0.005, 0.005])       # относительные ошибки (у лептонов — порог точности модели 0.5 %)
Y = lambda lm: np.exp(np.array([np.interp(lm, lg, np.log(T[:, j])) for j in range(9)]))
vMZ = 248.401; mMZ = T[0] * vMZ / np.sqrt(2) * 1e3                                      # бегущие массы при M_Z, МэВ
