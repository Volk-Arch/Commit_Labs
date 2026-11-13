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

from goldlab.physics.sm_running import lg, T, err, Y, Yx, vMZ, mMZ   # опытная таблица юкав — в physics/sm_running (одно место)
