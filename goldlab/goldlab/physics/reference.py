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
