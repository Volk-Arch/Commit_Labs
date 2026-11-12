"""Прибор орбиталей «целиком» (трек 1+1, узел): моды отклика по ВСЕМ x сразу. Каждая точка x кристалла — канал со своими (неравномерными) временами событий;
частоты мод общие для всех каналов, амплитуды — свои у каждого канала (форма орбитали). Частоты уточняются разделением переменных (VARPRO) по всем каналам
сразу, а не берутся с пика спектра; все моды (обе ветви, медленная часть) подгоняются вместе — примесь неучтённых уровней не утекает в орбитали.
Пинки чистой чётности: чётные дают только чётные уровни, нечётные — нечётные (кристалл и поле симметричны по x)."""
import numpy as np
from scipy.optimize import least_squares

def channels(t, x, phis, t0, t1, xmax, lights=None):
    """phis — отклики на несколько пинков; канал = (пинок, значение x). lights — безмассовая часть отклика (Φ·f, «свет») для каждого пинка:
    известная немодовая часть (ступенька прихода светового фронта) — входит отдельным столбцом со свободным коэффициентом."""
    win = (t > t0) & (t < t1); xs = np.unique(np.round(x[win & (np.abs(x) < xmax)], 6)); ch = []
    for k, xv in enumerate(xs):
        s = win & (np.abs(x - xv) < 1e-6)
        for j, p in enumerate(phis): ch.append((t[s], p[s], j, k, None if lights is None else lights[j][s]))
    return xs, ch

def _design(tt, om, lt=None):
    A = np.c_[np.exp(-1j * np.outer(tt, om)), np.ones_like(tt), tt]
    return A if lt is None else np.c_[A, lt]

def resid(om, ch):
    out = []
    for tt, y, j, k, lt in ch:
        if len(tt) < len(om) + 4: continue
        A = _design(tt, om, lt); c, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ c; out.append(np.r_[r.real, r.imag])
    return np.concatenate(out)

def fit(ch, om0, span=0.08):
    om0 = np.asarray(om0, float); sol = least_squares(resid, om0, args=(ch,), bounds=(om0 - span, om0 + span), x_scale=0.01, diff_step=1e-4)
    om = sol.x; amps = {}
    for tt, y, j, k, lt in ch:
        if len(tt) < len(om) + 4: continue
        A = _design(tt, om, lt); c, *_ = np.linalg.lstsq(A, y, rcond=None); amps[(j, k)] = c[:len(om)]
    tot = np.linalg.norm(np.concatenate([c_[1] for c_ in ch if len(c_[0]) >= len(om) + 4])); return om, amps, np.sqrt(2 * sol.cost) / tot

def shapes(om, amps, nk, nx):
    """форма каждой моды по x: для каждого пинка — вектор амплитуд по x; общая форма — главная сингулярная компонента по пинкам."""
    out = []
    for m in range(len(om)):
        Mx = np.zeros((nk, nx), complex)
        for (j, k), c in amps.items(): Mx[j, k] = c[m]
        U, S, Vh = np.linalg.svd(Mx, full_matrices=False); out.append((Vh[0] * S[0], S[1] / S[0] if len(S) > 1 else 0.0))
    return out
