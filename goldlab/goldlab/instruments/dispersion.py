"""ПРИБОР ДИСПЕРСИИ ПРОПАГАТОРА — закон ω(k) из суммы по парам без пакетов (§59, §3–§4): вес пары × cos(k·u·Δx) × e^{−zΔt}, сумма по парам и источникам,
против той же суммы от непрерывной функции (обрезка окна та же). Модель счёта: g_k(t) = A·√π/Γ(α)·(t/2ω)^{α−½}·J_{α−½}(ωt) (кратность полюса α = d/2);
хвост 3+1: g(t) = A·(sin ωt/ω − sin kt/k), безмассовый полюс известен, свободна только частота."""
import math
import numpy as np
from scipy.special import jv, gamma
from scipy.optimize import least_squares

def zgrid(Omax=5.0, sig=(0.5, 0.8, 1.2), nO=26): return np.array([sg - 1j * Om for sg in sig for Om in np.linspace(0, Omax, nO)])
def model(p, t):
    A, w, al = p; nu = al - 0.5; return A * math.sqrt(math.pi) / gamma(al) * (t / (2 * w)) ** nu * jv(nu, w * t)
def model_z(p, z, Tmax, nt=1501):
    tf = np.linspace(1e-9, Tmax, nt); return np.trapezoid(np.exp(-np.outer(z, tf)) * model(p, tf), tf, axis=1)
def fit_z(z, D, k, m, Tmax, al_fix=None):
    """подгонка преобразования Лапласа счёта: (A, ω, α), невязка."""
    w0 = math.sqrt(k * k + m * m); best = None; nrm = max(np.linalg.norm(D), 1e-30)
    def res(q):
        p = (q[0], q[1], al_fix if al_fix else q[2]); r = (model_z(p, z, Tmax) - D) / nrm; return np.r_[r.real, r.imag]
    for wg in np.linspace(0.6 * w0, 1.5 * w0, 5):
        for ag in ([None] if al_fix else [1.0, 1.5, 2.0, 2.5]):
            x0 = [1.0, wg] + ([] if al_fix else [ag]); lo = [-np.inf, 0.05] + ([] if al_fix else [0.55]); hi = [np.inf, 10] + ([] if al_fix else [3.5])
            try: s_ = least_squares(res, x0, bounds=(lo, hi))
            except Exception: continue
            if best is None or s_.cost < best.cost: best = s_
    return list(best.x) + ([al_fix] if al_fix else []), math.sqrt(2 * best.cost)
def model_tail_z(A, w, k, z, Tmax, nt=1501):
    tf = np.linspace(1e-9, Tmax, nt); return np.trapezoid(np.exp(-np.outer(z, tf)) * (A * (np.sin(w * tf) / w - np.sin(k * tf) / k)), tf, axis=1)
def fit_tail(z, D, k, m, Tmax):
    """хвост 3+1: нормировка 8π (та же, что у «1 на пару»), свободна только частота; (ω, невязка, невязка предсказания ω₀ без подгонки)."""
    w0 = math.sqrt(k * k + m * m); best = None; nrm = max(np.linalg.norm(D), 1e-30); A = 8 * math.pi
    def res(q): r = (model_tail_z(A, q[0], k, z, Tmax) - D) / nrm; return np.r_[r.real, r.imag]
    for wg in np.linspace(max(k * 1.001, 0.7 * w0), 1.6 * w0, 9):
        s_ = least_squares(res, [wg], bounds=([k * 1.0001], [10]))
        if best is None or s_.cost < best.cost: best = s_
    return best.x[0], math.sqrt(2 * best.cost), float(np.linalg.norm(res([w0])))
def collect(X, C, h, d, Tmax, ms, dirs, ks, z, kind='count', acc=None):
    """накопить Σ_пар w·cos(k·u·Δx)·e^{−zΔt} по источникам в глубине ромба; dirs — {имя: направление}."""
    from goldlab.world.propagator import pairs, tau_hat, weight
    acc = acc or {'nsrc': 0, 'npair': 0, 'z': {}}; n = len(X); r = np.linalg.norm(X[:, 1:], axis=1); src = np.nonzero(np.abs(X[:, 0]) + r < h - Tmax - 0.3)[0]
    ii, jj, T = pairs(X, C, src, Tmax); tau = tau_hat(C, src, ii, jj, n, h, d) if (kind == 'tail' or any(m > 0 for m in ms)) else None
    DX = X[jj, 1:] - X[src[ii], 1:]; EZ = np.exp(-np.outer(T, z)); acc['nsrc'] += len(src); acc['npair'] += len(T)
    for m in ms:
        from goldlab.world.propagator import weight as W
        w = W(tau, m, kind) if tau is not None else np.ones(len(T))
        for name, u in dirs.items():
            u = np.array(u, float)[:DX.shape[1]]; u /= np.linalg.norm(u); pr = DX @ u
            for k in ks: acc['z'][(m, name, k)] = acc['z'].get((m, name, k), 0) + (w * np.cos(k * pr)) @ EZ
    return acc
