"""НЕПРЕРЫВНЫЙ ЭТАЛОН атома тем же прибором (RK4 PDE + шаровые слои + гармоническая инверсия).
Вынесено из atom31f (§813/G27): fuzzy-марш убран, действующий эталон сохранён. AL/A — связь/ядро (скрипты согласуют contref.AL)."""
import math, numpy as np
import scipy.linalg as sl, scipy.optimize as so
from goldlab.instruments import hinv as Hv
from goldlab.instruments.hinv import _fixed_point

AL, A = 0.45, 0.5

def _radial(M, R, H, h=0.04, Rbox=None, dt=0.01, Uextra=None, m2=None, cz=0.0, Lz=2.0, pauli=0.0, trunc=False):
    """trunc=True — как в дискретном мире: вне шара R нет событий, значит нет ни вставок массы, ни потенциала (свободный безмассовый
    свет снаружи остаётся — он идёт одним шагом ядра)."""
    Rbox = Rbox or max(4 * R, 40.0); r = h * np.arange(1, int(Rbox / h) + 1); N = len(r); U = -AL / np.sqrt(r * r + A * A)
    if Uextra is not None: U = U + Uextra(r)
    prof = np.exp(-AL * M * r); ball = r < R; m2 = M * M if m2 is None else m2
    def lap(u, l):
        d = np.empty_like(u); d[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h ** 2; d[0] = (u[1] - 2 * u[0]) / h ** 2; d[-1] = (-2 * u[-1] + u[-2]) / h ** 2
        return d - l * (l + 1) / r ** 2 * u
    fz = cz * r * np.exp(-r / Lz) / np.sqrt(3); dU = AL * r / (r * r + A * A) ** 1.5; fp = pauli * 1j * dU
    th = (r < R).astype(float) if trunc else np.ones(N); U = U * th; fz = fz * th; fp = fp * th; m2v = m2 * th
    def F(y):
        us, up, vs, vp = y
        a_s = 2j * U * vs + U * U * us + lap(us, 0) - m2v * us + (fz + fp) * up
        a_p = 2j * U * vp + U * U * up + lap(up, 1) - m2v * up + (fz + fp) * us
        return np.array([vs, vp, a_s, a_p])
    y = np.array([np.zeros(N, complex), np.zeros(N, complex), (r * prof).astype(complex), np.zeros(N, complex)]); ts = []; sig = []; t = 0.0
    while t < H - 0.2:
        k1 = F(y); k2 = F(y + dt / 2 * k1); k3 = F(y + dt / 2 * k2); k4 = F(y + dt * k3); y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += dt
        ts.append(t); sig.append(np.sum((r * prof * y[0])[ball]) * h)
    ts = np.array(ts); sig = np.array(sig); s = (ts > 1.5) & (ts < H - 0.3); tt = ts[s]; w = np.sin(np.pi * (tt - tt.min()) / np.ptp(tt)) ** 2
    om = np.linspace(0.15, 1.3, 2301); S = np.abs(np.exp(-1j * np.outer(om, tt)) @ (w * sig[s])) ** 2; i = int(np.argmax(S)); a, b, c = S[i - 1], S[i], S[i + 1]
    return om[i] + 0.5 * (a - c) / (a - 2 * b + c) * (om[1] - om[0])

def cloud(M, e2=AL / 2, N=2000, Rb=80.0):
    """КГ 1s массы M в поле ядра; заряд облака (E − U)|φ|², его потенциал e²·[Q(r)/r + ∫_r σ/r′]; J — точный сдвиг уровня."""
    h = Rb / N; r = h * np.arange(1, N + 1); U = -AL / np.sqrt(r * r + A * A)
    D = (np.diag(np.full(N, 2.0)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)) / h ** 2
    lam = lambda om, Ut: sl.eigh(D + np.diag(M * M - (om - Ut) ** 2), eigvals_only=True, subset_by_index=[0, 0])[0]
    level = lambda Ut: so.brentq(lambda o: lam(o, Ut), 0.3 * M, 0.99999 * M)
    E = level(U); _, v = sl.eigh(D + np.diag(M * M - (E - U) ** 2), subset_by_index=[0, 0]); u = v[:, 0]
    sig = (E - U) * u * u; sig /= np.sum(sig) * h; Q = np.cumsum(sig) * h; out = np.cumsum((sig / r)[::-1])[::-1] * h
    Uc = e2 * (Q / r + out); return r, sig / (4 * np.pi * r * r), Uc, E, level(U + Uc) - E

def cont_refs(M, R, H, trunc=False):
    cz = 0.12 * M * M / ((2 / M) / math.e); Lz = 2 / M; kw = dict(trunc=trunc)
    E1 = _radial(M, R, H, **kw); E2 = _radial(M, R, H, m2=0.81 * M * M, **kw); Es = _radial(M, R, H, cz=cz, Lz=Lz, **kw); Ed = _radial(M, R, H, pauli=1.0, **kw)
    rr, sg, Uc, Ec, Jc = cloud(M); Ej = _radial(M, R, H, Uextra=lambda q: np.interp(q, rr, Uc), **kw)
    return dict(E=E1, slope=(E1 - E2) / (0.19 * M * M), stark=Es - E1, spin=Ed - E1, J=Ej - E1, J_exact=Jc)

def energy_level_cont(M, R, H, pauli=0.0, E0=None, h=0.04):
    """то же в непрерывной теории тем же прибором; источник и вставки — только внутри шара R (как в дискретном мире)."""
    r = h * np.arange(1, int(max(4 * R, 40) / h) + 1); N = len(r); th = (r < R).astype(float); U = -AL / np.sqrt(r * r + A * A) * th
    prof = np.exp(-AL * M * r); ball = r < R; fp = pauli * 1j * AL * r / (r * r + A * A) ** 1.5 * th
    def lap(u, l):
        d = np.empty_like(u); d[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h ** 2; d[0] = (u[1] - 2 * u[0]) / h ** 2; d[-1] = (-2 * u[-1] + u[-2]) / h ** 2
        return d - l * (l + 1) / r ** 2 * u
    def omega(E):
        m2 = (M * M + 2 * E * U - U * U) * th
        def F(y):
            us, up, vs, vp = y; return np.array([vs, vp, lap(us, 0) - m2 * us + fp * up, lap(up, 1) - m2 * up + fp * us])
        y = np.array([np.zeros(N, complex), np.zeros(N, complex), (r * prof * th).astype(complex), np.zeros(N, complex)]); ts = []; sig = []; t = 0.0; dt = 0.01
        while t < H - 0.2:
            k1 = F(y); k2 = F(y + dt / 2 * k1); k3 = F(y + dt / 2 * k2); k4 = F(y + dt * k3); y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += dt
            ts.append(t); sig.append(np.sum((r * prof * y[0])[ball]) * h)
        ts = np.array(ts); sig = np.array(sig); s = (ts > 1.5) & (ts < H - 0.3); tt = ts[s]; w = np.sin(np.pi * (tt - tt.min()) / np.ptp(tt)) ** 2
        om = np.linspace(0.15, 1.3, 2301); S = np.abs(np.exp(-1j * np.outer(om, tt)) @ (w * sig[s])) ** 2; i = int(np.argmax(S)); a, b, c = S[i - 1], S[i], S[i + 1]
        return om[i] + 0.5 * (a - c) / (a - 2 * b + c) * (om[1] - om[0])
    return _fixed_point(omega, E0 or 0.8 * M)


def cont_level_hinv(M, R, H, pauli=0.0, trunc=True, h=0.04):
    """непрерывная теория (фаза — как положено: (i∂t − U)²), тот же прибор: слои, инверсия. trunc — источник и поле только в шаре R."""
    from . import hinv as Hv
    r = h * np.arange(1, int(max(4 * R, 40) / h) + 1); N = len(r); th = (r < R).astype(float) if trunc else np.ones(N)
    U = -AL / np.sqrt(r * r + A * A) * th; prof = np.exp(-AL * M * r); m2 = M * M * th; fp = pauli * 1j * AL * r / (r * r + A * A) ** 1.5 * th
    def lap(u, l):
        d = np.empty_like(u); d[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h ** 2; d[0] = (u[1] - 2 * u[0]) / h ** 2; d[-1] = (-2 * u[-1] + u[-2]) / h ** 2
        return d - l * (l + 1) / r ** 2 * u
    def F(y):
        us, up, vs, vp = y
        return np.array([vs, vp, 2j * U * vs + U * U * us + lap(us, 0) - m2 * us + fp * up, 2j * U * vp + U * U * up + lap(up, 1) - m2 * up + fp * us])
    y = np.array([np.zeros(N, complex), np.zeros(N, complex), (r * prof * th).astype(complex), np.zeros(N, complex)]); t = 0.0; dt = 0.01
    shells = np.linspace(0, R, 7); out = []; ts = []
    while t < H - 0.2:
        k1 = F(y); k2 = F(y + dt / 2 * k1); k3 = F(y + dt / 2 * k2); k4 = F(y + dt * k3); y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += dt
        if abs(t / 0.5 - round(t / 0.5)) < 1e-6: ts.append(t); out.append([np.sum((r * y[0])[(r >= a) & (r < b)]) * h for a, b in zip(shells[:-1], shells[1:])])
    ts = np.array(ts); Y = np.array(out).T; s = ts > 1.5; return Hv.level(Y[:, s], 0.5, 0.05, M)[0]

