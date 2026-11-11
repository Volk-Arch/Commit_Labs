"""§362 (Н3): спектр связанной пары 1+1 напрямую — собственные числа одного шага пары W = (фаза притяжения)·(U ⊗ U), без отклика во времени.
Пара как в `bound11_31` (§359): прогулка уголками, масса m = θ·p, притяжение из порядка V = κ|x_A − x_B| (мгновенно — названное приближение).
(1) Однородная среда: полный импульс K сохраняется ⇒ сектор K = 0 — волна по относительной координате r (4 компоненты на точку), шаг — точная матрица 4L × 4L; собственные числа e^{−iE}.
    Связанные состояния — локализованные по r; уровни E − 2m против точной задачи p²/2μ + κ|r| (μ = m/2): нули Ai′ (чётные) и Ai (нечётные), масштаб (κ²/2μ)^⅓.
(2) Кристалл: K не сохраняется — полный шаг пары на L² точках, несколько собственных чисел у дна (обращение со сдвигом), связанные — локализованные по |x_A − x_B|."""
import os, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.special import ai_zeros
TAU = (1 + 5 ** .5) / 2; T0 = time.time()
p = 0.3; th = float(os.environ.get('TH', '0.34')); m = th * p
def exact(kap, n=6):
    mu = m / 2; sc = (kap ** 2 / (2 * mu)) ** (1 / 3); a, ap, _, _ = ai_zeros(n); return np.sort(np.concatenate([-ap, -a]))[:n] * sc
def Uk(k, mm):
    c, s = np.cos(mm), np.sin(mm); return np.diag([np.exp(-1j * k), np.exp(1j * k)]) @ np.array([[c, -1j * s], [-1j * s, c]])
def uniform(kap, L):
    ks = 2 * np.pi * np.fft.fftfreq(L); r = np.arange(L); rr = np.abs((r + L // 2) % L - L // 2)
    free = np.array([np.kron(Uk(k, m), Uk(-k, m)) for k in ks])                                   # K = 0: k_B = −k_A
    def W(v):
        v = v.reshape(L, 4); vt = np.fft.fft(v, axis=0); vt = np.einsum('kij,kj->ki', free, vt); v = np.fft.ifft(vt, axis=0); return (np.exp(-1j * kap * rr)[:, None] * v).ravel()
    M = np.column_stack([W(e) for e in np.eye(4 * L)]); w, V = np.linalg.eig(M); E = -np.angle(w)
    loc = np.array([(np.abs(V[:, i].reshape(L, 4)) ** 2).sum(1) @ rr for i in range(4 * L)])
    sel = (E > 2 * m - 0.05) & (E < 2 * m + 0.2) & (loc < L / 6); o = np.argsort(E[sel]); return E[sel][o] - 2 * m, loc[sel][o]
def crystal(kap, L, k=8):
    j = np.arange(L); deep = ((j * TAU) % 1.0) < p; thv = th * deep; c, s = np.cos(thv), np.sin(thv); rows, cols, vals = [], [], []
    for x in range(L):
        xp, xm = (x + 1) % L, (x - 1) % L; rows += [xp, xp, L + xm, L + xm]; cols += [x, L + x, x, L + x]; vals += [c[x], -1j * s[x], -1j * s[x], c[x]]
    U = sp.csr_matrix((vals, (rows, cols)), shape=(2 * L, 2 * L)); jj = np.tile(j, 2); dx = np.abs(((jj[:, None] - jj[None, :]) + L // 2) % L - L // 2)
    W = sp.diags(np.exp(-1j * kap * dx).ravel()) @ sp.kron(U, U, format='csc')
    Eu, _ = uniform(kap, L); sig = np.exp(-1j * (2 * m + Eu[0])) if len(Eu) else np.exp(-1j * 2 * m)
    w, V = sla.eigs(W, k=k, sigma=sig, which='LM'); E = -np.angle(w); loc = np.array([(np.abs(V[:, i]) ** 2 * dx.ravel()).sum() / (np.abs(V[:, i]) ** 2).sum() for i in range(k)])
    o = np.argsort(E); return E[o] - 2 * m, loc[o]
def dedup(E, tol=3e-4):
    out = []
    for x in E:
        if not out or x - out[-1] > tol: out.append(x)
    return np.array(out)
print('m = θ·p = %.3f; каждый уровень шага пары удвоен (удвоитель дискретного шага, как в `collide_31`) — печатаются различные' % m, flush=True)
for kap, L in ((2e-4, 512), (1e-3, 256), (3e-3, 256)):
    ex = exact(kap); E, loc = uniform(kap, L); E = dedup(E)
    print('однородно, κ = %.0e, L = %d: связанные E − 2m = %s | точная задача %s | отношение %s   %.0f с' % (kap, L, ', '.join('%.5f' % x for x in E[:6]), ', '.join('%.5f' % x for x in ex),
          ', '.join('%.3f' % (a / b) for a, b in zip(E[:6], ex)), time.time() - T0), flush=True)
for kap, L in ((1e-3, 128), (3e-3, 96)):
    E, loc = crystal(kap, L); Eu, _ = uniform(kap, L); Eu = dedup(Eu)
    print('кристалл, κ = %.0e, L = %d: у дна E − 2m = %s (разлёт %s) | однородно тем же L: нижний %.5f ⇒ кристалл/однородно %.4f   %.0f с' % (kap, L, ', '.join('%.5f' % x for x in E[:6]), ', '.join('%.1f' % x for x in loc[:6]),
          Eu[0], E[0] / Eu[0], time.time() - T0), flush=True)
print('спектр пары: готово')
