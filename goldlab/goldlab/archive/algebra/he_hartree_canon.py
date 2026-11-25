"""СЕЙЧАС п. 3: «гелий» 3+1 на каноническом мире (под-мир density31, марш rules31) — среднее поле (Хартри) без матриц N×N.
Электрон m = 1/τ², ядро Zα = 0.6 (поле — счёт по связям), отталкивание α_e = 0.3 (Z = 2) — правилом 5 по связям от облака другого электрона.
Заряд нормирован калибровочным откликом k (U → U/k; k измерен тем же прибором: dE/dδU). Сверка — непрерывный КГ-Хартри (he_cont.py): сдвиг/J = 0.869."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
TAU = (1 + 5 ** 0.5) / 2; M = 1 / TAU ** 2; Af.AL = 0.6; Af.A = 0.5
rho = float(os.environ.get('RHO', '1')); R = 7.5; H = 20.0; ae = float(os.environ.get('AEH', '0.3')); k = float(os.environ.get('KG', '0.963')); T0 = time.time()
W, obs = Ru.observed_world(M, 0.6, R, rho=rho, H=H); X = W.X; Un = W.U_order / k; t = X[:, 0]; r = np.linalg.norm(X[:, 1:], axis=1); n = len(X)
lev = lambda phi: Af.level_hinv(W.at, phi) if np.all(np.isfinite(phi)) else np.nan
def fixed(Uv, E0):
    E = Af._fixed_point(lambda E: lev(W.run(-(2 * E * Uv - Uv * Uv), f=W.f_order)), E0, tol=2e-5, it=10)
    return E, W.run(-(2 * E * Uv - Uv * Uv), f=W.f_order)
sh = np.linspace(0, R, 13); k_ = np.digitize(r, sh) - 1; win = (t > 3.0) & (t < H - 0.5)
def cloud(phi, E, V):
    """облако на кристалле: по каждому слою r — амплитуда уровня E (МНК на e^{±iEt}, 1, t); плотность заряда КГ ∝ (E − V)|h|² на событие."""
    hk = np.zeros(len(sh) - 1, complex)
    for j in range(len(sh) - 1):
        s_ = win & (k_ == j)
        if s_.sum() < 12: continue
        A = np.c_[np.exp(1j * t[s_] * E), np.exp(-1j * t[s_] * E), np.ones(s_.sum()), t[s_]]; hk[j] = np.linalg.lstsq(A, phi[s_], rcond=None)[0][1]
    h2 = np.abs(hk) ** 2; w = np.where((k_ >= 0) & (k_ < len(hk)), h2[np.clip(k_, 0, len(hk) - 1)], 0.0) * np.maximum(E - V, 0)
    Tsp = np.ptp(t); rbar = n / (4 / 3 * np.pi * R ** 3 * Tsp); g = w * rbar * Tsp / max(w.sum(), 1e-30)
    return w, g
def UH_of(g): return -W.field_links(g, ae) / k          # отталкивание: знак +
mJ = (t > 6) & (r < R - 1)
E0, phi0 = fixed(Un, 0.31); w0, g0 = cloud(phi0, E0, Un); U1 = UH_of(g0); J1 = (w0[mJ] * U1[mJ]).sum() / w0[mJ].sum()
print('ρ=%g, N=%d, k=%.3f: E0 = %.5f; J1 (правило 5, облако КГ) = %.5f   %.0f с' % (rho, n, k, E0, J1, time.time() - T0), flush=True)
# первый порядок как отклик уровня (без плотности): dε/dλ при U + λ·U1
El, _ = fixed(Un + 0.25 * U1, E0); print('  отклик уровня на поле облака: (ε(¼U1) − E0)/(¼) = %.5f (против J1 = %.5f)' % ((El - E0) / 0.25, J1), flush=True)
Uh = U1.copy(); E = E0
for it in range(12):
    E, ph = fixed(Un + Uh, E); w, g = cloud(ph, E, Un + Uh); Un_new = UH_of(g)
    JH = (w[mJ] * Uh[mJ]).sum() / w[mJ].sum(); Ep = 2 * E - JH
    print('  итерация %d: ε = %.5f, J_H = %.5f, пара = %.5f, сдвиг/J1 = %.4f   %.0f с' % (it, E, JH, Ep, (Ep - 2 * E0) / J1, time.time() - T0), flush=True)
    if np.max(np.abs(Un_new - Uh)) < 2e-4: break
    Uh = 0.5 * Uh + 0.5 * Un_new
print('ИТОГ (ρ=%g): сдвиг Хартри / J1 = %.4f (непрерывный КГ-Хартри 0.869); J1 = %.5f (непр. 0.0602 при гладком ядре)' % (rho, (Ep - 2 * E0) / J1, J1), flush=True)
