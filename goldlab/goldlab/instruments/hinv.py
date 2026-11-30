"""ГАРМОНИЧЕСКАЯ ИНВЕРСИЯ — уровни из короткого сигнала многих каналов (матричный пучок). Линейная алгебра, без физики."""
import numpy as np
from scipy.linalg import eig, svd

def pencil(Y, dt, K, L=None):
    """Y — (каналы, отсчёты) комплексный. Возвращает частоты ω, затухания γ и амплитуды (норма по каналам), по убыванию амплитуды."""
    Y = np.atleast_2d(Y); C, N = Y.shape; L = L or N // 2
    H0 = np.vstack([np.array([y[i:i + L] for i in range(N - L)]) for y in Y])       # строки — сдвиги, по всем каналам
    H1 = np.vstack([np.array([y[i + 1:i + 1 + L] for i in range(N - L)]) for y in Y])
    U, s, Vh = np.linalg.svd(H0, full_matrices=False); K = min(K, int((s > 1e-12 * max(s[0], 1e-30)).sum()))   # фильтр нулевых синг. значений (пустые каналы)
    Uk, sk, Vk = U[:, :K], s[:K], Vh[:K].conj().T
    A = np.diag(1 / sk) @ Uk.conj().T @ H1 @ Vk; z = np.linalg.eigvals(A)
    om = np.angle(z) / dt; ga = -np.log(np.abs(z)) / dt
    V = np.vander(z, N, increasing=True).T                                            # N × K
    amps = np.array([np.linalg.lstsq(V, y, rcond=None)[0] for y in Y])                # C × K
    w = np.linalg.norm(amps, axis=0); o = np.argsort(-w)
    return om[o], ga[o], w[o]

def level(Y, dt, lo, hi, K=8):
    """уровень — мода в окне частот [lo, hi] с наибольшей амплитудой и малым затуханием."""
    om, ga, w = pencil(Y, dt, K); m = (om > lo) & (om < hi) & (np.abs(ga) < 0.1)
    if not m.any(): return np.nan, (om, ga, w)
    i = np.nonzero(m)[0][0]; return om[i], (om, ga, w)

def bin_shells(vals, dist, tim, nsh=5, Rmax=5.0, dtb=0.5):
    """ЕДИНЫЙ бинning сигнала в шаровые слои × время — адаптер к pencil (§728, один читатель).
    vals/dist/tim по событиям (амплитуда, расстояние от источника, время); средний vals в слое×шаге × объём слоя.
    Используется rules31.ExchangeWorld.chan; частоты затем pencil/level. Не плодить отдельные биннеры."""
    sh = np.linspace(0, Rmax, nsh + 1); nb = int(tim.max() / dtb) + 1; kb = np.minimum((tim / dtb).astype(int), nb - 1); b = np.digitize(dist, sh) - 1; ok = (b >= 0) & (b < nsh)
    Y = np.zeros((nsh, nb), complex); C_ = np.zeros((nsh, nb)); np.add.at(Y, (b[ok], kb[ok]), vals[ok]); np.add.at(C_, (b[ok], kb[ok]), 1)
    return Y / np.maximum(C_, 1) * (4 / 3 * np.pi * (sh[1:]**3 - sh[:-1]**3))[:, None], dtb


def read_mode(Y, dtb, target, tag='', lo=0.7, hi=2.0, verbose=True):
    """Чтение ведущей моды из забиннированного сигнала Y (прибор гармонической инверсии; эволюция ⊥ чтение)."""
    k0 = int(1.5 / dtb); om, ga, w = pencil(Y[:, k0:-1], dtb, 10)
    ok = (np.abs(om) > lo * target) & (np.abs(om) < hi * target) & (np.abs(ga) < 0.3)
    if verbose: print('      %s моды: ' % tag + ' '.join('%+.3f/%+.2f/%.2g' % (o, g, a_) for o, g, a_ in zip(om, ga, w)), flush=True)
    return abs(om[np.nonzero(ok)[0][0]]) if ok.any() else np.nan


# ---------------- неподвижная точка ω(E)=E (секущая, вынесено из atom31f §813/G27) ----------------
def _fixed_point(omega, E0, tol=2e-4, it=6):
    w0 = omega(E0); E1 = w0; w1 = omega(E1)
    for _ in range(it):
        if abs(w1 - E1) < tol: break
        E2 = E1 - (w1 - E1) * (E1 - E0) / ((w1 - E1) - (w0 - E0)); E0, w0, E1 = E1, w1, E2; w1 = omega(E1)
    return E1
