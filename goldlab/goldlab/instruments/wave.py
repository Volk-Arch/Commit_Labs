"""НЕСТАТИЧЕСКИЙ СРЕЗ: ВОЛНА (канон 09, план I.6; §538). Срез ds² = dt² − (δ_ij + h_ij)dx^i dx^j, h₊: h_xx = −h_yy = ε·cos k(t − z) — бегущая волна, у среза нет ни
времени Киллинга, ни покоя. Правило то же, что у всех срезов: порядок — путь света по самому срезу. Для слабой волны путь — прямая (Ферма, ошибка ε²), время света
T(a → b) = E + ½∫ h_nn ds вдоль неё — в закрытом виде (light_time). Прибор — счёт событий в ромбе пары (strain_read): ln N против ln τ⁴ по срезу.
ЧТО ГОТОВО И ЧТО НЕТ. Порядок и прибор проверены на посыпке Пуассона (наклон 1.02 и при постоянной h, и на волне λ = 24). События мира — окно на срезе; здесь же для
скорости — кристалл ядра в координатах среза, а это НЕ наш мир: в собственной мере он растянут волной, и счёт отвечает на 0.72–0.89 (§538). Вложение среза-волны в тень
не найдено: самое простое (две оси тени поворачиваются с проходом волны, x′ = c·x·cos κu, y′ = c·y·sin κu) даёт волну плюс поток света того же порядка (R_uu = −c²κ² ≠ 0)."""
import numpy as np
from goldlab.world.core import crystal, r_for_density

def light_time(A, B, eps, k):
    """время света a → b по срезу с волной (первый порядок по ε), A, B — (…, 4)."""
    D = B - A; E = np.linalg.norm(D[..., 1:], axis=-1); n = D[..., 1:] / np.maximum(E, 1e-300)[..., None]
    pa = k * (A[..., 0] - A[..., 3]); q = k * (1 - n[..., 2]); ql = np.abs(q * E) > 1e-6
    I = np.where(ql, (np.sin(pa + q * E) - np.sin(pa)) / np.where(ql, q, 1.0), E * np.cos(pa))    # ∫₀ᴱ cos(φ_a + q s) ds
    return E + 0.5 * eps * (n[..., 0] ** 2 - n[..., 1] ** 2) * I

def wave_world(eps, lam, rho=1.0, L=8.0):
    """события ромба |t| + |x| ≤ L и их порядок на срезе с волной: (X, R), R[i, j] = i ≺ j."""
    X = crystal([(-L, L)] * 4, r_for_density(rho, 4)); X = X[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= L]; X = X[np.argsort(X[:, 0], kind='stable')]
    k = 2 * np.pi / lam; n = len(X); R = np.zeros((n, n), bool)
    for a in range(0, n, 200):
        Aa = X[a:a + 200, None, :]; Bb = X[None, :, :]; dt = Bb[..., 0] - Aa[..., 0]
        R[a:a + 200] = (dt > 0) & (dt > light_time(Aa, Bb, eps, k))
    return X, R

def strain_read(X, R, eps, lam, dt=(5.0, 7.0), dx=(2.5, 4.0), cmin=0.95):
    """прибор — счёт событий в ромбе пары (i ≺ k ≺ j): для пар вдоль x и вдоль y; возвращает (ln N, предсказание ln τ⁴ по срезу, ln τ⁴ плоское, направление ±1)."""
    Rf = R.astype(np.float32); N = Rf @ Rf; k = 2 * np.pi / lam; II, JJ = [], []
    for a in range(0, len(X), 300):                                                               # кусками: n² пар не держим
        D = X[None, :, :] - X[a:a + 300, None, :]; T = D[..., 0]; E = np.linalg.norm(D[..., 1:], axis=-1)
        i, j = np.nonzero(R[a:a + 300] & (T > dt[0]) & (T < dt[1]) & (E > dx[0]) & (E < dx[1])); u = D[i, j, 1:] / E[i, j, None]
        m = (np.abs(u[:, 0]) > cmin) | (np.abs(u[:, 1]) > cmin); II.append(i[m] + a); JJ.append(j[m])
    I, J = np.concatenate(II), np.concatenate(JJ); Dd = X[J] - X[I]; e = np.linalg.norm(Dd[:, 1:], axis=1); t = Dd[:, 0]; n = Dd[:, 1:] / e[:, None]
    A, B = X[I], X[J]
    pa = k * (A[:, 0] - A[:, 3]); q = k * (t - Dd[:, 3]); ql = np.abs(q) > 1e-9                 # фаза волны вдоль отрезка a → b (времениподобного)
    hbar = eps * (n[:, 0] ** 2 - n[:, 1] ** 2) * np.where(ql, (np.sin(pa + q) - np.sin(pa)) / np.where(ql, q, 1.0), np.cos(pa))   # τ² = Δt² − (δ + h̄)ΔxΔx
    tau2 = t ** 2 - e ** 2 * (1 + hbar); tau2f = t ** 2 - e ** 2
    return np.log(np.maximum(N[I, J], 0.5)), 2 * np.log(tau2), 2 * np.log(tau2f), np.where(np.abs(n[:, 0]) > cmin, 1, -1), 0.5 * (A[:, 0] + B[:, 0] - A[:, 3] - B[:, 3]) * k
