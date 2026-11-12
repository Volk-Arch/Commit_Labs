"""ВЫВЕДЕНО ИЗ МИРА без входа: нити (точки с равными прочими координатами), спинор тени (Γ-матрицы тонких осей),
оператор на нитях H = Σ_a Γ_a ⊗ iD_a (журнал track31-doc §192, §270) и вакуум — заполненное море (знак спектра).
Масса (β·mass) — поворот цепочки; это условие опыта, а не часть мира."""
import numpy as np

def gammas(n):
    """эрмитовы Γ₁…Γₙ, {Γᵢ, Γⱼ} = 2δᵢⱼ, размер 2^⌊n/2⌋ (Жордан — Вигнер на ⌊n/2⌋ модах-битах; при нечётном n последняя — киральность)."""
    m = n // 2; P = [np.array(a, complex) for a in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    def kr(ops):
        out = np.ones((1, 1), complex)
        for o in ops: out = np.kron(out, o)
        return out
    G = [kr([P[2]] * (k // 2) + [P[k % 2]] + [np.eye(2)] * (m - k // 2 - 1)) for k in range(2 * m)]
    if n % 2:
        C = np.eye(2 ** m, dtype=complex)
        for g in G: C = C @ g
        G.append(C * (-1j) ** m)
    return G

def threads(X, a, tol=1e-6):
    """нити оси a: списки индексов точек с равными прочими координатами, по возрастанию координаты a."""
    key = np.round(np.delete(X, a, 1) / tol).astype(np.int64); o = np.lexsort((X[:, a],) + tuple(key[:, ::-1].T))
    cut = np.nonzero(np.any(np.diff(key[o], axis=0) != 0, 1))[0] + 1
    return [g for g in np.split(o, cut) if len(g) > 1]

def order_op(X, axes, mass=None):
    """H = Σ_a Γ_a ⊗ iD_a (D_a — синк по номеру вдоль нити: (−1)^{i−j}/(i − j)) + β·mass (β — ещё одна Γ; mass — число на точку или None).
    Разреженная эрмитова матрица на (точка ⊗ спинор). Нули H — безмассовые семейства; β·mass — поворот цепочки (масса = угол × частота, §260)."""
    import scipy.sparse as sp
    G = gammas(len(axes) + 1); d = G[0].shape[0]; N = len(X); H = sp.csr_matrix((N * d, N * d), dtype=complex)
    for k, a in enumerate(axes):
        r, c, v = [], [], []
        for g in threads(X, a):
            i, j = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); ok = i != j
            r.append(g[i[ok]]); c.append(g[j[ok]]); v.append((-1.0) ** (i[ok] - j[ok]) / (i[ok] - j[ok]))
        if r: H = H + sp.kron(sp.csr_matrix((1j * np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N)), sp.csr_matrix(G[k]))
    if mass is not None: H = H + sp.kron(sp.diags(np.asarray(mass, float)), sp.csr_matrix(G[-1]))
    return ((H + H.conj().T) / 2).tocsr()

def sea(H):
    """ВАКУУМ — заполненное море (канон 04: море = знак спектра): все состояния с E < 0 заняты. Возвращает (E, все состояния, занятые)."""
    Hd = H.toarray() if hasattr(H, 'toarray') else np.asarray(H); e, V = np.linalg.eigh(Hd); return e, V, V[:, e < 0]
