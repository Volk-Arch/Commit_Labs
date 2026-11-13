"""КАЛИБРОВОЧНАЯ 1+1 НА КРИСТАЛЛЕ ПОЛНЫМ СЧЁТОМ — готовая физика (гамильтониан Когута — Сасскинда), посаженная на звенья кристалла: одно место для сценариев
schwed_31, schwmps_31, qcd11_31, qcdmps_31 (журнал track31-doc §364–§369).
  Звенья — длины по слову Фибоначчи (длинное : короткое = τ : 1, среднее ā): fib_lengths.
  Швингер (U(1), g = 1): H = Σ w_n (φ†_n φ_{n+1} + h.c.) + m Σ (−1)ⁿ φ†φ + Σ J_n L_n², w = 1/(2a), J = a/2; поле исключено законом Гаусса (§363: в 1+1 мгновенно точно).
  Точная диагонализация в секторе заряда 0: basis, hamiltonian, low. Цвет SU(N): C_F и натяжение по точкам целой струны — CF, fit_sigma."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from itertools import combinations
TAU = (1 + 5 ** .5) / 2
def fib_lengths(n, abar):
    w = 'L'
    while len(w) < n: w = ''.join('LS' if c == 'L' else 'L' for c in w)
    a = np.array([TAU if c == 'L' else 1.0 for c in w[:n]]); return a * abar / a.mean()
_cache = {}
def basis(N):
    if N in _cache: return _cache[N]
    st = np.array(sorted(sum(1 << i for i in c) for c in combinations(range(N), N // 2)), dtype=np.int64)
    bits = ((st[:, None] >> np.arange(N)) & 1).astype(np.int8); _cache[N] = (st, bits); return st, bits
def hamiltonian(N, abar, m, crystal=False, ext=None):
    st, bits = basis(N); a = fib_lengths(N - 1, abar) if crystal else np.full(N - 1, abar); w, J = 1 / (2 * a), a / 2
    q = bits - (1 - (-1) ** np.arange(N)) / 2                                         # заряд узла: занятый чётный — +1, пустой нечётный — −1
    L = np.cumsum(q, axis=1)[:, :N - 1] + (0 if ext is None else ext[None, :])
    diag = m * (bits * (-1) ** np.arange(N)).sum(1) + (L ** 2 * J[None, :]).sum(1)
    rows, cols, vals = [np.arange(len(st))], [np.arange(len(st))], [diag]
    for n in range(N - 1):
        sel = bits[:, n] != bits[:, n + 1]; src = np.where(sel)[0]; tgt = np.searchsorted(st, st[src] ^ ((1 << n) | (1 << (n + 1))))
        rows.append(src); cols.append(tgt); vals.append(np.full(len(src), w[n]))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(st), len(st))), bits
def low(H, k=3, tol=1e-10):
    """k нижних уровней разреженного H (Ланцош)."""
    w, V = sla.eigsh(H, k=k, which='SA', tol=tol); o = np.argsort(w); return w[o], V[:, o]
CF = {2: 0.75, 3: 4 / 3}
def fit_sigma(r):
    """натяжение — наклон V(d) по точкам, где струна цела (⟨Q_q·Q_q̄⟩ < −½ C_F)"""
    x = [t['d'] for t in r if t['qq'] < -0.5]; y = [t['V'] for t in r if t['qq'] < -0.5]
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else float('nan')
