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

# ---------- цвет SU(N) с кварками точной диагонализацией (бывший класс сценария qcd11_31; им пользуются qcd11_31 и сверка qcdmps_31) ----------
LAM = 4.0                                                                                # штраф за полный цветовой заряд (поле за краем ⇒ синглет)
pc = lambda x: np.bitwise_count(x).astype(np.int64)
class Chain:
    """S динамических узлов + статические [(место, число фермионов)]; моды: индекс c·M + k (k < S — динамические, дальше статические)."""
    def __init__(s, Nc, S, abar, m, crystal=False, static=(), extra=0):
        s.Nc, s.S, s.st_ = Nc, S, list(static); s.M = S + len(s.st_); M = s.M
        a = fib_lengths(S - 1, abar) if crystal else np.full(S - 1, abar); s.w, J = 1 / (2 * a), a / 2
        s.C = np.array([J[n:].sum() for n in range(S)]) + LAM                                 # C(i) = Σ_{n ≥ i} J_n (+ штраф: поле за краем ⇒ синглет)
        s.pos = np.array(list(range(S)) + [p for p, _ in s.st_]); s.m = m
        F = Nc * (S // 2) + sum(o for _, o in s.st_) + extra; assert F % Nc == 0; nc = F // Nc
        per = np.array([sum(1 << i for i in c) for c in combinations(range(M), nc)], dtype=np.int64); x = per
        for c in range(1, Nc): x = (x[:, None] | (per[None, :] << np.int64(c * M))).ravel()
        for j, (_, o) in enumerate(s.st_):
            mk = np.int64(sum(1 << (c * M + S + j) for c in range(Nc))); x = x[pc(x & mk) == o]
        states = x
        s.basis = np.array(sorted(states), dtype=np.int64); s.dim = len(s.basis)
    def mode(s, c, k): return c * s.M + k
    def occ(s, k):
        return sum(((s.basis >> s.mode(c, k)) & 1) for c in range(s.Nc))
    def _hop(s, st, a, b):
        """φ†_a φ_b на массиве состояний: (маска допустимых, новые состояния, знак)"""
        ok = ((st >> b) & 1).astype(bool) & ~(((st >> a) & 1).astype(bool) if a != b else np.zeros(len(st), bool))
        x = st ^ (np.int64(1) << b); sg = 1 - 2 * (pc(st & ((np.int64(1) << b) - 1)) & 1)
        y = x ^ (np.int64(1) << a); sg = sg * (1 - 2 * (pc(x & ((np.int64(1) << a) - 1)) & 1))
        return ok, y, sg
    def _add(s, R, Cc, V, st0, idx, ops, coef):
        """коэффициент · (произведение φ†φ, справа налево) на всех состояниях базиса"""
        st, sg, keep = st0, np.ones(len(st0)), np.ones(len(st0), bool)
        for a, b in reversed(ops):
            ok, st, g = s._hop(st, a, b); keep &= ok; sg = sg * g
        st, sg, src = st[keep], sg[keep], idx[keep]; tgt = np.searchsorted(s.basis, st)
        good = (tgt < s.dim); good[good] &= s.basis[tgt[good]] == st[good]
        R.append(tgt[good]); Cc.append(src[good]); V.append(coef * sg[good])
    def QQ(s, k, l, coef, R, Cc, V):
        """coef · Q_k·Q_l (k ≠ l) = coef · [½ Σ_{c,c'} E_{cc'}(k) E_{c'c}(l) − (1/2N) n_k n_l]"""
        st, idx, Nc = s.basis, np.arange(s.dim), s.Nc
        diag = sum(((st >> s.mode(c, k)) & 1) * ((st >> s.mode(c, l)) & 1) for c in range(Nc)) * 0.5 - s.occ(k) * s.occ(l) / (2 * Nc)
        R.append(idx); Cc.append(idx); V.append(coef * diag.astype(float))
        for c in range(Nc):
            for c2 in range(Nc):
                if c != c2: s._add(R, Cc, V, st, idx, [(s.mode(c, k), s.mode(c2, k)), (s.mode(c2, l), s.mode(c, l))], 0.5 * coef)
    def H(s):
        st, idx, Nc, S = s.basis, np.arange(s.dim), s.Nc, s.S; R, Cc, V = [], [], []
        diag = np.zeros(s.dim)
        for k in range(S): diag += s.m * (-1) ** k * s.occ(k)
        for k in range(s.M):                                                                  # на узле: Q_k² = Казимир Λⁿ = n(N−n)(N+1)/(2N)
            n = s.occ(k); diag += s.C[s.pos[k]] * n * (Nc - n) * (Nc + 1) / (2 * Nc)
        R.append(idx); Cc.append(idx); V.append(diag)
        for k in range(s.M):
            for l in range(k + 1, s.M): s.QQ(k, l, 2 * s.C[max(s.pos[k], s.pos[l])], R, Cc, V)
        for n in range(S - 1):
            for c in range(Nc):
                s._add(R, Cc, V, st, idx, [(s.mode(c, n), s.mode(c, n + 1))], s.w[n]); s._add(R, Cc, V, st, idx, [(s.mode(c, n + 1), s.mode(c, n))], s.w[n])
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))), shape=(s.dim, s.dim))
    def corr(s, v, k, l):
        R, Cc, V = [], [], []; s.QQ(k, l, 1.0, R, Cc, V); O = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))), shape=(s.dim, s.dim)); return float(v @ (O @ v))
def gens(Nc):
    """генераторы T^a фундаментального представления, Tr T^aT^b = ½δ (Паули/2, Гелл-Манн/2)"""
    out = []
    for i in range(Nc):
        for j in range(i + 1, Nc):
            X = np.zeros((Nc, Nc), complex); X[i, j] = X[j, i] = 0.5; out.append(X); Y = np.zeros((Nc, Nc), complex); Y[i, j], Y[j, i] = -0.5j, 0.5j; out.append(Y)
    for k in range(1, Nc):
        D = np.zeros((Nc, Nc), complex); D[:k, :k] = np.eye(k); D[k, k] = -k; out.append(D / np.sqrt(2 * k * (k + 1)))
    return out
