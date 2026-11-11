"""§364: модель Швингера на кристалле полным многочастичным счётом — без среднего поля и без RPA (ср. §69 `schwslice11`, §52–53 `schwinger11`).
Поле — закон Гаусса из порядка (§363: в 1+1 поле мгновенно точно), исключено: L_n = ε₀ + Σ_{k≤n} q_k. Частицы — стаггерированные фермионы (Когут — Сасскинд) на цепочке событий
среза; кристалл — длины звеньев по слову Фибоначчи (длинное : короткое = τ : 1, среднее ā); однородно — все ā. Гамильтониан (g = 1):
  H = Σ_n w_n (φ†_n φ_{n+1} + h.c.) + m Σ (−1)ⁿ φ†φ + Σ_n J_n L_n²,   w_n = 1/(2a_n), J_n = a_n/2.
Счёт — точная диагонализация в секторе полного заряда 0 (C(N, N/2) состояний), без обрезки. Две задачи:
(1) масса Швингера (m = 0): щель E₁ − E₀ → e/√π = 0.5642 (точно, непрерывный предел) — экстраполяция по N, затем по ā;
(2) разрыв струны: статические заряды ±1 на расстоянии d (ε₀ += 1 между ними) — энергия V(d) растёт по натяжению, затем выходит на полку, когда выгоднее родить пару;
    заряд моря у статических зарядов — экранирование."""
import os, sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from itertools import combinations
TAU = (1 + 5 ** .5) / 2; T0 = time.time()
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
def low(H, k=3):
    w, V = sla.eigsh(H, k=k, which='SA', tol=1e-10); o = np.argsort(w); return w[o], V[:, o]
if __name__ == '__main__':
    print('(1) масса Швингера, m = 0: щель E₁ − E₀ в единицах g (точно 1/√π = 0.5642)', flush=True)
    Ns = [int(x) for x in os.environ.get('NS', '14,16,18,20').split(',')]; ABS = [1.0, 0.8, 0.6, 0.5]
    res = {}
    for cr in (False, True):
        for abar in ABS:
            gaps = []
            for N in Ns:
                H, _ = hamiltonian(N, abar, 0.0, cr); e, _ = low(H, 2); gaps.append(e[1] - e[0])
            co = np.polyfit(1 / np.array(Ns, float) ** 2, gaps, 1); res[(cr, abar)] = co[-1]
            print('   %-9s ā = %.2f: щель по N = %s: %s ⇒ N → ∞ (по 1/N²): %.4f   %.0f с' % ('кристалл' if cr else 'однородно', abar, ','.join(map(str, Ns)), ', '.join('%.4f' % x for x in gaps), co[-1], time.time() - T0), flush=True)
        ab = np.array(ABS); g = np.array([res[(cr, x)] for x in ab]); c1 = np.polyfit(ab, g, 1); c2 = np.polyfit(ab, g, 2)
        print('   %-9s ā → 0: μ/g = %.4f (линейно), %.4f (квадратично); точно 0.5642 (%+.1f %% / %+.1f %%)' % ('кристалл' if cr else 'однородно', c1[-1], c2[-1], 100 * (c1[-1] / 0.5642 - 1), 100 * (c2[-1] / 0.5642 - 1)), flush=True)
    print('(2) разрыв струны: статические заряды ±1 на расстоянии d, m/g = 0.3, ā = 0.6, N = 20', flush=True)
    N, abar, m = int(os.environ.get('NSTR', '20')), 0.6, 0.3
    for cr in (False, True):
        H0, bits = hamiltonian(N, abar, m, cr); e0, v0 = low(H0, 1); E0 = e0[0]; q0 = ((np.abs(v0[:, 0]) ** 2)[:, None] * (bits - (1 - (-1) ** np.arange(N)) / 2)).sum(0)
        Vd, scr = [], []
        c = N // 2
        for d in range(2, N - 3, 2):
            i = c - d // 2; ext = np.zeros(N - 1); ext[i:i + d] = 1.0
            H, _ = hamiltonian(N, abar, m, cr, ext); e, v = low(H, 1); Vd.append(e[0] - E0)
            qd = ((np.abs(v[:, 0]) ** 2)[:, None] * (bits - (1 - (-1) ** np.arange(N)) / 2)).sum(0) - q0
            scr.append(qd[max(0, i - 3):i + 1].sum() + 0.0)                                   # заряд моря у левого статического заряда (он −1: поле +1 правее)
        ds = np.arange(2, N - 3, 2) * abar
        print('   %-9s V(d) − V при d = %s: %s' % ('кристалл' if cr else 'однородно', ', '.join('%.1f' % x for x in ds), ', '.join('%.3f' % x for x in Vd)), flush=True)
        print('   %-9s заряд моря у левого статического заряда (экранирование, −1 → полное): %s   натяжение по первым точкам %.3f (σ = g²/2 = 0.5 без экранирования)   %.0f с'
              % ('', ', '.join('%+.2f' % x for x in scr), np.polyfit(ds[:3], Vd[:3], 1)[0], time.time() - T0), flush=True)
    print('Швингер полным счётом: готово')
