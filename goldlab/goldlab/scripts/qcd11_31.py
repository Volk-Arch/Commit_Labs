"""§367 (Д4 в 1+1): цвет на кристалле полным счётом — SU(2) и SU(3) с кварками в 1+1, без среднего поля (продолжение `schwed_31`, §364).
Тот же счёт, что Швингер: кварки — стаггерированные фермионы с N_c цветами на цепочке событий среза; звенья — по слову Фибоначчи (τ : 1, среднее ā) или однородно.
Поле цвета исключено законом Гаусса (в 1+1 поле мгновенно точно, §363; при открытых краях связи калибруются в 1): энергия поля на звене n — J_n·(Σ_{k≤n} Q_k)²,
Q_k^a = φ†_k T^a φ_k — цветной заряд узла (T^a — генераторы, Tr T^aT^b = ½δ). Гамильтониан (g = 1):
  H = Σ_n w_n Σ_c (φ†_{n,c} φ_{n+1,c} + h.c.) + m Σ_n (−1)ⁿ n_n + Σ_n J_n (Σ_{k≤n} Q_k)²,   w_n = 1/(2a_n), J_n = a_n/2,
поле за правым краем равно нулю ⇔ полный цвет — синглет (штраф λ·Q²_полн). Точная диагонализация в секторе «поровну каждого цвета», без обрезки.
Статический кварк и антикварк — узлы без прыжков с одним (кварк) или N_c − 1 (антикварк) фермионом: их цвет — квантовый, только через поле.
Что считается: (1) струна — V(d) растёт с натяжением g²C_F/2 (C_F = 3/4 у SU(2), 4/3 у SU(3)), затем рвётся: море рождает пару, и статический кварк дружит по цвету
уже не с далёким антикварком, а с соседом — ⟨Q_q·Q_q̄⟩ от −C_F к 0; (2) адроны — мезон (первое возбуждение) и барион (сектор с N_c лишними кварками) — все синглеты."""
import os, sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schwed_31 import fib_lengths
T0 = time.time(); LAM = 4.0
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
def low(H, k=1):
    w, V = sla.eigsh(H, k=k, which='SA', tol=1e-9); o = np.argsort(w); return w[o], V[:, o]
CF = {2: 0.75, 3: 4 / 3}
def gens(Nc):
    """генераторы T^a фундаментального представления, Tr T^aT^b = ½δ (Паули/2, Гелл-Манн/2)"""
    out = []
    for i in range(Nc):
        for j in range(i + 1, Nc):
            X = np.zeros((Nc, Nc), complex); X[i, j] = X[j, i] = 0.5; out.append(X); Y = np.zeros((Nc, Nc), complex); Y[i, j], Y[j, i] = -0.5j, 0.5j; out.append(Y)
    for k in range(1, Nc):
        D = np.zeros((Nc, Nc), complex); D[:k, :k] = np.eye(k); D[k, k] = -k; out.append(D / np.sqrt(2 * k * (k + 1)))
    return out
def check_dense(Nc=2):
    """сверка с прямой сборкой через матрицы Йордана — Вигнера и генераторы T^a (SU(2): 4 узла, SU(3): 2 узла; статические кварк и антикварк)"""
    S = 4 if Nc == 2 else 2; st_ = [(1, 1), (S - 1, Nc - 1)]; ch = Chain(Nc, S, 0.8, 0.3, True, st_); M = ch.M; nm = Nc * M
    I2, Z, A = sp.identity(2, format='csr'), sp.diags([1., -1.]).tocsr(), sp.csr_matrix(np.array([[0., 1.], [0., 0.]]))
    def ann(j):
        out = sp.identity(1, format='csr')
        for i in range(nm): out = sp.kron(out, Z if i < j else (A if i == j else I2), format='csr')
        return out
    cs = [ann(j) for j in range(nm)]; c = lambda col, k: cs[col * M + k]
    Ta = gens(Nc); NA = len(Ta)
    Q = [[sum(Ta[a][i, j] * c(i, k).T @ c(j, k) for i in range(Nc) for j in range(Nc)) for a in range(NA)] for k in range(M)]
    H = sum(ch.w[n] * (c(i, n).T @ c(i, n + 1) + c(i, n + 1).T @ c(i, n)) for n in range(S - 1) for i in range(Nc)).astype(complex).tocsr()
    H += sum(ch.m * (-1) ** k * c(i, k).T @ c(i, k) for k in range(S) for i in range(Nc))
    for k in range(M):
        for l in range(M): H += ch.C[max(ch.pos[k], ch.pos[l])] * sum(Q[k][a] @ Q[l][a] for a in range(NA))
    sel = [int(sum(1 << (nm - 1 - j) for j in range(nm) if (x >> j) & 1)) for x in ch.basis]                   # номер базиса в кроне: мода 0 — старший бит
    Hd = H.toarray()[np.ix_(sel, sel)]; e1 = np.linalg.eigvalsh(Hd)[:3]; e2 = np.linalg.eigvalsh(ch.H().toarray())[:3]
    return e1, e2
def string(Nc, S, abar, m, crystal, ds, prof=False):
    """V(d) статических q (1 фермион) и q̄ (N_c − 1) на узлах i, j = i + d; расстояние — по длинам звеньев; ⟨Q_q·Q_q̄⟩, ⟨Q_q·Q_рядом⟩ и профиль ⟨Q_q·Q_k⟩ по узлам — в долях C_F"""
    vac = Chain(Nc, S, abar, m, crystal); E0 = low(vac.H())[0][0]; out = []
    a = fib_lengths(S - 1, abar) if crystal else np.full(S - 1, abar)
    for d in ds:
        i = (S - 1 - d) // 2; j = i + d
        ch = Chain(Nc, S, abar, m, crystal, [(i, 1), (j, Nc - 1)]); e, v = low(ch.H()); v = v[:, 0]
        kq, kb = S, S + 1; qq = ch.corr(v, kq, kb) / CF[Nc]
        pr = [ch.corr(v, kq, k) / CF[Nc] for k in range(S)] if prof else None
        cl = sum(ch.corr(v, kq, k) for k in range(max(0, i - 1), min(S, i + 2))) / CF[Nc]          # «облако»: динамические узлы рядом со статическим кварком
        out.append(dict(d=float(a[i:j].sum()), V=float(e[0] - E0), qq=qq, cloud=cl, i=i, j=j, prof=pr))
    return out
def fit_sigma(r):
    """натяжение — наклон V(d) по точкам, где струна цела (⟨Q_q·Q_q̄⟩ < −½ C_F)"""
    x = [t['d'] for t in r if t['qq'] < -0.5]; y = [t['V'] for t in r if t['qq'] < -0.5]
    return np.polyfit(x, y, 1)[0] if len(x) >= 2 else float('nan')
def hadrons(Nc, S, abar, m, crystal):
    vac = Chain(Nc, S, abar, m, crystal); e, _ = low(vac.H(), 3); bar = Chain(Nc, S, abar, m, crystal, extra=Nc); eb, _ = low(bar.H(), 1)
    return e[1] - e[0], eb[0] - e[0], vac.dim, bar.dim
if __name__ == '__main__':
    for Nc in (2, 3):
        e1, e2 = check_dense(Nc); print('сверка SU(%d) + статические q, q̄: прямая сборка с генераторами %s / счёт %s' % (Nc, ', '.join('%.6f' % x for x in e1), ', '.join('%.6f' % x for x in e2)), flush=True)
    ab, m = float(os.environ.get('ABAR', '1.0')), float(os.environ.get('MQ', '0.2')); dump = {}
    for Nc, S in ((2, int(os.environ.get('S2', '10'))), (3, int(os.environ.get('S3', '6')))):
        print('SU(%d), %d узлов, ā = %.1f, m = %.2f; натяжение без моря g²C_F/2 = %.3f' % (Nc, S, ab, m, CF[Nc] / 2), flush=True)
        for cr in (False, True):
            r = string(Nc, S, ab, m, cr, range(1, S - 1), prof=bool(os.environ.get('JSON'))); sg = fit_sigma(r); dump['SU%d_%s' % (Nc, 'crystal' if cr else 'uniform')] = dict(S=S, abar=ab, m=m, CF=CF[Nc], sigma=sg, pts=r)
            print('   %-9s струна: d = %s' % ('кристалл' if cr else 'однородно', ', '.join('%.2f' % t['d'] for t in r)), flush=True)
            print('   %-9s   V(d) = %s' % ('', ', '.join('%.3f' % t['V'] for t in r)))
            print('   %-9s   ⟨Q_q·Q_q̄⟩/C_F (−1 — струна, 0 — разорвана) = %s' % ('', ', '.join('%+.2f' % t['qq'] for t in r)))
            print('   %-9s   ⟨Q_q·Q_рядом⟩/C_F (−1 — кварк одет морем) = %s' % ('', ', '.join('%+.2f' % t['cloud'] for t in r)))
            print('   %-9s   натяжение, пока струна цела: %.3f ⇒ σ/(g²C_F/2) = %.2f   %.0f с' % ('', sg, sg / (CF[Nc] / 2), time.time() - T0), flush=True)
        SH = S + 2 if Nc == 3 else S
        for cr in ((False, True) if os.environ.get('HAD', '1') == '1' else ()):
            mm, mb, d0, d1 = hadrons(Nc, SH, ab, m, cr)
            print('   %-9s адроны (%d узлов): мезон %.3f, барион (%d кварка) %.3f, барион/мезон %.3f; размеры %d / %d   %.0f с' % ('кристалл' if cr else 'однородно', SH, mm, Nc, mb, mb / mm, d0, d1, time.time() - T0), flush=True)
    if os.environ.get('JSON'):
        import json; json.dump(dump, open(os.environ['JSON'], 'w'), ensure_ascii=False)
    print('цвет 1+1 полным счётом: готово')
