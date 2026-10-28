"""Фаза между частями 10 и 15 на море ВСЕГО кристалла (5917 меток): энергия BdG по Намбу, блочно по секторам поворотов на 90° (блок = сектор kk частиц ⊕ сопряжённый −kk дырок),
как rim15_31 PHASE=1, но без ограничения на подкристалл. Вопрос (§243, разбор 28 окт.): на оболочке τ⁻² (12 меток, обод мира 13) обе части сидят вместе; ставит ли море всего
кристалла там 90° (тогда лептон/кварк первого поколения ≥ 1) или допускает π. Наборы профилей (P10; P15): A — ровный; класс «обод» (есть ±τ⁻¹, 4101 меток); B — ровный; оболочка τ⁻²
(12); C — ровный; оболочка 1.146 (160 меток, обод мира 245); D — обе части только на оболочке τ⁻². Δ = a·(P10 ⊗ U) + a·β·e^{iφ}·(P15 ⊗ UJ), ΔE = −¼Σ|E_BdG| + ½Σ|E_H|.
Сверка машины (CHECK=1): мир 245 плотно против секторов (те же профили, что rim15_31: −7.815 / −8.778 при β = 1, φ = 0 / 90°). Инвариантность U и UJ под спинорными поворотами печатается.
Запуск из goldlab: PYTHONUTF8=1 python checks/seaphase31.py   [A=0.3 PHASES=0,45,90,135 RATIOS=0.35,0.5,1 SETS=A,B,C,D CHECK=1]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
t0 = time.time()
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, G6, Y, TAU = g['n'], g['d'], g['y2'], g['edges'], g['G6'], g['Y'], g['TAU']
src2 = src[src.index('def sectors'):src.index('def zeros_world')]
src2 = src2.replace("    B = []\n    for kk, lst in cols.items():\n", "    B = []; KK = []\n    for kk, lst in cols.items():\n        KK.append(kk)\n").replace("    return B\n", "    return KK, B\n")
assert 'KK.append' in src2 and 'return KK, B' in src2
exec(compile(src2, 'sectors_k', 'exec'), g); sectors_k = g['sectors']
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3)); UJ = U @ J
for j in range(3):
    for sg in (1, -1):
        S = (np.eye(d) + sg * G6[2 * j] @ G6[2 * j + 1]) / np.sqrt(2)
        print('спинорный поворот в плоскости %d, знак %+d: |S U Sᵀ − U| = %.1e, |S UJ Sᵀ − UJ| = %.1e' % (j, sg, la.norm(S @ U @ S.T - U), la.norm(S @ UJ @ S.T - UJ)), flush=True)
A = float(os.environ.get('A', '0.3')); PH = [float(x) for x in os.environ.get('PHASES', '0,45,90,135').split(',')]; RT = [float(x) for x in os.environ.get('RATIOS', '0.35,0.5,1').split(',')]
ab = np.abs(Y); rimcls = ((np.abs(ab - 1 / TAU) < 1e-6).sum(1) > 0).astype(float); sh2 = (np.abs(y2 - 1 / TAU ** 2) < 1e-6).astype(float)
r245 = sorted(set(np.round(y2[y2 < (edges[4] + edges[5]) / 2], 9)))[-1]; sh245 = (np.abs(y2 - r245) < 1e-6).astype(float); ones = np.ones(n)
SETS = {'A': ('10 ровный; 15 класс обод', ones, rimcls), 'B': ('10 ровный; 15 оболочка τ⁻²', ones, sh2), 'C': ('10 ровный; 15 оболочка 1.146', ones, sh245), 'D': ('10 и 15 только на оболочке τ⁻²', sh2, sh2)}
print('метки: всего %d, класс обод %d, оболочка τ⁻² %d, оболочка 1.146 (%.3f) %d; a = %.2f' % (n, int(rimcls.sum()), int(sh2.sum()), r245, int(sh245.sum()), A), flush=True)
class Sea:
    """море на метках ls: H, секторы, блоки Намбу (частицы сектора kk ⊕ дырки сектора −kk)"""
    def __init__(self, ls, tag):
        self.ls = np.asarray(ls); self.H = g['thin_H'](self.ls); KK, B = sectors_k(self.ls, self.H); key = {kk: i for i, kk in enumerate(KK)}
        L = sorted(set(KK) | set(tuple((-x) % 8 for x in kk) for kk in KK)); self.B = B
        self.blocks = [(key.get(l), key.get(tuple((-x) % 8 for x in l))) for l in L]
        self.Hs = [(Bi.conj().T @ (self.H @ Bi)).toarray() for Bi in B]; self.Hs = [(h + h.conj().T) / 2 for h in self.Hs]
        self.E0 = -0.5 * sum(np.abs(la.eigvalsh(h)).sum() for h in self.Hs)
        print('  море %s: %d меток, %d секторов (размеры %d–%d), блоков %d, E0 = %.4f; %.0f с' % (tag, len(ls), len(KK), min(b.shape[1] for b in B), max(b.shape[1] for b in B), len(self.blocks), self.E0, time.time() - t0), flush=True)
    def pair_blocks(self, P, M):
        """D = B_kk† (P ⊗ M) conj(B_−kk) по блокам"""
        PM = sp.kron(sp.diags(P[self.ls]), sp.csr_matrix(M)).tocsr()
        return [None if p is None or q is None else (self.B[p].conj().T @ (PM @ self.B[q].conj())).toarray() for p, q in self.blocks]
    def energy(self, D10, D15, c10, c15):
        E = 0.0
        for (p, q), d10, d15 in zip(self.blocks, D10, D15):
            if p is None: blk = -np.conj(self.Hs[q])
            elif q is None: blk = self.Hs[p]
            else: D = c10 * d10 + c15 * d15; blk = np.block([[self.Hs[p], D], [D.conj().T, -np.conj(self.Hs[q])]])
            E += -0.25 * np.abs(la.eigvalsh(blk)).sum()
        return E - self.E0
if os.environ.get('CHECK', '1') != '0':
    ls = np.where(y2 < (edges[4] + edges[5]) / 2)[0]; sea = Sea(ls, 'мир 245 (сверка)'); Hd = sea.H.toarray(); E0d = -0.5 * np.abs(la.eigvalsh(Hd)).sum()
    D10 = sea.pair_blocks(ones, U); D15 = sea.pair_blocks(sh245, UJ)
    for beta, phi in ((1.0, 0.0), (1.0, 90.0), (0.5, 45.0)):
        cf = A * beta * np.exp(1j * np.deg2rad(phi)); Dl = A * np.kron(np.diag(ones[ls]), U) + cf * np.kron(np.diag(sh245[ls]), UJ)
        Hb = np.block([[Hd, Dl], [Dl.conj().T, -Hd.conj()]]); Ed = -0.25 * np.abs(la.eigvalsh((Hb + Hb.conj().T) / 2)).sum() - E0d; Es = sea.energy(D10, D15, A, cf)
        print('  сверка мир 245 (10 ровный, 15 обод), β = %.2f, φ = %g°: плотно %.6f, секторами %.6f, расх. %.1e (rim15_31: −7.815 / −8.778 при β = 1, 0° / 90°); %.0f с' % (beta, phi, Ed, Es, abs(Ed - Es), time.time() - t0), flush=True)
sea = Sea(np.arange(n), 'весь кристалл'); i90 = PH.index(90.0) if 90.0 in PH else None
for s in os.environ.get('SETS', 'A,B,C,D').split(','):
    name, P10, P15 = SETS[s]; D10 = sea.pair_blocks(P10, U); D15 = sea.pair_blocks(P15, UJ)
    for beta in RT:
        vals = [sea.energy(D10, D15, A, A * beta * np.exp(1j * np.deg2rad(ph))) for ph in PH]
        extra = '' if i90 is None else '; E(0°) − E(90°) = %+.5f (%.3f %% от |E(90°)|)' % (vals[0] - vals[i90], 100 * (vals[0] - vals[i90]) / abs(vals[i90]))
        print('набор %s (%s), β/a = %.2f: ΔE при фазе %s°: %s%s; %.0f с' % (s, name, beta, '/'.join('%g' % p for p in PH), ' '.join('%.5f' % v for v in vals), extra, time.time() - t0), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)
