"""Орбитальная B−L-закрутка семейства на ободе: если часть 15 — не отдельный конденсат со свободной фазой (море держит 90°, nuphase31), а закрутка того же поворота в тонких
плоскостях, то у нулевых мод мира должна быть орбитальная закрутка L = Σ_p (x_{2p} p_{2p+1} − x_{2p+1} p_{2p}) (p_a = iD_a — синк-импульс по нитям, x — координаты меток:
физические и теневые), вещественная по построению, и её знак на ободах соседних миров (245: 1.146, 13: 0.382) — противоположный (Дж.—Я.). Печать по мирам: собственные числа
8×8-матриц орбитальной закрутки L (все метки / только обод, P L P) и спиновой J в нулевом пространстве, закрутка лептонной компоненты (J = ±3/2), tr L·J.
Запуск из goldlab: PYTHONUTF8=1 python checks/wind31.py [WORLDS=1,2,3,4]"""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'texture2_31.py'), encoding='utf-8').read(); src = src[:src.index("W = [17, 4, 1]")]
g = {'__file__': os.path.join(_H, 'texture2_31.py'), '__name__': 'tx'}; exec(compile(src, 'texture2_31.py', 'exec'), g)
G = g['g']; n, d, y2, edges, g7, proj, zw, J, Plep = g['n'], g['d'], g['y2'], g['edges'], g['g7'], g['proj'], G['zeros_world'], g['J'], g['Plep']
c, cp, I, Y = G['c'], G['cp'], G['I'], G['Y']; Yp = cp[I]
def pmats(ls):
    """синк-импульсы p_a = iD_a (m × m) по нитям вдоль оси a среди меток ls — как thin_H без Γ"""
    m = len(ls); pos = {int(l): i for i, l in enumerate(ls)}; key = {tuple(I[l]): int(l) for l in ls}; P = []
    for a in range(6):
        rows, cols, vals = [], [], []; seen = set()
        for l in ls:
            l = int(l)
            if l in seen: continue
            v = I[l]; ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for z, q in enumerate(ch):
                    if x != z: rows.append(pos[p]); cols.append(pos[q]); vals.append(1j * (-1) ** (x - z) / (x - z))
        P.append(sp.csr_matrix((vals, (rows, cols)), shape=(m, m), dtype=complex).toarray() if vals else np.zeros((m, m), complex))
    return P
NAMES = {1: '13', 2: '73', 3: '85', 4: '245'}
def ev(M): return ' '.join('%+.3f' % v for v in np.sort(la.eigvalsh((M + M.conj().T) / 2)))
for wi in [int(x) for x in os.environ.get('WORLDS', '1,2,3,4').split(',')]:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; m = len(ls); Zw, gap = zw(ls); Zw = np.asarray(Zw, dtype=complex)
    def chir(sgn):
        u, s, vh = la.svd(proj((np.eye(d) + sgn * g7) / 2, Zw), full_matrices=False); return u[:, :int((s > 1e-6).sum())]
    Z = np.hstack([chir(+1), chir(-1)]); Zr = Z.reshape(n, d, -1)[ls]                          # m × d × 8
    P = pmats(ls); s_ = sorted(set(np.round(y2[ls], 9)))[-1]; rim = (np.abs(y2[ls] - s_) < 1e-9).astype(float)
    out = ['мир %s (%d меток, обод %.3f: %d):' % (NAMES.get(wi, wi), m, s_, int(rim.sum()))]
    for nm, X in (('физ.', Y[ls]), ('тень', Yp[ls])):
        L = sum(np.diag(X[:, 2 * p]) @ P[2 * p + 1] - np.diag(X[:, 2 * p + 1]) @ P[2 * p] for p in range(3)); Lr = np.diag(rim) @ L @ np.diag(rim)
        ML = np.einsum('iak,ij,jal->kl', Zr.conj(), L, Zr); MLr = np.einsum('iak,ij,jal->kl', Zr.conj(), Lr, Zr); MJ = np.einsum('iak,ab,ibl->kl', Zr.conj(), J, Zr)
        # лептонная компонента: главные векторы (1⊗P_л)Z в нулевом пространстве
        _, sv, vh = la.svd(np.einsum('iak,ab,ibl->kl', Zr.conj(), Plep, Zr), full_matrices=False); V = vh[:2].conj().T      # 2 лептонных направления (L и R)
        out.append('   x = %s: L все метки: eig %s; L обод: eig %s; лептон: ⟨L⟩ = %s, ⟨L обод⟩ = %s; tr(L·J)/8 = %+.4f' % (
            nm, ev(ML), ev(MLr), ' '.join('%+.4f' % np.real(v.conj() @ ML @ v) for v in V.T), ' '.join('%+.4f' % np.real(v.conj() @ MLr @ v) for v in V.T), np.real(np.trace(ML @ MJ)) / 8))
    out.append('   J (спин B−L) в нулях: eig %s; %.0f с' % (ev(MJ), time.time() - t0)); print('\n'.join(out), flush=True)
