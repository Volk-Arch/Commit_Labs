"""К7п: «тугая связь» ямок — эффективная матрица прыжков между ямками (вопрос пользователя: как рождается смешивание поколений; журнал `track31-doc` §171).
Тонкий оператор H(M) = H₀ − M·Γ₇ − Σε_j·P_j (фон «2 + 1»), исключаем все метки, кроме ямок (центр W = 8.3, 64 метки; бока W = 9.1 — 3 группы по 64, по плоскости,
где лежит нулевая координата), точно — дополнением Шура при нулевой энергии: H_eff = H_pp − H_po·H_oo⁻¹·H_op. Печать: нормы блоков H_eff между ямками (на пару меток, как
амплитуда прыжка t), отдельно прямой член H_pp и наведённый «через стену» (−H_po H_oo⁻¹ H_op). Прыжки между нулями поколений ⟨z_i|H|z_j⟩ — тождественный ноль: H блочно-диагонален по секторам поворота, а нули поколений лежат в разных секторах."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
from scipy.sparse.linalg import splu
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
Pj = []
for j in range(3):
    p_ = Y[:, 2*j]**2 * Y[:, 2*j+1]**2; Pj.append((sp.kron(sp.diags(p_ - p_.mean()), sp.identity(d)) @ G7).tocsr())
Hc = H0.tocsr(); g7 = G7[:d, :d].toarray()
Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 1)
yp = np.stack([Y[:, 2*j] ** 2 + Y[:, 2*j+1] ** 2 for j in range(3)], 1)
cen = np.where(Wr == 8.3)[0]; side = np.where(Wr == 9.1)[0]; grp = [side[np.argmin(yp[side], 1) == j] for j in range(3)]
pk = [cen] + grp; names = ['центр', 'бок0', 'бок1', 'бок2']; lab = np.concatenate(pk); nb = [len(x) for x in pk]; off = np.cumsum([0] + nb)
print('ямки: %s меток   %.0f с' % (nb, time.time() - T0), flush=True)
inpk = np.zeros(n, bool); inpk[lab] = True
ip = (lab[:, None] * d + np.arange(d)[None, :]).ravel()
pos = -np.ones(n * d, int); pos[ip] = np.arange(len(ip))
# по секторам поворота (ямки — объединения орбит ⇒ каждый базисный вектор сектора либо целиком в ямках, либо целиком вне): Шур — плотно, сектор за сектором
secP = {}
for kk, B in Bs.items():
    Bc = B.tocsc(); m = np.array([inpk[Bc.indices[Bc.indptr[q]:Bc.indptr[q+1]] // d].all() for q in range(B.shape[1])]); secP[kk] = m
blkP = {kk: [(B.conj().T @ (P_ @ B)).toarray() for P_ in Pj] for kk, B in Bs.items()}
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466,0:12.0,0:4.72').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
    NP = len(ip); App = np.zeros((NP, NP), complex); Ind = np.zeros((NP, NP), complex)
    for kk, B in Bs.items():
        h0, gg, _ = blk[kk]; Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        m = secP[kk]
        if not m.any(): continue
        A_ = Hs[np.ix_(m, m)]; Bo = Hs[np.ix_(m, ~m)]; Co = Hs[np.ix_(~m, ~m)]
        I_ = -Bo @ la.solve(Co, Bo.conj().T, assume_a='her')
        Bp = B[:, np.where(m)[0]].toarray()[ip]                                   # базис сектора на строках ямок
        App += Bp @ A_ @ Bp.conj().T; Ind += Bp @ I_ @ Bp.conj().T
    Ind = 0.5 * (Ind + Ind.conj().T); Heff = App + Ind
    def bb(A, a, b): return A[off[a]*d:off[a+1]*d, off[b]*d:off[b+1]*d]
    print('\nρ = %.2f, M = %.3f   %.0f с' % (rho, Mo, time.time() - T0), flush=True)
    for nm, A in (('прямой H_pp', App), ('через стену (наведённый)', Ind), ('полный H_eff', Heff)):
        T = np.array([[np.linalg.norm(bb(A, a, b)) / math.sqrt(nb[a] * nb[b]) for b in range(4)] for a in range(4)])
        print('  %-26s норма блока на пару меток:\n%s' % (nm, '\n'.join('     %-6s %s' % (names[a], ' '.join('%9.4f' % T[a, b] for b in range(4))) for a in range(4))), flush=True)
    # число прямых связей (метки-соседи по графу оператора) между ямками
    if rho == 0.2:
        B_ = abs(Hc).tocsr(); cnt = np.zeros((4, 4), int)
        for a in range(4):
            for b in range(4):
                sub = B_[(pk[a][:, None] * d + np.arange(d)).ravel()][:, (pk[b][:, None] * d + np.arange(d)).ravel()]
                L = (abs(sub) > 1e-12).toarray().reshape(nb[a], d, nb[b], d).any((1, 3)); np.fill_diagonal(L, False) if a == b else None; cnt[a, b] = L.sum()
        print('  прямых соседей между ямками (пар меток): %s' % cnt.tolist(), flush=True)
    # 4×4 «тугая связь»: низшая полоса каждой ямки — проекция H_eff на нижние |λ| собственные векторы диагональных блоков
    ev = [la.eigh(bb(Heff, a, a)) for a in range(4)]
    low = [V[:, np.argsort(np.abs(e))[:8]] for e, V in ev]
    Tl = np.array([[np.linalg.norm(low[a].conj().T @ bb(Heff, a, b) @ low[b]) / math.sqrt(8) for b in range(4)] for a in range(4)])
    print('  низшая полоса ямок (8 состояний на ямку): диагональ ≈ «глубина» |λ|, вне — прыжок t:\n%s' % '\n'.join('     %-6s %s' % (names[a], ' '.join('%9.4f' % Tl[a, b] for b in range(4))) for a in range(4)), flush=True)
    sv = np.sort(np.abs(la.eigvalsh(Heff)))[:12]
    print('  низшие |λ| H_eff на ямках: %s' % ' '.join('%.3f' % x for x in sv), flush=True)
print('К7п-итог. готово   %.0f с' % (time.time() - T0))
