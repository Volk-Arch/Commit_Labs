"""Н3″ (env SINGLET=1 — бесцветный канал: пары нулей с одинаковыми зарядами в свободных плоскостях, §168): масса от взаимодействия без выбора поля — линеаризованное уравнение щели на нулях перекрытия (журнал `track31-doc` §167; мысль пользователя «масса от взаимодействия;
выбор один за раз»). Контактное взаимодействие на метке: конденсат в канале (k, l) порождает локальное поле F_kl(ℓ) = Σ_{a ∈ L_k, b ∈ R_l} z_a(ℓ)z_b(ℓ)† (+ эрм. сопр.); оно в первом
порядке (точная разделённая разность знаковой функции, как `ov6y`) даёт массы M^(kl)_ab = ⟨z_a|Γ₇δV|z_b⟩ между нулями a ∈ L, b ∈ R; конденсат канала (i, j) ∝ Σ_{a∈L_i, b∈R_j} M_ab ⇒
линейное отображение T на каналах (3×3 = 9). Канал с наибольшим |собственным числом| конденсирует первым («выбор один за раз»); его вектор Δ — узор конденсата; массы — сингулярные
числа M(Δ) (12×12: поколения × внутренние состояния). Без свободных чисел, кроме общей силы связи (она выпадает из отношений)."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
rho = float(os.environ.get('RHO', '0.2')); Mo = float(os.environ.get('MO', '11.466')); eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
S = {}; zl = []                                                                                    # (сектор, вид, сторона, вектор в базисе сектора)
for kk in list(blk):
    h0, gg, _ = blk[kk]; Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
    e, U = la.eigh(Hs); s = np.sign(e); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((U * s) @ U.conj().T)); z = Wh[sv < 1e-9].conj().T
    if z.shape[1]:
        c7, R = la.eigh(z.conj().T @ gg @ z); z = z @ R
        S[kk] = (e, U, s, gg)
        for i in range(z.shape[1]): zl.append((kk, spec_j(kk), 'L' if c7[i] > 0 else 'R', z[:, i]))
    del blkP[kk]
del blk
L = [x for x in zl if x[2] == 'L']; R = [x for x in zl if x[2] == 'R']; fams = sorted(set(x[1] for x in zl))
print('ρ = %.2f, M = %.3f: нулей L %d, R %d; семьи %s   %.0f с' % (rho, Mo, len(L), len(R), fams, time.time() - T0), flush=True)
full = lambda x: (Bs[x[0]] @ x[3]).reshape(n, d)
ZL = [full(x) for x in L]; ZR = [full(x) for x in R]
def colour_match(A, B, k, l):                                                                      # бесцветная пара: одинаковые заряды поворота в плоскостях, не занятых видами k, l
    free = [q for q in range(3) if q not in (k, l)]
    return all(A[q] == B[q] for q in free)
def field(k, l):                                                                                   # локальное поле канала (k, l), эрмитово
    blocks = np.zeros((n, d, d), complex)
    for a, xa in enumerate(L):
        if xa[1] != k: continue
        for b, xb in enumerate(R):
            if xb[1] != l: continue
            if os.environ.get('SINGLET') and not colour_match(xa[0], xb[0], k, l): continue
            blocks += np.einsum('lx,ly->lxy', ZL[a], ZR[b].conj())
    F = sp.block_diag([sp.csr_matrix(B) for B in blocks], format='csr'); return (F + F.conj().T) * 0.5
def masses(F):
    M = np.zeros((len(L), len(R)), complex); cache = {}
    for a, xa in enumerate(L):
        A = xa[0]; eA, UA, sA, gA = S[A]; al = UA.conj().T @ (gA.conj().T @ xa[3])            # ⟨z_a|Γ₇ ⇒ коэффициенты по собственным векторам сектора A
        for b, xb in enumerate(R):
            Bk = xb[0]; key = (A, Bk)
            if key not in cache:
                X = Bs[A].conj().T @ (F @ Bs[Bk]); X = X.toarray() if sp.issparse(X) else np.asarray(X)
                if np.abs(X).max() < 1e-13: cache[key] = None
                else:
                    eB, UB, sB, _ = S[Bk]; dS = sA[:, None] - sB[None, :]
                    K = np.where(dS != 0, dS / np.where(dS != 0, eA[:, None] - eB[None, :], 1.0), 0.0); cache[key] = K * (UA.conj().T @ X @ UB)
            if cache[key] is None: continue
            be = S[Bk][1].conj().T @ xb[3]; M[a, b] = -(al.conj() @ cache[key] @ be)
    return M
chans = [(k, l) for k in fams for l in fams]; T = np.zeros((len(chans), len(chans)), complex); Ms = {}
for c2, (k, l) in enumerate(chans):
    Ms[(k, l)] = masses(field(k, l))
    for c1, (i, j) in enumerate(chans):
        T[c1, c2] = sum(Ms[(k, l)][a, b] for a, xa in enumerate(L) if xa[1] == i for b, xb in enumerate(R) if xb[1] == j)
    print('  канал (%d, %d): норма масс %.4f   %.0f с' % (k, l, np.linalg.norm(Ms[(k, l)]), time.time() - T0), flush=True)
print('матрица отклика T (каналы %s):\n%s' % (chans, '\n'.join('   ' + ' '.join('%8.4f' % abs(x) for x in row) for row in T)), flush=True)
lam, vec = la.eig(T); o = np.argsort(-np.abs(lam)); lam = lam[o]; vec = vec[:, o]
print('собственные числа T (по модулю): %s' % ' '.join('%.4f' % abs(x) for x in lam), flush=True)
for r in range(3):
    D = vec[:, r]; Mt = sum(D[c] * Ms[ch] for c, ch in enumerate(chans)); sv = np.sort(np.linalg.svd(Mt, compute_uv=False))[::-1]
    lv = np.unique(np.round(sv / sv[0], 5))[::-1]
    print('  канал №%d (|λ| = %.4f): узор Δ по каналам %s\n     массы (отн. к наибольшей): %s'
          % (r + 1, abs(lam[r]), ' '.join('(%d,%d)%+.2f%+.2fi' % (ch[0], ch[1], D[c].real, D[c].imag) for c, ch in enumerate(chans) if abs(D[c]) > 0.05), ' '.join('%.4f' % x for x in lv)), flush=True)
print('Н3″-итог. готово   %.0f с' % (time.time() - T0))
