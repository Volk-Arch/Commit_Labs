"""Текстура масс по трём семействам подкристаллов τ (миры 5917, 245, 13): полные матрицы M_ij = Σ_k [a_k T10_k + b_k e^{iφ_k} T15_k]_ij, где
T10_k,ij = z_L(i)ᵀ (1_мира_k ⊗ U)† z_R(j) (канал 10 — ровный на мире k, слеп к сорту), T15_k,ij = z_L(i)ᵀ (обод_k ⊗ UJ)† z_R(j) (канал 15 на собственном ободе мира k).
Лептон (J = ±3/2) и кварк (J = ±1/2) отдельно: по симметрии каждый блок 4×4 = diag(лептон, кварк·1₃) в базисе J ⇒ по одному числу на (k, i, j, сорт).
Печать: таблицы T10 и T15 (лептон / кварк), затем массы и отношения лептон/кварк по поколениям для набора амплитуд (AMP="a0,a1,a2;b0,b1,b2;phi0,phi1,phi2" — несколько через |),
в том числе текстура Джорджи — Ярлскога: b только на мире 245, a только на мирах 5917 и 245 (у мира 13 своего конденсата нет).
Запуск из goldlab: PYTHONUTF8=1 python checks/texture31.py"""
import os, sys, itertools, numpy as np, scipy.linalg as la
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, G6, g7 = g['n'], g['d'], g['y2'], g['edges'], g['G6'], g['g7']
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3))
ev, EV = la.eigh(J); sel = np.abs(np.abs(ev) - 1.5) < 1e-6; Plep = EV[:, sel] @ EV[:, sel].conj().T; Pq = np.eye(d) - Plep
W = [17, 4, 1]; NAMES = {17: '5917', 4: '245', 1: '13'}; fam = {}; mask = {}; rim = {}
for wi in W:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; Zw, gap = g['zeros_world'](ls); Zw = np.asarray(Zw, dtype=complex)
    # ИСПРАВЛЕНО 28.10: деление нулей по знаку ⟨Γ₇⟩ было ошибкой (базис eigh не киральный — у миров 245 и 13 выходило 6/2 и 5/3); теперь проекция на Γ₇ = ±1.
    # Числа в work/texture.log и texture_fit.log (б) получены до исправления; верные — в texture2_31.py / work/texture2.log (там же — фазы элементов).
    def chir(sgn, Z=Zw):
        u, s_, _ = la.svd(np.einsum('ab,nbk->nak', (np.eye(d) + sgn * g7) / 2, Z.reshape(n, d, -1)).reshape(n * d, -1), full_matrices=False); return u[:, :int((s_ > 1e-6).sum())]
    fam[wi] = (chir(+1), chir(-1))
    mask[wi] = (y2 < (lo + hi) / 2).astype(float); s = sorted(set(np.round(y2[ls], 9)))[-1]; rim[wi] = ((np.abs(y2 - s) < 1e-9) & (y2 < (lo + hi) / 2)).astype(float)
    print('мир %s: нулей %d, щель %.3f, меток %d, обод |y′|² = %.3f (%d меток)' % (NAMES[wi], Zw.shape[1], gap, len(ls), s, int(rim[wi].sum())), flush=True)
def app(f, M, X): return (f[:, None, None] * np.einsum('ab,nbk->nak', M.conj().T, X.reshape(n, d, -1))).reshape(n * d, -1)   # (f ⊗ M)† X
def proj(P, X): return np.einsum('ab,nbk->nak', P, X.reshape(n, d, -1)).reshape(n * d, -1)
def entry(f, M, i, j, P):
    """одно число: сингулярное число блока (P z_L(i))ᵀ (f ⊗ M)† (P z_R(j)); для лептона ранг 1, для кварка 3 одинаковых"""
    s_ = la.svdvals(proj(P, fam[i][0]).T @ app(f, M, proj(P, fam[j][1]))); return float(s_[0])
T10 = {}; T15 = {}
for k in W:
    for i in W:
        for j in W:
            T10[(k, i, j)] = (entry(mask[k], U, i, j, Plep), entry(mask[k], U, i, j, Pq)); T15[(k, i, j)] = (entry(rim[k], U @ J, i, j, Plep), entry(rim[k], U @ J, i, j, Pq))
for nm, T in (('T10 (канал 10, ровный на мире k)', T10), ('T15 (канал 15, обод мира k)', T15)):
    print(nm + ': строки i (L), столбцы j (R); лептон / кварк')
    for k in W:
        print('  конденсат мира %4s:' % NAMES[k])
        for i in W: print('     L %4s: ' % NAMES[i] + '  '.join('R %4s %.3f / %.3f' % (NAMES[j], *T[(k, i, j)]) for j in W), flush=True)
# массы и отношения при наборах амплитуд
def masses(a, b, phi):
    out = {}
    for si, P in ((0, 'лептон'), (1, 'кварк')):
        M = np.zeros((3, 3), complex)
        for ki, k in enumerate(W):
            for ii, i in enumerate(W):
                for jj, j in enumerate(W):
                    M[ii, jj] += a[ki] * T10[(k, i, j)][si] + b[ki] * np.exp(1j * phi[ki]) * T15[(k, i, j)][si]
        s_ = la.svdvals(M); out[P] = (np.sort(s_)[::-1], M)
    return out
AMPS = os.environ.get('AMP', '1,1,1;0,0,0;0,0,0|1,1,1;1,1,1;0,0,0|1,1,1;1,1,1;1.5708,1.5708,1.5708|1,1,0;0,1,0;0,0,0|1,1,0;0,1,0;0,1.5708,0|1,0.3,0;0,0.5,0;0,0,0').split('|')
print('массы (сингулярные числа M, по убыванию) и отношения лептон/кварк по поколениям; амплитуды a (10) и b (15) по мирам 5917, 245, 13; φ — фаза 15 относительно 10:')
for spec in AMPS:
    a, b, phi = [[float(x) for x in part.split(',')] for part in spec.split(';')]; res = masses(a, b, phi); ml, mq = res['лептон'][0], res['кварк'][0]
    print('  a = %s, b = %s, φ = %s: лептоны %s; кварки %s; отношения l/q по поколениям (тяж→лёг): %s' % (a, b, ['%.2f' % p for p in phi], ' '.join('%.4f' % x for x in ml), ' '.join('%.4f' % x for x in mq), ' '.join('%.3f' % (x / y) if y > 1e-12 else 'inf' for x, y in zip(ml, mq))), flush=True)
print('готово', flush=True)
