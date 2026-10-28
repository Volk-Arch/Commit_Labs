"""Перекрёстные юкавы между семействами трёх подкристаллов τ (миры 5917, 245, 13) от конденсата на ободе каждого подкристалла, каналы 10 (U) и 15 (U·J):
Y_ij = z_L(i)ᵀ (f_обод(i) ⊗ M)† z_R(j) — строка i: чей конденсат, столбец j: чьё семейство. Диагональ — масса своего поколения, вне диагонали — смешивание с соседним
(в текстуре Джорджи — Ярлскога «1/3» первого поколения — от смешивания со вторым через нуль на диагонали, а не от своего клебша). Отдельно — лептон (J = ±3/2) и кварк (J = ±1/2)
на диагонали канала 15. Нули миров считаются заново (функции worlds_overlap31). Запуск из goldlab: PYTHONUTF8=1 python checks/crossyuk31.py"""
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
W = {17: 5917, 4: 245, 1: 13}; fam = {}
def chir(Z, sgn):   # ИСПРАВЛЕНО 28.10: деление нулей по знаку ⟨Γ₇⟩ было ошибкой (базис eigh не киральный); проекция на Γ₇ = ±1. Числа в work/crossyuk.log — до исправления, верные в texture2_31
    u, s_, _ = la.svd(np.einsum('ab,nbk->nak', (np.eye(d) + sgn * g7) / 2, Z.reshape(n, d, -1)).reshape(n * d, -1), full_matrices=False); return u[:, :int((s_ > 1e-6).sum())]
for wi in W:
    lo_, hi_ = edges[wi], edges[wi + 1]; Zw, _gap = g['zeros_world'](np.where(y2 < (lo_ + hi_) / 2)[0]); Zw = np.asarray(Zw, dtype=complex); print('мир %d: нулей %d, щель %.3f' % (W[wi], Zw.shape[1], _gap), flush=True); fam[wi] = (chir(Zw, +1), chir(Zw, -1))
def rimf(wi):
    lo, hi = edges[wi], edges[wi + 1]; ls = y2 < (lo + hi) / 2; s = sorted(set(np.round(y2[ls], 9)))[-1]; return ((np.abs(y2 - s) < 1e-9) & ls).astype(float)
ev, EV = la.eigh(J); sel = np.abs(np.abs(ev) - 1.5) < 1e-6; Plep = EV[:, sel] @ EV[:, sel].conj().T; Pq = np.eye(d) - Plep
print('Y_ij: сингулярные числа (4); строка — конденсат на ободе мира i, столбец — семейство мира j')
for nm, M in (('10 (U)', U), ('15 (UJ)', U @ J)):
    print('канал %s:' % nm)
    for i in W:
        f = rimf(i); FM = lambda X: (f[:, None, None] * np.einsum('ab,nbk->nak', M.conj().T, X.reshape(n, d, -1))).reshape(n * d, -1)   # (f ⊗ M†) X поблочно
        print('   обод мира %4d: ' % W[i] + ' | '.join('→ %4d: %s' % (W[j], ' '.join('%.3f' % x for x in la.svdvals(fam[i][0].T @ FM(fam[j][1])))) for j in W), flush=True)
print('канал 15, диагональ: юкава по лептону (J = ±3/2) и по кварку (J = ±1/2):')
for i in W:
    f = rimf(i); FM = lambda X: (f[:, None, None] * np.einsum('ab,nbk->nak', (U @ J).conj().T, X.reshape(n, d, -1))).reshape(n * d, -1); zL, zR = fam[i]
    for lab, P in (('лептон', Plep), ('кварк ', Pq)):
        ap = lambda X: np.einsum('ab,nbk->nak', P, X.reshape(n, d, -1)).reshape(n * d, -1); print('   мир %4d %s: %s' % (W[i], lab, ' '.join('%.3f' % x for x in la.svdvals(ap(zL).T @ FM(ap(zR)))[:4])), flush=True)
print('готово')
