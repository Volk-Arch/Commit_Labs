"""Заряженная часть поворота из того, что уже есть (журнал `track31-doc` §265; мысль пользователя: «заряд у нас уже был — использовать»).
Заряд в каноне: целое число оборотов фазы вокруг окна (канон 03); точные заряды поворотов на 90° в трёх тонких плоскостях (§139, `sec6_31`). Поворот с зарядом q в плоскости j —
поворот, амплитуда которого несёт фазу обхода окна: g(y′) = z_j^q, z_j = y′_{2j} + i·y′_{2j+1} (тень метки). Поворот на 90° в плоскости — точная симметрия меток ⇒ правило отбора:
такой поворот связывает только состояния, заряды которых отличаются на q. Здесь: блоки поворота B_g = Φᴴ(g·[глубина] ⊗ U)Φ* на семействах 18 миров в базисе с определённым B − L
(лептон |J| = 3/2, кварк |J| = 1/2), что видит лептон и что кварк; где живёт заряженный поворот (центр или обод окна); лестница 4 + 6 (правило Джонстона, как `ladder4_31`)
и отношение «заряженный / простой» по поколениям — растёт ли и меняет ли знак (инфляция переводит y′ в −y′/τ: нечётный по y′ поворот меняет знак на каждом уровне)."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0; WK = os.path.join(_D, '..', '..', 'work')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); n = len(I); Y = cp[I]; y2 = (Y ** 2).sum(1)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): return M
U = Umat(1); J = sum(1j * G[2 * a] @ G[2 * a + 1] / 2 for a in range(3))
z = [Y[:, 2 * a] + 1j * Y[:, 2 * a + 1] for a in range(3)]
GF = {'1 (простой)': np.ones(n, complex), '|y′|² (простой, к ободу)': y2.astype(complex),
      'z₁ (заряд 1, плоскость 1)': z[0], 'z̄₁': z[0].conj(), 'z₁z₂z₃ (заряд 3, бесцветный)': z[0] * z[1] * z[2], 'z̄₁z̄₂z̄₃': (z[0] * z[1] * z[2]).conj(),
      'z₁z̄₂ (заряд 0, цветной)': z[0] * z[1].conj(), 'z₁²': z[0] ** 2}
sh = sorted(set(np.round(y2, 9))); NW = len(sh); shell = np.array([sh.index(v) for v in np.round(y2, 9)])
Qs, cls = [], []
for w in range(NW):
    P = np.load(os.path.join(WK, 'transport_w%02d_N1.npz' % w))['P']
    ev, EV = la.eigh(np.einsum('lai,ab,lbj->ij', P.conj(), J, P)); Qs.append(np.einsum('lai,ij->laj', P, EV)); cls.append(ev)
def blocks(g):
    out = np.zeros((NW, NW, 8, 8), complex)
    for w in range(NW):
        Q = Qs[w]; X = np.einsum('ab,lbn->lan', U, Q.conj()) * g[:, None, None]
        for s in range(w + 1):
            idx = shell == s; out[w, s] = Q[idx].reshape(-1, 8).conj().T @ X[idx].reshape(-1, 8)
    return out
def sortnorm(B, ev):
    lep = np.abs(np.abs(ev) - 1.5) < 0.25; qu = ~lep
    return la.svdvals(B[np.ix_(lep, lep)]).max(), la.svdvals(B[np.ix_(qu, qu)]).max(), la.svdvals(B[np.ix_(lep, qu)]).max()
BL = {k: blocks(g) for k, g in GF.items()}
iw = {int((y2 < sh[w] + 1e-9).sum()): w for w in range(NW)}
print('(1) правило отбора: блок поворота на всём семействе своего мира — лептон·лептон, кварк·кварк, лептон·кварк (наибольшее сингулярное число):')
for m_ in (13, 245, 5917):
    w = iw[m_]; print('   мир %d (J: %s)' % (m_, ' '.join('%+.2f' % x for x in cls[w])))
    for k, B in BL.items():
        Bw = B[w, :w + 1].sum(0); l, q, x = sortnorm(Bw, cls[w]); print('      %-30s лептон %.3e  кварк %.3e  смешанный %.3e' % (k, l, q, x))
    # где живёт: доля |B| с обода (крайняя оболочка мира)
    print('      доля с обода (крайняя оболочка): ' + '; '.join('%s %.2f' % (k.split(' ')[0], la.svdvals(B[w, w]).max() / max(la.svdvals(B[w, :w + 1].sum(0)).max(), 1e-300)) for k, B in BL.items()), flush=True)
def world_of(rb2): return max([i for i in range(NW) if sh[i] < rb2], default=-1)
def ladder(B, part, D=4, K=3, nr=3000):
    rr = (np.arange(nr) + 0.5) / nr * R0; out = []
    for k in range(K):
        rk2 = R2 * TAU ** (-2 * k); tot = 0.0
        for r in rr:
            w = world_of(R2 - r * r); t = rk2 - r * r
            if w < 0 or t <= 0: continue
            Bm = sum(B[w, s] for s in range(w + 1) if sh[s] < t)
            if np.isscalar(Bm): continue
            tot += r ** (D - 1) * sortnorm(Bm, cls[w])[part]
        out.append(tot)
    return np.array(out)
print('(2) лестница 4 + 6 (правило Джонстона) по поколениям 3, 2, 1 — лептон и кварк; отношение к простому повороту:', flush=True)
base = {p: ladder(BL['1 (простой)'], p) for p in (0, 1)}
for k, B in BL.items():
    for p, nm in ((0, 'лептон'), (1, 'кварк')):
        L_ = ladder(B, p) if k != '1 (простой)' else base[p]
        if L_[0] < 1e-12 * base[p][0]: print('   %-30s %s: ноль (правило отбора)' % (k, nm)); continue
        print('   %-30s %s: %s (шаги ×%.0f, ×%.0f); к простому: %s' % (k, nm, ' : '.join('%.2e' % (x / L_[0]) for x in L_), L_[0] / L_[1], L_[1] / L_[2],
              ' '.join('%.3g' % (L_[i] / base[p][i] / (L_[0] / base[p][0])) for i in range(3))), flush=True)
print('(3) поворот, чувствующий гиперзаряд правого партнёра: m = |a + b·Y_R| (u_R 2/3, d_R −1/3, e_R −1); одно β = b/a на поколение против двух отношений (M_Z):')
d_ = np.array([1.54e-5, 3.06e-4, 1.630e-2]); e_ = np.array([2.77713e-6, 5.85042e-4, 9.9378e-3]); u_ = np.array([7.04e-6, 3.56e-3, 0.967]); bb = np.linspace(-20, 20, 400001)
with np.errstate(divide='ignore'):
    ru = np.abs(1 + 2 * bb / 3) / np.abs(1 - bb / 3); re_ = np.abs(1 - bb) / np.abs(1 - bb / 3)
    for g in range(3):
        err = np.abs(np.log(ru / (u_[g] / d_[g]))) + np.abs(np.log(re_ / (e_[g] / d_[g]))); i = np.nanargmin(err)
        print('   поколение %d: β = %.3f — верх/низ %.3g (опыт %.3g), лептон/низ %.3g (опыт %.3g)' % (g + 1, bb[i], ru[i], u_[g] / d_[g], re_[i], e_[g] / d_[g]))
print('заряженный поворот: готово   %.0f с' % (time.time() - T0))
