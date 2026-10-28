"""Сверка счёта другой сессии (`rim15_31`; журнал `track31-doc` §243): каналы 10 (U) и 15 (U·J) на СОБСТВЕННЫХ морях подкристаллов k = 1 (245 меток) и k = 2 (13 меток), плотно.
Для каждого мира: оператор порядка H = Σ Γ_a ⊗ iD_a на его метках (как §192, `zcount_31`); его 8 нулей — семейство мира; вес семейства на своём ободе (крайняя оболочка);
восприимчивость моря к спариванию второго порядка (как `gap2_31`, нормированные каналы, с перекрёстным членом) по типам меток мира; самый выгодный режим каждого канала — где сидит;
лептон/кварк этого режима на собственном семействе мира. Слой 0 — для сравнения из `gap2_31` / §239."""
import os, sys, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
import itertools
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24)
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): return M
U = Umat(1); J = sum(1j * G[2 * j] @ G[2 * j + 1] / 2 for j in range(3)); CH = [('10', U / np.sqrt(8)), ('15', U @ J / np.sqrt(6))]
av = np.abs(c); lev = [0.0, 1 / TAU, 1.0, TAU]
typ = [tuple(int(sum(abs(av[I[l][a]] - v) < 1e-9 for a in range(6))) for v in lev) for l in range(len(I))]
def H_of(ls):
    m = len(ls); pos = {l: i for i, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}; H = np.zeros((m * d, m * d), complex)
    for a in range(6):
        Dm = np.zeros((m, m)); seen = set()
        for l in ls:
            if l in seen: continue
            v = I[l]; ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(c))) if t in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for zz, q in enumerate(ch):
                    if x != zz: Dm[pos[p], pos[q]] = (-1) ** (x - zz) / (x - zz)
        H += np.kron(1j * Dm, G[a])
    return (H + H.conj().T) / 2
def sorts(B):
    sv = np.sort(la.svdvals(B))
    for v in sv:
        if (np.abs(sv - v) <= 1e-6 * max(sv.max(), 1e-300) + 1e-3 * v).sum() >= 6: q = v; break
    else: q = np.median(sv)
    far = sv[np.abs(sv - q) > 1e-3 * max(q, 1e-300)]; return (far.mean() if len(far) else q), q
for k in (1, 2):
    ls = np.where(y2 < R0 * R0 * TAU ** (-2 * k) - 1e-9)[0]; m = len(ls); H = H_of(ls); e, V = la.eigh(H)
    z = np.abs(e) < 1e-8; Z = V[:, z]; nz = int(z.sum()); gap = np.abs(e[~z]).min()
    yy = y2[ls]; rim = np.abs(yy - yy.max()) < 1e-9; Zl = Z.reshape(m, d, nz); wl = (np.abs(Zl) ** 2).sum((1, 2)) / nz
    print('мир k = %d: меток %d, нулей %d, щель %.3f; оболочки |y′|²: %s; вес семейства на своём ободе (|y′|² = %.3f, меток %d): %.3f' %
          (k, m, nz, gap, ' '.join('%.3f' % s for s in sorted(set(np.round(yy, 3)))), yy.max(), rim.sum(), wl[rim].sum()), flush=True)
    TY = sorted(set((round(y2[l], 6), typ[l]) for l in ls)); T = len(TY); tix = np.array([TY.index((round(y2[l], 6), typ[l])) for l in ls]); cnt = np.bincount(tix, minlength=T)
    nzm = np.abs(e) > 1e-6; W = np.where((np.outer(e, e) > 0) & nzm[:, None] & nzm[None, :], 1.0 / (np.abs(e)[:, None] + np.abs(e)[None, :] + 1e-300), 0.0)
    Dt = []
    for nm, M in CH:
        for t in range(T):
            F = np.kron(np.diag((tix == t).astype(float)), M); Dt.append(V.conj().T @ F @ V.conj())
    chi = np.zeros((2 * T, 2 * T))
    for i in range(2 * T):
        WDi = W * Dt[i]
        for j in range(i, 2 * T):
            v = 0.5 * np.real(np.sum(WDi * Dt[j].conj())); chi[i, j] = v; chi[j, i] = v
    print('   перекрёстный член 10 × 15: max %.1e (диагональ до %.2f) — тождество §242' % (np.abs(chi[:T, T:]).max(), np.abs(chi).max()), flush=True)
    for ci, (nm, M) in enumerate(CH):
        cc = chi[ci * T:(ci + 1) * T, ci * T:(ci + 1) * T]
        print('   канал %s: выигрыш на метку χ_tt/n_t по типам (оболочка, тип): %s' % (nm, '; '.join('%.3f %d%d%d%d: %.3f' % (TY[t][0], *TY[t][1], cc[t, t] / cnt[t]) for t in range(T))), flush=True)
        A = np.diag(1 / cnt) @ cc; ev, EV = la.eig(A); i = np.argmax(ev.real); a = EV[:, i].real; a = a / a[np.argmax(np.abs(a))]
        f = a[tix]; B = Z.T.conj() @ np.kron(np.diag(f), M) @ Z.conj(); l_, q_ = sorts(B)
        rimw = (a[[TY.index(x) for x in TY if abs(x[0] - yy.max()) < 1e-6]] ** 2 * cnt[[TY.index(x) for x in TY if abs(x[0] - yy.max()) < 1e-6]]).sum() / (a ** 2 * cnt).sum()
        print('     режим на пороге: собств. %.4f; доля режима на ободе %.2f; на своём семействе: лептон %.3e, кварк %.3e, лептон/кварк %.3f' % (ev[i].real, rimw, l_, q_, l_ / q_), flush=True)
print('свои моря подкристаллов: готово   %.0f с' % (time.time() - T0))
