"""Лестница поколений в 4 + 6 без цепочки (журнал `track31-doc` §257): оценка массы бегущей ветви через блоки семейств, проверенная на 1 + 6 и 2 + 6.
Ветвь при k → 0 почти равномерно проходит события; на событии с миром w и тенью x′ остановки слоя k дают блок спаривания на семействе
  B(w, t) = Φ_wᴴ (f_t ⊗ U) Φ_w*,  t = r_k² − |x′|²,  f_t(y) = [y′² < t] (правило Джонстона) или (t − y′²)₊ (вес по глубине).
Оценка: m_k ∝ ∫ (тень x′ равномерно в D-шаре) ‖B(w(x′), t(x′))‖ — средняя «сила остановок» по событиям. Сверка с ветвью (§254–256): D = 1 и 2; затем D = 3 и 4.
Затем — сорта: тот же интеграл для конденсата из двух частей a·(10) + x·b·(15) с профилями режимов на пороге (§242): лептон и кварк отдельно, по поколениям."""
import os, sys, numpy as np, scipy.linalg as la, itertools
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0; W = os.path.join(_D, '..', '..', 'work')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); n = len(I); y2 = (cp[I] ** 2).sum(1)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): return M
U = Umat(1); J = sum(1j * G[2 * j] @ G[2 * j + 1] / 2 for j in range(3))
sh = sorted(set(np.round(y2, 9))); NW = len(sh); shell = np.array([sh.index(v) for v in np.round(y2, 9)])
P = [np.load(os.path.join(W, 'transport_w%02d_N1.npz' % w))['P'] for w in range(NW)]
def blocks(M, prof=None):                                                                 # B[w][s] = Φ_wᴴ (1_shell s · prof ⊗ M) Φ_w*
    out = np.zeros((NW, NW, 8, 8), complex)
    for w in range(NW):
        X = np.einsum('ab,lbn->lan', M, P[w].conj())
        if prof is not None: X = X * prof[:, None, None]
        for s in range(w + 1):
            idx = shell == s; out[w, s] = P[w][idx].reshape(-1, 8).conj().T @ X[idx].reshape(-1, 8)
    return out
BU = blocks(U)
def world_of(rb2): return max([i for i in range(NW) if sh[i] < rb2], default=-1)
def ladder(D, mode, Bs=BU, sortfn=None, K=4, nr=4000):
    rr = (np.arange(nr) + 0.5) / nr * R0; wgt = rr ** (D - 1) if D > 0 else np.ones(nr); out = []
    for k in range(K):
        rk2 = R2 * TAU ** (-2 * k); tot = 0.0 if sortfn is None else np.zeros(2)
        for r, wt in zip(rr, wgt):
            w = world_of(R2 - r * r); t = rk2 - r * r
            if w < 0 or t <= 0: continue
            if mode == 'ind': cf = np.array([1.0 if sh[s] < t else 0.0 for s in range(NW)])
            else: cf = np.array([max(t - sh[s], 0.0) for s in range(NW)])
            Bm = np.tensordot(cf[:w + 1], Bs[w, :w + 1], 1)
            tot = tot + wt * (la.svdvals(Bm).max() if sortfn is None else sortfn(Bm))
        out.append(tot)
    out = np.array(out); return out / (out[0] if sortfn is None else 1.0)
print('оценка через блоки семейств против ветви (§254–256):')
for D, ref_ind, ref_dep in ((1, '1 : 4.4e-2 : 4.4e-4 : 2.5e-5', '1 : 1.0e-2 : 5.7e-5 : 3.1e-6'), (2, '—', '1 : 3.4e-3 : 1.5e-5 : 8.2e-7')):
    a = ladder(D, 'ind'); b = ladder(D, 'dep')
    print('   D = %d: единичный вес %s (ветвь %s); вес по глубине %s (ветвь %s)' % (D, ' : '.join('%.1e' % x for x in a), ref_ind, ' : '.join('%.1e' % x for x in b), ref_dep), flush=True)
for D in (3, 4):
    a = ladder(D, 'ind'); b = ladder(D, 'dep')
    print('   D = %d: единичный вес %s (шаги ×%s); вес по глубине %s (шаги ×%s)' % (D, ' : '.join('%.1e' % x for x in a), ', '.join('%.0f' % (a[i] / a[i + 1]) for i in range(3)),
          ' : '.join('%.1e' % x for x in b), ', '.join('%.0f' % (b[i] / b[i + 1]) for i in range(3))), flush=True)
np.save(os.path.join(W, 'ladder4_BU.npy'), BU)
print('лестница 4 + 6: готово')
# --- сорта: конденсат из двух частей с профилями режимов на пороге (§242), лептон и кварк по поколениям
av = np.abs(c[I]); lev = [0.0, 1 / TAU, 1.0, TAU]; TY = [tuple(int(x) for x in t) for t in np.load(os.path.join(W, 'bitshelf.npz'))['types']]
tix = np.array([TY.index(tuple(int((np.abs(av[l] - v) < 1e-9).sum()) for v in lev)) for l in range(n)])
g2 = np.load(os.path.join(W, 'gap2.npz')); chi, cnt = g2['chi'], g2['cnt']; T = len(cnt)
def mode(r):
    Gd = np.concatenate([np.ones(T), r * np.ones(T)]); n2 = np.concatenate([cnt, cnt]); ev, EV = la.eig(np.diag(Gd / n2) @ chi); v = EV[:, np.argmax(ev.real)].real; return v[:T], v[T:]
a10, _ = mode(-5 / 27); _, b15 = mode(1.0)
f10 = a10[tix]; f10 /= np.sqrt((f10 ** 2).mean()); f15 = b15[tix]; f15 /= np.sqrt((f15 ** 2).mean())
B10 = blocks(U / np.sqrt(8), f10); B15 = blocks(U @ J / np.sqrt(6), f15)
def srt(B):
    sv = np.sort(la.svdvals(B))
    for v in sv:
        if (np.abs(sv - v) <= 1e-6 * max(sv.max(), 1e-300) + 1e-3 * v).sum() >= 6: q = v; break
    else: q = np.median(sv)
    far = sv[np.abs(sv - q) > 1e-3 * max(q, 1e-300)]; return np.array([far.mean() if len(far) else q, q])
print('сорта (D = 4, правило Джонстона): конденсат a·(10, профиль режима калибровочного ядра) + x·e^{iφ}·(15, профиль режима гравитации); лептон/кварк по поколениям 3, 2, 1 и шаги:')
for x in (0.0, 0.3, 1.0, 3.0):
    for ph in ((0.0, 90.0) if x > 0 else (0.0,)):
        Bs = BU * 0 + B10 + x * np.exp(1j * np.radians(ph)) * B15
        res = ladder(4, 'ind', Bs=Bs, sortfn=srt, K=3)
        lep = np.array([r[0] for r in res]); qu = np.array([r[1] for r in res])
        print('   x = %.1f, φ = %3.0f°: лептон/кварк %s; шаги лептона ×%.0f, ×%.0f; кварка ×%.0f, ×%.0f' % (x, ph, ' '.join('%.2f' % (l / q) for l, q in zip(lep, qu)),
              lep[0] / lep[1], lep[1] / lep[2], qu[0] / qu[1], qu[1] / qu[2]), flush=True)
print('сорта: готово')
