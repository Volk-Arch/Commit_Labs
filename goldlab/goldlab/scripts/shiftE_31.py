"""Тянет ли море окно зацепления в сторону (журнал `track31-doc` §259)? Мысль пользователя: окно зацепления «хочет» сдвинуться вместе с тем, что склеивает, а частицы сопротивляются.
Цепочка 1 + 6 (семейства событий, как `stitch_31`), Намбу: спаривание с профилем окна, сдвинутого в толстой тени на δ: f_i(y) = [ (x′_i − δ)² + y′² < R² ] (правило Джонстона, слой 0),
амплитуда a; энергия моря E(δ) = −¼Σ|E_БдГ| относительно δ = 0. Каналы 10 (U) и 15 (U·J). Если минимум при δ ≠ 0 — море само сдвигает окно (есть «тяга»); цена сдвига — кручение (§224)."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
os.environ['NLEV'] = '1'; os.environ.setdefault('XMAX', '300')
src = open(os.path.join(_D, 'transport_31.py'), encoding='utf-8').read(); src = src[:src.index("e, V = la.eigh(H, subset_by_value")]
g = {'__file__': os.path.join(_D, 'transport_31.py'), '__name__': 'tr'}; exec(compile(src, 'transport_31.py', 'exec'), g)
H, WS, wid, L, off, xps, NW, R0, R2, G, d, y2 = (g[k] for k in ('H', 'WS', 'wid', 'L', 'off', 'xps', 'NW', 'R0', 'R2', 'G', 'd', 'y2'))
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G): return M
U = Umat(1); J = sum(1j * G[2 * j] @ G[2 * j + 1] / 2 for j in range(3)); N = H.shape[0]; A_ = float(os.environ.get('A', '0.1'))
def E_of(M, dl):
    D = np.zeros((N, N), complex)
    for i in range(L):
        f = ((xps[i] - dl) ** 2 + y2 < R2).astype(float); P = WS[wid[i]][1]
        X = np.einsum('ab,lbn->lan', M, P.conj()) * f[:, None, None]; D[off[i]:off[i + 1], off[i]:off[i + 1]] = A_ * (P.reshape(-1, 8).conj().T @ X.reshape(-1, 8))
    Hb = np.block([[H, D], [D.conj().T, -H.conj()]]); return -0.25 * np.abs(la.eigvalsh((Hb + Hb.conj().T) / 2)).sum()
E00 = -0.25 * np.abs(la.eigvalsh(np.block([[H, 0 * H], [0 * H, -H.conj()]]))).sum()
for nm, M in (('10', U / np.sqrt(8)), ('15', U @ J / np.sqrt(6))):
    row = []
    for fr in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        row.append((fr, E_of(M, fr * R0) - E00)); print('   канал %s, δ = %.2f R: выигрыш моря %.5f   %.0f с' % (nm, fr, row[-1][1], time.time() - T0), flush=True)
    best = min(row, key=lambda q: q[1]); print('канал %s: минимум при δ = %.2f R (выигрыш %.5f против %.5f при δ = 0)' % (nm, best[0], best[1], row[0][1]), flush=True)
print('тяга окна: готово   %.0f с' % (time.time() - T0))
