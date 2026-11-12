import sys, math, numpy as np, scipy.linalg as la
sys.path.insert(0,'/home/claude/goldlab/goldlab/scripts')
from k10_31 import thin_set
from k10b_31 import edges
from worldgen31 import gammas
def dense_dirac(c, I, w, k, wilson):
    G, _ = gammas(k); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]; n = len(I)
    gk = np.eye(d, dtype=complex)
    for g in G: gk = gk @ g
    gk = gk / np.sqrt((gk @ gk)[0, 0])
    if np.abs(gk - gk.conj().T).max() > 1e-9: gk = 1j * gk
    E = edges(c, I); sq = np.sqrt(w); H = np.zeros((n * d, n * d), complex)
    for i, j, ax, h in E:
        kap = 0.5 * (w[i] + w[j]) / h / (sq[i] * sq[j]); blk = 1j * kap * G[ax] * 0.5
        H[i*d:(i+1)*d, j*d:(j+1)*d] += blk; H[j*d:(j+1)*d, i*d:(i+1)*d] -= blk
        if wilson:
            kap2 = wilson * 0.5 * (w[i] + w[j]) / h ** 2                                   # −Δ в L²(W): диагональ κ/w_i, вне диагонали −κ/√(w_i w_j) ⇒ √w·const — точный ноль
            H[i*d:(i+1)*d, i*d:(i+1)*d] += kap2 / w[i] * gk; H[j*d:(j+1)*d, j*d:(j+1)*d] += kap2 / w[j] * gk
            H[i*d:(i+1)*d, j*d:(j+1)*d] -= kap2 / (sq[i] * sq[j]) * gk; H[j*d:(j+1)*d, i*d:(i+1)*d] -= kap2 / (sq[i] * sq[j]) * gk
    H = 0.5 * (H + H.conj().T); return H, np.kron(np.eye(n), gk), d
if __name__ == '__main__':
  for k in (2, 4):
      # тонкий сектор с k тонкими осями: то же окно (шар тени по всем 4 + k), ρ подобран так, чтобы r = 1.765 (как у золотого алфавита при k = 6)
      from b3_31 import numbers
      r = 1.765; c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
      I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; w = (r * r - Q[ok]) ** 2; w = w / w.sum()
      for wil in (0.0, 1.0):
          H, Gk, d = dense_dirac(c, I, w, k, wil); ev, V = la.eigh(H); o = np.argsort(np.abs(ev)); ev, V = ev[o], V[:, o]
          z = np.abs(ev) < 1e-8; nz = int(z.sum()); chz = np.linalg.eigvalsh(V[:, z].conj().T @ Gk @ V[:, z]) if nz else np.array([])
          small = np.abs(ev[:16]); ch = np.real(np.einsum('ik,ij,jk->k', V[:, :16].conj(), Gk, V[:, :16]))
          print('k = %d тонких, меток %d, %s: нулевых %d (n+ %d, n- %d); |λ| у нуля %s; <Γ> у первых %s' % (k, len(I), 'Вильсон' if wil else 'наивный', nz, int((chz > .5).sum()), int((chz < -.5).sum()),
                ' '.join('%.2e' % x for x in small[:10]), ' '.join('%+.2f' % x for x in ch[:10])), flush=True)
