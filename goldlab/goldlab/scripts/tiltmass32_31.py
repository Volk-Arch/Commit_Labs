"""П2 без запрета крамерса (журнал `track31-doc` §221): модель 3 + 2 — три толстые оси (золотой кристалл Z[τ]³, тень R³) и две тонкие (K = 2, 37 меток); у оператора нет T с [T, H] = 0
(`tiltsym_31`), масса от геометрии не запрещена. События (x, ℓ): |x′ − δφ_ℓ n|² + |y′_ℓ|² < R². Оператор порядка: синк по толстым нитям (метка и две другие толстые координаты фиксированы)
и по тонким (в толстой точке). В каждой точке у тонкого оператора нули с тонкой киральностью g = iΓ₄Γ₅ = ±1 (толстые Γ с g коммутируют ⇒ в первом порядке смешивания нет).
Эффективный оператор на нулях — точное дополнение Шура при z = iη: H_эфф(z) = z − [P†(z − H)⁻¹P]⁻¹. Масса — блок g = + ↔ g = −: r = ‖H₊₋‖/‖H₊₊‖ (инвариант поворотов внутри блоков).
Сравнение: δ = 0 (тонкий набор и так меняется от точки к точке) против перекоса (радиальный профиль) и контроля (постоянный)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.core import numbers
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2
R = r_of_rho(0.24); L = float(os.environ.get('L', '4.5')); ETA = float(os.environ.get('ETA', '1e-3'))
_, c, cp, I, _ = thin_set_r(R, k=2, rax=R); y2 = (cp[I] ** 2).sum(1); nl = len(I)
G, _ = gammas(5); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]; gch = 1j * G[3] @ G[4]
def sinc_add(idx, rows, cols, vals):
    for a_, p in enumerate(idx):
        for b_, q in enumerate(idx):
            if a_ != b_: rows.append(p); cols.append(q); vals.append((-1) ** (a_ - b_) / (a_ - b_))
def world(x0, phi, delta):
    ax = [numbers(x0[i], x0[i] + L, -R - 1.0, R + 1.0) for i in range(3)]
    V = [ax[i][0] for i in range(3)]; Vp = [ax[i][1] for i in range(3)]
    J = np.indices([len(v) for v in V]).reshape(3, -1).T
    xp = np.stack([Vp[i][J[:, i]] for i in range(3)], 1)
    shift = delta * phi                                                                      # сдвиг центра окна метки вдоль n = (1, 0, 0) тени
    d2 = ((xp[:, None, :] - np.stack([shift, 0 * shift, 0 * shift], 1)[None]) ** 2).sum(2) + y2[None, :]
    pres = d2 < R * R; keep = pres.any(1); J = J[keep]; pres = pres[keep]
    N = int(pres.sum()); num = -np.ones(pres.shape, int); num[pres] = np.arange(N)
    Ds = [([], [], []) for _ in range(5)]
    for i in range(3):                                                                       # толстые нити
        o1, o2 = [k for k in range(3) if k != i]; grp = {}
        for p in range(len(J)): grp.setdefault((J[p, o1], J[p, o2]), []).append(p)
        for key, pts in grp.items():
            pts = sorted(pts, key=lambda p: V[i][J[p, i]])
            for l in range(nl):
                idx = [num[p, l] for p in pts if pres[p, l]]
                if len(idx) > 1: sinc_add(idx, *Ds[i])
    for p in range(len(J)):                                                                  # тонкие нити
        ls = np.where(pres[p])[0]
        for a in range(2):
            other = I[ls, 1 - a]
            for v in np.unique(other):
                g_ = ls[other == v]; g_ = g_[np.argsort(c[I[g_, a]])]; sinc_add([num[p, l] for l in g_], *Ds[3 + a])
    Ms = [sp.csr_matrix((D[2], (D[0], D[1])), shape=(N, N)) for D in Ds]
    H = sum(sp.kron(1j * Ms[k], sp.csr_matrix(G[k])) for k in range(5)).tocsc(); H = (H + H.conj().T) / 2
    Ht = sum(sp.kron(1j * Ms[k], sp.csr_matrix(G[k])) for k in (3, 4)).tocsr(); Ht = (Ht + Ht.conj().T) / 2
    return H, Ht, pres, num, N, len(J)
def measure(x0, phi, delta):
    H, Ht, pres, num, N, npts = world(x0, phi, delta); cols = []; chi = []
    for p in range(npts):
        st = np.concatenate([[d * k + t for t in range(d)] for k in num[p, pres[p]]])
        e, U = la.eigh(Ht[st][:, st].toarray()); z = np.abs(e) < 1e-8; Z = U[:, z]
        S = Z.conj().T @ np.kron(np.eye(len(st) // d), gch) @ Z; cs, W = la.eigh((S + S.conj().T) / 2); Z = Z @ W
        for q in range(Z.shape[1]):
            v = np.zeros(d * N, complex); v[st] = Z[:, q]; cols.append(v); chi.append(int(np.round(cs[q])))
    P = np.array(cols).T; chi = np.array(chi); zI = 1j * ETA
    lu = sla.splu((zI * sp.identity(d * N, format='csc') - H).tocsc())
    GP = lu.solve(P); M = P.conj().T @ GP; He = zI * np.eye(len(chi)) - la.inv(M)
    He = (He + He.conj().T) / 2; pl = chi > 0; mi = chi < 0
    return np.linalg.norm(He[np.ix_(pl, mi)]) / np.linalg.norm(He[np.ix_(pl, pl)]), npts, N, pl.sum(), mi.sum()
NENS = int(os.environ.get('NENS', '3')); rng = np.random.default_rng(7); X0s = rng.uniform(0, 300, (NENS, 3))
rad = y2 - y2.mean(); rad /= np.sqrt((rad ** 2).mean())
print('3 + 2: R = %.4f, меток %d, спинор %d, куб %g, η = %g' % (R, nl, d, L, ETA), flush=True)
for nm, phi, dl in [('δ = 0', np.zeros(nl), 0.0), ('постоянный 0.2', np.ones(nl), 0.2), ('радиальный 0.2', rad, 0.2), ('радиальный 0.4', rad, 0.4)]:
    rs = [measure(x0, phi, dl) for x0 in X0s]
    print('%-16s точек %s, событий %s, нулей + / − %d / %d: смешивание r = ‖H₊₋‖/‖H₊₊‖ = %s (среднее %.4f)   %.0f с'
          % (nm, [r_[1] for r_ in rs], [r_[2] for r_ in rs], rs[0][3], rs[0][4], ' '.join('%.4f' % r_[0] for r_ in rs), np.mean([r_[0] for r_ in rs]), time.time() - T0), flush=True)
print('3 + 2: готово   %.0f с' % (time.time() - T0))
