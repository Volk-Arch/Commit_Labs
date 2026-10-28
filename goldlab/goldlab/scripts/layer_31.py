"""C0, пункт 1 (журнал `track31-doc` §227): живёт ли частица, которая останавливается только на глубоких событиях слоя k, в тонком мире этого слоя? Тождество под-кристалла (dirac §61):
между остановками частица видит только D-блок свободного распространителя всего мира, K_DD = Φ_DD(I − bΦ_DD)⁻¹. В 1+1 Φ_DD — свет самого под-кристалла (свет = счёт). В 10D это
надо проверить: D-блок функции Грина полного тонкого оператора порядка (§192) при E → 0 — это дополнение Шура H_эфф = z − [((z − H)⁻¹)_DD]⁻¹, z = iη — против собственного оператора
слоя H_k (нити только из меток слоя, §226). Совпадают низкие уровни и нули — частица на слое видит семейство слоя. Не совпадают — видит проекцию единственного семейства всего мира.
Счёт по 64 секторам поворотов (слой — объединение оболочек, столбцы секторов живут на орбитах). Печать: нули и нижние уровни H_эфф и H_k; перекрытие нижних 8 мод с нулями H_k."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
src = open(os.path.join(_D, 'b7p_31.py'), encoding='utf-8').read(); src = src[:src.index("E0, _ = E_of")]
g = {'__file__': os.path.join(_D, 'b7p_31.py'), '__name__': 'b7p'}; exec(compile(src, 'b7p_31.py', 'exec'), g)
Bs, hb, G, d, n, I, c, cp, r = g['Bs'], g['hb'], g['G'], g['d'], g['n'], g['I'], g['c'], g['cp'], g['r']
TAU = (1 + 5 ** 0.5) / 2; y2 = (cp[I] ** 2).sum(1); keys = list(Bs); ETA = float(os.environ.get('ETA', '1e-7'))
lab = {}
for k_, B in Bs.items():
    Bc = B.tocsc(); lab[k_] = np.array([Bc.indices[Bc.indptr[q]] // d for q in range(B.shape[1])])
def H_layer(keep):
    key = {tuple(v): i for i, v in enumerate(I) if keep[i]}; Ds = []
    for a in range(6):
        rows, cols, vals = [], [], []; seen = set()
        for i, v in enumerate(I):
            if not keep[i] or i in seen: continue
            ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for z, q in enumerate(ch):
                    if x != z: rows.append(p); cols.append(q); vals.append((-1) ** (x - z) / (x - z))
        Ds.append(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))
    H = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); return (H + H.conj().T) / 2
for kk in [int(x) for x in os.environ.get('KS', '1,2').split(',')]:
    keep = y2 < r * r * TAU ** (-2 * kk) - 1e-12; Hk = H_layer(keep)
    ev_eff = []; ev_k = []; ov = []
    for k_ in keys:
        cD = keep[lab[k_]]
        if not cD.any(): continue
        h = hb[k_]; z = 1j * ETA; m = h.shape[0]
        Gz = la.solve(z * np.eye(m) - h, np.eye(m)[:, cD]); GDD = Gz[cD]
        He = z * np.eye(cD.sum()) - la.inv(GDD); He = (He + He.conj().T) / 2
        BD = Bs[k_][:, np.where(cD)[0]]; hk = (BD.conj().T @ (Hk @ BD)).toarray(); hk = (hk + hk.conj().T) / 2
        e1, U1 = la.eigh(He); e2, U2 = la.eigh(hk)
        ev_eff += list(e1); ev_k += list(e2)
        z2 = np.abs(e2) < 1e-8
        if z2.any():
            o1 = np.argsort(np.abs(e1))[:z2.sum()]; ov.append(la.svdvals(U2[:, z2].conj().T @ U1[:, o1]))
    ae = np.sort(np.abs(ev_eff)); ak = np.sort(np.abs(ev_k)); ovs = np.concatenate(ov) if ov else np.array([])
    print('слой k = %d (меток %d): собственный оператор слоя — нулей %d, следующие %s | частица с остановками (Шур полного мира) — нижние %s; перекрытие нижних мод с нулями слоя: %s   %.0f с'
          % (kk, keep.sum(), int((ak < 1e-8).sum()), ' '.join('%.3f' % x for x in ak[ak > 1e-8][:4]), ' '.join('%.3f' % x for x in ae[:12]),
             ' '.join('%.3f' % x for x in np.sort(ovs)[::-1]), time.time() - T0), flush=True)
print('слои: готово   %.0f с' % (time.time() - T0))
