"""Семейства всех 18 тонких миров событий (§235) и их взаимные перекрытия: сколько РАЗЛИЧНЫХ тонких состояний семейства несёт окно (к C0: «три слоя + точка», §226–229).
Мир i — метки с |y′|² < порога между соседними оболочками (18 миров: 1, 13, 73, 85, 245, 365, 605, … , 5917 меток). На каждом — оператор §192 (нити по осям в метках мира, счётная
координата, синк-производная; H = Σ_a Γ_a ⊗ iD_a), нули по 64 секторам поворотов (базис — как в `order16_31`), вложенные в полное пространство 5917 × 8.
Выход: матрица перекрытий (сингулярные числа Z_i† Z_j — все 8 одинаковы по симметрии, печатаем первое и разброс), доли толстых событий по мирам, Γ₇ нулей, группы миров с
перекрытием > 0.9 (одно состояние) — то есть честное число различимых семейств, без выбора слоёв r_k = R·τ^{−k} заранее.
Запуск из goldlab: PYTHONUTF8=1 python checks/worlds_overlap31.py   [SAVE=1 — сохранить нули миров в work/worlds_zeros.npz]"""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts')); sys.path.insert(0, _S)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2
R0 = r_of_rho(0.24); R2 = R0 * R0
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); Y = c[I]; y2 = (cp[I] ** 2).sum(1); n = len(I)
G6, _ = gammas(6); G6 = [np.array(g, complex) for g in G6]; d = 8
g7 = np.eye(d, dtype=complex)
for g in G6: g7 = g7 @ g
g7 = g7 * (1j ** 3); g7 = g7 / np.sqrt(np.abs((g7 @ g7)[0, 0]))
sh = sorted(set(np.round(y2, 9))); edges = sh + [R2]
def rotY(Yv, j): Z = Yv.copy(); Z[:, 2*j], Z[:, 2*j+1] = -Yv[:, 2*j+1], Yv[:, 2*j]; return Z
keyY = {tuple(np.round(v, 9)): i for i, v in enumerate(Y)}; rl = [np.array([keyY[tuple(np.round(v, 9))] for v in rotY(Y, j)]) for j in range(3)]
def thin_H(ls):
    """H = Σ_a Γ_a ⊗ iD_a на метках ls (индексы в полном наборе): нити по осям, счётная координата, синк. Возвращает разреженную (m·d × m·d)."""
    m = len(ls); pos = {int(l): i for i, l in enumerate(ls)}; key = {tuple(I[l]): int(l) for l in ls}; rows, cols, vals = [], [], []
    for a in range(6):
        seen = set()
        for l in ls:
            l = int(l)
            if l in seen: continue
            v = I[l]; ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for z, q in enumerate(ch):
                    if x == z: continue
                    w = 1j * (-1) ** (x - z) / (x - z)                                    # iD ⊗ Γ_a
                    blk = w * G6[a]; nz = np.nonzero(np.abs(blk) > 1e-14)
                    rows.append(pos[p] * d + nz[0]); cols.append(pos[q] * d + nz[1]); vals.append(blk[nz])
    if not vals: return sp.csr_matrix((m * d, m * d), dtype=complex)                   # точка: нитей нет, H = 0, все 8 состояний — нули
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m * d, m * d))
    return ((H + H.conj().T) / 2).tocsr()
def sectors(ls, H):
    """базис 64 секторов поворотов на 90° (метки мира × спинор), как в order16_31; возвращает список (B_k разреженная)"""
    m = len(ls); pos = {int(l): i for i, l in enumerate(ls)}; maps = [np.array([pos[int(rl[j][int(l)])] for l in ls]) for j in range(3)]
    SS = []; rng = np.random.default_rng(3); x = rng.normal(size=m * d) + 1j * rng.normal(size=m * d); Hx = H @ x
    for j in range(3):
        a, b = 2*j, 2*j+1; best = None
        for sg in (1, -1):
            S = (np.eye(d) + sg * G6[a] @ G6[b]) / np.sqrt(2); P = sp.csr_matrix((np.ones(m), (maps[j], np.arange(m))), shape=(m, m)); Rm = sp.kron(P, sp.csr_matrix(S)).tocsr()
            cm = np.linalg.norm(Rm @ Hx - H @ (Rm @ x)) / max(np.linalg.norm(Hx), 1e-30)
            if best is None or cm < best[0]: best = (cm, S)
        SS.append(best[1]); assert best[0] < 1e-8, 'поворот %d не коммутирует: %.1e' % (j, best[0])
    seen = np.zeros(m, bool); rng2 = np.random.default_rng(11); cf = rng2.normal(size=3) + 1j * rng2.normal(size=3); cols = {}
    for i in range(m):
        if seen[i]: continue
        orb = {i}; fr = [i]
        while fr:
            q = fr.pop()
            for mp in maps:
                q2 = int(mp[q])
                if q2 not in orb: orb.add(q2); fr.append(q2)
        orb = sorted(orb); seen[orb] = True; po = {e: q for q, e in enumerate(orb)}; Rloc = []
        for j in range(3):
            Pm = np.zeros((len(orb), len(orb))); Pm[[po[int(maps[j][e])] for e in orb], range(len(orb))] = 1.0; Rloc.append(np.kron(Pm, SS[j]))
        A = sum(cf[j] * Rloc[j] for j in range(3)); ev, U = la.eig(A); grp = {}
        for q in range(U.shape[1]):
            u = U[:, q]; kk = tuple(int(np.round(np.angle(u.conj() @ Rloc[j] @ u / (u.conj() @ u)) / (np.pi / 4))) % 8 for j in range(3)); grp.setdefault(kk, []).append(u)
        idx = (np.array(orb)[:, None] * d + np.arange(d)[None, :]).ravel()
        for kk, us in grp.items():
            Qo, Ro = np.linalg.qr(np.array(us).T); rk = int((np.abs(np.diag(Ro)) > 1e-9).sum())
            for q in range(rk): cols.setdefault(kk, []).append((idx, Qo[:, q]))
    B = []
    for kk, lst in cols.items():
        R_ = np.concatenate([x_[0] for x_ in lst]); C_ = np.concatenate([np.full(len(x_[0]), ci) for ci, x_ in enumerate(lst)]); V_ = np.concatenate([x_[1] for x_ in lst])
        B.append(sp.csr_matrix((V_, (R_, C_)), shape=(m * d, len(lst))))
    return B
def zeros_world(ls):
    H = thin_H(ls); m = len(ls); Z = []; gap = np.inf
    if m * d <= 4000:
        e, U = la.eigh(H.toarray()); z = np.abs(e) < 1e-8; Z.append(U[:, z]); gap = np.abs(e[~z]).min() if (~z).any() else np.inf
    else:
        for Bk in sectors(ls, H):
            Hs = (Bk.conj().T @ (H @ Bk)).toarray(); Hs = (Hs + Hs.conj().T) / 2; e, U = la.eigh(Hs); z = np.abs(e) < 1e-8
            if z.any(): Z.append(np.asarray(Bk @ U[:, z]))
            if (~z).any(): gap = min(gap, np.abs(e[~z]).min())
    Zl = np.concatenate(Z, 1) if Z else np.zeros((m * d, 0)); Zf = np.zeros((n, d, Zl.shape[1]), complex); Zf[ls] = Zl.reshape(m, d, -1)
    return Zf.reshape(n * d, -1), gap
worlds = []; ZS = []
for i in range(len(sh)):
    lo, hi = edges[i], edges[i + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; u1, u2 = max(R2 - hi, 0), R2 - lo; frac = (u2 / R2) ** 2 - (u1 / R2) ** 2
    Z, gap = zeros_world(ls); ZS.append(Z); c7 = la.eigvalsh(Z.conj().T @ (g7 @ Z.reshape(n, d, -1)).reshape(n * d, -1)) if Z.shape[1] else np.array([])
    worlds.append((i, lo, hi, len(ls), Z.shape[1], gap, frac))
    print('мир %2d: r_b² ∈ (%.3f, %.3f], меток %5d, нулей %d (Γ₇: %s), щель %.3f, доля событий %.4f   %.0f с' % (i, lo, hi, len(ls), Z.shape[1], '+' * int((c7 > 0).sum()) + '-' * int((c7 < 0).sum()), gap, frac, time.time() - T0), flush=True)
N = len(worlds); OV = np.zeros((N, N)); SPR = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        s_ = la.svdvals(ZS[i].conj().T @ ZS[j]) if ZS[i].shape[1] and ZS[j].shape[1] else np.zeros(1); OV[i, j] = s_[0]; SPR[i, j] = s_[0] - s_[-1]
print('перекрытия семейств миров (первое сингулярное число Z_i† Z_j; разброс восьми ≤ %.1e):' % SPR.max(), flush=True)
print('      ' + ' '.join('%5d' % w[3] for w in worlds))
for i in range(N): print('%5d ' % worlds[i][3] + ' '.join('%5.3f' % OV[i, j] for j in range(N)), flush=True)
# группы «одно состояние» (перекрытие > 0.9 транзитивно) и перекрытия соседей
grp = list(range(N))
for i in range(N):
    for j in range(i + 1, N):
        if OV[i, j] > 0.9:
            gi, gj = grp[i], grp[j]
            for q in range(N):
                if grp[q] == gj: grp[q] = gi
groups = {}
for i in range(N): groups.setdefault(grp[i], []).append(i)
print('группы миров с перекрытием > 0.9 (одно тонкое состояние): %s' % '; '.join('[' + ' '.join('%d' % worlds[i][3] for i in g) + '] доля событий %.3f' % sum(worlds[i][6] for i in g) for g in groups.values()), flush=True)
print('перекрытие соседних миров (i, i+1): ' + ' '.join('%.3f' % OV[i, i + 1] for i in range(N - 1)), flush=True)
for name, idx in (('точка', 0), ('слой 2 (13)', 1), ('слой 1 (245)', 4), ('слой 0 (5917)', N - 1)):
    print('  %s → все миры: %s' % (name, ' '.join('%.3f' % OV[idx, j] for j in range(N))), flush=True)
if os.environ.get('SAVE'):
    W = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'); os.makedirs(W, exist_ok=True)
    np.savez(os.path.join(W, 'worlds_zeros.npz'), OV=OV, worlds=np.array(worlds), Z=np.array(ZS, dtype=object))
print('готово   %.0f с' % (time.time() - T0), flush=True)
