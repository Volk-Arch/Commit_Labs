"""К7т3-окна: куда сдвигает окна безмассовости наклон (журнал `track31-doc` §161; проверка, предложенная другой ИИ). Наклон t·(cos φ·y_{2j} + sin φ·y_{2j+1})·Γ₇ сливает
секторы k_j ↔ k_j ± 2 (группы по 4). В каждой группе — нуль-точки H(M) = H₀ − M·Γ₇ − ε·P − t·F как вещественные собственные числа Γ₇(H₀ − ε·P − t·F) (пучок), со знаками ветвей;
индекс группы при M = LO — прямо. Число нулей перекрытия = Σ|индекс группы| — окна M, где безмассовы виды тройки (по группам). Если при t ≠ 0 окна живы, но сдвинуты (M_j(t) = M_j(0) + c_j t²),
«массы» §161 — выход из окна, а не юкава. Только группы со всеми нечётными k (нули живут только там)."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, gc
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
rho = float(os.environ.get('RHO', '0.2')); eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); j = int(os.environ.get('PL', '0')); phi = math.radians(float(os.environ.get('PHI', '45')))
LO, HI = float(os.environ.get('LO', '11.0')), float(os.environ.get('HI', '12.2'))
H1 = {kk: blk[kk][0] - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])) for kk in blk}; G7b = {kk: blk[kk][1] for kk in blk}
del blkP, blk; gc.collect()
F = (sp.kron(sp.diags(math.cos(phi) * Y[:, 2*j] + math.sin(phi) * Y[:, 2*j+1]), sp.identity(d)) @ G7).tocsr()
groups = {}
for kk in H1:
    if all(x % 2 == 1 for x in kk): groups.setdefault(tuple(kk[q] % 2 if q == j else kk[q] for q in range(3)), []).append(kk)
def spc(rep):
    o = [q for q in range(3) if q != j and rep[q] in (3, 5)]
    return o[0] if len(o) == 1 else (j if not o else 9)
for t in [float(x) for x in os.environ.get('TS', '0,0.1,0.2').split(',')]:
    allg = []
    for rep, mem in groups.items():
        dims = [Bs[kk].shape[1] for kk in mem]; off = np.concatenate([[0], np.cumsum(dims)]); N = off[-1]
        Hm = np.zeros((N, N), complex); Gm = np.zeros((N, N), complex)
        for a, ka in enumerate(mem):
            Hm[off[a]:off[a+1], off[a]:off[a+1]] = H1[ka]; Gm[off[a]:off[a+1], off[a]:off[a+1]] = G7b[ka]
            for b, kb in enumerate(mem):
                if t and (kb[j] - ka[j]) % 8 in (2, 6): Hm[off[a]:off[a+1], off[b]:off[b+1]] -= t * (Bs[ka].conj().T @ (F @ Bs[kb])).toarray()
        Hm = (Hm + Hm.conj().T) / 2
        e0 = la.eigvalsh(Hm - LO * Gm); i0 = int(round(0.5 * ((e0 < 0).sum() - (e0 > 0).sum()) + 0.5 * np.real(np.trace(Gm))))
        ev, V = la.eig(Gm @ Hm); re_ = sorted([i for i in range(N) if abs(ev[i].imag) < 1e-6 * max(1, abs(ev[i].real)) and LO < ev[i].real < HI], key=lambda i: ev[i].real)
        grp = []
        for i in re_:
            if grp and ev[i].real - ev[grp[-1][-1]].real < 1e-5: grp[-1].append(i)
            else: grp.append([i])
        pts = []
        for g in grp:
            Nq, _ = la.qr(V[:, g], mode='economic'); sl = np.linalg.eigvalsh(-(Nq.conj().T @ Gm @ Nq)); pts.append((float(np.mean(ev[g].real)), int(np.sign(sl).sum())))
        allg.append((spc(rep), i0, pts)); del Hm, Gm, V; gc.collect()
    grid = np.unique(np.concatenate([[LO, HI], [p[0] for _, _, ps in allg for p in ps]])); out = []
    for a, b in zip(grid[:-1], grid[1:]):
        m = 0.5 * (a + b); cnt = {0: 0, 1: 0, 2: 0, 9: 0}
        for s_, i0, ps in allg: cnt[s_] += abs(i0 - sum(sg for mp, sg in ps if mp < m))
        key = (cnt[0], cnt[1], cnt[2], cnt[9])
        if out and out[-1][2] == key: out[-1][1] = b
        else: out.append([a, b, key])
    print('наклон в плоскости %d, φ = %.0f°, t = %.2f: окна M (нули видов 0/1/2 + прочие):' % (j, math.degrees(phi), t), flush=True)
    for a, b, k in out:
        if b - a > 2e-4 and any(k): print('   %.4f … %.4f: %d/%d/%d + %d%s' % (a, b, *k, '   ← ровно тройка' if k[0] and k[1] and k[2] and not k[3] else ''), flush=True)
    print('   %.0f с' % (time.time() - T0), flush=True)
print('К7т3-окна-итог. готово')
