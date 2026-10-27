"""К7ю-окна: при каком M у перекрытия безмассовы ровно три поколения (журнал `track31-doc` §153). Нули перекрытия = Σ|индекс сектора| (§151); индекс сектора меняется на ±1
в каждой нуль-точке H(M) этого сектора (знак ветви — dλ/dM). Нуль-точки — вещественные собственные числа Γ₇(H₀ − Σε_j P_j) по секторам (приём пучка). Печать по ρ («2 + 1»):
окна M, в которых безмассовы виды тройки (по плоскостям) и «прочие» семьи (секторы без своей плоскости), — ищем окно «тройка без лишних»."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else (-1 if not s_ else 9)
lo, hi = float(os.environ.get('LO', '10.5')), float(os.environ.get('HI', '13.0'))
for rho in [float(x) for x in os.environ.get('RHOS', '0,0.05,0.1,0.2').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6) + float(os.environ.get('DEL', '0')) * np.array([1, -1, 0]) / math.sqrt(2); ev_all = []                # DEL — ломка S₂ пары (§177)
    for kk, (h0, g7, _) in blk.items():
        Hs = h0 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        # индекс сектора при M = lo (прямо) и нуль-точки на (lo, hi) со знаками
        e0 = la.eigvalsh(Hs - lo * g7); i0 = 0.5 * ((e0 < 0).sum() - (e0 > 0).sum()) + 0.5 * np.real(np.trace(g7))
        ev, V = la.eig(g7 @ Hs); re_ = sorted([i for i in range(len(ev)) if abs(ev[i].imag) < 1e-6 * max(1, abs(ev[i].real)) and lo < ev[i].real < hi], key=lambda i: ev[i].real)
        grp = []
        for i in re_:
            if grp and ev[i].real - ev[grp[-1][-1]].real < 1e-5: grp[-1].append(i)
            else: grp.append([i])
        pts = []
        for g in grp:
            N, _ = la.qr(V[:, g], mode='economic'); sl = np.linalg.eigvalsh(-(N.conj().T @ g7 @ N))
            pts.append((float(np.mean(ev[g].real)), int(np.sign(sl).sum())))
        ev_all.append((kk, int(round(i0)), pts))
    grid = np.unique(np.concatenate([[lo, hi], [p[0] for _, _, ps in ev_all for p in ps]]))
    mids = 0.5 * (grid[:-1] + grid[1:]); rows = []
    for m in mids:
        cnt = {0: 0, 1: 0, 2: 0, -1: 0, 9: 0}
        for kk, i0, ps in ev_all:
            ind = i0 - sum(sg for (mp, sg) in ps if mp < m)
            cnt[spec_j(kk)] += abs(int(ind))
        rows.append((m, cnt))
    # склеить соседние одинаковые
    out = []
    for i, (m, c) in enumerate(rows):
        key = (c[0], c[1], c[2], c[-1] + c[9])
        if out and out[-1][2] == key: out[-1][1] = grid[i + 1]
        else: out.append([grid[i], grid[i + 1], key])
    print('ρ = %.2f: окна M (нули видов 0/1/2 и прочих):' % rho, flush=True)
    for a, b, k in out:
        if b - a > 1e-3 and any(k): print('   %.4f … %.4f: %d/%d/%d + %d%s' % (a, b, *k, '   ← ровно тройка' if k[0] and k[1] and k[2] and not k[3] else ''), flush=True)
print('К7ю-окна-итог. готово   %.0f с' % (time.time() - T0))
