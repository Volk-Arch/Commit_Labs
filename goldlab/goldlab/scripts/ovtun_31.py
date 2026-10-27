"""К7т: насколько нули «вязнут» в стене и сидят ли левые и правые половинки на одном слое (журнал `track31-doc` §155). Нули перекрытия (§151) разбиты по киральности
Γ₇ = ±1 («левые» / «правые»); профиль по слоям окна q = Q/r² и по локальной массе Вильсона W(метка) (стена — где W = M, §154). Затухание в стену: плотность нулей на метку против
расстояния (в тонких координатах y) до ближайшей метки стены (|W − M| < δ) — отдельно в сторону W < M (внутрь окна) и W > M (к краю); наклон log-плотности даёт длину затухания ξ.
Если L и R сидят на разных слоях, масса между ними — туннельная, ∝ exp(−d/ξ): экспоненциальная иерархия без подбора."""
import os, sys, math, time, numpy as np, scipy.linalg as la
from scipy.spatial import cKDTree
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Qn = (cp[I] ** 2).sum(1) / r ** 2
Hc = H0.tocsr(); g7d = G7[:d, :d].toarray()
Wl = np.array([np.real(np.trace(g7d @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)])
edges = np.array([0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); dl = float(os.environ.get('DL', '0.5'))
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0:12.0,0.2:11.466').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); P = {}
    for kk, (h0, g7, _) in blk.items():
        Hs = h0 - Mo * g7 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, U = la.eigh(Hs); Dv = np.eye(len(e)) + g7 @ ((U * np.sign(e)) @ U.conj().T)
        _, sv, Wh = la.svd(Dv); Z = Wh[sv < 1e-9].conj().T
        if Z.shape[1] == 0: continue
        c7, R = la.eigh(Z.conj().T @ g7 @ Z); Z = Z @ R; j = spec_j(kk)
        for i in range(Z.shape[1]):
            key = (j, 'L' if c7[i] > 0 else 'R'); v = Bs[kk] @ Z[:, i]
            P[key] = P.get(key, np.zeros(n)) + (np.abs(v) ** 2).reshape(n, d).sum(1)
    wall = np.abs(Wl - Mo) < dl; tree = cKDTree(Y[wall]); dist, _ = tree.query(Y); side = np.sign(Wl - Mo)
    print('ρ = %.2f, M = %.3f: меток стены (|W − M| < %.1f) %d; по слоям q: %s' % (rho, Mo, dl, wall.sum(), ' '.join('%.2f' % (((Qn >= a) & (Qn < b) & wall).sum() / wall.sum()) for a, b in zip(edges[:-1], edges[1:]))), flush=True)
    for key in sorted(P, key=lambda k: (k[0], k[1])):
        p = P[key] / P[key].sum(); h = [p[(Qn >= a) & (Qn < b)].sum() for a, b in zip(edges[:-1], edges[1:])]
        # затухание: средняя плотность на метку в бинах расстояния, по сторонам
        xi = {}
        for sgn, nm in ((-1, 'внутрь (W<M)'), (1, 'к краю (W>M)')):
            sel = (side == sgn) & ~wall; bins = np.quantile(dist[sel], np.linspace(0, 1, 7)); xs, ys = [], []
            for a, b in zip(bins[:-1], bins[1:]):
                s_ = sel & (dist >= a) & (dist <= b)
                if s_.sum() > 5 and p[s_].mean() > 0: xs.append(dist[s_].mean()); ys.append(np.log(p[s_].mean()))
            xi[nm] = -1 / np.polyfit(xs, ys, 1)[0] if len(xs) >= 3 else float('nan')
        print('  %s %s: доли по q %s; на стене %.2f; длина затухания ξ: %s' % ('вид %d' % key[0] if key[0] >= 0 else 'прочие', key[1],
              ' '.join('%.2f' % x for x in h), p[wall].sum(), ', '.join('%s %.2f' % (k, v) for k, v in xi.items())), flush=True)
        if key[1] == 'L':                                                            # «вязкость»: плотность на метку по классам локальной массы W (относительно равномерной 1/n)
            Wr = np.round(Wl, 1); cls = [x for x in np.unique(Wr) if (Wr == x).sum() >= 20]
            print('      плотность на метку / равномерная по классам W: %s' % '  '.join('W=%.1f(%d): %.2f' % (x, (Wr == x).sum(), p[Wr == x].mean() * n) for x in sorted(cls)[:14]), flush=True)
print('К7т-итог. готово   %.0f с' % (time.time() - T0))
