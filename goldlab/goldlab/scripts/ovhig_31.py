"""Ступень 3а (журнал `track31-doc` §173): Хиггс, сидящий в одной точке куба («выбор один за раз»). Дираковская юкава §172: Y_ab[φ] = Σ_ℓ φ(ℓ) z_aᵀ(ℓ) U† z_b(ℓ) (a — левые нули,
b — правые). Если φ = δ(ℓ − ℓ₀), то Y = A₀ᵀU†B₀, где A₀ — значения 12 левых нулей в точке ℓ₀ (8-спинор, но левые лежат в половине Γ₇ = +1 — 4 компоненты) ⇒ **ранг Y ≤ 4**:
массу получает не больше одного семейства «лептон + 3 кварка», остальные 8 состояний — безмассовы. Проверка: ранг; какие поколения в тяжёлой четвёрке (смешивание из геометрии точки);
бесцветна ли она (1 лептон : 3 кварка); как растут следующие массы, если Хиггс — облако радиуса σ вокруг ℓ₀ (иерархия от размера облака)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Gm = [np.array(g, complex) for g in G]; g7 = G7[:d, :d].toarray()
ns = la.null_space(np.vstack([np.kron(Gm[a].conj().T, np.eye(d)) - np.kron(np.eye(d), Gm[a]) for a in range(6)]))
U = ns[:, 0].reshape(d, d, order='F'); U = U / np.sqrt(np.abs(U @ U.conj().T)[0, 0])
Hc = H0.tocsr(); Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 1)
yp = np.stack([Y[:, 2*j] ** 2 + Y[:, 2*j+1] ** 2 for j in range(3)], 1)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
def lepton(kk, j):                                                                                   # разметка §137/§172: спинорные знаки из зарядов сектора; лептон — все знаки одинаковы
    s = [((kk[p] - (4 if p == j else 0)) % 8) for p in range(3)]; return len(set(s)) == 1
def place(i):
    if Wr[i] == 8.3: return 'центр'
    if Wr[i] == 9.1: return 'бок %d' % int(np.argmin(yp[i]))
    return 'прочие'
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466,0:12.555').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); L = []; R = []
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, Uq = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((Uq * np.sign(e)) @ Uq.conj().T)); z = Wh[sv < 1e-9].conj().T
        if z.shape[1] == 0: continue
        c7, Rr = la.eigh(z.conj().T @ gg @ z); z = z @ Rr; V = (Bs[kk] @ z).reshape(n, d, -1)
        for i in range(z.shape[1]): (L if c7[i] > 0 else R).append(dict(kk=kk, j=spec_j(kk), lep=lepton(kk, spec_j(kk)), v=V[:, :, i]))
    A = np.stack([x['v'] for x in L], 2); B = np.stack([x['v'] for x in R], 2)                   # (n, d, 12)
    AU = np.einsum('yx,lxa->lya', U.conj(), A)                                                       # (U† вставлен: zᵀU†z' = Σ_x z_x (U†)_{xy} z'_y = Σ_y (U*ᵀ... ) — через U*)
    # проверка нормировки: φ = 1 даёт сингулярные числа 1
    Y1 = np.einsum('lya,lyb->ab', AU, B); print('\n=== ρ = %.2f, M = %.3f: φ = 1 ⇒ сингулярные числа %s' % (rho, Mo, ' '.join('%.3f' % s for s in la.svdvals(Y1))), flush=True)
    gL = np.array([x['j'] for x in L]); lepL = np.array([x['lep'] for x in L])
    stats = {}
    for i in range(n):
        Yp = np.einsum('ya,yb->ab', AU[i], B[i]); u_, s_, _ = la.svd(Yp)
        if s_[0] < 1e-14: continue
        rk = int((s_ > 1e-8 * s_[0]).sum()); top = u_[:, :4]; w = (np.abs(top) ** 2).sum(1)    # вес состояний в тяжёлой четвёрке
        gen = [w[gL == g].sum() / 4 for g in range(3)]; lep = w[lepL].sum() / 4
        st = stats.setdefault(place(i), []); st.append((rk, s_[:4] / s_[0], gen, lep, s_[0]))
    for pl in sorted(stats):
        S = stats[pl]; rks = sorted(set(x[0] for x in S))
        print('  Хиггс в одной точке, %-7s (%4d точек): ранг %s; 4 масс тяжёлой четвёрки (отн.) %s; поколения в ней %s; доля лептона %.3f (бесцветно = 0.25)'
              % (pl, len(S), rks, ' '.join('%.3f' % v for v in np.mean([x[1] for x in S], 0)), ' / '.join('%.3f' % v for v in np.mean([x[2] for x in S], 0)), np.mean([x[3] for x in S])), flush=True)
    # облако радиуса σ вокруг точки (центр куба — вершина, боковая ямка плоскости 2, плоскости 0)
    for pl_nm, sel in (('вершина (центр)', np.where(Wr == 8.3)[0]), ('бок. ямка пл. 2', np.where((Wr == 9.1) & (np.argmin(yp, 1) == 2))[0]), ('бок. ямка пл. 0', np.where((Wr == 9.1) & (np.argmin(yp, 1) == 0))[0])):
        i0 = sel[0]; dist2 = ((Y - Y[i0]) ** 2).sum(1)
        for sig in (0.3, 0.6, 1.0, 1.5, 2.5, 5.0):
            ph = np.exp(-dist2 / sig ** 2); Yp = np.einsum('l,lya,lyb->ab', ph, AU, B); s_ = la.svdvals(Yp); s_ = s_ / s_[0]
            grp = [s_[4*k:4*k+4] for k in range(3)]
            print('    облако σ = %.1f у точки «%s»: массы по четвёркам (отн.) %s' % (sig, pl_nm, ' | '.join(' '.join('%.2e' % v for v in g_) for g_ in grp)), flush=True)
    for pl in sorted(stats): print('  абсолютная юкава точки (s₀, среднее): %-7s %.4f (макс %.4f)' % (pl, np.mean([x[4] for x in stats[pl]]), np.max([x[4] for x in stats[pl]])), flush=True)
    # Хиггс-точка с прыжками: φ(ℓ) = t^{dist(ℓ, ℓ₀)} — расстояние по графу тонкого оператора
    import scipy.sparse as sp_
    from scipy.sparse.csgraph import shortest_path
    Bb = abs(Hc).tocsr(); rr, cc = Bb.nonzero(); m_ = (rr // d) != (cc // d)
    adj = sp_.csr_matrix((np.ones(m_.sum()), (rr[m_] // d, cc[m_] // d)), shape=(n, n))
    for pl_nm, sel in (('вершина (центр)', np.where(Wr == 8.3)[0]), ('бок. ямка пл. 2', np.where((Wr == 9.1) & (np.argmin(yp, 1) == 2))[0]), ('бок. ямка пл. 0', np.where((Wr == 9.1) & (np.argmin(yp, 1) == 0))[0])):
        i0 = sel[0]; dist = shortest_path(adj, indices=i0, unweighted=True); cnt = [int((dist == k).sum()) for k in range(4)]
        rows = []
        for t in (0.003, 0.01, 0.03, 0.1, 0.3):
            ph = np.where(np.isfinite(dist), t ** dist, 0.0); Yp = np.einsum('l,lya,lyb->ab', ph, AU, B); s_ = la.svdvals(Yp); s_ = s_ / s_[0]
            rows.append((t, s_[4], s_[8], max(np.ptp(s_[4*k:4*k+4]) for k in range(3))))
        ex = [np.polyfit(np.log([r[0] for r in rows[:3]]), np.log([r[q] for r in rows[:3]]), 1)[0] for q in (1, 2)]
        print('    точка с прыжками «%s» (соседей по слоям %s): %s; показатели m₂ ∝ t^%.2f, m₃ ∝ t^%.2f'
              % (pl_nm, cnt, '  '.join('t=%g: 1 : %.2e : %.2e (разброс в четвёрке %.0e)' % r for r in rows), ex[0], ex[1]), flush=True)
print('ступень 3а: готово   %.0f с' % (time.time() - T0))
