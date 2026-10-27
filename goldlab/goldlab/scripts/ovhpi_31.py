"""Ступень 3б (журнал `track31-doc` §174): где на кубе живёт Хиггс — профиль из отклика моря, без входов руками.
Дираковский Хиггс (бесцветный канал §172) — спаривание ψᵀU†φψ; через C (U H* U† = −H) задача Боголюбова ≅ [[H, φ],[φ, H]] ⇒ энергия моря E(H + φ) + E(H − φ) ⇒ во втором порядке
Хиггс чувствует море как скалярный потенциал φ(ℓ)·1 (C-нечётный, §164, §169). Отклик: δ²E = −Σ_{m: λ<0, n: λ>0} 2/(|λ_m| + |λ_n|) |⟨m|φ|n⟩|² ≡ −φᵀΠφ. При локальной цене Σφ²/(2G)
(форма не зависит от G) Хиггс садится в главный собственный вектор Π («выбор один за раз»). Считаются профили, симметричные к поворотам (по 193 орбитам — точно, сектор за сектором). Затем юкавы поколений по тождеству §172: y_g = Σ φ ρ_g."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
g7 = G7[:d, :d].toarray(); Hc = H0.tocsr()
Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 1)
yp = np.stack([Y[:, 2*j] ** 2 + Y[:, 2*j+1] ** 2 for j in range(3)], 1)
orb_of = np.empty(n, int)
for o, orb in enumerate(orbits): orb_of[np.array(orb)] = o
no = len(orbits); osz = np.array([len(o) for o in orbits])
# столбцы базиса сектора → орбита (каждый столбец живёт на одной орбите)
colorb = {}
for kk, B in Bs.items():
    Bc = B.tocsc(); colorb[kk] = np.array([orb_of[Bc.indices[Bc.indptr[q]] // d] for q in range(B.shape[1])])
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
def place_of_orbit(o):
    i = orbits[o][0]
    if Wr[i] == 8.3: return 'центр'
    if Wr[i] == 9.1: return 'бок%d' % int(np.argmin(yp[i]))
    return 'прочие'
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466,0:12.555').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6) + float(os.environ.get('DEL', '0')) * np.array([1, -1, 0]) / math.sqrt(2)      # DEL — ломка S₂ пары (§178)
    Pi = np.zeros((no, no)); eig = {}; rho_g = {0: np.zeros(n), 1: np.zeros(n), 2: np.zeros(n), -1: np.zeros(n)}
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, Uq = la.eigh(Hs); eig[kk] = (e, Uq)
        neg = e < 0; pos = ~neg; Wm = 2.0 / (np.abs(e[neg])[:, None] + np.abs(e[pos])[None, :])
        co = colorb[kk]; os_ = np.unique(co); Yr = np.empty((len(os_), Wm.size), complex)
        for t, o in enumerate(os_):
            c_ = co == o; X = Uq[c_][:, neg].conj().T @ Uq[c_][:, pos]; Yr[t] = (np.sqrt(Wm) * X).ravel()
        Pi[np.ix_(os_, os_)] += np.real(Yr @ Yr.conj().T)
        # нули перекрытия этого сектора → плотности поколений
        _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((Uq * np.sign(e)) @ Uq.conj().T)); z = Wh[sv < 1e-9].conj().T
        if z.shape[1]:
            c7, Rr = la.eigh(z.conj().T @ gg @ z); z = z @ Rr
            for i in range(z.shape[1]):
                if c7[i] > 0: rho_g[spec_j(kk)] += (np.abs((Bs[kk] @ z[:, i]).reshape(n, d)) ** 2).sum(1) / 4
    np.savez(os.path.join(_D, '..', '..', 'work', 'ovhpi_r%g_M%g%s.npz' % (rho, Mo, ('_d' + os.environ['DEL']) if os.environ.get('DEL') else '')), Pi=Pi, r0=rho_g[0], r1=rho_g[1], r2=rho_g[2], rP=rho_g[-1])
    # обобщённая задача: Π f = λ D f, D = diag(|орбита|) (цена Σ_ℓ φ²)
    Dh = 1 / np.sqrt(osz); Ps = Dh[:, None] * Pi * Dh[None, :]; lam, V = la.eigh(Ps); o_ = np.argsort(-lam)
    print('\n=== ρ = %.2f, M = %.3f   %.0f с' % (rho, Mo, time.time() - T0), flush=True)
    print('  Π (симметричные профили): главные числа %s' % ' '.join('%.4f' % lam[i] for i in o_[:6]), flush=True)
    places = np.array([place_of_orbit(o) for o in range(no)])
    for r in range(3):
        f = Dh * V[:, o_[r]]; f = f * np.sign(f[np.argmax(np.abs(f))]); phi = f[orb_of]; w2 = phi ** 2 / (phi ** 2).sum()
        share = {p: w2[np.array([places[orb_of[i]] == p for i in range(n)])].sum() for p in ('центр', 'бок0', 'бок1', 'бок2', 'прочие')}
        yg = [phi @ rho_g[g] for g in (0, 1, 2, -1)]; ym = max(abs(v) for v in yg); ya = np.array(yg) / np.linalg.norm(phi) * math.sqrt(n)   # в единицах юкавы постоянного Хиггса той же нормы
        corrW = np.corrcoef(phi, Wl)[0, 1]; sgnfrac = (phi > 0).mean()
        print('  мода %d (λ = %.4f): доля φ² — %s; корреляция с W %.2f; знак + у %.2f меток; юкавы поколений 0 / 1 / 2 / партнёр в единицах постоянного Хиггса %s'
              % (r + 1, lam[o_[r]], ', '.join('%s %.3f' % kv for kv in share.items()), corrW, sgnfrac, ' / '.join('%+.2e' % v for v in ya)), flush=True)
        if r == 0:
            top = np.argsort(-np.abs(f) * np.sqrt(osz))[:6]
            print('     сильнейшие орбиты: %s' % '; '.join('%s |o|=%d W=%.2f φ=%+.3f' % (places[o], osz[o], Wl[orbits[o][0]], f[o] / np.abs(f).max()) for o in top), flush=True)
    # жёсткость Хиггса: цена κ·Σ_связи (φ_ℓ − φ_ℓ')² (граф тонкого оператора); κ неизвестна — шкала
    import scipy.sparse as sp_
    Bb = abs(Hc).tocsr(); rr, cc = Bb.nonzero(); m_ = (rr // d) != (cc // d)
    adj = sp_.csr_matrix((np.ones(m_.sum()), (rr[m_] // d, cc[m_] // d)), shape=(n, n)); adj = (adj > 0).astype(float)
    Lap = sp_.diags(np.asarray(adj.sum(1)).ravel()) - adj
    S = sp_.csr_matrix((np.ones(n), (np.arange(n), orb_of)), shape=(n, no)); Lo = (S.T @ Lap @ S).toarray()
    for kap in ((0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0) if not os.environ.get('NOKAP') else ()):
        A_ = Dh[:, None] * (Pi - kap * Lo) * Dh[None, :]; lam2, V2 = la.eigh(A_); i2 = np.argsort(-lam2)
        rows = []
        for r in range(2):
            f = Dh * V2[:, i2[r]]; phi = f[orb_of]; w2 = phi ** 2 / (phi ** 2).sum()
            share = [w2[Wr == 8.3].sum(), w2[Wr == 9.1].sum(), w2[(Wl > 12.5)].sum()]
            yg = np.array([phi @ rho_g[g] for g in range(3)]) / np.linalg.norm(phi) * math.sqrt(n)
            rows.append('мода %d λ=%.3f: φ² центр %.2f, бока %.2f, стена W>12.5 %.2f, знак+ %.2f; юкавы %s' % (r + 1, lam2[i2[r]], *share, max((phi > 0).mean(), (phi < 0).mean()), ' / '.join('%+.1e' % v for v in yg)))
        print('  κ = %-5g %s' % (kap, ' || '.join(rows)), flush=True)
print('ступень 3б: готово   %.0f с' % (time.time() - T0))
