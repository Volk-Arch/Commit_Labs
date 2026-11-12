"""Корреляция в литии: полное взаимодействие конфигураций трёх электронов в пространстве готовых атомных семейств на той же решётке (журнал `track31-doc` §71).
§68: самосогласованное поле (Хартри — Фок) на решётке дало энергию отрыва 0.19638 Ha = непрерывный Х — Ф; до опыта 0.19814 не хватает корреляции (0.0018 Ha).
Базис — предметы движка «водородоподобный атом при заряде ядра Z» (собраны теми же правилами, 96³, κ = 0.2): Z = 3 (1s, 2s, 2p×3), Z = 4.5 (компактные — корреляция ядра 1s²),
Z = 1.3 (2s, 2p — валентные), Z = 2.2 (1s); канонизация Лёвдина. Li (3 электрона, S_z = ½) и Li⁺ (2 электрона, синглет) — полное ВК в одном и том же базисе (тот же прибор);
энергия отрыва IE = E(Li⁺) − E(Li). Эталоны: решёточный Х — Ф −7.38427 / −7.18789 (§68); точные −7.47806 / −7.27991 (корреляция 0.0453 / 0.0435 Ha); IE: Х — Ф 0.19633, опыт 0.19814."""
import os, sys, math, time, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics import engine31 as E

def fam(N, m, kap, Z, k):
    U, obj = E.load('Hlev', N, m, kap, Z=Z)
    if U is None or U.shape[-1] < k: U, obj = E.build_states(N, m, kap, k=k, Z=Z)
    return [U[..., i] for i in range(k)], obj

def sign_apply(det, ops):
    """det — frozenset занятых спин-орбиталей (упорядочены по номеру); ops — список (тип, индекс) справа налево: ('a', i) — уничтожение, ('c', a) — рождение. Возвращает (знак, det′) или (0, None)."""
    occ = sorted(det); sgn = 1
    for t, p in ops:
        if t == 'a':
            if p not in occ: return 0, None
            k = occ.index(p); sgn *= (-1) ** k; occ.pop(k)
        else:
            if p in occ: return 0, None
            k = sum(1 for q in occ if q < p); sgn *= (-1) ** k; occ.insert(k, p)
    return sgn, frozenset(occ)

def fci(h, eri, nel_a, nel_b):
    n = h.shape[0]; so = lambda p, s: 2 * p + s                                   # спин-орбиталь: 2p + σ
    dets = [frozenset([so(p, 0) for p in A] + [so(q, 1) for q in B]) for A in itertools.combinations(range(n), nel_a) for B in itertools.combinations(range(n), nel_b)]
    idx = {d: i for i, d in enumerate(dets)}; D = len(dets); H = np.zeros((D, D))
    def g(P, Q, R, S):                                                             # ⟨PQ|RS⟩ = (pr|qs) δσ
        p, sp = divmod(P, 2); q, sq = divmod(Q, 2); r, sr = divmod(R, 2); s_, ss = divmod(S, 2)
        return eri[p, r, q, s_] if (sp == sr and sq == ss) else 0.0
    for i, d in enumerate(dets):
        occ = sorted(d)
        # одночастичные и двухчастичные возбуждения
        for P in occ:
            for Rr in range(2 * n):
                if Rr % 2 != P % 2: continue
                if Rr != P and Rr in d: continue
                sgn, d2 = sign_apply(d, [('a', P), ('c', Rr)])
                if sgn == 0: continue
                j = idx.get(d2)
                if j is None: continue
                H[j, i] += sgn * h[Rr // 2, P // 2]
        for P, Q in itertools.combinations(occ, 2):
            for Rr in range(2 * n):
                for S in range(2 * n):
                    if Rr == S: continue
                    val = 0.5 * (g(Rr, S, P, Q) - g(Rr, S, Q, P))
                    if val == 0: continue
                    sgn, d2 = sign_apply(d, [('a', P), ('a', Q), ('c', S), ('c', Rr)])
                    if sgn == 0: continue
                    j = idx.get(d2)
                    if j is None: continue
                    H[j, i] += sgn * val
    H = (H + H.T) / 2
    return np.linalg.eigvalsh(H)[0], D

if __name__ == '__main__':
    T0 = time.time(); N = 96; m = 1.0; kap = 0.2; Ha = m * kap ** 2; Z = 3.0
    basis = []
    for z, k, take in ((3.0, 5, range(5)), (4.5, 5, range(5)), (1.3, 5, range(1, 5)), (2.2, 1, range(1))):
        F, obj = fam(N, m, kap, z, k); basis += [F[i] for i in take]
        print('семейство Z = %g: %d функций (E₁s = %.4f Ha)   %.0f с' % (z, len(list(take)), obj['E'][0] / Ha, time.time() - T0), flush=True)
    W = E.World(N, m, kap); Vn = W.V_nucleus(Z=Z); Hf = W.H(Vn); Gq = np.fft.fftn(W.G).real; conv = lambda r: np.fft.ifftn(np.fft.fftn(r) * Gq).real
    X = np.array([b.ravel() for b in basis]); S = X @ X.T; ev, Ue = np.linalg.eigh(S); keep = ev > 1e-6 * ev.max(); C = Ue[:, keep] / np.sqrt(ev[keep])
    phi = C.T @ X; n = phi.shape[0]; h = phi @ np.array([Hf(p).real for p in phi]).T; h = (h + h.T) / 2
    P = phi.reshape((n,) + W.sh); pairs = [(i, j) for i in range(n) for j in range(i, n)]; pot = {pr: conv(P[pr[0]] * P[pr[1]]) for pr in pairs}
    eri = np.zeros((n, n, n, n))
    for (i, j) in pairs:
        for (k, l) in pairs:
            v = kap * float((pot[(i, j)] * P[k] * P[l]).sum())
            for a_, b_ in ((i, j), (j, i)):
                for c_, d_ in ((k, l), (l, k)): eri[a_, b_, c_, d_] = v
    print('базис после канонизации: %d функций; интегралы готовы   %.0f с' % (n, time.time() - T0), flush=True)
    E2, D2 = fci(h, eri, 1, 1); E3, D3 = fci(h, eri, 2, 1)
    IE = (E2 - E3) / Ha
    print('полное ВК: Li⁺ (2 электрона, %d детерминантов) %.5f Ha (решёточный Х — Ф −7.18789: корреляция %.4f Ha; точная корреляция 0.0435); '
          'Li (3 электрона, %d детерминантов) %.5f Ha (Х — Ф −7.38427: корреляция %.4f Ha; точная 0.0453)   %.0f с' % (D2, E2 / Ha, (-7.18789 - E2 / Ha), D3, E3 / Ha, (-7.38427 - E3 / Ha), time.time() - T0), flush=True)
    print('энергия отрыва тем же прибором: IE = %.5f Ha (решёточный Х — Ф 0.19638; опыт 0.19814: %+.2f %%)' % (IE, 100 * (IE / 0.19814 - 1)), flush=True)
