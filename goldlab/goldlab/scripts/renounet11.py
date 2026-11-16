"""СЕТЬ RENOU БЕЗ ПОДПОРОК НА НАШЕМ МИРЕ (журнал `bell-chain-doc` шаг 20, `fullnet.py` архива; track31-doc §574). Два настоящих источника, развязанных причинностью, и Боб — слияние.
Лаб. система, всё зеркально по P (x → −x): источник 1 — нечётная накачка (заряд 2q) у x ≈ −6, среда M₁ — полоса t ∈ [−11, −9], x ∈ [−7, −5]; источник 2 = P(источник 1).
Алиса — события (A₁, A₂) при x ∈ [−11, −8.5]; кубит 1 Боба — (Q₁, Q₂) у центра слева; Чарли = P(A), кубит 2 Боба = P(Q). Развязка: A и Q — вне будущего среды M₂ (и зеркально) ⇒ пары «не туда»
и двойные пары от одного источника — ровно 0 (печатается). Боб: оба кубита снова выпускаются в мир; в среде слияния M_f у оси два кванта на разных входных ногах события сливаются в один
(обращение распада), слитый квант ловит детектор нечётной моды на оси. Проектор слияния Φ = 2Σ_s d(s)(u_i u′_j − Σ_a r_i(a) r′_j(a)); без поля — ровно синглет. Ещё три исхода Белла — проводка
кубита 2 перед слиянием (перекрест = X, фаза π = Z) — локальные операции, руками. Поле — только в лабораториях Алисы и Чарли (|x| > XL на обоих концах ноги).
Алиса и Чарли — приборы из событий кристалла (renou11.devices), пластинок нет. Запуск: python renounet11.py (BS = 0,0.3; XL = 4)."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import closed as CL
import importlib.util as _iu
_sp = _iu.spec_from_file_location('renou11', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'renou11.py')); RN = _iu.module_from_spec(_sp); _sp.loader.exec_module(RN)

XL = float(os.environ.get('XL', '4')); NMAX = int(os.environ.get('NMAX', '1500')); NDONE = int(os.environ.get('NDONE', '2'))
S = CL.Closed(rho=4.0, L=24.0, m0=2.0, dim=2); X = S.X; n = S.n; R = S.R; P_ = S.Pimg; K = 2; Zm = RN.Zm
H, Hs = CL.P @ np.linalg.matrix_power(CL.G, K), CL.P @ np.linalg.matrix_power(CL.GS, K); Xa = CL.frame(X, -K * CL.ETA0 / 2)
ea = np.array([e[0] for e in S.edges]); eb = np.array([e[1] for e in S.edges]); lab = np.minimum(np.abs(X[ea, 1]), np.abs(X[eb, 1])) > XL
def field(B):
    S.set_field(B)
    if XL and B: S.f = np.where(lab, S.f, 1.0)
def fph(a, b, B): return np.exp(1j * B / 2 * (X[a, 0] * X[b, 1] - X[a, 1] * X[b, 0])) if min(abs(X[a, 1]), abs(X[b, 1])) > XL or not XL else 1.0
box = lambda t0, t1, x0, x1: [j for j in range(n) if t0 <= X[j, 0] <= t1 and x0 <= X[j, 1] <= x1]
M1 = box(-11, -9, -7, -5); M2 = [int(P_[j]) for j in M1]
pump1 = {j: np.sign(X[j, 1] + 6) for j in box(-13.45, -12.55, -7.5, -4.5) if X[j, 1] != -6}
reach2 = R[np.array(M2)].any(0); fromM1 = R[np.array(M1)].any(0)
candA = [j for j in box(-8, -5.5, -11, -8.5) if not reach2[j] and fromM1[j]]
candQ = [j for j in box(-8, -5.5, -2.0, -0.5) if not reach2[j] and fromM1[j]]
Mf = box(-3.5, -1, -1.5, 1.5); det = {j: np.sign(X[j, 1]) for j in box(1.55, 2.45, -2.5, 2.5) if X[j, 1] != 0}
print('событий %d: M₁ %d, накачка %d, кандидаты Алисы %d, кубита Боба %d, среда слияния %d, детектор %d' % (n, len(M1), len(pump1), len(candA), len(candQ), len(Mf), len(det)), flush=True)

def emit_from(beta, lo): return beta[lo].sum(0) / math.sqrt(len(lo)) if len(lo) else np.zeros(beta.shape[1])

def devices(A1, A2, B, nmax=NMAX, seed=0):
    """приборы renou11 с полем только в лабораториях: та же сборка ячеек, фазы световодов по fph этого сценария."""
    rs = np.random.default_rng(seed); SX = np.array([[0, 1], [1, 0]]); SY = np.array([[0, -1j], [1j, 0]])
    def cells(a1, a2, cond=0.2, dt=2.0):
        out = []
        for Y in np.nonzero(R[a1] & R[a2])[0]:
            if Xa[Y, 0] - max(Xa[a1, 0], Xa[a2, 0]) > dt: continue
            din = np.array([X[Y] - X[a1], X[Y] - X[a2]]); ds = S.outl[Y]
            for i, j in itertools.combinations(range(len(ds)), 2):
                dout = np.array([X[ds[i]] - X[Y], X[ds[j]] - X[Y]]); Kk = np.exp(-CL.mink(dout[:, None, :], din[None, :, :]) / S.m0); U_, s_, Vt = np.linalg.svd(Kk)
                if s_.min() >= cond * s_.max(): out.append((int(Y), ds[i], ds[j], U_ @ Vt))
        return out
    def Tdev(chain, mir):
        T = np.eye(2, dtype=complex); prev = chain[0]
        for (Y, u, v, V) in chain[1:]:
            Yp, p1, p2 = (P_[Y], P_[prev[0]], P_[prev[1]]) if mir else (Y, prev[0], prev[1])
            T = V @ np.diag([fph(p1, Yp, B), fph(p2, Yp, B)]) @ T; prev = (u, v)
        return T
    c1 = cells(A1, A2); As, Cs, seen = [Zm], [Zm], set()
    def add(chain):
        Ta = Tdev(chain, False); oa = Ta.conj().T @ Zm @ Ta; key = tuple(np.round([np.trace(oa @ SX).real, np.trace(oa @ SY).real, np.trace(oa @ Zm).real], 2))
        if key in seen: return
        seen.add(key); Tc = Tdev(chain, True); As.append(oa); Cs.append(Tc.conj().T @ Zm @ Tc)
    for c in c1: add([(A1, A2), c])
    tries = 0
    while len(As) < nmax and tries < 6 * nmax and c1:
        tries += 1; c = c1[rs.integers(len(c1))]; c2 = cells(c[1], c[2])
        if c2: add([(A1, A2), c, c2[rs.integers(len(c2))]])
    return As, Cs

def pump_p(B, inj, medium):
    field(2 * B); _, _, r = S.run({k: np.array([v + 0j]) for k, v in inj.items()}, record=set(medium)); return {s: r[s][0] for s in medium}

for B in [float(b) for b in os.environ.get('BS', '0,0.3').split(',')]:
    p1 = pump_p(B, {k: v / math.sqrt(len(pump1)) for k, v in pump1.items()}, M1)
    p2 = pump_p(B, {int(P_[k]): v / math.sqrt(len(pump1)) for k, v in pump1.items()}, M2)
    field(B); capt = sorted(set(candA + candQ + [int(P_[j]) for j in candA + candQ])); beta, col = S.backward(capt)
    def G(p):
        g = np.zeros((len(capt),) * 2, complex)
        for s, ps in p.items():
            lo = S.legs[s][1]
            if len(lo) < 2: continue
            b = beta[lo]; u = b.sum(0); g += ps * (np.outer(u, u) - b.T @ b)
        return g
    G1, G2 = G(p1), G(p2)
    ia = [col[j] for j in candA]; iq = [col[j] for j in candQ]; ipa = [col[int(P_[j])] for j in candA]; ipq = [col[int(P_[j])] for j in candQ]
    leak = max(np.abs(G1[np.ix_(ia + iq, ipa + ipq)]).max(), np.abs(G1[np.ix_(ipa + ipq, ipa + ipq)]).max(), np.abs(G2[np.ix_(ia + iq, ia + iq)]).max())
    blk = G1[np.ix_(ia, iq)]; best = []
    for a1, a2 in itertools.combinations(range(len(ia)), 2):
        for q1, q2 in itertools.combinations(range(len(iq)), 2):
            Mx = blk[np.ix_([a1, a2], [q1, q2])]; nm = np.linalg.norm(Mx)
            if nm > 1e-300: best.append((2 * abs(np.linalg.det(Mx)) / nm ** 2, a1, a2, q1, q2))
    best.sort(key=lambda t: -t[0])
    print('B = %.2f: утечка «не туда» (пары и двойные пары) max |G| = %.1e при типичном %.1e; пар %d, C макс %.4f' % (B, leak, np.abs(blk).max(), len(best), best[0][0]), flush=True)
    done = 0
    for C, a1, a2, q1, q2 in best:
        if done >= NDONE: break
        A = (candA[a1], candA[a2]); Q = (candQ[q1], candQ[q2]); PA = tuple(int(P_[k]) for k in A); PQ = tuple(int(P_[k]) for k in Q)
        psi = G1[np.ix_([col[k] for k in A], [col[k] for k in Q])]; phi = G2[np.ix_([col[k] for k in PQ], [col[k] for k in PA])]
        psi, phi = psi / np.linalg.norm(psi), phi / np.linalg.norm(phi)
        rel = list(Q) + list(PQ); field(B); _, amp, _ = S.run({k: np.eye(4)[i].astype(complex) for i, k in enumerate(rel)})
        field(2 * B); bD, cD = S.backward(sorted(det)); dvec = np.array([sum(det[k] * emit_from(bD, S.legs[s][1])[cD[k]] for k in det) for s in range(n)])
        Phi = np.zeros((2, 2), complex)
        for s in Mf:
            li = S.legs[s][0]
            if len(li) < 2: continue
            r = amp[li]; u = r.sum(0); Phi += 2 * dvec[s] * (np.outer(u[:2], u[2:]) - r[:, :2].T @ r[:, 2:])
        nP = np.linalg.norm(Phi)
        if nP < 1e-300: continue
        CPhi = 2 * abs(np.linalg.det(Phi)) / nP ** 2; Xm = np.array([[0, 1], [1, 0]]); Zp = np.diag([1.0, -1.0])
        bobs = [np.conj(Phi @ Op.T) / nP for Op in (np.eye(2), Xm, Zp, Xm @ Zp)]; V = np.array([b.reshape(4) for b in bobs]); orth = np.abs(V.conj() @ V.T - np.eye(4)).max()
        As, Cs = devices(A[0], A[1], B)
        if len(As) < 3: continue
        T = max(RN.best_T(psi, phi, [bobs[i] for i in pm], As, Cs, restarts=8) for pm in itertools.permutations(range(4)))
        Tid = max(RN.best_T(psi, phi, [RN.BELL[i] for i in pm], As, Cs, restarts=8) for pm in itertools.permutations(range(4)))
        caus = sum(bool(R[a, c] or R[c, a]) for a in A for c in PA); done += 1
        print('  Алиса (%.2f, %.2f), кубит Боба (%.2f, %.2f): C источника %.4f; слияние C(Φ) = %.6f, неортогональность исходов %.1e, |Φ|² %.1e; приборов %d; T = %.3f (Боб — слияние) / %.3f (идеальный Белл); связей Алиса–Чарли %d  [вещ. 7.66]'
              % (X[A[0], 0], X[A[0], 1], X[Q[0], 0], X[Q[0], 1], C, CPhi, orth, nP ** 2, len(As), T, Tid, caus), flush=True)
