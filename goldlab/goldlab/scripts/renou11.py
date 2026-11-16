"""СЕТЬ RENOU НА НАШЕМ МИРЕ (1+1; журнал `bell-chain-doc` шаги 3, 18, 20; перенос в goldlab — track31-doc §573). Нужны ли миру комплексные числа?
Схема (Renou и др., Nature 600, 625 (2021)): источник 1 — пара Алиса + Боб, источник 2 — пара Боб + Чарли; Боб — измерение в базисе Белла (4 исхода b₁b₂), Алиса — 3 настройки, Чарли — 6.
  T = Σ_b [(−1)^{b₂}(S11 + S12) + (−1)^{b₁}(S21 − S22) + (−1)^{b₂}(S13 + S14) − (−1)^{b₁+b₂}(S33 − S34) + (−1)^{b₁}(S25 + S26) − (−1)^{b₁+b₂}(S35 − S36)].
  Комплексная КМ — до 6√2 = 8.485; вещественная КМ (любая размерность) — T ≤ 7.6605; опыт 2022 — 7.83 ± 0.03.
На мире: замкнутая система «мир + тень» (instruments/closed.py) — источник, синглет и делители из правила ядра, как у Белла (`bell11`); настройки Алисы и Чарли — выбор события-делителя
кристалла (пластинок нет). Поле закрученного среза (`Closed.set_field`: фаза ноги a → b = (B/2)(t_a x_b − x_a t_b)) — единственное, что делает амплитуды комплексными.
Руками (как в шаге 18): Боб — идеальное измерение Белла; второй источник — копия первого (зеркальная). Приборы — из одной и двух ячеек кристалла (делители + световоды). (Шаг 20 архива — два настоящих источника и слияние у Боба — ☐ перенос.)
Запуск: python renou11.py (B = 0, 0.1, 0.3)."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import closed as CL

r2 = math.sqrt(2); Zm = np.diag([1.0, -1.0]).astype(complex)
BELL = [np.array([[1, 0], [0, 1]]) / r2, np.array([[1, 0], [0, -1]]) / r2, np.array([[0, 1], [1, 0]]) / r2, np.array([[0, 1], [-1, 0]]) / r2]
TERMS = ((1, 1, 0, 1), (1, 2, 0, 1), (2, 1, 1, 1), (2, 2, 1, -1), (1, 3, 0, 1), (1, 4, 0, 1), (3, 3, 2, -1), (3, 4, 2, 1), (2, 5, 1, 1), (2, 6, 1, 1), (3, 5, 2, -1), (3, 6, 2, 1))
SG = [((-1) ** b2, (-1) ** b1, (-1) ** (b1 + b2)) for b1, b2 in ((0, 0), (0, 1), (1, 0), (1, 1))]

def best_T(psi, phi, bobs, Aset, Cset, restarts=12, seed=0):
    """T линеен по каждой наблюдаемой — подъём по координатам на конечных наборах настроек (выбор делителя)."""
    psi = psi / np.linalg.norm(psi); phi = phi / np.linalg.norm(phi); A_, C_ = np.array(Aset), np.array(Cset)
    SB = np.array([np.einsum('ac,iab,jcd,bd->ij', ch.conj(), A_, C_, ch, optimize=True).real for ch in [psi @ b.conj() @ phi for b in bobs]])
    W = {}
    for x, z, k, s in TERMS: W[(x, z)] = W.get((x, z), 0) + np.array([s * g[k] for g in SG])
    Wt = {k: np.einsum('b,bac->ac', v, SB) for k, v in W.items()}; tot = lambda ia, ic: sum(Wt[(x, z)][ia[x - 1], ic[z - 1]] for (x, z) in Wt)
    rs = np.random.default_rng(seed); best = -1e9
    for _ in range(restarts):
        ia = list(rs.integers(0, len(Aset), 3)); ic = list(rs.integers(0, len(Cset), 6)); cur = tot(ia, ic)
        for _ in range(60):
            old = cur
            for x in (1, 2, 3): ia[x - 1] = int(np.argmax(sum(Wt[(xx, z)][:, ic[z - 1]] for (xx, z) in Wt if xx == x)))
            for z in range(1, 7): ic[z - 1] = int(np.argmax(sum(Wt[(x, zz)][ia[x - 1], :] for (x, zz) in Wt if zz == z)))
            cur = tot(ia, ic)
            if cur <= old + 1e-12: break
        best = max(best, cur)
    return best

def T_of(psi, phi, Aset, Cset):
    return max(best_T(psi, phi, [BELL[i] for i in pm], Aset, Cset) for pm in itertools.permutations(range(4)))

if __name__ == '__main__':
    RHO = float(os.environ.get('RHO', '4')); LW = float(os.environ.get('LW', '24')); M0 = float(os.environ.get('M0', '2.0')); COND = float(os.environ.get('COND', '0.1'))
    SPW = float(os.environ.get('SPW', '2.5')); NQ = int(os.environ.get('NQ', '3'))
    S = CL.Closed(rho=RHO, L=LW, m0=M0, dim=2); X = S.X; n = S.n; R = S.R; K = 2
    H, Hs = CL.P @ np.linalg.matrix_power(CL.G, K), CL.P @ np.linalg.matrix_power(CL.GS, K); Xa = CL.frame(X, -K * CL.ETA0 / 2)
    quads = []
    for A1 in [k for k in range(n) if 1.0 <= Xa[k, 0] <= 5.0 and 0.2 <= Xa[k, 1] <= 3.5]:
        A2 = S.img(A1, H, Hs)
        if A2 < 0 or S.Pimg[A1] < 0 or S.Pimg[A2] < 0: continue
        quads.append((A1, A2, int(S.Pimg[A1]), int(S.Pimg[A2])))
    rec = sorted({k for q in quads for k in q})
    odd = {j: np.sign(X[j, 1]) for j in range(n) if abs(X[j, 0] + 11) <= 0.45 and abs(X[j, 1]) <= 3.0 and X[j, 1] != 0}
    strip = [j for j in range(n) if abs(X[j, 0] + 7) <= 0.45 and abs(X[j, 1]) <= 3.0]
    def fph(a, b, B): return np.exp(1j * B / 2 * (X[a, 0] * X[b, 1] - X[a, 1] * X[b, 0]))
    P_ = S.Pimg; SX = np.array([[0, 1], [1, 0]]); SY = np.array([[0, -1j], [1j, 0]])
    def cells_from(a1, a2, cond=0.2, dt=2.0):
        """вещественные ячейки кристалла: событие-делитель Y в будущем a₁, a₂ (не дальше dt), выходы — пара звеньев Y → (u, v); матрица — полярная часть ядра."""
        out = []
        for Y in np.nonzero(R[a1] & R[a2])[0]:
            if Xa[Y, 0] - max(Xa[a1, 0], Xa[a2, 0]) > dt: continue
            din = np.array([X[Y] - X[a1], X[Y] - X[a2]]); ds = S.outl[Y]
            for i, j in itertools.combinations(range(len(ds)), 2):
                dout = np.array([X[ds[i]] - X[Y], X[ds[j]] - X[Y]]); Kk = np.exp(-CL.mink(dout[:, None, :], din[None, :, :]) / S.m0); U_, s_, Vt = np.linalg.svd(Kk)
                if s_.min() >= cond * s_.max(): out.append((int(Y), ds[i], ds[j], U_ @ Vt))
        return out
    def devices(A1, A2, B, nmax=1500, seed=0):
        """приборы из одной и двух ячеек (интерферометр из событий кристалла), фазы поля на световодах; у Чарли — те же приборы, отражённые зеркалом P
        (там поле даёт свои фазы). Плюс прямое наблюдение пути (Z). Настройка = выбор прибора, пластинок нет."""
        rs = np.random.default_rng(seed)
        def Tdev(chain, mir):
            T = np.eye(2, dtype=complex); prev = chain[0]
            for (Y, u, v, V) in chain[1:]:
                Yp, p1, p2 = (P_[Y], P_[prev[0]], P_[prev[1]]) if mir else (Y, prev[0], prev[1])
                T = V @ np.diag([fph(p1, Yp, B), fph(p2, Yp, B)]) @ T; prev = (u, v)
            return T
        c1 = cells_from(A1, A2); As, Cs, seen = [Zm], [Zm], set()
        def add(chain):
            Ta = Tdev(chain, False); oa = Ta.conj().T @ Zm @ Ta; key = tuple(np.round([np.trace(oa @ SX).real, np.trace(oa @ SY).real, np.trace(oa @ Zm).real], 2))
            if key in seen: return
            seen.add(key); Tc = Tdev(chain, True); As.append(oa); Cs.append(Tc.conj().T @ Zm @ Tc)
        for c in c1: add([(A1, A2), c])
        tries = 0
        while len(As) < nmax and tries < 6 * nmax and c1:
            tries += 1; c = c1[rs.integers(len(c1))]; c2 = cells_from(c[1], c[2])
            if c2: add([(A1, A2), c, c2[rs.integers(len(c2))]])
        return As, Cs
    for B in [float(b) for b in os.environ.get('BS', '0,0.1,0.3').split(',')]:
        S.set_field(2 * B); _, _, r = S.run({k: np.array([v / math.sqrt(len(odd))]) for k, v in odd.items()}, record=set(strip)); p = {s: r[s][0] for s in strip}   # накачка — заряд 2q
        S.set_field(B); beta, col = S.backward(rec)
        rows = []
        for q in quads:
            iA, iB = [col[q[0]], col[q[1]]], [col[q[2]], col[q[3]]]; M = np.zeros((2, 2), complex)
            for s in strip:
                lo = S.legs[s][1]
                if len(lo) >= 2: M += p[s] * (beta[lo][:, iA].T @ (np.ones((len(lo), len(lo))) - np.eye(len(lo))) @ beta[lo][:, iB])
            nm = np.linalg.norm(M)
            if nm > 1e-300: rows.append((2 * abs(np.linalg.det(M)) / nm ** 2, q, M / nm))
        rows.sort(key=lambda t: -t[0]); done = 0; print("B = %g: четвёрок %d, с источником %d" % (B, len(quads), len(rows)), flush=True)
        for C, q, Mn in rows:
            if done >= NQ: break
            Aset, Cset = devices(q[0], q[1], B)
            if len(Aset) < 3: continue
            T = T_of(Mn, Mn, Aset, Cset); done += 1; caus = sum(bool(R[a, c] or R[c, a]) for a in q[:2] for c in q[2:])
            print('B = %.2f: источник C = %.4f, приборов %d у Алисы и столько же зеркальных у Чарли, причинных связей между входами Алисы и Чарли %d: T = %.3f   [вещественная КМ ≤ 7.660, опыт 7.83, комплексная 8.485]'
                  % (B, C, len(Aset), caus, T), flush=True)
