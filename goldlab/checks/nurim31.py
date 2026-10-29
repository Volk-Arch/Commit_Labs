"""Что фиксирует относительный знак B−L-части на соседних ободах (§12: Дж.—Я. = противоположные знаки, море без ν безразлично, seaphase2)? Модель nutilt31 (тонкое море мира ⊗
слабые копии 00 и 10, без толстой динамики): бидублет канала верха Δ_u = κ·(1 + β·(P₁ + s_D·P₂)·J)⊗U·E_{10,00} — 10-часть ровная, 15-часть с коэффициентом β на ободах
P₁ (внешний обод мира) и P₂ (обод подкристалла внутри) с относительным знаком s_D = ±1 и фазой φ к 10-части; майорановская часть Δ_ν = c·(P₁ + s_M·P₂)⊗M_ν·E_{00,00}, s_M = ±1.
Печать для каждого c: E(ν одна, s_M = ±) — предпочитает ли море чередование у самой M_R; E(Δ_u без ν, s_D = ±) — контроль (≈ 0); E(Δ_u + ν, s_D = ±, s_M = ±) — фиксирует ли
интерференция знак 15-части. Запуск из goldlab: PYTHONUTF8=1 python checks/nurim31.py   [WORLDS=4 KAP=0.3 BETA=1 CS=1,3 PHI=0]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, G6, g7 = g['n'], g['d'], g['y2'], g['edges'], g['G6'], g['g7']
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3)); ev, EV = la.eigh(J); v = EV[:, np.argmax(ev)]; Mnu = np.outer(v, v)
KAP = float(os.environ.get('KAP', '0.3')); BETA = float(os.environ.get('BETA', '1')); CS = [float(x) for x in os.environ.get('CS', '1,3').split(',')]; PHI = np.deg2rad(float(os.environ.get('PHI', '0')))
NAMES = {1: '13', 2: '73', 3: '85', 4: '245', 5: '365', 6: '605'}; Wu = np.array([[0, 1], [1, 0]], float); W00 = np.array([[1, 0], [0, 0]], float)
for wi in [int(x) for x in os.environ.get('WORLDS', '4').split(',')]:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; m = len(ls); H = g['thin_H'](ls).toarray(); H2 = np.kron(np.eye(2), H)
    e0 = la.eigvalsh(H); E0 = -0.5 * np.abs(e0).sum() * 2; yy = y2[ls]; shells = sorted(set(np.round(yy, 6)))
    P1 = (np.abs(yy - shells[-1]) < 1e-6).astype(float); P2 = (np.abs(yy - 0.382) < 1e-3).astype(float) if shells[-1] > 0.4 else np.zeros(m)
    print('мир %s: %d меток; обод P₁ = %.3f (%d меток), внутренний обод P₂ = 0.382 (%d меток); κ = %.2f, β = %.2f, φ = %.0f°, c ∈ %s; N_BdG = %d' % (NAMES.get(wi, wi), m, shells[-1], int(P1.sum()), int(P2.sum()), KAP, BETA, np.degrees(PHI), CS, 4 * m * d), flush=True)
    def E(kap, sD, c, sM):
        Dl = np.zeros((2 * m * d, 2 * m * d), complex)
        if kap: Dl += kap * np.kron(Wu, np.kron(np.eye(m), U) + BETA * np.exp(1j * PHI) * np.kron(np.diag(P1 + sD * P2), U @ J))
        if c: Dl += c * np.kron(W00, np.kron(np.diag(P1 + sM * P2), Mnu))
        Hb = np.block([[H2, Dl], [Dl.conj().T, -H2.conj()]]); ev_ = la.eigvalsh((Hb + Hb.conj().T) / 2); return -0.25 * np.abs(ev_).sum() - E0
    Ed = {s: E(KAP, s, 0, 1) for s in (+1, -1)}
    print('   без ν: E(Δ_u, s_D = +) = %.6f, E(s_D = −) = %.6f, разность (+)−(−) = %+.2e (%.1e от |E|)   %.0f с' % (Ed[1], Ed[-1], Ed[1] - Ed[-1], abs(Ed[1] - Ed[-1]) / abs(Ed[1]), time.time() - t0), flush=True)
    for c in CS:
        En = {s: E(0, 1, c, s) for s in (+1, -1)}
        print('   c = %.1f: ν одна: E(s_M = +) = %.5f, E(s_M = −) = %.5f, разность = %+.2e (%.1e от |E|)   %.0f с' % (c, En[1], En[-1], En[1] - En[-1], abs(En[1] - En[-1]) / abs(En[1]), time.time() - t0), flush=True)
        for sM in (+1, -1):
            Eu = {s: E(KAP, s, c, sM) for s in (+1, -1)}; T = {s: Eu[s] - Ed[s] - En[sM] for s in (+1, -1)}
            print('      s_M = %+d: E(Δ_u + ν, s_D = +) = %.5f, (s_D = −) = %.5f; разность (+)−(−) = %+.2e (%.1e от |E|) → море %s знак 15-части на ободах; наклоны T(s_D = ±) = %+.4f, %+.4f   %.0f с' % (
                sM, Eu[1], Eu[-1], Eu[1] - Eu[-1], abs(Eu[1] - Eu[-1]) / abs(Eu[1]), 'предпочитает ПРОТИВОПОЛОЖНЫЙ' if Eu[-1] < Eu[1] else 'предпочитает ОДИНАКОВЫЙ', T[1], T[-1], time.time() - t0), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)
