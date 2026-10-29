"""Какая фаза части 15 к части 10 реализуется (§248 / §293)? Модель nurim31 (мир 245, копии 00 и 10): E(φ) для бидублета верха Δ_u = κ(1 + β e^{iφ}(P₁ + s_D P₂)J)⊗U при
знаке Дж.—Я. (s_D = −1) без ν и с парой ν^cν^c на тех же ободах (c). Без ν море тянет к 90° (§248); вопрос — сдвигает ли пара ν^cν^c минимум к 0° (интерференция ∝ c·β·cos φ).
Печать: E(φ) − E(0°) по φ для каждого c, положение минимума. Запуск из goldlab: PYTHONUTF8=1 python checks/nuphase31.py [WORLDS=4 KAP=0.3 BETA=1 CS=0,1,3 PHIS=0,45,90,135,180 SD=-1]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'nurim31.py'), encoding='utf-8').read(); src = src[:src.index("for wi in [int(x)")]
g = {'__file__': os.path.join(_H, 'nurim31.py'), '__name__': 'nr'}; exec(compile(src, 'nurim31.py', 'exec'), g)
y2, edges, d, U, J, Mnu, KAP, BETA, Wu, W00, NAMES, thin_H = g['y2'], g['edges'], g['d'], g['U'], g['J'], g['Mnu'], g['KAP'], g['BETA'], g['Wu'], g['W00'], g['NAMES'], g['g']['thin_H']
CS = [float(x) for x in os.environ.get('CS', '0,1,3').split(',')]; PHIS = [float(x) for x in os.environ.get('PHIS', '0,45,90,135,180').split(',')]; SD = float(os.environ.get('SD', '-1'))
for wi in [int(x) for x in os.environ.get('WORLDS', '4').split(',')]:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; m = len(ls); H = thin_H(ls).toarray(); H2 = np.kron(np.eye(2), H)
    e0 = la.eigvalsh(H); E0 = -0.5 * np.abs(e0).sum() * 2; yy = y2[ls]; shells = sorted(set(np.round(yy, 6)))
    P1 = (np.abs(yy - shells[-1]) < 1e-6).astype(float); P2 = (np.abs(yy - 0.382) < 1e-3).astype(float) if shells[-1] > 0.4 else np.zeros(m)
    print('мир %s: %d меток; κ = %.2f, β = %.2f, s_D = %+.0f; φ ∈ %s; c ∈ %s' % (NAMES.get(wi, wi), m, KAP, BETA, SD, PHIS, CS), flush=True)
    def E(phi, c):
        Dl = KAP * np.kron(Wu, np.kron(np.eye(m), U) + BETA * np.exp(1j * np.deg2rad(phi)) * np.kron(np.diag(P1 + SD * P2), U @ J))
        if c: Dl = Dl + c * np.kron(W00, np.kron(np.diag(P1 + P2), Mnu))
        Hb = np.block([[H2, Dl], [Dl.conj().T, -H2.conj()]]); ev_ = la.eigvalsh((Hb + Hb.conj().T) / 2); return -0.25 * np.abs(ev_).sum() - E0
    for c in CS:
        Es = [E(p, c) for p in PHIS]; i = int(np.argmin(Es))
        print('   c = %.1f: E(φ) − E(0°) = %s; минимум при φ = %g° (E = %.5f); размах %.2e (%.1e от |E|)   %.0f с' % (
            c, '  '.join('%g°: %+.5f' % (p, e - Es[0]) for p, e in zip(PHIS, Es)), PHIS[i], Es[i], max(Es) - min(Es), (max(Es) - min(Es)) / abs(Es[0]), time.time() - t0), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)
