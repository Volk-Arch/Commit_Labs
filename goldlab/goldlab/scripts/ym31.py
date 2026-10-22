"""Трек 3+1, блок 11: Янг — Миллс SU(3) на решётке счёта — конфайнмент из самодействия глюонов и закон для трёх кварков (журнал `track31-doc` §18).
Решётка: три оси среза (решётка счёта, куб — своя симметрия кристалла) + ось слоёв; евклидово чтение (прибор). Связи U ∈ SU(3), действие Вильсона β Σ(1 − ⅓Re tr U_□);
группа SU(3) и β — условия опыта (HAND). Конфайнмент не задаётся: в `baryon31` струна была символом (−Δ)⁻² из счёта, здесь она должна появиться сама.
Чтение: петли Вильсона кварк — антикварк W(R, T) и барионные петли (три плеча вдоль осей от узла-соединения, ε на концах) со сглаженными пространственными связями;
V(R) = −ln W(T + 1)/W(T). Подгонка: V = A + σR − e/R (кварк — антикварк); у бариона σ₃ при длине Y (сумма от точки Ферма) — закон Y даёт σ₃/σ = 1, закон Δ (σ/2 на пару) — 0.866."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import ym_cold, ym_heatbath, ym_plaquette, ym_wilson, ym_smear, ym_reunit, ym_multihit, YM_PLAQ, YM_SIGMA, _dag

EPS = np.zeros((3, 3, 3))
for a, b, c, s in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]: EPS[a, b, c] = s

def baryon_loops(U, Rmax, Tmax, t_axis=3):
    """W₃(R, T): узел-соединение x₀; плечи длины R вдоль осей 0, 1, 2 среза; на каждом плече M_k = S_k(t)·T(q_k)·S_k(t + T)†; W = εε M₁M₂M₃ / 6."""
    W = np.zeros((Rmax + 1, Tmax + 1)); I3 = np.broadcast_to(np.eye(3, dtype=complex), U[0].shape)
    Lt = [I3.copy()]
    for T in range(1, Tmax + 1): Lt.append(Lt[-1] @ np.roll(U[t_axis], -(T - 1), axis=t_axis))
    S = {ax: [I3.copy()] for ax in range(3)}
    for ax in range(3):
        for R in range(1, Rmax + 1): S[ax].append(S[ax][-1] @ np.roll(U[ax], -(R - 1), axis=ax))
    for R in range(1, Rmax + 1):
        for T in range(1, Tmax + 1):
            M = [S[ax][R] @ np.roll(Lt[T], -R, axis=ax) @ _dag(np.roll(S[ax][R], -T, axis=t_axis)) for ax in range(3)]
            W[R, T] = np.einsum('abc,def,...ad,...be,...cf->...', EPS, EPS, M[0], M[1], M[2]).real.mean() / 6
    return W

def reflect(U, ax):
    """отражение решётки x_ax → −x_ax (связи вдоль ax переворачиваются): та же конфигурация, другое плечо — восемь октантов для бариона."""
    V = np.flip(U, axis=1 + ax).copy(); V[ax] = _dag(np.roll(V[ax], -1, axis=ax)); return V

def baryon_octants(U, Rmax, Tmax):
    out = 0
    for sx in (0, 1):
        for sy in (0, 1):
            for sz in (0, 1):
                V = U
                for ax, sg in enumerate((sx, sy, sz)):
                    if sg: V = reflect(V, ax)
                out = out + baryon_loops(V, Rmax, Tmax)
    return out / 8

def fitV(Rs, V, w=None):
    A = np.stack([np.ones_like(Rs), Rs, -1 / Rs], 1); c = np.linalg.lstsq(A if w is None else A * w[:, None], V if w is None else V * w, rcond=None)[0]; return c

if __name__ == '__main__':
    T0 = time.time(); L = int(os.environ.get('L', '12')); beta = float(os.environ.get('BETA', '5.7')); nth = int(os.environ.get('NTH', '150')); nconf = int(os.environ.get('NCONF', '40'))
    nsk = int(os.environ.get('NSKIP', '5')); Rm = int(os.environ.get('RMAX', '6')); Tm = int(os.environ.get('TMAX', '6')); R3 = int(os.environ.get('R3', '4'))
    rng = np.random.default_rng(int(os.environ.get('SEED', '1'))); U = ym_cold(L); MH = int(os.environ.get('MH', '0'))
    for k in range(nth):
        U = ym_heatbath(U, beta, rng)
        if k % 20 == 19: U = ym_reunit(U)
    print('SU(3) на решётке счёта %d⁴, β = %g: термализация %d проходов; плакет %.4f (решёточная КХД %.4f)   %.0f с' % (L, beta, nth, ym_plaquette(U), YM_PLAQ.get(beta, float('nan')), time.time() - T0), flush=True)
    Ws, W3s, Ps = [], [], []
    for c in range(nconf):
        for k in range(nsk): U = ym_heatbath(U, beta, rng)
        U = ym_reunit(U); Us = ym_smear(U, int(os.environ.get('NAPE', '12')), 0.5)
        if MH > 0: Us[3] = ym_multihit(U, beta, rng, MH)[3]                                      # временные связи — среднее по своему окружению (R ≥ 2)
        Ps.append(ym_plaquette(U)); Ws.append(ym_wilson(Us, Rm, Tm)); W3s.append(baryon_octants(Us, R3, Tm) if os.environ.get('OCT', '1') == '1' else baryon_loops(Us, R3, Tm))
        if c % 10 == 9:
            print('   конфигураций %d   %.0f с' % (c + 1, time.time() - T0), flush=True)
            if os.environ.get('SAVE'): np.savez(os.environ['SAVE'], W=np.array(Ws), W3=np.array(W3s), P=np.array(Ps), L=L, beta=beta, MH=MH)
    Ws = np.array(Ws); W3s = np.array(W3s); Pm = np.mean(Ps); nb = len(Ws)
    if os.environ.get('SAVE'): np.savez(os.environ['SAVE'], W=Ws, W3=W3s, P=np.array(Ps), L=L, beta=beta, MH=MH)
    def jack(f, X):
        full = f(X.mean(0)); js = np.array([f(np.delete(X, i, 0).mean(0)) for i in range(len(X))]); return full, np.sqrt((len(X) - 1) * ((js - js.mean(0)) ** 2).sum(0))
    Tf = int(os.environ.get('TFIT', '3'))
    Vq = lambda W: -np.log(np.maximum(W[1:, Tf + 1], 1e-30) / np.maximum(W[1:, Tf], 1e-30))
    V, dV = jack(Vq, Ws); Rs = np.arange(1, Rm + 1, dtype=float)
    ok = np.isfinite(V) & (dV < 0.2) & ((Rs >= 2) if MH > 0 else True); c = fitV(Rs[ok], V[ok], 1 / np.maximum(dV[ok], 1e-3))
    print('плакет ⟨P⟩ = %.4f (эталон %.4f); V(R) кварк — антикварк, R = 1…%d (T = %d→%d): %s' % (Pm, YM_PLAQ.get(beta, float('nan')), Rm, Tf, Tf + 1, ' '.join('%.3f±%.3f' % (a, b) for a, b in zip(V, dV))), flush=True)
    print('   подгонка A + σR − e/R: σa² = %.4f (решёточная КХД ~%.3f), e = %.3f (струна Люшера π/12 = 0.262), A = %.3f; a√σ = %.3f   %.0f с'
          % (c[1], YM_SIGMA.get(beta, float('nan')), c[2], c[0], math.sqrt(max(c[1], 0)), time.time() - T0), flush=True)
    sig, e = c[1], c[2]
    T3 = int(os.environ.get('TFIT3', '2')); V3, dV3 = jack(lambda W: -np.log(np.maximum(W[1:, T3 + 1], 1e-30) / np.maximum(W[1:, T3], 1e-30)), W3s)
    Vq2, dVq2 = jack(lambda W: -np.log(np.maximum(W[1:, T3 + 1], 1e-30) / np.maximum(W[1:, T3], 1e-30)), Ws)
    R3s = np.arange(1, R3 + 1, dtype=float); LY = math.sqrt(6) * R3s; P2 = 1.5 * math.sqrt(2) * R3s; inv = 3 / (math.sqrt(2) * R3s)   # плечи вдоль x, y, z: стороны R√2
    print('барион (три плеча длины R = 1…%d вдоль осей среза, ε на концах; 8 октантов; T = %d→%d): V₃(R) = %s; кварк — антикварк при том же T: %s' % (R3, T3, T3 + 1, ' '.join('%.3f±%.3f' % (a, b) for a, b in zip(V3, dV3)), ' '.join('%.3f±%.3f' % (a, b) for a, b in zip(Vq2, dVq2))), flush=True)
    ok3 = np.isfinite(V3) & (dV3 < 0.3)
    if ok3.sum() >= 2:
        y = V3[ok3] + 0.5 * e * inv[ok3]                                                                     # кулоновская часть — половина пары (один глюон), из подгонки кварк — антикварк
        AY = np.stack([np.ones(ok3.sum()), LY[ok3]], 1); cY = np.linalg.lstsq(AY / dV3[ok3, None], y / dV3[ok3], rcond=None)[0]
        print('   σ₃ по длине Y (подгонка A + σ₃·L_Y): σ₃/σ = %.3f (закон Y → 1, закон Δ → 0.866); наклон по полупериметру: σ_Δ/σ = %.3f (закон Δ → 1)   %.0f с'
              % (cY[1] / sig, cY[1] * math.sqrt(6) / (1.5 * math.sqrt(2)) / sig, time.time() - T0), flush=True)
