"""ЯНГ — МИЛЛС SU(3) на решётке счёта — конфайнмент из самодействия глюонов и закон для трёх кварков (§18; восстановлено из архива §742, A6/C3).
Решётка: три оси среза (куб — своя симметрия кристалла) + ось слоёв; евклидово чтение. Связи U∈SU(3), действие Вильсона β Σ(1−⅓Re tr U_□);
группа SU(3) и β — условия опыта (HAND). Конфайнмент не задаётся: струна должна появиться сама из самодействия.
Чтение: петли Вильсона кварк—антикварк W(R,T) и барионные (три плеча вдоль осей, ε на концах); V(R)=−ln W(T+1)/W(T).
Подгонка V=A+σR−e/R; барион σ₃ по длине Y (закон Y→1, закон Δ→0.866). Динамика YM (Монте-Карло heatbath) — самодействие поля.
Запуск: L=8 BETA=5.7 NTH=80 NCONF=20 python ym31.py."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.ym import ym_cold, ym_heatbath, ym_plaquette, ym_wilson, ym_smear, ym_reunit, ym_multihit, YM_PLAQ, YM_SIGMA, _dag

EPS = np.zeros((3, 3, 3))
for a, b, c, s in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]: EPS[a, b, c] = s

def baryon_loops(U, Rmax, Tmax, t_axis=3):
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
    T0 = time.time(); L = int(os.environ.get('L', '8')); beta = float(os.environ.get('BETA', '5.7')); nth = int(os.environ.get('NTH', '80')); nconf = int(os.environ.get('NCONF', '20'))
    nsk = int(os.environ.get('NSKIP', '5')); Rm = int(os.environ.get('RMAX', '5')); Tm = int(os.environ.get('TMAX', '5')); R3 = int(os.environ.get('R3', '3'))
    rng = np.random.default_rng(int(os.environ.get('SEED', '1'))); U = ym_cold(L); MH = int(os.environ.get('MH', '0'))
    for k in range(nth):
        U = ym_heatbath(U, beta, rng)
        if k % 20 == 19: U = ym_reunit(U)
    print('SU(3) решётка счёта %d⁴ β=%g: термализация %d; плакет %.4f (решёточная КХД %.4f)   %.0f с' % (L, beta, nth, ym_plaquette(U), YM_PLAQ.get(beta, float('nan')), time.time() - T0), flush=True)
    Ws, W3s, Ps = [], [], []
    for c in range(nconf):
        for k in range(nsk): U = ym_heatbath(U, beta, rng)
        U = ym_reunit(U); Us = ym_smear(U, int(os.environ.get('NAPE', '12')), 0.5)
        if MH > 0: Us[3] = ym_multihit(U, beta, rng, MH)[3]
        Ps.append(ym_plaquette(U)); Ws.append(ym_wilson(Us, Rm, Tm)); W3s.append(baryon_octants(Us, R3, Tm) if os.environ.get('OCT', '1') == '1' else baryon_loops(Us, R3, Tm))
    Ws = np.array(Ws); W3s = np.array(W3s); Pm = np.mean(Ps)
    def jack(f, X):
        full = f(X.mean(0)); js = np.array([f(np.delete(X, i, 0).mean(0)) for i in range(len(X))]); return full, np.sqrt((len(X) - 1) * ((js - js.mean(0)) ** 2).sum(0))
    Tf = int(os.environ.get('TFIT', '3'))
    Vq = lambda W: -np.log(np.maximum(W[1:, Tf + 1], 1e-30) / np.maximum(W[1:, Tf], 1e-30))
    V, dV = jack(Vq, Ws); Rs = np.arange(1, Rm + 1, dtype=float)
    ok = np.isfinite(V) & (dV < 0.2) & ((Rs >= 2) if MH > 0 else True); c = fitV(Rs[ok], V[ok], 1 / np.maximum(dV[ok], 1e-3))
    print('плакет ⟨P⟩=%.4f (эталон %.4f); V(R) R=1…%d: %s' % (Pm, YM_PLAQ.get(beta, float('nan')), Rm, ' '.join('%.3f±%.3f' % (a, b) for a, b in zip(V, dV))), flush=True)
    print('ym31 подгонка A+σR−e/R: σa²=%.4f (решёточная КХД ~%.3f), e=%.3f (Люшер π/12=0.262), A=%.3f; a√σ=%.3f   %.0f с' % (c[1], YM_SIGMA.get(beta, float('nan')), c[2], c[0], math.sqrt(max(c[1], 0)), time.time() - T0), flush=True)
    sig, e = c[1], c[2]
    T3 = int(os.environ.get('TFIT3', '2')); V3, dV3 = jack(lambda W: -np.log(np.maximum(W[1:, T3 + 1], 1e-30) / np.maximum(W[1:, T3], 1e-30)), W3s)
    R3s = np.arange(1, R3 + 1, dtype=float); LY = math.sqrt(6) * R3s; inv = 3 / (math.sqrt(2) * R3s)
    ok3 = np.isfinite(V3) & (dV3 < 0.3)
    if ok3.sum() >= 2:
        y = V3[ok3] + 0.5 * e * inv[ok3]; AY = np.stack([np.ones(ok3.sum()), LY[ok3]], 1); cY = np.linalg.lstsq(AY / dV3[ok3, None], y / dV3[ok3], rcond=None)[0]
        print('   барион σ₃/σ=%.3f (закон Y→1, Δ→0.866); σ_Δ/σ=%.3f (закон Δ→1)   %.0f с' % (cY[1] / sig, cY[1] * math.sqrt(6) / (1.5 * math.sqrt(2)) / sig, time.time() - T0), flush=True)
