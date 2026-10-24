"""Трек 3+1, показ: трубка поля Янга — Миллса — плотность действия глюонов вокруг неподвижных кварка и антикварка и трёх кварков бариона
(журнал `track31-doc` §29; машина `ym31`: SU(3) на решётке счёта, тепловая ванна).
Чтение: петля Вильсона W(x₀) (пара: R вдоль x; барион: три плеча R вдоль x, y, z, ε на концах) в каждом узле мира, пространственные связи сглажены (APE),
временные — как есть (multihit здесь не годится: он меняет связи, от которых зависят плакеты у линий). Плотность действия s(x) = Σ(1 − ⅓Re tr U_□) по плакетам
(электрическая — с осью слоёв, магнитная — пространственные). Корреляция C(r) = ⟨Σ W(x₀) s(x₀ + r)⟩/⟨Σ W⟩ − ⟨s⟩ на среднем слое петли (r_t = T/2) —
3D-карта поля: где между кварками глюонное поле сильнее вакуумного (C > 0 — плакеты дальше от 1, энергия поля). Печатаем профиль вдоль оси и поперёк."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import ym_cold, ym_heatbath, ym_reunit, ym_plaquette, ym_smear, _dag

EPS = np.zeros((3, 3, 3))
for a, b, c, s in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]: EPS[a, b, c] = s

def plaq_density(U):
    """s_E(x), s_B(x): 1 − ⅓Re tr U_□ по плакетам (μ, t) и (μ, ν) пространственным, среднее по ориентациям."""
    sE = 0; sB = 0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P = U[mu] @ np.roll(U[nu], -1, axis=mu) @ _dag(np.roll(U[mu], -1, axis=nu)) @ _dag(U[nu]); s = 1 - np.trace(P, axis1=-2, axis2=-1).real / 3
            if nu == 3: sE = sE + s / 3
            else: sB = sB + s / 3
    return sE, sB

def loops(Us, U, R, T):
    """W(x₀) пары (R вдоль оси 0) и бариона (плечи R вдоль 0, 1, 2) в каждом узле: пространственные — сглаженные Us, временные — U."""
    I3 = np.broadcast_to(np.eye(3, dtype=complex), U[0].shape); Lt = I3.copy()
    for t in range(T): Lt = Lt @ np.roll(U[3], -t, axis=3)
    S = []
    for ax in range(3):
        A = I3.copy()
        for r in range(R): A = A @ np.roll(Us[ax], -r, axis=ax)
        S.append(A)
    M = [S[ax] @ np.roll(Lt, -R, axis=ax) @ _dag(np.roll(S[ax], -T, axis=3)) for ax in range(3)]
    Wq = np.trace(M[0] @ _dag(Lt), axis1=-2, axis2=-1).real / 3
    W3 = np.einsum('abc,def,...ad,...be,...cf->...', EPS, EPS, M[0], M[1], M[2]).real / 6
    return Wq, W3

if __name__ == '__main__':
    T0 = time.time(); L = int(os.environ.get('L', '12')); beta = float(os.environ.get('BETA', '5.7')); nth = int(os.environ.get('NTH', '150')); nconf = int(os.environ.get('NCONF', '120'))
    R = int(os.environ.get('R', '4')); R3 = int(os.environ.get('R3', '3')); T = int(os.environ.get('T', '4')); nsk = int(os.environ.get('NSKIP', '4'))
    rng = np.random.default_rng(int(os.environ.get('SEED', '11'))); U = ym_cold(L)
    for k in range(nth):
        U = ym_heatbath(U, beta, rng)
        if k % 20 == 19: U = ym_reunit(U)
    acc = {}; tm = T // 2; T3 = int(os.environ.get('T3', '3')); add = lambda k, v: acc.__setitem__(k, acc.get(k, 0) + v)
    for c in range(nconf):
        for k in range(nsk): U = ym_heatbath(U, beta, rng)
        U = ym_reunit(U); Us = ym_smear(U, 12, 0.5); sE, sB = plaq_density(U)
        Wq, _ = loops(Us, U, R, T); _, W3 = loops(Us, U, R3, T3); FE, FB = np.fft.fftn(sE), np.fft.fftn(sB)
        for key, W, tt in (('q', Wq, tm), ('b', W3, T3 // 2)):
            FW = np.conj(np.fft.fftn(W))
            add(key + 'E', np.fft.ifftn(FW * FE).real[..., tt]); add(key + 'B', np.fft.ifftn(FW * FB).real[..., tt]); add(key + 'n', W.sum())   # Σ_x₀ W(x₀) s(x₀ + r)
        add('sE', sE.mean()); add('sB', sB.mean())
        if c % 20 == 19: print('   конфигураций %d   %.0f с' % (c + 1, time.time() - T0), flush=True)
    mE, mB = acc['sE'] / nconf, acc['sB'] / nconf
    E2 = {k: -(acc[k + 'E'] / acc[k + 'n'] - mE) for k in 'qb'}; B2 = {k: acc[k + 'B'] / acc[k + 'n'] - mB for k in 'qb'}   # евклидов знак: E² поля = −Δs_E
    Cq, C3 = E2['q'], E2['b']; ax = Cq[:, 0, 0]; perp = [Cq[R // 2, d % L, 0] for d in range(0, L // 2)]
    print('SU(3) %d⁴, β = %g, %d конф.: ⟨s_E⟩ = %.4f, ⟨s_B⟩ = %.4f; пара (R = %d, T = %d): E² вдоль оси (x = −2 … R + 2) %s; B² там же %s'
          % (L, beta, nconf, mE, mB, R, T, ' '.join('%+.4f' % v for v in np.r_[ax[-2:], ax[:R + 3]]), ' '.join('%+.4f' % v for v in np.r_[B2['q'][-2:, 0, 0], B2['q'][:R + 3, 0, 0]])), flush=True)
    print('   E² поперёк в середине (x = R/2, d = 0 …): %s; вне (середина мира) %+.4f; барион (R = %d, T = %d): E² в соединении %+.4f, в середине плеча %+.4f, вне %+.4f   %.0f с'
          % (' '.join('%+.4f' % v for v in perp), Cq[L // 2, L // 2, L // 2], R3, T3, C3[0, 0, 0], C3[R3 // 2, 0, 0], C3[L // 2, L // 2, L // 2], time.time() - T0), flush=True)
    if os.environ.get('VOLSAVE'): np.savez_compressed(os.environ['VOLSAVE'], Cq=Cq.astype(np.float32), C3=C3.astype(np.float32), Bq=B2['q'].astype(np.float32), R=R, R3=R3, L=L)
