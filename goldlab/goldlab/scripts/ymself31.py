"""САМОДЕЙСТВИЕ YM — петля Вильсона в поле из закрутки (§741, A6/C3; physics/nonab.py).
W(R,T)=Tr U(петля R×T)/4, V(R)=−log|W|/T — потенциал между цветовыми зарядами. Поле из геометрии среза (закрутка нормалей).
V(R) растёт с R — конфайнящая тенденция поля из закрутки; полный area-закон (линейный V=σR, струна) требует динамики YM
(сильная связь, Монте-Карло по конфигурациям) — открыто A6/C3. Здесь статическая петля в геометрическом поле.
§744 ЦВЕТНОЙ СЕКТОР: группа цвета = группа нормального расслоения, НЕ названа руками. Лист 3+1 в кристалле R^{1,9}
(10=4 толстых+6 тонких) → 6 нормалей → so(6) ≅ su(4) (киральный спинор = 4: r,g,b,лептон); выбор комплексной структуры
(лептонное направление |000⟩) → стабилизатор su(3)=8 (§79/k6_31/k4_31). Петли трёх видов в том же геометрическом поле:
полная SU(4), кварковая (блоки 3×3), лептонная (U₄₄) — прибор k4_31. Запуск: python ymself31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.linalg import expm, null_space
from goldlab.physics import nonab as NB
from goldlab.instruments.so10 import gammas, spin_rep, so_gens, chiral_P

h = NB.make_h('nonabelian', k=0.15, l=0.12, a=1.5)
def rect_loop(R, T, base=(0.0, 0.0)):
    bT, bx = base
    return [(bT, bx), (bT, bx + R), (bT + T, bx + R), (bT + T, bx), (bT, bx)]
V = {}
for R in (0.5, 1.0, 1.5, 2.0):
    U = NB.holonomy(h, rect_loop(R, 3.5), nsteps=50); W = np.trace(U).real / 4
    V[R] = -np.log(max(abs(W), 1e-12)) / 3.5
growth = V[2.0] / V[0.5]
print('ymself31 V(R) при T=3.5: ' + ' '.join('R=%.1f:%.4f' % (R, V[R]) for R in (0.5, 1.0, 1.5, 2.0)), flush=True)
print('ymself31 рост V(2)/V(0.5)=%.2f (конфайнящая тенденция; полный area-закон V=σR — динамика YM, открыто A6/C3)' % growth, flush=True)

# --- §744: группа цвета из нормального расслоения (6 тонких нормалей) + цветные петли в поле закрутки ---
Gm, m = gammas(6)                                   # 3 моды = 3 бита цвета, спинор 8
Pp, Pm = chiral_P(Gm)
e0 = np.zeros(8, complex); e0[0] = 1                # |000⟩ — пустое состояние битов цвета (лептон, синглет)
B = Pm if np.linalg.norm(Pm.conj().T @ e0) > 0.99 else Pp     # киральный блок, содержащий |000⟩ (4 состояния)
fock = [int(np.argmax(np.abs(B[:, j]))) for j in range(4)]
lep = fock.index(0)
B = B[:, [j for j in range(4) if j != lep] + [lep]]           # базис (r,g,b,лептон)
so6 = so_gens(6)
Sp = [B.conj().T @ spin_rep(A, Gm) @ B for A in so6]         # so(6) → su(4): киральный спинор = 4 цвета
rank = np.linalg.matrix_rank(np.array([S.ravel() for S in Sp]), tol=1e-8)
ah = max(np.abs(S + S.conj().T).max() for S in Sp); tr = max(abs(np.trace(S)) for S in Sp)
comm = [Sp[i] @ Sp[j] - Sp[j] @ Sp[i] for i in range(15) for j in range(i + 1, 15)]
closed = np.linalg.matrix_rank(np.array([S.ravel() for S in Sp + comm]), tol=1e-8)
psi = np.zeros(4, complex); psi[3] = 1              # лептонное направление = выбор комплексной структуры
Mstab = np.array([S @ psi for S in Sp]).T
dim3 = null_space(np.vstack([Mstab.real, Mstab.imag])).shape[1]
print('ymself31 группа из геометрии: 6 тонких нормалей → so(6)=%d образующих → киральный спинор 4 = su(4) (ранг %d, антиэрмитовость %.1e, след %.1e, замкнутость %d); выбор лептонного направления → стабилизатор su(3)=%d (цвет)' % (
    len(so6), rank, ah, tr, closed, dim3), flush=True)

h6 = NB.make_h6(k=0.15, l=0.12, a=1.5)
def color_loop(R, T, nsteps=50):
    path = [(0.0, 0.0, 0.0, 0.0), (0.0, R, 0.0, 0.0), (T, R, 0.0, 0.0), (T, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)]
    U4 = np.eye(4, dtype=complex); U3 = np.eye(3, dtype=complex); ul = 1.0 + 0j; gtt = 1e9
    for q0, q1 in zip(path[:-1], path[1:]):
        q0 = np.array(q0); dq = np.array(q1) - q0
        for s in range(nsteps):
            qm = q0 + (s + 0.5) / nsteps * dq
            A = NB.conn_n(h6, qm, 6)
            gtt = min(gtt, NB.frame_n(h6, qm, 6)[1][0, 0])
            S = B.conj().T @ spin_rep(-(A[0] * dq[0] + A[1] * dq[1]) / nsteps, Gm) @ B
            E = expm(S); U4 = E @ U4; U3 = E[:3, :3] @ U3; ul = E[3, 3] * ul
    return U4, U3, ul, gtt
Vq = {}; Vl = {}; V4 = {}; gmin = 1e9
for R in (0.5, 1.0, 1.5):
    U4, U3, ul, gtt = color_loop(R, 2.0); gmin = min(gmin, gtt)
    V4[R] = -np.log(max(abs(np.trace(U4).real / 4), 1e-12)) / 2.0
    Vq[R] = -np.log(max(abs(np.trace(U3).real / 3), 1e-12)) / 2.0
    Vl[R] = -np.log(max(abs(ul.real), 1e-12)) / 2.0
print('ymself31 цветной сектор (лист 3+1, 6 нормалей, T=2.0, лоренцевость min G_TT=%.3f): ' % gmin + ' '.join(
    'R=%.1f: SU(4)=%.4f кварки=%.4f лептон=%.4f' % (R, V4[R], Vq[R], Vl[R]) for R in (0.5, 1.0, 1.5)), flush=True)
print('ymself31 цвет из закрутки: группа so(6)≅su(4)=%d → стабилизатор лептона su(3)=%d выведена из ранга нормального расслоения (6 тонких) и выбора комплексной структуры, не HAND; кварковая петля растёт R=0.5→1.5: %.4f→%.4f (рост %.2f, конфайнящая тенденция); лептон без выбора тоже заперт (%.4f→%.4f, как k4_31 κ=0) — освобождает его выбор комплексной структуры; динамика YM на связях кристалла — открыто A6/C3' % (
    rank, dim3, Vq[0.5], Vq[1.5], Vq[1.5] / Vq[0.5], Vl[0.5], Vl[1.5]), flush=True)
