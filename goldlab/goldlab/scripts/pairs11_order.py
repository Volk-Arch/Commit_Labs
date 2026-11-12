"""§470: рождение пар из моря в 1+1 на операторе порядка (а не на прогулке с монетой, §461). Цепочка из ядра (world/mir.py), нить замкнута в кольцо —
производная по счёту на замкнутой нити (её спектр k = 2πn/N), поле — поток через кольцо: k → k + Φ(t)/N, перепада потенциала нет (§469).
Масса β·θ: на всех событиях или на глубоких. Море — все состояния ниже нуля. После плавного включения и выключения пары — заселённость верхней зоны,
по конечному импульсу: рождённые тоннелем у k = 0 кончают с k ∈ (0, ΔK), перескочившие через край |k| = π (решётка) — с k ∈ (−π, −π + ΔK); полный сдвиг ΔK = E·T < π. Сверка — Швингер 1+1: пар на длину и время (E/2π)·e^{−πm²/E}.
Запуск: python pairs11_order.py N МАССА (все|глубокие) E1,E2,..."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import mir
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400; M = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3; KIND = sys.argv[3] if len(sys.argv) > 3 else 'все'
FIELDS = [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0.04,0.05,0.06,0.08,0.1').split(',')]
ECUT = float(os.environ.get('ECUT', 1.2)); RAMP = float(os.environ.get('RAMP', 12)); DK = float(os.environ.get('DK', 2.5)); DT = 0.25; BACK = os.environ.get('BACK', '0') == '1'   # полный сдвиг импульса E·T ≈ DK < π: рождённые у k = 0 кончают с k ∈ (0, DK), перескочившие через край — с k ∈ (−π, −π + DK)
x, s, r = mir.chain(N + 0.5); x, s = x[:N], s[:N]; k = mir.depth(s, r); mass = np.full(N, M) if KIND == 'все' else np.where(k >= 1, M, 0.0)
n = np.fft.fftfreq(N) * N; F = np.exp(-2j * np.pi * np.outer(np.arange(N), n) / N) / math.sqrt(N)          # базис волн на замкнутой нити
sx = np.array([[0, 1], [1, 0]], complex); sz = np.array([[1, 0], [0, -1]], complex)                          # Γ вдоль нити и β (как в order_op)
def H(phi):
    kk = 2 * np.pi * n / N + phi / N; kk = (kk + np.pi) % (2 * np.pi) - np.pi                                # производная по счёту: −i·d → k на (−π, π]
    D = (F * kk) @ F.conj().T; return np.kron(D, sx) + np.kron(np.diag(mass), sz)
e0, W0 = np.linalg.eigh(H(0.0)); gap = np.abs(e0).min(); sea = W0[:, e0 < 0]; up = W0[:, e0 > 0]; eu = e0[e0 > 0]
print('кольцо из %d событий, масса %.2f (%s), щель %.4f, море %d' % (N, M, KIND, gap, sea.shape[1]), flush=True)
rows = []
for Ef in FIELDS:
    R = int(RAMP / DT); T = max(0, int((DK / Ef - RAMP) / DT)); Et = np.array([math.sin(math.pi / 2 * min(t, T + 2 * R - 1 - t) / R) ** 2 if (t < R or t >= T + R) else 1.0 for t in range(T + 2 * R)]) * Ef
    if BACK: Et = np.concatenate([Et, -Et])                                                                   # туда и обратно: ∫E dt = 0, перескоки через край возвращаются
    Phi = 0.0; P = sea.copy()
    for t in range(len(Et)):
        e, W = np.linalg.eigh(H(Phi + Et[t] * DT * N / 2)); P = W @ (np.exp(-1j * e * DT)[:, None] * (W.conj().T @ P)); Phi += Et[t] * DT * N
    e1, W1 = np.linalg.eigh(H(Phi)); U = W1[:, e1 > 0]; Fk = np.kron(F, np.eye(2))                            # поле выключено, поток остался (калибровка): зоны H(Φ_кон)
    A = Fk.conj().T @ (U @ (U.conj().T @ P)); nk = (np.abs(A) ** 2).sum(1).reshape(N, 2).sum(1)               # число частиц по конечному импульсу
    kend = (2 * np.pi * n / N + Phi / N + np.pi) % (2 * np.pi) - np.pi; dk = Ef * (T + R) * DT
    phys = (kend > -0.4) & (kend < dk + 0.4); n_near = nk[phys].sum(); n_all = nk.sum(); Teff = (T + R) * DT
    if BACK: n_near, Teff = n_all, 2 * Teff                                                              # туда-обратно: считаем все пары, время — оба прохода
    pred = Ef / (2 * math.pi) * math.exp(-math.pi * gap ** 2 / Ef) * N * Teff; rows.append((Ef, n_near / (N * Teff)))
    print('   E = %.3f: пар от тоннеля %.4f (через край зоны %.4f); Швингер (E/2π)e^{−πm²/E}·N·T = %.4f; отношение %.3f' % (Ef, n_near, n_all - n_near, pred, n_near / pred), flush=True)
xs = np.array([1 / e for e, _ in rows]); ys = np.log([v / e for e, v in rows]); a = np.polyfit(xs, ys, 1)[0]
print('   наклон ln(Γ/E) по 1/E: %.3f; −π·щель² = %.3f (отношение %.3f)' % (a, -math.pi * gap ** 2, a / (-math.pi * gap ** 2)))
