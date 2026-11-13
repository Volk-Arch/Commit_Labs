"""Трек 3+1, показ: ход часов из счёта на изогнутом срезе в 3D (журнал `track31-doc` §21, §29; приборы instruments.bent: bent_world, clock_at).
Мир — вложенный Шварцшильд (M — условие опыта), часы неподвижных наблюдателей — счёт интервала до слоя t ≈ Δ (время Киллинга). Каждые часы — точка в шаре
около r₀; их замедление 1 − τ̂/Δ раскладываем по ячейкам. Рядом — теория 1 − √(1 − 2M/r) в тех же ячейках. Дыра — в стороне −x (центр r = 0)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.instruments.bent import bent_world, clock_at as clock

if __name__ == '__main__':
    T0 = time.time(); M = float(os.environ.get('M', '0.5')); rho = 8.0; h = 6.0; r0 = 8.0; Dt = 3.0; Rs = 2.5; seeds = [int(v) for v in os.environ.get('SEEDS', '0,1,2,3,4,5').split(',')]
    allc = []
    for sd in seeds:
        X = bent_world(M, r0, h, rho, sd); X = X[np.argsort(X[:, 0])]; c = clock(X, rho, r0, Dt, Rs); allc.append(c)
        print('мир %d: часов %d   %.0f с' % (sd, len(c), time.time() - T0), flush=True)
    C = np.vstack(allc); r, rat, P = C[:, 0], C[:, 1], C[:, 2:5]
    # калибровка шкалы счёта (общий множитель τ̂/Δ мира): по плоскому миру не берём — из самих часов, как в clock31: c₀ подгонки
    u = M / r; A = np.stack([np.ones(len(u)), -u], 1); co, *_ = np.linalg.lstsq(A, rat, rcond=None); slow = 1 - rat / co[0]
    th = 1 - np.sqrt(1 - 2 * M / r)
    nb = 10; edges = np.linspace(-Rs, Rs, nb + 1); idx = np.clip(((P - np.array([r0, 0, 0]) + Rs) / (2 * Rs) * nb).astype(int), 0, nb - 1)
    Vm = np.zeros((nb,) * 3); Vt = np.zeros((nb,) * 3); Nn = np.zeros((nb,) * 3)
    for (i, j, k), s_, t_ in zip(idx, slow, th): Vm[i, j, k] += s_; Vt[i, j, k] += t_; Nn[i, j, k] += 1
    ok = Nn > 0; Vm[ok] /= Nn[ok]; Vt[ok] /= Nn[ok]
    near, far = r < r0 - 1.0, r > r0 + 1.0
    print('часов %d (миров %d): замедление ближе к дыре (r < %.0f) %.4f ± %.4f, дальше (r > %.0f) %.4f ± %.4f; теория (Шварцшильд) %.4f / %.4f; κ_Φ = %.3f   %.0f с'
          % (len(C), len(seeds), r0 - 1, slow[near].mean(), slow[near].std() / math.sqrt(near.sum()), r0 + 1, slow[far].mean(), slow[far].std() / math.sqrt(far.sum()), th[near].mean(), th[far].mean(), co[1] / co[0], time.time() - T0), flush=True)
    if os.environ.get('VOLSAVE'): np.savez_compressed(os.environ['VOLSAVE'], Vm=Vm, Vt=Vt, Nn=Nn, P=P, slow=slow, th=th, r0=r0, Rs=Rs, M=M)
