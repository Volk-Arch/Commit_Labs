"""Движок мира, опыт 2 (Е2): столкновение с готовым атомом — пролёт протона мимо водорода, возбуждение 1s → 2s, 2p (журнал `track31-doc` §51).
Готовые предметы движка: «водород, нижние уровни» (1s, 2s, 2p×3 на решётке 80³, a₀ = 4ā). Протон летит по прямой R(t) = (b, 0, z₀ + vt), его поле — G той же
бесконечной решётки, заряд поделён между соседними узлами (облако в ячейке), без периодических образов (`engine31.coulomb_open`; Фурье-сдвиг с образами — PROJ=fourier); электрон ведётся теми же правилами (расщепление). В конце — населённости 2s и 2p (по чётности: 2s чётное, 2p нечётное).
Эталоны: тот же прибор — первый порядок теории возмущений на той же решётке и том же отрезке пути (a_n = −i∫⟨n|V_p(t)|1s⟩e^{iω_n t}dt);
непрерывный ориентир — дипольное приближение на всей прямой: P(2p) = (2κd/(vb))²ξ²[K₁(ξ)² + K₀(ξ)²], ξ = ωb/v, d = 0.7449a₀ (и то же на отрезке пути)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import engine31 as E
from scipy.special import k0, k1

if __name__ == '__main__':
    T0 = time.time(); N = int(os.environ.get('NE', '80')); m = 1.0; kap = float(os.environ.get('KAP', '0.25')); a0 = 1 / (m * kap)
    U, obj = E.load('Hlev', N, m, kap); built = False
    if U is None: U, obj = E.build_states(N, m, kap, k=5); built = True
    Ev = np.array(obj['E']); W = E.World(N, m, kap); V0 = W.V_nucleus(); X = W.X
    par = [float((U[..., i] * np.flip(np.roll(U[..., i], -1, axis=(0, 1, 2)), axis=(0, 1, 2))).sum()) for i in range(U.shape[-1])]   # чётность: ψ(−x) (решётка с узлом 0)
    n2 = [i for i in range(1, U.shape[-1]) if abs(Ev[i] - (-0.125 * m * kap ** 2)) < 0.15 * 0.125 * m * kap ** 2]          # уровни n = 2 (по энергии)
    # тройка 2p вырождена точно (симметрия куба), но решатель может найти не все три: достраиваем перестановками осей и ортонормируем
    P2 = [U[..., i] for i in n2 if par[i] < 0]; cand = [np.transpose(v, pm) for v in P2 for pm in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0))]
    Bm = np.array([c.ravel() for c in cand]).T; Uq, Sq, _ = np.linalg.svd(Bm, full_matrices=False); P2 = [Uq[:, k].reshape(W.sh) for k in range(int((Sq > 1e-6 * Sq[0]).sum()))]
    S2 = [U[..., i] for i in n2 if par[i] > 0]
    Ev2p = [float((v * W.H(V0)(v.ravel()).real.reshape(W.sh)).sum()) for v in P2]
    U = np.stack([U[..., 0]] + S2 + P2, -1); Ev = np.array([Ev[0]] + [Ev[i] for i in n2 if par[i] > 0] + Ev2p); par = [1.0] + [1.0] * len(S2) + [-1.0] * len(P2)
    i1 = 0; i2s = list(range(1, 1 + len(S2))); i2p = list(range(1 + len(S2), U.shape[-1]))
    print('предметы: «%s» %s (N = %d, a₀ = %.0fā): E = %s (Ридберг −%.6f; n = 2: −%.6f); чётность %s → 2s: %s, 2p: %s   %.0f с'
          % (obj['kind'], 'собраны сейчас' if built else 'взяты готовыми', N, a0, ' '.join('%.6f' % e for e in Ev), 0.5 * m * kap ** 2, 0.125 * m * kap ** 2,
             ' '.join('%+.2f' % p for p in par), i2s, i2p, time.time() - T0), flush=True)
    psi1 = U[..., i1].astype(complex); d = 128 * math.sqrt(2) / 243 * a0; Xf = X.astype(float)
    dl = math.sqrt(sum(float((U[..., j] * Xf[..., 0] * U[..., i1]).sum()) ** 2 for j in i2p))     # дипольный элемент 1s→2p на той же решётке
    print('диполь 1s→2p: на решётке %.4f a₀, в непрерывном %.4f a₀ (d²: отношение %.4f)' % (dl / a0, d / a0, (dl / d) ** 2), flush=True); om = Ev[i2p].mean() - Ev[i1]
    b = float(os.environ.get('B', '3')) * a0; z0 = -(N / 2 - 3); dt = float(os.environ.get('DT', '0.25'))
    for v in [float(x) * kap for x in os.environ.get('VS', '2,4').split(',')]:                          # скорость в атомных единицах v₀ = κ (ħ = m = 1)
        Ttot = 2 * abs(z0) / v; n = int(round(Ttot / dt)); psi = psi1.copy(); eT = np.exp(-1j * dt * W.T); a1 = np.zeros(U.shape[-1], complex); t = 0.0
        Vp = (lambda t: E.coulomb_open(W, (b, 0.0, z0 + v * t))) if os.environ.get('PROJ', 'open') == 'open' else (lambda t: E.coulomb_at(W, (b, 0.0, z0 + v * t)))
        Vc = V0 + Vp(0.0)
        for k in range(n):
            psi = np.exp(-0.5j * dt * Vc) * psi; psi = np.fft.ifftn(eT * np.fft.fftn(psi)); t += dt; Vc = V0 + Vp(t); psi = np.exp(-0.5j * dt * Vc) * psi
            Vt = Vc - V0; a1 += -1j * dt * np.array([np.exp(1j * (Ev[j] - Ev[i1]) * (t - Ttot / 2)) * float((U[..., j] * Vt * U[..., i1]).sum()) for j in range(U.shape[-1])])
        amp = np.array([complex((U[..., j] * psi).sum()) for j in range(U.shape[-1])])
        P2s = sum(abs(amp[j]) ** 2 for j in i2s); P2p = sum(abs(amp[j]) ** 2 for j in i2p); P1 = abs(amp[i1]) ** 2
        Q2s = sum(abs(a1[j]) ** 2 for j in i2s); Q2p = sum(abs(a1[j]) ** 2 for j in i2p)
        xi = om * b / v; Pdip = (2 * kap * d / (v * b)) ** 2 * xi ** 2 * (k1(xi) ** 2 + k0(xi) ** 2)
        ts = np.linspace(-Ttot / 2, Ttot / 2, 4001); Rz = v * ts; R3 = (b ** 2 + Rz ** 2) ** 1.5
        ax = np.trapezoid(kap * d * b / R3 * np.exp(1j * om * ts), ts); az = np.trapezoid(kap * d * Rz / R3 * np.exp(1j * om * ts), ts); Pwin = abs(ax) ** 2 + abs(az) ** 2
        print('v = %.1f v₀, b = %.0f a₀ (ξ = ωb/v = %.3f), путь |z| ≤ %.0fā: опыт — P(1s) = %.4f, P(2p) = %.5f, P(2s) = %.2e; тот же прибор (1-й порядок на решётке) — P(2p) = %.5f, P(2s) = %.2e (опыт/1-й порядок %.3f); '
              'дипольное приближение — на отрезке пути %.5f (с решёточным d: %.5f; 1-й порядок к нему %.3f), на всей прямой %.5f   %.0f с'
              % (v / kap, b / a0, xi, abs(z0), P1, P2p, P2s, Q2p, Q2s, P2p / Q2p, Pwin, Pwin * (dl / d) ** 2, Q2p / (Pwin * (dl / d) ** 2), Pdip, time.time() - T0), flush=True)
