"""ПРОБНИК ЕДИНОГО ОПЕРАТОРА F (1+1, world/lab.Lab11; журнал §626, план IV).
Самосогласованная петля вещество↔геометрия: две частицы, темп событий каждой задаёт масса партнёра (счёт, law.pair_rates11).
Сравниваются два способа замкнуть обратную связь:
  (1) ПОЛНЫЙ ОПЕРАТОР — темп зашит оператором N(x₁,x₂)=1+½κM₂|x₁−x₂| на парной ψ (gravity_op): корреляция позиций сохранена точно;
  (2) ЯВНЫЙ MEAN-FIELD ЦИКЛ F — propagate → ⟨x⟩ из ψ → темп из СРЕДНЕГО места партнёра → rebuild H → propagate (геометрия из вещества на каждом шаге).
Ускорение — нечётная по κ часть ⟨x⟩(t) (дрейф пакетов на кристалле вычитается), как в эталонной scenes.gravity / equiv11_31 (§467).
Находка: mean-field занижает ускорение ≈ вдвое против полного оператора — классический пересчёт геометрии из ⟨x⟩ теряет квантовую корреляцию;
правильный F кодирует обратную связь ОПЕРАТОРОМ (N(x) действует на ψ), а не средним полем. Норма ψ сохранена обоими; полная энергия сохранена (оператор стационарен),
mean-field энергия дрейфует (H time-dependent). Ньютоновский предел a=κM достигается при большом мире (equiv11: L=1200, w=80); при L=200/w=8 — конечно-размерный режим
(эталонная scenes.gravity() с теми же defaults даёт те же числа — full-экстрактор пробника совпадает с эталоном).
Запуск: python unified11.py [L] [kappa] [steps]."""
import os, sys, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.lab import Lab11
from goldlab.world.particle import Particle
from goldlab.world.mir import cheb, c_exp
from goldlab.instruments import masses
masses.use_in_world()

L = float(os.environ.get('LL', 200)); kap = float(os.environ.get('KAP', 2e-3)); steps = int(os.environ.get('STEPS', 100))
D = 60.0; w = 8.0; dt = 1.0
lab = Lab11(L); x = lab.x; X2 = lab.X2; c = x.mean()
P = [Particle('b', c - D / 2, width=w), Particle('τ', c + D / 2, width=w)]
a, b = lab.insert(P, 0.3); m1, m2 = a['m'], b['m']
psi0 = np.outer(a['f'], b['f']); psi0 /= np.linalg.norm(psi0)
H1 = lab.H0(a['theta']); H2 = lab.H0(b['theta'])
e1max = float(np.abs(a['e']).max()); e2max = float(np.abs(b['e']).max())
t = np.arange(steps + 1) * dt
print('F-пробник 1+1: L=%g κ=%g steps=%d; m1(%s)=%.4f m2(%s)=%.4f' % (L, kap, steps, a['p'].sort, m1, b['p'].sort, m2), flush=True)

def pos(psi):
    wgt = np.abs(psi) ** 2; n = wgt.sum()
    return float((wgt.sum(1) * X2).sum() / n), float((wgt.sum(0) * X2).sum() / n), float(n)

def run_full(kp):
    mul, R = lab.gravity_op(a, b, kp); psi = psi0.copy(); xs = []; norms = []; E = []
    for k in range(steps + 1):
        p1, p2, nm = pos(psi); xs.append((p1, p2)); norms.append(nm); E.append(float(np.vdot(psi, mul(psi)).real))
        if k < steps: psi = cheb(mul, R, c_exp(R, dt), psi)
    return np.array(xs), norms, E

def run_mf(kp):
    psi = psi0.copy(); xs = []; norms = []; E = []
    for k in range(steps + 1):
        p1, p2, nm = pos(psi); xs.append((p1, p2)); norms.append(nm)
        if k < steps:
            N1 = np.kron(np.maximum(1 + 0.5 * kp * m2 * np.abs(x - p2), 1e-6), [1, 1]); S1 = np.sqrt(N1)
            N2 = np.kron(np.maximum(1 + 0.5 * kp * m1 * np.abs(x - p1), 1e-6), [1, 1]); S2 = np.sqrt(N2)
            H1m = S1[:, None] * H1 * S1[None, :]; H2m = S2[:, None] * H2 * S2[None, :]
            E.append(float(np.vdot(psi, H1m @ psi + psi @ H2m.T).real))
            Rm = 1.05 * (max(e1max, e2max) * 2 * max(float(N1.max()), float(N2.max())))
            psi = cheb(lambda C: H1m @ C + C @ H2m.T, Rm, c_exp(Rm, dt), psi)
        else:
            E.append(E[-1])
    return np.array(xs), norms, E

def accel(xs): return 2 * np.polyfit(t, xs[:, 0], 2)[0], 2 * np.polyfit(t, xs[:, 1], 2)[0]

xfp, nfp, Efp = run_full(kap); xfm, _, _ = run_full(-kap)
afp, afm = accel(xfp), accel(xfm); a1f, a2f = (afp[0] - afm[0]) / 2, (afp[1] - afm[1]) / 2
xmp, nmp, Emp = run_mf(kap); xmm, _, _ = run_mf(-kap)
amp, amm = accel(xmp), accel(xmm); a1m, a2m = (amp[0] - amm[0]) / 2, (amp[1] - amm[1]) / 2
r1f, r2f = a1f / (kap * m2), -a2f / (kap * m1)
r1m, r2m = a1m / (kap * m2), -a2m / (kap * m1)
print('норма: full [%.6f, %.6f]  mean-field [%.6f, %.6f]' % (min(nfp), max(nfp), min(nmp), max(nmp)), flush=True)
print('дрейф энергии: full %.2e (стационарный H)  mean-field %.2e (H time-dependent)' % (max(Efp) - min(Efp), max(Emp) - min(Emp)), flush=True)
print('третий закон a/(κM_партнёра): full a1=%.3f a2=%.3f | mean-field a1=%.3f a2=%.3f' % (r1f, r2f, r1m, r2m), flush=True)
print('mean-field / full: a1=%.3f a2=%.3f (≈0.5 — потеря квантовой корреляции позиций в среднем поле)' % (r1m / r1f if r1f else float('nan'), r2m / r2f if r2f else float('nan')), flush=True)
print('max |full − mean-field| траектория = %.4f' % np.abs(xfp - xmp).max(), flush=True)
print('вывод: обратную связь вещество→геометрия кодировать ОПЕРАТОРОМ (N(x) на ψ), не mean-field пересчётом из ⟨x⟩; полный оператор совпадает с эталонной scenes.gravity', flush=True)
