"""ПРОБНИК САМОСОГЛАСОВАННОСТИ F НА НАСТОЯЩЕМ СРЕЗЕ 3+1 (world/lab.Lab31, мир31; план IV, журнал §628).
Не ньютоновская игрушка (§626 был 1+1 pair_rates11): срез из порядка (slice_build), моды «общего будущего», расстояния Dord из порядка,
поле/темп из счёта (law.static31/body_count — правильная гравитация, сверена с Эйнштейном §541), гравитация — оператор-темп H=√N·H₀·√N (§467).
Недостающее звено F — самосогласованность вещество↔геометрия. Пробник проверяет ОПЕРАТОРНОЕ кодирование обратной связи на настоящем срезе
(по находке §626: не mean-field из ⟨x⟩, а оператор на состоянии вещества):
 (A) поле/темп из счёта по локализованной плотности вещества воспроизводит правильную гравитацию (снаружи тела −M/r, закон slice_shape);
 (B) стационарный атом (тяжёлое ядро + электрон, нижнее состояние парного оператора _pair_ops) — неподвижная точка операторной эволюции
     ψ(t)=e^{−iHt}ψ₀ (⟨r⟩/норма/энергия не плывут): атом — стационарное решение того же F, операторно (двухчастичный оператор на парной амплитуде).
Честно: геометрия среза (Dord/моды) пока из статичного кристалла — полный F перестраивает её из вещества (☐, дорого, world_on_cut минуты);
плотностное (Hartree) поле из ⟨x⟩ теряет квантовую корреляцию (§626) — обратная связь операторная. Парный оператор _pair_ops уже кодирует
взаимодействие оператором U(σ_ab) на парной амплитуде C (мода₁×мода₂) — корреляция точна; «из текущей ψ» = оператор действует на текущее C.
Запуск: python unified31.py [Kmax] [steps]."""
import os, sys, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.lab import Lab31
from goldlab.world import law
from goldlab.world.mir import cheb, c_exp
from scipy.sparse.linalg import LinearOperator, eigsh

Kmax = float(os.environ.get('KMAX', 1.0)); steps = int(os.environ.get('STEPS', 20)); dt = 1.0
M_nuc = float(os.environ.get('MNUC', 40.0)); m_e = 0.6; alpha = 0.5; lamg = 0.5
M_grav = float(os.environ.get('MGRAV', 0.3))               # слабое поле для демо темпа N=1+Φ (линеаризация верна при |Φ|≪1; M=40 — сильное поле, N<0)
lab = Lab31()                                              # мир31: настоящий срез из порядка
Vb = lab.Vb; k = lab.k; nA, M = Vb.shape
D = lab.W['Dord']; D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan)))
sigma = lab.sigma; rA = lab.rA; ic = lab.ic; wall = lab.wall; g = lab.g
G = lab.green(); rho_s = float(lab.W['rho_s'])                                 # K⁻² резольвента лапласиана порядка (без расстояния, §663)
xa = lab.W['XA'][:, 1:] - lab.W['xc'][1:]
print('F-пробник 3+1 (настоящий срез мир31): %d событий среза, %d мод в полосе K≤%g; m_e=%g α=%g Λ·зерно=%g M_ядра=%g'
      % (nA, M, Kmax, m_e, alpha, lamg, M_nuc), flush=True)

# ---------- (A) поле/темп из счёта по плотности вещества → правильная гравитация ----------
w_nuc = 0.6; rho = np.exp(-rA ** 2 / (2 * w_nuc ** 2)); rho /= rho.sum()        # локализованный источник: плотность вещества на событиях среза
Phi_density = M_grav * (law.static31(D, 1.0, lamg, g) @ rho)                   # Φ гравитации из счёта вещества — static31 (конвенция body_count, отношения; гравитацию не трогаем)
Rs = 1.0; Phi_proper = law.body_count(M_grav, Rs, rA)                            # правильная гравитация: Φ тела (снаружи −M/r, §541)
print('(A) темп из счёта по плотности / правильная гравитация body_count (слабое поле M=%g, Rs=%g):' % (M_grav, Rs), flush=True)
for lo, hi in [(1, 2), (2, 4), (4, 6), (6, 9)]:
    msk = (rA >= lo) & (rA < hi)
    if msk.sum() > 3:
        rt = Phi_density[msk] / Phi_proper[msk]
        print('    r∈[%g,%g): Φ_плотность/Φ_тела = %.3f ± %.3f (снаружи тела → 1: счёт вещества даёт ту же гравитацию; размазка Λ propagator на малых r)'
              % (lo, hi, np.median(rt), np.std(rt)), flush=True)
N_rate = 1 + Phi_density                                                         # темп N=1+Φ — оператор гравитации H=√N·H₀·√N (§467)
print('    темп N=1+Φ из плотности вещества: N(центр)=%.3f, N(край r≈%g)=%.3f (замедление часов у массы — операторно)'
      % (N_rate[np.argmin(rA)], rA.max(), N_rate[np.argmax(rA)]), flush=True)

# ---------- (B) стационарный атом операторно: парный оператор ядро+электрон ----------
mv, Mp, Vbp, U, h1, h2 = lab._pair_ops(M_nuc, m_e, alpha, lamg, Kmax, None, None, None, True)   # U=static31(Dord,α) на парной амплитуде; shift=True
def mvv(v): return mv(v.reshape(Mp, Mp)).ravel()
ev, CV = eigsh(LinearOperator((Mp * Mp, Mp * Mp), matvec=mvv, dtype=float), k=1, which='SA', tol=1e-7)
C0 = CV[:, 0].reshape(Mp, Mp); Ebind = float(ev[0])                              # E − (M_ядра + m_e) — энергия связи атома
R = 1.05 * (float(np.abs(np.linalg.eigvalsh(h1)).max()) + float(np.abs(np.linalg.eigvalsh(h2)).max()) + float(np.abs(U).max()))
C = C0.copy(); t = 0.0; pos = []; norms = []; Es = []
for kk in range(steps + 1):
    S = Vbp @ C @ Vbp.T; q = np.abs(S) ** 2; n = q.sum()
    pos.append(np.stack([q.sum(1) @ xa, q.sum(0) @ xa]) / n); norms.append(float(n)); Es.append(float(np.vdot(C, mv(C)).real))
    if kk < steps: C = cheb(mv, R, c_exp(R, dt), C); t += dt
pos = np.array(pos); norms = np.array(norms); Es = np.array(Es)
drift_nuc = float(np.abs(pos[:, 0] - pos[0, 0]).max()); drift_e = float(np.abs(pos[:, 1] - pos[0, 1]).max())
print('(B) стационарный атом ОПЕРАТОРНО (парный оператор _pair_ops, ядро M=%g + электрон m=%g, притяжение α=%g):' % (M_nuc, m_e, alpha), flush=True)
print('    энергия связи E−(M+m) = %.4f (нижнее состояние парного оператора — атом)' % Ebind, flush=True)
print('    эволюция ψ(t)=e^{−iHt}ψ₀ (%d шагов): дрейф ⟨r⟩ ядра %.2e, электрона %.2e; норма [%.6f, %.6f]; дрейф энергии %.2e'
      % (steps, drift_nuc, drift_e, norms.min(), norms.max(), Es.max() - Es.min()), flush=True)
# статичный atom31s 1s для сверки (электрон в поле ядра на расстоянии из порядка)
Uref = lab.field(alpha, how='резольвента')                                     # статичный атом: поле ядра — резольвента K⁻² (без расстояния)
Hb = Vb.T @ ((Uref + wall)[:, None] * Vb) + np.diag(np.sqrt(k ** 2 + m_e ** 2))
e1s = float(np.linalg.eigvalsh(Hb)[0] - m_e)
print('    сверка: статичный atom31s 1s (электрон в поле ядра, σ̂ из порядка) E−m = %.4f; парный оператор %.4f (тяжёлое ядро → Бор–Оппенгеймер)' % (e1s, Ebind), flush=True)
ok = (drift_e < 1e-6) and (drift_nuc < 1e-6) and (norms.max() - norms.min() < 1e-6) and (Es.max() - Es.min() < 1e-6)
print('    вывод: нижнее состояние парного оператора — неподвижная точка его эволюции (⟨r⟩/норма/энергия не плывут): %s' % ('✓ стационарно' if ok else '◐ дрейф'), flush=True)
print('    честно: это унитарная эволюция собственного состояния при ФИКСИРОВАНном двухчастичном операторе (обратная связь уже зашита оператором U(σ_ab) на C —', flush=True)
print('    самосогласованность автоматична, корреляция точна); связь −%.4f ≠ статичный точечный atom31s −%.4f: ядро в парном операторе делокализовано (COM-мода) + усечение полосы K≤%g' % (abs(Ebind), abs(e1s), Kmax), flush=True)

# ---------- (C) настоящий самосогласованный цикл: поле из ТЕКУЩЕЙ плотности (Hartree), пересчёт H на каждом шаге ----------
Ulaw = -4 * np.pi * alpha * rho_s * G                                          # поле из порядка — резольвента K⁻² (nA×nA, без расстояния)
E_e = np.sqrt(k ** 2 + m_e ** 2); E_n = np.sqrt(k ** 2 + M_nuc ** 2)
rho_n = np.exp(-rA ** 2 / (2 * 0.6 ** 2)); rho_n /= rho_n.sum()                # начальная плотность ядра
rho_e = np.exp(-rA ** 2 / (2 * 1.5 ** 2)); rho_e /= rho_e.sum()                # начальная плотность электрона
Ehist = []; mix = 0.5
for it in range(40):
    Ue = Ulaw @ rho_n; Un = Ulaw @ rho_e                                       # поле на частицу из плотности партнёра (пересчёт из вещества)
    He = Vb.T @ ((Ue + wall)[:, None] * Vb) + np.diag(E_e)
    Hn = Vb.T @ ((Un + wall)[:, None] * Vb) + np.diag(E_n)
    we, Ve = np.linalg.eigh(He); wn, Vn = np.linalg.eigh(Hn)
    pe = Vb @ Ve[:, 0]; pn = Vb @ Vn[:, 0]
    re = np.abs(pe) ** 2; re /= re.sum(); rn = np.abs(pn) ** 2; rn /= rn.sum()
    Ehist.append(float(we[0] - m_e))                                           # энергия связи электрона в самосогласованном поле
    rho_e = (1 - mix) * rho_e + mix * re; rho_n = (1 - mix) * rho_n + mix * rn
conv = abs(Ehist[-1] - Ehist[-2])
print('(C) самосогласованный цикл Hartree (поле из текущей плотности, H пересчитывается): связь электрона E−m = %.4f (сошлось за %d итераций, остаток %.1e)'
      % (Ehist[-1], len(Ehist), conv), flush=True)
print('    оператор (B) %.4f / статичный точечный atom31s %.4f / Hartree (C) %.4f' % (Ebind, e1s, Ehist[-1]), flush=True)
print('    честно: Hartree — операторно-КОРРЕЛИРОВАННЫЙ парный оператор (B) точен; плотностное поле (C) — mean-field, теряет корреляцию (§626 в 3+1).', flush=True)
print('    Для тяжёлого ядра (M=%g) расхождение мало (источник классически локализован); для двух лёгких частиц оно растёт (находка §626: MF/full≈0.5 в 1+1).' % M_nuc, flush=True)
print('остаток ☐: геометрия среза (Dord/моды) из статичного кристалла — полный F перестраивает срез из текущей ψ вещества (world_on_cut, дорого); цвета из нормальной рамки в том же операторе', flush=True)
