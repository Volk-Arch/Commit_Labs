"""«Мелькающие копии» (журнал `track31-doc` §189; мысль пользователя: члены Z₃-тройки, которых окно не пропускает, появляются в 4D, когда окно шевелится, и уходят обратно).
Шаг 1 на модели k = 4 тонких оси (две плоскости; плотно, без секторов): окно-шар тени радиуса r_b при том же алфавите {0, ±τ⁻¹, ±1, ±τ}. При r_b = R (наше окно) постоянный класс «все ±1»
не помещается (тень² 4 > R²); при r_b ≥ 2.05 — помещается («окно вздохнуло»). Тонкий оператор H(M) = H₀ − MΓ (Вильсон r = 1 — тот же прибор, что весь трек; 8-спинор = две копии
4-мерного). Печать: (1) индекс −½·Tr sign H(M) по сетке M для обоих окон — сколько семейств; (2) в точках MZ — нулевые моды перекрытия и их вес на классах: вершины (все ±τ), «все ±1»
(впущенная копия), середины рёбер, прочее."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from k10b_31 import dirac
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; K = int(os.environ.get('K', '4')); R0 = r_of_rho(0.24)
for rb in [float(x) if x != 'R' else R0 for x in os.environ.get('RBS', 'R,2.1').split(',')]:
    _, c, cp, I, w = thin_set_r(rb, k=K, rax=R0); Y = c[I]; n = len(I); ab = np.abs(Y)
    H0, G7, d = dirac(c, I, w, float(os.environ.get('WR', '1.0')))
    from worldgen31 import gammas
    Gg, _ = gammas(6); Gg = [np.array(g, complex) for g in Gg]; Z = 1j * Gg[K] @ Gg[K + 1] if K <= 4 else None   # копии 8-спинора: iΓ_KΓ_{K+1} = ±1 (неиспользуемые оси)
    if Z is not None:
        ez, Vz = la.eigh((Z + Z.conj().T) / 2); V = Vz[:, ez > 0]; B = np.kron(np.eye(n), V)
        H0 = B.conj().T @ (H0 @ B); G7 = B.conj().T @ (G7 @ B); d = V.shape[1]
    else:
        H0 = H0.toarray(); G7 = G7.toarray()
    print('   одна копия спинора: d = %d, Γ²−1 = %.1e, [H₀,Γ] симм. %.1e' % (d, np.abs(G7 @ G7 - np.eye(n * d)).max(), np.abs((H0 @ G7 + G7 @ H0)).max()), flush=True)
    cls = {'вершины (все ±τ)': (np.abs(ab - TAU) < 1e-6).all(1), 'все ±1': (np.abs(ab - 1) < 1e-6).all(1),
           'середины рёбер (один 0, прочие ±τ)': ((ab < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1),
           'одна ±1, прочие ±τ': ((np.abs(ab - 1) < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1)}
    print('окно r_b = %.3f: меток %d (%s); размер %d   %.0f с' % (rb, n, ', '.join('%s %d' % (k_, v.sum()) for k_, v in cls.items()), n * d, time.time() - T0), flush=True)
    Ms = np.arange(float(os.environ.get('LO', '0.5')), float(os.environ.get('HI', '9.01')), float(os.environ.get('STEP', '0.5'))); row = []
    for M in Ms:
        e, U = la.eigh(H0 - M * G7); S = (U * np.sign(e)) @ U.conj().T; A = G7 @ S; A = A + A.conj().T   # D†D = 2 + ΓS + SΓ ⇒ нули D ⟺ собственные A = −2
        ea = la.eigvalsh(A); nz = int((ea < -2 + 1e-7).sum()); row.append((M, nz, np.sort(ea + 2)[nz] if nz < len(ea) else 0))
    print('   нулей перекрытия по M (в скобках — следующий уровень D†D): %s   %.0f с' % ('  '.join('%.1f:%d(%.3f)' % r_ for r_ in row), time.time() - T0), flush=True)
    for M in [float(x) for x in os.environ.get('MZ', '').split(',') if x]:
        e, U = la.eigh(H0 - M * G7); S = (U * np.sign(e)) @ U.conj().T; _, sv, Wh = la.svd(np.eye(n * d) + G7 @ S); z = Wh[sv < 1e-6].conj().T
        if z.shape[1] == 0: print('   M = %.2f: нулевых мод нет (наименьшее сингулярное %.2e)' % (M, sv.min()), flush=True); continue
        dens = (np.abs(z.reshape(n, d, -1)) ** 2).sum(1)                                 # (n, моды)
        tot = dens.sum(1) / z.shape[1]
        print('   M = %.2f: нулевых мод %d; вес (в среднем на моду): %s; прочее %.3f   %.0f с' % (M, z.shape[1], ', '.join('%s %.3f' % (k_, tot[v].sum()) for k_, v in cls.items()),
              1 - sum(tot[v].sum() for v in cls.values()), time.time() - T0), flush=True)
print('мелькание: готово   %.0f с' % (time.time() - T0))
