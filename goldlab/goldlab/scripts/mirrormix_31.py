"""§378 (М-г): смешивание из лестницы копий и зеркала верха — два числа кристалла на все углы.
Из §376: перекрёстных мест между копиями ровно √(C_a·C_b) ⇒ амплитуда перехода между соседними поколениями — √(C_лёгкой/C_тяжёлой) по МЕСТАМ (часть 10), а не по массам с текстурой.
Низ: поколения 3, 2, 1 живут на копиях 0, 1, 2 ⇒ θ_d(3–2) = √(C₁/C₀) = 0.1833, θ_d(2–1) = √(C₂/C₁) = 0.1406.
Верх — зеркало (§349: t ↔ d, c ↔ s, u ↔ b): t живёт на копии 2, c — на 1, u — на 0 ⇒ θ_u(3–2) = √(C₂/C₁) = 0.1406, θ_u(2–1) = √(C₁/C₀) = 0.1833 — те же два числа наоборот.
Левые повороты «от тяжёлого» (как вся ортогонализация проекта): U = R₂₃·R₁₂; V = U_верх†·U_низ. Единственное, что не задано, — фаза между поворотами верха и низа для каждой пары
поколений (0 или четверть оборота, §360); перебираются все четыре. Контроль «сколько пробовали»: те же четыре фазы при другом порядке поворотов, по массам вместо мест и без зеркала —
32 варианта; считается, сколько из них дают V_us и V_cb в пределах 10 %."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.masses import C
from goldlab.instruments import masses as R
u, d, e, _ = R.model()
EXP = dict(us=0.2250, cb=0.0410, ub=0.00369, td=0.0086, ts=0.0403, J=3.08e-5)
def rot(i, j, s, ph=0.0):
    M = np.eye(3, dtype=complex); c = np.sqrt(1 - s * s); M[i, i] = M[j, j] = c; M[i, j] = s * np.exp(-1j * ph); M[j, i] = -s * np.exp(1j * ph); return M
def ckm(d21, d32, u21, u32, p21, p32, heavy_first=True):
    if heavy_first: Ud, Uu = rot(1, 2, d32) @ rot(0, 1, d21), rot(1, 2, u32, p32) @ rot(0, 1, u21, p21)
    else: Ud, Uu = rot(0, 1, d21) @ rot(1, 2, d32), rot(0, 1, u21, p21) @ rot(1, 2, u32, p32)
    V = Uu.conj().T @ Ud; J = np.imag(V[0, 1] * V[1, 2] * np.conj(V[0, 2]) * np.conj(V[1, 1]))
    A = np.abs(V); return dict(us=A[0, 1], cb=A[1, 2], ub=A[0, 2], td=A[2, 0], ts=A[2, 1], J=abs(J))
def amps(source, mirror):
    if source == 'места': d21, d32 = np.sqrt(C[2] / C[1]), np.sqrt(C[1] / C[0]); m21, m32 = np.sqrt(C[1] / C[0]), np.sqrt(C[2] / C[1])
    else: d21, d32 = np.sqrt(d[2] / d[1]), np.sqrt(d[1] / d[0]); m21, m32 = np.sqrt(d[1] / d[0]), np.sqrt(d[2] / d[1])
    if not mirror: m21, m32 = (np.sqrt(u[2] / u[1]), np.sqrt(u[1] / u[0])) if source == 'массы' else (d21, d32)
    return d21, d32, m21, m32
PH = [(0, 0), (np.pi / 2, 0), (0, np.pi / 2), (np.pi / 2, np.pi / 2)]
fmt = lambda r: '  '.join('%s %.4g (×%.2f)' % (k, r[k], r[k] / EXP[k]) for k in ('us', 'cb', 'ub', 'td', 'ts', 'J'))
if __name__ == '__main__':
    print('места копий C = %s ⇒ √(C₁/C₀) = %.4f, √(C₂/C₁) = %.4f' % (', '.join('%.3f' % c for c in C), np.sqrt(C[1] / C[0]), np.sqrt(C[2] / C[1])))
    print('ОСНОВНОЙ ВАРИАНТ: места, зеркало, «от тяжёлого»; фазы (2–1, 3–2):')
    a = amps('места', True)
    for p in PH: print('   (%3.0f°, %3.0f°): %s' % (np.degrees(p[0]), np.degrees(p[1]), fmt(ckm(*a, *p))))
    print('   опыт: us 0.2250, cb 0.0410, ub 0.00369, td 0.0086, ts 0.0403, J 3.08e-5')
    hits = []; tot = 0
    for src in ('места', 'массы'):
        for mir in (True, False):
            for hf in (True, False):
                for p in PH:
                    r = ckm(*amps(src, mir), *p, heavy_first=hf); tot += 1
                    if abs(r['us'] / EXP['us'] - 1) < .1 and abs(r['cb'] / EXP['cb'] - 1) < .1: hits.append((src, mir, hf, p, r))
    print('контроль: вариантов %d; V_us и V_cb оба в 10 %% — %d:' % (tot, len(hits)))
    for src, mir, hf, p, r in hits: print('   %s, %s, %s, фазы (%.0f°, %.0f°): ub ×%.2f, td ×%.2f, J ×%.2f' % (src, 'зеркало' if mir else 'без зеркала', 'от тяжёлого' if hf else 'от лёгкого', np.degrees(p[0]), np.degrees(p[1]), r['ub'] / EXP['ub'], r['td'] / EXP['td'], r['J'] / EXP['J']))
    s, t = np.sqrt(C[1] / C[0]), np.sqrt(C[2] / C[1])
    print('в одну строку: √(a² + b²) = %.4f ≈ V_us,  a − b = %.4f ≈ V_cb  (a = √(C₁/C₀), b = √(C₂/C₁))' % (np.hypot(s, t), s - t))
    print('зеркальное смешивание: готово')
