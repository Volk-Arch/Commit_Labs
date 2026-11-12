"""Блок 7 (релятивистский Лэмб), часть «поляризация вакуума»: отклик моря Дирака на решётке счёта на внешний заряд — Π(q) против Юлинга (журнал `track31-doc` §36).
Море — знак спектра свободного H(p) = α·p + βm (как во всех опытах 3+1: точный импульс решётки, p в зоне [−π, π)³ в единицах 1/ā; p + q — по модулю зоны).
Статический отклик заряда на потенциал: χ(q) = −(2/V) Σ_p Tr[P₋(p) P₊(p + q)] / (E(p) + E(p + q)), Tr[P₋P₊′] = 1 − (p·p′ + m²)/(EE′) (4×4, оба спина).
Вакуум — изолятор: χ ∝ q² у нуля, Π(q) = 4πα|χ(q)|/q² → константа (перенормировка заряда, логарифм от полосы); Π_R(q) = Π(q) − Π(0) — физическая часть.
Эталон (Юлинг, один контур): Π_R(q) = (2α/π)∫₀¹ x(1 − x) ln(1 + x(1 − x)q²/m²) dx; у малых q — (α/π) q²/(15m²) (это и есть сдвиг 2s: −(4/15)(α/π)(Zα)⁴m/n³,
у водорода −27.13 МГц); у больших — (α/3π) ln(q²/m²) − 5α/9π (бег константы: коэффициент 1/3π на один заряженный фермион).
Контроль — соседская разность sin p (8 удвоителей): бег обязан выйти в 8 раз сильнее. Π(0) против ln(π/ā m) — заряд «перенормирован» шагом решётки."""
import os, sys, math, time, numpy as np

def chi(q, m, N, kin='exact', r=1.0):
    """χ(q) для q вдоль x (q — кратно 2π/N), решётка N³ по зоне. kin: 'exact' — точный импульс (рвётся на краю зоны, нелокален); 'naive' — sin p (8 удвоителей);
    'wilson' — sin p и масса m + rΣ(1 − cos p) (локальный, удвоители тяжёлые — как оператор порядка с ближайшим слоем, §35)."""
    p = 2 * math.pi * (np.arange(N) - N // 2) / N; nq = int(round(q * N / (2 * math.pi)))
    X, Y, Z = np.meshgrid(p, p, p, indexing='ij')
    if kin == 'exact': sx, sy, sz, M = X, Y, Z, m + 0 * X
    else: sx, sy, sz = np.sin(X), np.sin(Y), np.sin(Z); M = m + (r * (3 - np.cos(X) - np.cos(Y) - np.cos(Z)) if kin == 'wilson' else 0 * X)
    E = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2 + M ** 2)
    sx2, M2, E2 = (np.roll(A, -nq, axis=0) for A in (sx, M, E))                                  # p + q по модулю зоны (сдвиг сетки на nq узлов)
    tr = 1 - (sx * sx2 + sy * sy + sz * sz + M * M2) / (E * E2)                                   # sy, sz не меняются при сдвиге вдоль x
    return -2 * np.mean(tr / (E + E2))

def uehling(q, m):
    x = np.linspace(0, 1, 4001); w = x * (1 - x); return (2 / math.pi) * np.trapezoid(w * np.log1p(w * q * q / (m * m)), x)   # в единицах α

if __name__ == '__main__':
    T0 = time.time(); N = int(os.environ.get('NP', '128')); ms = [float(v) for v in os.environ.get('MS', '0.2,0.1').split(',')]
    for m in ms:
        qs = 2 * math.pi * np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32]) / N; qs = qs[qs < 2.0]
        q0 = 2 * math.pi / N
        res = {}
        for kin in ('exact', 'naive', 'wilson'):
            c = [abs(chi(q, m, N, kin)) for q in qs]; P = [4 * math.pi * ci / q ** 2 for ci, q in zip(c, qs)]   # Π/α
            res[kin] = np.array(P)
        ex0 = lambda P: P[0] - (P[1] - P[0]) * qs[0] ** 2 / (qs[1] ** 2 - qs[0] ** 2)              # Π(0): прямая по q² через две наименьшие точки (без эталона)
        P0e = ex0(res['exact']); P0n = ex0(res['naive']); P0w = ex0(res['wilson'])
        Re = P0e - res['exact']; Rn = P0n - res['naive']; Rw = P0w - res['wilson']; U = np.array([uehling(q, m) for q in qs])   # знак: Π_R > 0 — связь растёт на малых расстояниях
        print('m = %g/ā (комптоновская длина %.0f шагов), сетка зоны %d³: Π(0)/α — точный импульс %.4f, соседская %.4f, Вильсон %.4f; (1/3π)·2ln(π/m) = %.4f   %.0f с'
              % (m, 1 / m, N, P0e, P0n, P0w, 2 * math.log(math.pi / m) / (3 * math.pi), time.time() - T0), flush=True)
        print('   q/m: %s' % ' '.join('%.2f' % (q / m) for q in qs), flush=True)
        print('   Π_R/α — решётка (точный импульс): %s' % ' '.join('%.5f' % v for v in Re), flush=True)
        print('   Π_R/α — Юлинг:                    %s' % ' '.join('%.5f' % v for v in U), flush=True)
        print('   Π_R/α — соседская (8 удвоителей): %s; отношение к Юлингу на q/m ≥ 2: %s' % (' '.join('%.5f' % v for v in Rn), ' '.join('%.2f' % (a / b) for a, b, q in zip(Rn, U, qs) if q / m >= 2)), flush=True)
        print('   Π_R/α — Вильсон (1 лёгкая + тяжёлые): %s; отношение к Юлингу: %s' % (' '.join('%.5f' % v for v in Rw), ' '.join('%.2f' % (a / b) for a, b in zip(Rw, U))), flush=True)
        sm = (qs / m) <= 1.6
        if sm.sum() >= 2:
            cl = np.polyfit((qs[sm] / m) ** 2, Rw[sm] * math.pi, 1)[0]; cu = np.polyfit((qs[sm] / m) ** 2, U[sm] * math.pi, 1)[0]
            print('   малые q (Вильсон): Π_R ≈ c·(α/π)·q²/m² — решётка c = %.4f, Юлинг тем же отбором точек %.4f (точно 1/15 = %.4f) → сдвиг 2s водорода −27.13 МГц × %.3f = %.2f МГц'
                  % (cl, cu, 1 / 15, cl / cu, -27.13 * cl / cu), flush=True)
        big = (qs / m) >= 3
        if big.sum() >= 2:
            sl = np.polyfit(np.log((qs[big] / m) ** 2), Rw[big], 1)[0]; se = np.polyfit(np.log((qs[big] / m) ** 2), Re[big], 1)[0]; su = np.polyfit(np.log((qs[big] / m) ** 2), U[big], 1)[0]; sn = np.polyfit(np.log((qs[big] / m) ** 2), Rn[big], 1)[0]
            print('   большие q: наклон по ln(q²/m²) — Вильсон %.4f, Юлинг (те же точки) %.4f, асимптота 1/3π = %.4f; соседская %.4f (= %.2f × Юлинг); точный импульс %.4f' % (sl, su, 1 / (3 * math.pi), sn, sn / su, se), flush=True)
    print('   %.0f с' % (time.time() - T0), flush=True)
