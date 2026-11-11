"""§338–340: точная лестница поколений C(k), шесть масс низа и лептонов, верх, девять масс, нейтрино (текстура — `fam3_31`, §337).
Лестница: правило «6 + 2» (§318) без непрерывного предела. «Цвет 6» — метка в подмире k (|y′|² < R²τ⁻²ᵏ: 5917, 245, 13 меток); «слабый бит 2» — толстая тень события в одной слабой
плоскости в круге r_k² = R²τ⁻²ᵏ. У метки y толстые события заполняют 4-шар радиуса² R² − |y′|² (окно 10D общее), доля круга в 4-шаре P₁(u) = 2u − u², u = r_k²/(R² − |y′|²) ≤ 1.
C(k) = Σ_{y ∈ подмир k} P₁ — число мест поворота копии k (каждая метка считается один раз, доля событий — в шаре своей метки).
Модель: y_низ,лептон(k) = κ·C(k)·F(сорт, k); y_верх(k) = κ·(2/3)·10^(2−k)·C(k) (k = 0, 1, 2 — третье, второе, первое поколение). Подобрано: κ, масштаб M_C (или общий множитель
лептонов f), числа 2/3 и 10 у верха; C(k) выбран из ~15 точных счётов, третий обод — по τ/b.
Опыт: бегущие юкавы СМ (MS-bar, две петли) при M_Z … 10¹⁶ ГэВ — Antusch, Hinze, Saad, arXiv:2510.01312v2, табл. 2 и ур. 4 (ПДГ 2024); между узлами — по логарифму масштаба."""
import os, sys, numpy as np, scipy.linalg as la
from scipy.optimize import minimize_scalar
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from fam3_31 import tau, lt, R2, Nt, t2, Nk, rk, Li, cmat, Ftex
Fd, Fl = Ftex(-.5), Ftex(1.5)
P1 = lambda a, r2: (lambda u: 2 * u - u * u)(np.clip(a / r2, 0, 1))                    # доля 4-шара радиуса² r2 с плоскостью в круге радиуса² a
P4 = lambda a, r2: np.clip(a / r2, 0, 1) ** 2                                          # то же для 4-шара радиуса² a
def Cof(R2x=R2, fun=P1): return np.array([(Nt * (t2 < rk(k, R2x)) * fun(rk(k, R2x), R2x - t2)).sum() for k in range(3)])
C = Cof(); st = lambda p: '×%.2f, ×%.2f (τ^%.2f, τ^%.2f)' % (p[0] / p[1], p[1] / p[2], np.log(p[0] / p[1]) / lt, np.log(p[1] / p[2]) / lt)
lg = np.array([np.log10(91.188), 3, np.log10(3e3), 4, 5, 7, 9, 12, 16])                 # масштабы таблицы; столбцы: y_u y_c y_t y_d y_s y_b y_e y_μ y_τ
T = np.array([[7.04e-6, 3.56e-3, 0.967, 1.54e-5, 3.06e-4, 1.630e-2, 2.77713e-6, 5.85042e-4, 0.99378e-2], [6.15e-6, 3.11e-3, 0.8616, 1.35e-5, 2.68e-4, 1.401e-2, 2.8227e-6, 5.9465e-4, 1.0101e-2],
              [5.84e-6, 2.95e-3, 0.8242, 1.28e-5, 2.54e-4, 1.321e-2, 2.8402e-6, 5.9833e-4, 1.0163e-2], [5.54e-6, 2.80e-3, 0.7880, 1.22e-5, 2.42e-4, 1.246e-2, 2.8492e-6, 6.0022e-4, 1.0196e-2],
              [5.07e-6, 2.57e-3, 0.7309, 1.12e-5, 2.22e-4, 1.130e-2, 2.8637e-6, 6.0327e-4, 1.0248e-2], [4.39e-6, 2.22e-3, 0.6462, 0.97e-5, 1.93e-4, 0.961e-2, 2.8681e-6, 6.0421e-4, 1.0264e-2],
              [3.90e-6, 1.98e-3, 0.5838, 0.87e-5, 1.72e-4, 0.844e-2, 2.8508e-6, 6.0056e-4, 1.0201e-2], [3.37e-6, 1.71e-3, 0.5138, 0.75e-5, 1.50e-4, 0.719e-2, 2.7978e-6, 5.8939e-4, 1.0012e-2],
              [2.87e-6, 1.45e-3, 0.4454, 0.65e-5, 1.29e-4, 0.606e-2, 2.6935e-6, 5.6745e-4, 0.9639e-2]])
err = np.array([0.023, 0.018, 0.009, 0.015, 0.014, 0.009, 0.005, 0.005, 0.005])       # относительные ошибки (у лептонов — порог точности модели 0.5 %)
Y = lambda lm: np.exp(np.array([np.interp(lm, lg, np.log(T[:, j])) for j in range(9)]))
vMZ = 248.401; mMZ = T[0] * vMZ / np.sqrt(2) * 1e3                                      # бегущие массы при M_Z, МэВ
def six(lm, a, b, lad, flep=1.0):
    """низ и лептоны одной шкалой κ: модель = κ·лестница·F; возвращает κ, остатки опыт/модель (d s b e μ τ), χ², ск. отклонение"""
    y = Y(lm); l = np.log(y[3:] / np.concatenate([(lad * a)[::-1], flep * (lad * b)[::-1]])); w = 1 / err[3:] ** 2; k0 = (w * l).sum() / w.sum(); r = l - k0
    return np.exp(k0), np.exp(r), (r * r * w).sum(), np.sqrt((r * r).mean())
def bestMC(a, b, lad): return minimize_scalar(lambda lm: six(lm, a, b, lad)[2], bounds=(2.5, 16), method='bounded').x
def nine(lm, up, flep=1.0, a=None, b=None, lad=None):
    """девять масс одной шкалой: верх — заданный столбец up (третье, второе, первое), низ и лептоны — лестница·F"""
    a, b, lad = (Fd if a is None else a), (Fl if b is None else b), (C if lad is None else lad)
    l = np.log(Y(lm) / np.concatenate([up[::-1], (lad * a)[::-1], flep * (lad * b)[::-1]])); w = 1 / err ** 2; k0 = (w * l).sum() / w.sum(); r = l - k0
    return np.exp(k0), np.exp(r), (r * r * w).sum(), np.sqrt((r * r).mean())
k3 = np.array([2, 1, 0]); UP = (2 / 3) * 10.0 ** k3 * C

if __name__ == '__main__':
    print('лестница: C(k) = %.1f, %.3f, %.4f; ступени %s' % (C[0], C[1], C[2], st(C)))
    print('   для сравнения: число меток N_k %s; правило τ⁸ ×%.2f; 4-шар вместо круга %s; события без нормы на метку %s'
          % (st(Nk[:3].astype(float)), tau ** 8, st(Cof(fun=P4)), st(np.array([(Nt * (t2 < rk(k)) * P1(rk(k), R2 - t2) * (R2 - t2) ** 2).sum() for k in range(3)]))))
    print('шесть масс (d, s, b, e, μ, τ): подгоняются шкала κ и масштаб M_C; остатки опыт/модель')
    tp8 = np.array([tau ** 16, tau ** 8, 1.0]); s2 = (0, 1, -1)
    for nm, a, b, lad in (('τ⁸, диагональ, два обода (§316)', Ftex(-.5, s2, 'naive'), Ftex(1.5, s2, 'naive'), tp8), ('τ⁸, Шур, три обода', Fd, Fl, tp8),
                          ('C(k), диагональ, два обода', Ftex(-.5, s2, 'naive'), Ftex(1.5, s2, 'naive'), C), ('C(k), Шур, два обода', Ftex(-.5, s2), Ftex(1.5, s2), C), ('C(k), Шур, три обода', Fd, Fl, C)):
        lm = bestMC(a, b, lad); kap, r, chi, rms = six(lm, a, b, lad)
        print('   %-32s lg M_C = %5.2f | d s b %s | e μ τ %s | ск. %.1f %%, χ² = %.0f' % (nm + ':', lm, ' '.join('%.3f' % x for x in r[:3]), ' '.join('%.3f' % x for x in r[3:]), 100 * rms, chi))
    lmC = bestMC(Fd, Fl, C); kap, r6, chi6, rms6 = six(lmC, Fd, Fl, C); ok = [a for a in np.arange(6.5, 11.01, 0.01) if six(a, Fd, Fl, C)[2] < chi6 + 1]
    print('   лучший вариант: lg M_C = %.2f (χ² + 1: %.2f…%.2f), κ = %.4e (юкава на единицу C)' % (lmC, min(ok), max(ok), kap))
    print('общий множитель лептонов f на высоком масштабе (вместо M_C):')
    for lm in (10, 12, 13.57, 14.5, 16):
        f = minimize_scalar(lambda x: six(lm, Fd, Fl, C, x)[2], bounds=(0.8, 1.7), method='bounded').x; _, r, chi, rms = six(lm, Fd, Fl, C, f)
        print('   10^%-5.2f f = %.3f | d s b %s | e μ τ %s | ск. %.1f %%' % (lm, f, ' '.join('%.3f' % x for x in r[:3]), ' '.join('%.3f' % x for x in r[3:]), 100 * rms))
    print('верх: y_u(k)/C(k) по поколениям (третье, второе, первое), множитель q на поколение')
    for lm in (lmC, 12, 13.57, 16):
        y = Y(lm); ru = y[[2, 1, 0]] / C
        print('   10^%-5.2f y_u/C = %s | q = %.2f, %.2f | верх/низ(10) = %s' % (lm, ' '.join('%.3e' % x for x in ru), ru[0] / ru[1], ru[1] / ru[2], ' '.join('%.3f' % x for x in y[[2, 1, 0]] / (y[[5, 4, 3]] / Fd))))
    cu = (T[:, 1] / T[:, 0]).mean(); print('   инвариант бега c/u = %.1f ± 15 ⇒ q(2→1) = %.2f ± 0.30; правило τ¹²: c/u = %.0f; «зритель τ⁴»: q = %.2f' % (cu, cu / (C[1] / C[2]), tau ** 12, tau ** 4))
    print('девять масс: y_низ,лептон = κ·C(k)·F, y_верх = κ·(2/3)·10^(2−k)·C(k)')
    for lm, f in ((lmC, 1.0), (13.57, None)):
        if f is None: f = minimize_scalar(lambda x: nine(lm, UP, x)[2], bounds=(0.8, 1.7), method='bounded').x
        kap9, r, chi, rms = nine(lm, UP, f)
        print('   10^%.2f, f = %.3f, κ = %.4e: опыт/модель u c t %s | d s b %s | e μ τ %s | ск. %.1f %%, худшее %.1f %%' % (lm, f, kap9, ' '.join('%.3f' % x for x in r[:3]),
              ' '.join('%.3f' % x for x in r[3:6]), ' '.join('%.3f' % x for x in r[6:]), 100 * rms, 100 * np.abs(np.log(r)).max()))
        if f == 1.0: print('      массы при M_Z, МэВ (опыт → модель): ' + '; '.join('%s %.4g → %.4g' % (q_, m_, m_ / x) for q_, m_, x in zip('u c t d s b e μ τ'.split(), mMZ, r)))
    print('   другие формы верха (ск. отклонение девяти масс при 10^%.2f без множителя / при 10^13.57 с множителем f):' % lmC)
    for nm, up in (('(2/3)·10^(2−k)·C', UP), ('(2/3)·π^(2(2−k))·C', (2 / 3) * np.pi ** (2 * k3) * C), ('(2/3)·(3τ⁴/2)^(2−k)·C', (2 / 3) * (1.5 * tau ** 4) ** k3 * C), ('τ^(4(2−k))·C — «зритель τ⁴» (§318)', tau ** (4.0 * k3) * C)):
        a = nine(lmC, up); f = minimize_scalar(lambda x: nine(13.57, up, x)[2], bounds=(0.7, 1.8), method='bounded').x; b = nine(13.57, up, f)
        print('      %-36s %.1f %% (худшее %.0f %%) / %.1f %% (худшее %.0f %%)' % (nm, 100 * a[3], 100 * np.abs(np.log(a[1])).max(), 100 * b[3], 100 * np.abs(np.log(b[1])).max()))
    a = min((nine(lm, np.array([tau ** 24, tau ** 12, 1.0]), 1.0, Ftex(-.5, s2, 'naive'), Ftex(1.5, s2, 'naive'), tp8)[3], lm) for lm in np.arange(3, 16.01, 0.25))
    print('      формула §292–316 (τ¹², τ⁸, диагональ, два обода), лучший масштаб 10^%.1f: %.0f %%' % (a[1], 100 * a[0]))
    Fq = Ftex(0.25); print('   часть 15 у верха с клебшем +1/4 и ступенью τ¹²: c/u = %.0f (опыт 506), t/c = %.0f (опыт %.0f при M_C)' % (tau ** 12 * Fq[1] / Fq[2], tau ** 12 * Fq[0] / Fq[1], Y(lmC)[2] / Y(lmC)[1]))
    print('устойчивость: R² в пределах того же набора меток (3.000 < R² < 3.146); раздел иерархии между левым и правым состоянием')
    for R2x in (3.001, 3.06, R2, 3.145):
        c = Cof(R2x); lm = bestMC(Fd, Fl, c); print('   R² = %.4f: ступени C ×%.2f, ×%.2f | lg M_C = %.2f, ск. %.2f %%' % (R2x, c[0] / c[1], c[1] / c[2], lm, 100 * six(lm, Fd, Fl, c)[3]))
    def exact(kap, dL, dR): return la.svdvals(np.diag(dL) @ (Li @ cmat(kap) @ Li.T) @ np.diag(dR)) / (dL * dR)
    thin, thick = Nk[:3] / Nk[0], C / Nk[:3]; sq = np.sqrt(C / C[0])
    for nm, a, b in (('предел Шура', Fd, Fl), ('поровну (√C у каждого)', exact(-.5, sq, sq), exact(1.5, sq, sq)), ('тонкое у одного, толстое у другого', exact(-.5, thin, thick), exact(1.5, thick, thin))):
        lm = bestMC(a, b, C); _, r, chi, rms = six(lm, a, b, C); print('   %-36s F_л = %s | e μ τ %s | ск. %.1f %%' % (nm + ':', ' '.join('%.3f' % x for x in b), ' '.join('%.3f' % x for x in r[3:]), 100 * rms))
    print('нейтрино (качели; дираковская часть = верх, правые ∝ τ^(−20k), §295, §323): m₃/m₂ = (t/c)²/τ²⁰, m₂/m₁ = (c/u)²/τ²⁰')
    for lm in (lmC, 12, 14):
        y = Y(lm); r32 = (y[2] / y[1]) ** 2 / tau ** 20; r21 = (y[1] / y[0]) ** 2 / tau ** 20; m3 = np.sqrt(2.507e-3); m2 = m3 / r32; m1 = m2 / r21
        print('   t/c при 10^%.2f: m₃/m₂ = %.2f, m₂/m₁ = %.1f ⇒ m = %.1f, %.2f, %.2f мэВ; Δm²₂₁ = %.2f·10⁻⁵ эВ² (опыт 7.41 ± 0.21), Σ = %.0f мэВ' % (lm, r32, r21, m3 * 1e3, m2 * 1e3, m1 * 1e3, (m2 * m2 - m1 * m1) * 1e5, (m1 + m2 + m3) * 1e3))
    print('массы 11 нояб.: готово')
