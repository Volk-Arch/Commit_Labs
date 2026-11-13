"""§380: смешивание нейтрино из «вакуума без метки» + лестницы копий заряженных лептонов — полная проверка.
Гипотеза. Пустое состояние ν^c = 00000 (вакуумная пара, П6) не несёт ни одного бита — ни цвета, ни слабых плоскостей, значит и метки поколения (копии). Поэтому один массовый
вектор лёгких нейтрино — демократический (1, 1, 1)/√3 (вакуум одинаково связан со всеми тремя поколениями). Два других столбца должна задать симметрия, оставляющая (1, 1, 1) на месте:
перестановка двух поколений Z₂. Стандартная — μ ↔ τ (2 ↔ 3); у кристалла своя — ЗЕРКАЛО (§349: копия k ↔ 2 − k, поколение 1 ↔ 3). Столбцы: демократический, антисимметричный
по Z₂, симметричный (ортогональный обоим). Заряженные лептоны — как низ: U_e = R₂₃(a)R₁₂(b), a = √(C₁/C₀), b = √(C₂/C₁) (§378), фазы 0/90° для пар 2–1 и 3–2.
PMNS = U_e†·U_ν. Массы нейтрино — автомат (отношение Δm² 0.0283), углы на них не влияют.
Сборка Б (полная, по П6: дирак ν = верх): PMNS = U_e†·U_D·U_вакуум — «лептонная CKM» §378 на трибимаксимальном вакууме; сборка А — без U_D (контроль).
Контроль «сколько пробовали»: Б — 3 перестановки Z₂ × 6 назначений столбцов = 18; А — ещё × 4 фазы U_e = 72; попадание — все три угла в 15 %.
Опыт (NuFIT 5.x, нормальная иерархия): θ₁₂ 33.4 ± 0.8°, θ₂₃ 49 ± 1.3°, θ₁₃ 8.6 ± 0.1°."""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.masses import C
from mirrormix_31 import rot
a, b = np.sqrt(C[1] / C[0]), np.sqrt(C[2] / C[1]); EXP = (33.4, 49.0, 8.6)
def columns(pair):
    """демократический, антисимметричный и симметричный по перестановке pair (индексы 0, 1, 2 = поколения 1, 2, 3)"""
    dem = np.ones(3) / np.sqrt(3); i, j = pair; anti = np.zeros(3); anti[i], anti[j] = 1, -1; anti /= np.sqrt(2)
    sym = np.cross(dem, anti); return {'демокр.': dem, 'антисимм.': anti, 'симм.': sym / np.linalg.norm(sym)}
def angles(P):
    s13 = abs(P[0, 2]); c13 = np.sqrt(1 - s13 ** 2); return np.degrees(np.arcsin(abs(P[0, 1]) / c13)), np.degrees(np.arcsin(abs(P[1, 2]) / c13)), np.degrees(np.arcsin(s13))
def Ue(p21, p32): return rot(1, 2, a, p32) @ rot(0, 1, b, p21)
UD = rot(1, 2, b, 0.0) @ rot(0, 1, a, np.pi / 2)                                 # дираковский поворот нейтрино = верх (§378, П6)
def jarlskog(P): return np.imag(P[0, 1] * P[1, 2] * np.conj(P[0, 2]) * np.conj(P[1, 1]))
PAIRS = {'зеркало 1 ↔ 3 (кристалл)': (0, 2), 'μ ↔ τ, 2 ↔ 3 (стандарт)': (1, 2), 'e ↔ μ, 1 ↔ 2': (0, 1)}
PH = [(0, 0), (np.pi / 2, 0), (0, np.pi / 2), (np.pi / 2, np.pi / 2)]
if __name__ == '__main__':
    print('a = √(C₁/C₀) = %.4f (%.2f°), b = √(C₂/C₁) = %.4f (%.2f°)' % (a, np.degrees(np.arcsin(a)), b, np.degrees(np.arcsin(b))))
    VL = Ue(np.pi / 2 * 0, 0).conj().T @ UD
    print('лептонная «CKM» U_e†·U_D (как кварковая в §378): |V_12| %.4f, |V_23| %.4f, |V_13| %.4f' % tuple(abs(VL[i, j]) for i, j in ((0, 1), (1, 2), (0, 2))))
    allrows = []
    for asm in ('Б: U_e†·U_D·U_вакуум (полная сборка)', 'А: U_e†·U_вакуум (без дираковского поворота)'):
        rows = []
        for pn, pair in PAIRS.items():
            col = columns(pair)
            for perm in itertools.permutations(col):
                Unu = np.stack([col[k] for k in perm], 1)
                for ph in (PH if asm.startswith('А') else [(0, 0)]):
                    P = (VL if asm.startswith('Б') else Ue(*ph).conj().T) @ Unu
                    with np.errstate(invalid='ignore'): t = angles(P)
                    ok = not np.any(np.isnan(t)) and all(abs(x / y - 1) < .15 for x, y in zip(t, EXP)); rows.append((pn, perm, ph, t, ok, P))
        hits = [r for r in rows if r[4]]; allrows += rows
        print('%s: вариантов %d, все три угла в 15 %% — %d' % (asm, len(rows), len(hits)))
        for pn, perm, ph, t, ok, P in hits:
            print('   %-26s ν₁, ν₂, ν₃ = %s: θ₁₂ %.1f°  θ₂₃ %.1f°  θ₁₃ %.2f°;  |J| = %.4f, |sin δ_CP| = %.2f (знак — от ориентации четверти оборота)' % (pn, ', '.join(perm), *t, abs(jarlskog(P)), abs(jarlskog(P)) / np.prod([np.sin(np.radians(x)) * np.cos(np.radians(x)) for x in t[:2]]) / (np.cos(np.radians(t[2])) ** 2 * np.sin(np.radians(t[2]))) ))
    tb = [r for r in allrows if r[0].startswith('μ') and r[1] == ('симм.', 'демокр.', 'антисимм.')]
    print('стандартный трибимаксимальный (μ ↔ τ, ν₂ — демократический) во всех сборках:')
    for pn, perm, ph, t, ok, P in tb: print('   фазы (%.0f°, %.0f°): θ₁₂ %.1f°  θ₂₃ %.1f°  θ₁₃ %.2f°%s' % (np.degrees(ph[0]), np.degrees(ph[1]), *t, '   ← все три в 15 %' if ok else ''))
    print('всего вариантов %d; попаданий %d' % (len(allrows), sum(r[4] for r in allrows)))
    print('опыт: θ₁₂ 33.4°, θ₂₃ 49°, θ₁₃ 8.6°')
    print('вакуум без метки: готово')
