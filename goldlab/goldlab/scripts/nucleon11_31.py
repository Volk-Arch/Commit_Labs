"""§370: нуклон в 1+1 — барион и мезон SU(3) (и SU(2)) тензорными цепочками на кристалле и однородно, к пределу мелкого шага (тот же гамильтониан, что `qcd11_31`/`qcdmps_31`).
Мезон — первое возбуждение в секторе B = 0, барион — основное состояние с N_c лишними кварками; оба — бесцветные синглеты (поле за краем — ноль). Массы — разности с вакуумом.
С чем сверять (непрерывная теория, известный результат, не наш): КХД₂ с одним ароматом и лёгким кварком (m ≪ g) сводится к синус-Гордону с β² = 4π/N_c;
барион — солитон, мезоны — «дышащие» связанные пары солитонов: M_n = 2M_B·sin(nπξ/2), ξ = β²/(8π − β²) = 1/(2N_c − 1).
  SU(2): ξ = 1/3 ⇒ мезон = барион (M_π/M_B = 1; это и точная симметрия Паули — Гюрши двух цветов).
  SU(3): ξ = 1/5 ⇒ M_π/M_B = 2 sin(π/10) = 1/τ = 0.618, барион/мезон = τ = 1.618 — золотое сечение из sin 18°.
Счёт: шаг ā = 1, 0.7, 0.5 при m/g = 0.2, длины S событий; предел — по 1/S² и по ā.
ВАЖНО (§370): мишень τ — предел очень лёгкого кварка; при m/g = 0.2 массы адронов ~ g (0.84 и 1.07), это ещё не режим синус-Гордона, и SU(3) сходится к ≈ 1.3, а не к τ.
Честная проверка τ — m/g ≲ 0.02 и длинные цепочки (χ ≥ 240: при ā = 0.35 χ = 100 врёт на 15 %); SU(2) (мишень 1 при любом m — симметрия) идёт к 0.93."""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcdmps_31 import hadrons
T0 = time.time(); TAU = (1 + 5 ** .5) / 2
if __name__ == '__main__':
    m = float(os.environ.get('MQ', '0.2')); chi = int(os.environ.get('CHI', '100'))
    grid = {2: [(1.0, (12, 16, 20)), (0.7, (16, 20, 24)), (0.5, (20, 24, 28))], 3: [(1.0, (10, 12, 16)), (0.7, (12, 16, 20)), (0.5, (16, 20, 24))]}
    if os.environ.get('QUICK') == '1': grid = {2: [(1.0, (8, 10, 12))], 3: [(1.0, (8, 10, 12))]}               # самопроверка: один шаг; 8 событий — сверка с точной диагонализацией (§367: 0.945 / 0.995)
    only = os.environ.get('NC')
    for Nc in (2, 3):
        if only and int(only) != Nc: continue
        tgt = 1.0 if Nc == 2 else TAU
        for cr in [{'uniform': False, 'crystal': True}[x] for x in os.environ.get('MEDIA', 'uniform,crystal').split(',')]:
            lims = []
            for ab, Ss in grid[Nc]:
                rows = []
                for S in Ss:
                    mp, mb, ch = hadrons(Nc, S, ab, m, cr, chi=chi); rows.append((S, mp, mb))
                    print('   SU(%d) %-9s ā = %.1f, %2d событий: мезон %.4f, барион %.4f, барион/мезон %.3f (χ = %d)   %.0f с' % (Nc, 'кристалл' if cr else 'однородно', ab, S, mp, mb, mb / mp, ch, time.time() - T0), flush=True)
                x = 1 / np.array([r[0] for r in rows], float) ** 2; mp = np.polyfit(x, [r[1] for r in rows], 1)[-1]; mb = np.polyfit(x, [r[2] for r in rows], 1)[-1]; lims.append((ab, mp, mb))
                print('   SU(%d) %-9s ā = %.1f ⇒ длина → ∞: мезон %.4f, барион %.4f, барион/мезон %.3f' % (Nc, 'кристалл' if cr else 'однородно', ab, mp, mb, mb / mp), flush=True)
            if len(lims) < 2: continue
            r = np.array([l[2] / l[1] for l in lims]); a = np.array([l[0] for l in lims]); c = np.polyfit(a, r, 1)
            print('SU(%d) %-9s барион/мезон по шагу ā = %s: %s ⇒ ā → 0 (линейно): %.3f; непрерывная теория (m ≪ g): %.3f' % (Nc, 'кристалл' if cr else 'однородно', ', '.join('%.1f' % x for x in a), ', '.join('%.3f' % x for x in r), c[-1], tgt), flush=True)
    print('нуклон 1+1: готово')
