"""Б5: согласованность — один кристалл, три прибора (журнал `track31-doc` §100).
(а) Масштаб геометрической ломки (толстые/тонкие) = обратный размер тонкого пространства; по Калуце — Клейну R² = ⟨y′²⟩ = 4ℓ_P²α₄⁻¹ ⇒ M_ломки = M_P/(2√α₄⁻¹(M_ломки)) —
    без параметров кристалла (самосогласованно с бегом Ц2 `b2_31`).
(б) Мишень: Ц2 (Пати — Салам до M_R; условие α_L = α_R на шаге — P-симметрия) при этом масштабе ⇒ M_R и нужное α₄/α_L.
(в) Кристалл: на ступенях алфавита 5 (w = 2) и 7 (w = 3.4) отношение α_тонк/α_толст(ρ) = ⟨x′²⟩/⟨y′²⟩ (`b3_31.exact`); находим ρ*, где оно равно мишени.
(г) При ρ* — шаг 4D по Калуце — Клейну ā₄/ℓ_P и сравнение с независимыми приборами: запутанность полей 4.9 (§92), молекулы горизонта 0.86–0.90 (§98).
Один свободный параметр (ρ на ступени) — два условия (б↔в и г): нетривиальная проверка, а не подгонка."""
import os, sys, math, numpy as np
from fractions import Fraction as Fr
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b2_31 import chain_ps, MZ, MP
from b3_31 import exact

if __name__ == '__main__':
    for brk in ('дублет', 'триплет'):
        M = 8e17
        for it in range(30):
            MR, x = chain_ps(math.log(M / MZ), brk, Fr(1, 2)); Mn = MP / (2 * math.sqrt(x[0]))
            if abs(Mn / M - 1) < 1e-6: break
            M = Mn
        target = x[1] / x[0]
        print('Б5-а/б. поле ломки — %s (вещественный бидублет): масштаб ломки M = M_P/(2√α₄⁻¹) = %.2e ГэВ (α₄⁻¹ = %.2f, α_L⁻¹ = α_R⁻¹ = %.2f, R_тонк = %.1f ℓ_P); M_R = %.2e ГэВ; '
              'мишень α₄/α_L = %.3f' % (brk, M, x[0], x[1], 2 * math.sqrt(x[0]), MR, target), flush=True)
        for w, nm in ((2.0, '5'), (3.4, '7')):
            rhos = np.geomspace(0.25, 14, 60); rat = [exact(r_, w)['ratio'] for r_ in rhos]; alph = [exact(r_, w)['alph'] for r_ in rhos]
            sols = []
            for i in range(len(rhos) - 1):
                if alph[i] == alph[i + 1] and (rat[i] - target) * (rat[i + 1] - target) <= 0:
                    rs_ = brentq(lambda r_: exact(r_, w)['ratio'] - target, rhos[i], rhos[i + 1], xtol=1e-4); sols.append(rs_)
            if not sols:
                print('Б5-в. ступень алфавита %s (w = %g): отношение %.3f…%.3f — мишени %.3f нет' % (nm, w, min(rat), max(rat), target), flush=True); continue
            for rs_ in sols:
                e = exact(rs_, w); step = e['a4'] / math.sqrt(e['y2'] / (4 * x[0]))
                a1 = ((math.pi ** 2 / 2) * e['r'] ** 4 / 25) ** -0.25; stepa = step * a1 / e['a4']
                print('Б5-в/г. ступень алфавита %d (w = %g): отношение равно мишени при ρ* = %.2f ⇒ шаг 4D по Калуце — Клейну ā₄/ℓ_P = %.2f (запутанность полей 4.9: отношение %.2f; молекулы 0.86–0.90: %.1f)'
                      % (e['alph'], w, rs_, step, step / 4.9, step / 0.88), flush=True)
                print('Б5-д. оговорка единиц: шаг одного слоя меток a = %.3f (событий на 4-объём в слое %.2f) против шага всех событий ā₄ = %.3f; если решётка прибора запутанности — слой (на шаге a мир ещё 10-мерный), '
                      'то Калуца — Клейн даёт a/ℓ_P = %.1f против 4.9 (отношение %.1f); если все события — %.2f (отношение %.2f) ⇒ проверка зависит от кинетики на 10D-графе (опись п. 8)'
                      % (a1, (math.pi ** 2 / 2) * e['r'] ** 4 / 25, e['a4'], stepa, stepa / 4.9, step, step / 4.9), flush=True)
