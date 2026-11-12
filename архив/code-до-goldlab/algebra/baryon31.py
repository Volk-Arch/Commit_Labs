"""Трек 3+1, блок 6: барион — три кварка на узлах счёта (журнал `track31-doc` §11). Как `baryon11` в 1+1: цвет — ε_abc на вершине ⇒ пара в барионе весит
половину пары кварк — антикварк («закон Δ»: σ/2 и C_F·α/2 на пару); взаимодействие — тот же оператор порядка: конфайнмент (−Δ)⁻², Кулон (−Δ)⁻¹.
Решётка счёта бесконечна (срез ≫ адрона): поле пары — Фурье полной решётки, бесконечный предел — Ричардсон по периоду Lp, Lp/2 (конфайнмент — поправка ∝ 1/L, Кулон — ∝ r²/L³):
  конфайнмент: V(r) − V(0) → σr − K·σā, K = (1/π²)∫_вне зоны d³q/q⁴ = 0.33687 (свойство решётки; энергия отсчитывается от струны σr);
  Кулон: V(r) = −κ/r вдали, V(0) = −κ·I, I = (1/2π²)∫_зона d³q/q² = 2.4427 (конечная «самоэнергия» узла).
Волновая функция — в окне Ng (периодически, минимальные образы; окно ≫ адрона), полный импульс ноль: мезон — относительная координата (3D), барион —
две относительные (6D); кинетика — точный импульс решётки (Фурье, полоса |p_i| < π/ā): нерелятивистски p²/2m (сверка с непрерывной) и √(p² + m²).
Эталоны (непрерывная, нерелятивистски): мезон — Эйри (только струна) и радиальное уравнение (Корнелл); барион — гиперсферы K = 0 (верхняя граница)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import *   # приборы: ядро не трогают, подгонки нет (см. goldlab/instruments31.py)

from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.linalg import eigh_tridiagonal


if __name__ == '__main__':
    T0 = time.time(); mq = float(os.environ.get('MQ', '2')); als = float(os.environ.get('ALS', '0.3'))   # m/√σ; α_s
    runs = [tuple(map(float, s.split(':'))) for s in os.environ.get('RUNS', '10:0.8,12:0.75,12:0.6').split(',')]   # Ng : a√σ
    for kap_q, lab in [(0.0, 'струна σr'), (4 / 3 * als, 'Корнелл σr − (4/3)α_s/r, α_s = %g' % als)]:
        print('== %s; m/√σ = %g; барион — пара σ/2, (2/3)α_s/r (закон Δ) ==' % (lab, mq), flush=True)
        for Ng, asq in runs:
            Ng = int(Ng); sig = asq ** 2; m = mq * asq; kap = kap_q
            eM = meson(Ng, sig, kap, m, False); eB = baryon(Ng, sig, kap, m, False); eMc = meson_cont(sig, kap, m); eBc = baryon_cont(sig, kap, m)
            print('a√σ = %.2f, окно %d (L√σ = %.1f): нерелятивистски — мезон %.4f (непр. %.4f, %+.2f %%), барион %.4f (непр. K=0 %.4f, %+.2f %%), Б/М %.3f (непр. %.3f)   %.0f с'
                  % (asq, Ng, Ng * asq, eM / asq, eMc / asq, 100 * (eM / eMc - 1), eB / asq, eBc / asq, 100 * (eB / eBc - 1), eB / eM, eBc / eMc, time.time() - T0), flush=True)
            if kap == 0 and os.environ.get('YLAW', '1') == '1' and (Ng, asq) == (int(runs[0][0]), runs[0][1]):
                eY = baryon_Y(Ng, sig, m)
                print('      сравнение (не из порядка): закон Y (струна с узлом) — барион %.4f; Y/Δ %.3f   %.0f с' % (eY / asq, eY / eB, time.time() - T0), flush=True)
            if os.environ.get('REL', '1') == '1':
                eMr = meson(Ng, sig, kap, m, True); eBr = baryon(Ng, sig, kap, m, True)
                print('      √(p² + m²): мезон %.4f, барион %.4f (в √σ, без масс покоя); Б/М %.3f; масса: мезон %.3f, барион %.3f, Б/М %.3f   %.0f с'
                      % (eMr / asq, eBr / asq, eBr / eMr, 2 * mq + eMr / asq, 3 * mq + eBr / asq, (3 * mq + eBr / asq) / (2 * mq + eMr / asq), time.time() - T0), flush=True)
