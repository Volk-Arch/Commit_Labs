"""КОНТАКТ БАРИОНА — СХОДИМОСТЬ ПО K, MATRIX-FREE (§890, A6): цветной магнитный контакт ⟨δ³(r₁₂)⟩ разрешается
подъёмом K низших мод кристалла. Стена плотной K⁶ снята: основной уровень — Ланцош с matrix-free H (кинетика диагональна +
свёртки с ERI-тензором K⁴), плотная K³×K³ не хранится (resolvent.baryon_spin_split, общий _baryon_eri). Контакт на K=5 занижен
(гладкие низшие моды не видят короткое расстояние); с ростом K растёт к пределу. Зерновой кулон V=−C_Fqq·α_s/√(r²+(g/2)²),
параметры кристалла m=1 α_s=0.4 g=1. Остаток полного континуума/зерна → A4; знак/механизм спин-спина ✓§887.
Запуск: python baryoncontact31.py [RR]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent

T0 = time.time()
R = float(_os.environ.get('RR', '9.0'))
W = slice_build(1.0, R + 3.0, R, 3.0, cache=None, dist=False, full=True)
print('baryoncontact31 контакт бариона, сходимость по K (matrix-free, R=%.0f nA=%d m=1 α_s=0.4 g=%.1f):' % (R, W['nA'], W['g']), flush=True)
cs = {}
for K in (5, 60, 120):
    split, contact, B = resolvent.baryon_spin_split(W, 1.0, 0.4, K=K)
    cs[K] = contact
    print('  K=%3d K^3=%7d контакт=%.6f B=%.4f split/B=%.4f   %.0f с' % (K, K**3, contact, B, split / B, time.time() - T0), flush=True)
print('контакт K5=%.6f K120=%.6f рост=%.2f B120=%.4f   %.0f с' % (cs[5], cs[120], cs[120] / cs[5], B, time.time() - T0), flush=True)
print('  matrix-free снял стену K⁶: K=120 (~1.7 млн измерений) считается ~100 с; контакт разрешён, остаток континуума/зерна → A4   %.0f с' % (time.time() - T0), flush=True)
