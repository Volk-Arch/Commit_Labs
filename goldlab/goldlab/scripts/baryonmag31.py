"""ВЫВОД ПОПЕРЕЧНОГО (МАГНИТНОГО) ОБМЕНА ИЗ ПОЛЯ КРИСТАЛЛА (§893, A6): коэффициент спин-спин контакта — ЧТЕНИЕ поля,
не названное 8π/3. Магнитное поле момента спина кварка — дипольное поле из функции Грина G=K⁻² (ТОЙ ЖЕ, что даёт кулон
baryon_binding): B=∇×(μ×∇G), контактная часть B=(2/3)μδ³. Дипольный фактор 2/3 = 1−⟨k̂_x²⟩, где ⟨k̂_a k̂_b⟩=δ_ab/3 —
угловое усреднение поперечного обмена (изотропия 3D). Изотропия МЕДЯЕТСЯ из кристалла (пары событий антицепи), а не
называется: ⟨r̂_a r̂_b⟩=δ_ab/3 (off-diag~1e-19). Коэффициент = фактор·4π·C_Fqq·α_s/mq² (4π — нормировка связи, та же что у
кулона field). Число универсально (8π/3 Брейт—Ферми), но обмен — из поля, не вставка руками. Прежний геометрический
«вывод» 4π·trace(δ−n̂n̂)/3 (тождество trace=2) отклонён §888 — здесь фактор измерен из структуры поля, не тождество.
Запуск: python baryonmag31.py [MQ ALPHA_S RR]."""
import os as _os, sys as _sys, time, math
import numpy as np
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent

T0 = time.time()
mq = float(_os.environ.get('MQ', '1.0')); alpha_s = float(_os.environ.get('ALPHA_S', '0.4'))
R = float(_os.environ.get('RR', '9.0')); CFqq = 2.0 / 3
W = slice_build(1.0, R + 3.0, R, 3.0, cache=None, dist=False, full=True)

# изотропия кристалла: угловое усреднение направлений пар событий антицепи <r_a r_b> (должно быть delta/3)
XA = W['XA'][:, 1:]; d2 = np.zeros((len(XA), len(XA)))
for c in range(3):
    dc = XA[:, c][:, None] - XA[:, c][None, :]; d2 += dc * dc
mask = d2 > 1e-12; iso = np.zeros((3, 3))
for a in range(3):
    da = XA[:, a][:, None] - XA[:, a][None, :]
    for b in range(3):
        db = XA[:, b][:, None] - XA[:, b][None, :]
        ratio = np.zeros_like(d2); np.divide(da * db, d2, out=ratio, where=mask)
        iso[a, b] = ratio.sum() / mask.sum()
off = float(np.abs(iso - np.diag(np.diag(iso))).max())
factor = resolvent._magnetic_contact_factor(W)                      # 1 - <r_x^2> из поля
coef_field = factor * 4 * math.pi * CFqq * alpha_s / mq**2
coef_named = (8 * math.pi / 3) * CFqq * alpha_s / mq**2
split, contact, B = resolvent.baryon_spin_split(W, mq, alpha_s)     # коэффициент теперь из поля
print('baryonmag31 вывод магнитного обмена из поля (R=%.0f nA=%d mq=%.2f α_s=%.2f):' % (R, W['nA'], mq, alpha_s), flush=True)
print('  изотропия diag=%.5f off=%.1e фактор=%.5f коэф-поля/назв=%.6f split=%.5f   %.0f с' % (
    iso[0, 0], off, factor, coef_field / coef_named, split, time.time() - T0), flush=True)
print('  коэффициент = (1-<r_x^2>)·4π·C_Fqq·α_s/mq² из поля кристалла (изотропия мерена, 4π — нормировка связи как у кулона); число универсально 8π/3, обмен — чтение поля, не вставка   %.0f с' % (time.time() - T0), flush=True)
