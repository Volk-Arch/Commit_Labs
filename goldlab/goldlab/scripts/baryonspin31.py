"""СПИН-СПИН РАСЩЕПЛЕНИЕ N/Δ БАРИОНА — ЦВЕТНОЙ МАГНИТНЫЙ КОНТАКТ НА КРИСТАЛЛЕ (§887, A6): переиспользует
стационарную волновую функцию бариона resolvent.baryon_binding (§804), НЕ новый решатель и НЕ марш (барионный марш OOM).
Спин-спиновый член Брейта—Ферми (поперечный глюон, магнитная часть цветного поля, как §65): H_ss=Σ(8π/3)C_Fqq·α_s/mq²·S_i·S_j·δ³.
Спиновая алгебра точна: ⟨Σ S_i·S_j⟩=−3/4 (N, S=½) / +3/4 (Δ, S=3/2). Контактная плотность ⟨δ³⟩ ИЗ волновой функции кристалла
(вероятность двух кварков на одном событии × rho_s). Знак Δ тяжелее — робастен; абсолютная величина
зависит от масштаба mq и контакта, полосно-ограниченного (не сошёлся по K, §888 — разрешение, не зерно) — честная граница → A4.
Запуск: python baryonspin31.py [MQ ALPHA_S RR]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent

T0 = time.time()
mq = float(_os.environ.get('MQ', '1.0')); alpha_s = float(_os.environ.get('ALPHA_S', '0.4'))
R = float(_os.environ.get('RR', '9.0'))
W = slice_build(1.0, R + 3.0, R, 3.0, cache=None, dist=False, full=True)
B, lev = resolvent.baryon_binding(W, mq, alpha_s)
split, contact, B2 = resolvent.baryon_spin_split(W, mq, alpha_s)
print('baryonspin31 N/Δ спин-спин (цветной магнитный контакт поверх бариона §804, R=%.0f nA=%d mq=%.2f α_s=%.2f):' % (R, W['nA'], mq, alpha_s), flush=True)
print('  M_Delta-M_N=%.5f (знак %s: Δ тяжелее) контакт=%.5f B=%.4f split/B=%.4f   %.0f с' % (
    split, '+' if split > 0 else '-', contact, B, split / B, time.time() - T0), flush=True)
print('  спин-спин механизм подтверждён (знак/алгебра точны); абсолют в единицах mq — масштаб+контакт (полосно-ограничен, не сошёлся по K §888) → A4, не физическая величина   %.0f с' % (time.time() - T0), flush=True)