"""V_ub, V_td и J — одна неизвестная (журнал track31-doc §496). В сборке §378 (левые повороты «от тяжёлого», V = U_верх†·U_низ) точно:
|V_ub/V_cb| = tan θ₁₂(верх), |V_td/V_ts| = tan θ₁₂(низ), а V_us при фазах (90°, 0°) — их сумма под прямым углом. Значит, из шести чисел три (V_us, V_cb, V_ts) задают
сумма шагов 2–1 и разность шагов 3–2, а три других (V_ub, V_td, J) — только то, как шаг 2–1 поделён между верхом и низом.
  1. Проверка тождеств на приборе (instruments.mixing).
  2. Раскол по опыту: tan θ₁₂(верх) = V_ub/V_cb, tan θ₁₂(низ) = V_td/V_ts — и вся матрица с ним.
  3. Ход всех шести чисел при неизменной сумме √(a² + b²) — от «весь шаг у низа» до «весь у верха»."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import mixing as M

a, b = M.A_32, M.B_21; S = math.hypot(a, b); E = M.EXP_CKM
print('Два числа лестницы копий: a = √(C₁/C₀) = %.4f, b = √(C₂/C₁) = %.4f; сумма шагов 2–1 под прямым углом √(a² + b²) = %.4f, разность 3–2 a − b = %.4f' % (a, b, S, a - b))
print('\n1. Тождества сборки (фазы 90°, 0°; шаг 3–2: низ a, верх b):')
for d21, u21 in ((b, a), (0.20, 0.07), (0.12, 0.19)):
    r = M.ckm(d21, a, u21, b, math.pi / 2, 0)
    print('   θ₁₂ низ %.3f, верх %.3f:  V_ub/V_cb = %.4f (tan верх %.4f),  V_td/V_ts = %.4f (tan низ %.4f)' % (d21, u21, r['ub'] / r['cb'], math.tan(math.asin(u21)), r['td'] / r['ts'], math.tan(math.asin(d21))))
ru, rd = E['ub'] / E['cb'], E['td'] / E['ts']
print('\n2. Опыт: V_ub/V_cb = %.4f, V_td/V_ts = %.4f; их сумма под прямым углом %.4f при V_us = %.4f (угол треугольника α ≈ 90° — то же, что фаза четверти оборота, §441)' % (ru, rd, math.hypot(ru, rd), E['us']))
u21, d21 = math.sin(math.atan(ru)), math.sin(math.atan(rd))
print('   сборка §378: низ b = %.4f, верх a = %.4f;  нужно: низ %.4f, верх %.4f' % (b, a, d21, u21))
print('   с расколом по опыту: ' + M.fmt(M.ckm(d21, a, u21, b, math.pi / 2, 0)))
print('   сборка §378:         ' + M.fmt(M.ckm(b, a, a, b, math.pi / 2, 0)))
print('\n3. Сумма √(a² + b²) неизменна, доля верха f = sin²(угла раскола):')
print('   f      верх    низ   | V_us   V_cb    V_ub (×)       V_td (×)       J (×)')
for f in (0.0, 0.10, 0.151, 0.20, 0.30, 0.40, 0.628, 1.0):
    u = S * math.sqrt(f); d = S * math.sqrt(1 - f); r = M.ckm(d, a, u, b, math.pi / 2, 0)
    print('   %.3f  %.4f %.4f | %.4f %.4f  %.5f (×%.2f)  %.5f (×%.2f)  %.2e (×%.2f)%s' % (f, u, d, r['us'], r['cb'], r['ub'], r['ub'] / E['ub'], r['td'], r['td'] / E['td'], r['J'], r['J'] / E['J'],
          '   ← сборка §378' if abs(f - a * a / S ** 2) < 0.01 else ('   ← опыт' if abs(f - 0.151) < 0.002 else '')))
print('   (сборка §378: f = a²/(a² + b²) = %.3f)' % (a * a / S ** 2))
