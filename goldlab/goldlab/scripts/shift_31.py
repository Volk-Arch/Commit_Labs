"""Верх/низ и первая ступень (журнал `track31-doc` §258): счёт остановок в окнах (правило Джонстона, 4 + 6) с условиями на толстую тень.
(1) Ориентация: верх останавливается при x′·n > 0, низ — при x′·n < 0 (слабые биты = ориентация тени, §61) — по симметрии x′ → −x′ одинаково (проверка счётом).
(2) Сдвиг: окна остановок поколения k — шары радиуса r_k = Rτ^{−k} с центром, сдвинутым в тени на c_k (постоянный сдвиг δ или образ при инфляции δ·(−1/τ)^k);
    событие существует, если |x′|² + |y′|² < R². Вес слоя k = Σ_y объём пересечения 4-шаров (радиусы √(r_k² − y′²) и √(R² − y′²), расстояние |c_k|).
Вопрос: смягчает ли сдвиг первую ступень (×816 у ветви 4 + 6, ×241 в счёте, §256–257) и меняет ли шаги."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1)
z = np.linspace(-2 * R0, 2 * R0, 8001); dz = z[1] - z[0]
def lens4(a2, b2, dist):                                                                  # объём пересечения 4-шаров (квадраты радиусов a2, b2), центры на расстоянии dist
    if a2 <= 0 or b2 <= 0: return 0.0
    rho2 = np.minimum(a2 - (z - dist) ** 2, b2 - z ** 2); rho2 = np.clip(rho2, 0, None); return float(np.sum(4 / 3 * np.pi * rho2 ** 1.5) * dz)
ys, cnt = np.unique(np.round(y2, 9), return_counts=True)
def weight(k, ck):
    rk2 = R2 * TAU ** (-2 * k); return sum(m * lens4(rk2 - y, R2 - y, ck) for y, m in zip(ys, cnt))
w0 = [weight(k, 0.0) for k in range(4)]
print('без сдвига: 1 : %s (шаги ×%s)' % (' : '.join('%.2e' % (w / w0[0]) for w in w0[1:]), ', '.join('%.0f' % (w0[i] / w0[i + 1]) for i in range(3))))
print('ориентация (верх x′·n > 0, низ x′·n < 0): по симметрии окна x′ → −x′ вес верха = вес низа на каждой глубине ⇒ лестницы одинаковы (множитель общий) — счёт не нужен')
for kind in ('постоянный', 'образ при инфляции'):
    for dl in (0.2, 0.5, 0.8, 1.0, 1.2):
        d_ = dl * R0; ws = [weight(k, d_ if kind == 'постоянный' else abs(d_ * (-1 / TAU) ** k)) for k in range(4)]
        print('сдвиг %s δ = %.1f R: 1 : %s (шаги ×%s)' % (kind, dl, ' : '.join('%.2e' % (w / ws[0]) for w in ws[1:]), ', '.join('%.0f' % (ws[i] / max(ws[i + 1], 1e-300)) for i in range(3))), flush=True)
print('сдвиг окон: готово')
