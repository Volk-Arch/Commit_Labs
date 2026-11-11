"""§331: М-б — часть 15 у верха. В формуле §295 у верха c = 0 (части 15 нет). В Пати — Саламе верх и ν берут часть 15 из своего бидублета (у ν — ×(−3) к верху), и пара вакуума наводит её
с другим знаком, чем у низа (§286–288). Скан c_верх при той же формуле без свободной шкалы (§325, зерно 6.5·10¹⁷, сравнение при M_PS); у дираковского ν₃ — множитель |1 − 3·c_верх·x₁|²."""
import os, numpy as np
_D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_D, 'running_31.py'), encoding='utf-8').read(); g = {}; exec(src[:src.index('ref16 =')], g); masses, U, D, E = g['masses'], g['U'], g['D'], g['E']
t = (1 + 5 ** .5) / 2; x = [0.131, 0.905, -0.980]; m = masses(10 ** 13.57)
for cu in (0, 0.25, 0.5, -0.25, -0.5):
    r = []
    for s_, Dk, c in ((U, 12, cu), (D, 8, -.5), (E, 8, 1.5)):
        for k, q in enumerate(reversed(s_)): r.append((q, 6.5e17 * t ** (-100 + Dk * (2 - k)) * abs(1 + c * x[k]) / m[q]))
    l = np.log([v for q, v in r]); nu = abs(1 - 3 * cu * x[0]) ** 2
    print('c_верх %+.2f: %s | разброс ×%.2f, худшее ×%.2f | ν₃ к опыту ×%.2f' % (cu, ' '.join('%s %.2f' % qv for qv in r), np.exp(l.std()), np.exp(abs(l).max()), 1.33 * nu))
print('часть 15 у верха: готово')
