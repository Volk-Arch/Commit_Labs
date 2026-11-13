"""§360: смешивание как «корень отношения мест» на массах автомата (`instruments.masses`, §355). «Корень — физическое действие»: амплитуда перехода между поколениями — корень отношения
их чисел мест поворота (вероятность ∝ отношение мест). Для соседних поколений одного сектора это √(m_лёгкий/m_тяжёлый); смешивание — разность низа и верха:
|V_ij| = |√(m_d,i/m_d,j) − e^{iφ}·√(m_u,i/m_u,j)|. Фаза φ не подбирается: печатаются оба края (φ = 0 и π) и четверть оборота (π/2). Массы — модель автомата на масштабе чтения."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import masses as R
u, d, e, _ = R.model()                                                   # k = 0, 1, 2 — третье, второе, первое поколение
exp = {'us': 0.2250, 'cb': 0.0410, 'ub': 0.00369}
pairs = {'us': (2, 1), 'cb': (1, 0), 'ub': (2, 0)}                        # (лёгкое, тяжёлое) в номерах k
for nm, (i, jj) in pairs.items():
    a, b = np.sqrt(d[i] / d[jj]), np.sqrt(u[i] / u[jj])
    vals = {ph: abs(a - np.exp(1j * ph) * b) for ph in (0, np.pi / 2, np.pi)}
    print('|V_%s|: √(низ) = %.4f, √(верх) = %.4f ⇒ φ = 0: %.4f, φ = π/2: %.4f, φ = π: %.4f | опыт %.4f' % (nm, a, b, vals[0], vals[np.pi / 2], vals[np.pi], exp[nm]))
print('смешивание корнем: готово')
