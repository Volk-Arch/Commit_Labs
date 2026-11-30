"""§444, G15 §906: масштаб электрослабой ломки без поля Хиггса — из самих дираковских поворотов (почти целиком топ).
Прежняя вилка v = 169…345 ГэВ брала ПОСТОЯННУЮ полюсную массу M_t=172.6 в интеграле Пейджелса–Стокара;
учёт 3-петлевого бега m_t(p) (pagels_stokar_running) снимает завышение 345 → 218…231 ГэВ (в 6–11% от опыта 246.2 ГэВ)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.physics.sm_running import weak_scale, yt_down, pagels_stokar_running
tau = (1 + 5 ** .5) / 2; GRAIN = 6.31e17; L = GRAIN * tau ** -20
if __name__ == '__main__':
    print('ступень первой пары Λ = %.3g ГэВ' % L)
    va, vb, share, g2 = weak_scale(L)
    vps_ms, vps_pole = pagels_stokar_running(L)
    print('(а) главный логарифм (пост. M_t): v = %.0f ГэВ, M_W = %.1f ГэВ; доля топа %.3f' % (va, g2 * va / 2, share))
    print('(б) составность (y_t→∞): y_t(m_t) = %.3f ⇒ v = %.0f ГэВ, M_W = %.1f ГэВ' % (yt_down(L, 30.0), vb, g2 * vb / 2))
    print('(в) точный интеграл Пейджелса–Стокара с бегущей m_t(p): v = %.1f ГэВ (MSbar) … %.1f ГэВ (полюсная); M_W = %.1f … %.1f ГэВ (опыт 246.2 / 80.4)' % (
        vps_ms, vps_pole, g2 * vps_ms / 2, g2 * vps_pole / 2))
    print('вилка v: %.0f … %.0f ГэВ (опыт 246); уточнённый Пейджелс–Стокар %.1f … %.1f ГэВ' % (vb, va, vps_ms, vps_pole))
    print('масштаб слабой ломки: готово')
