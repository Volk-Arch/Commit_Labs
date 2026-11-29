"""C2 □A=J ИЗ ЗАКОНА ТРУБКИ — статический предел на чистом кристалле (§879, без среза).
Поле заряда = безмассовое запаздывающее распространение (трубка событий источника × пропагатор). Каноническое счётное поле
count_field (instruments/field, ρ-ковариантно §724/728) — сумма пропагаторного хвоста по трубке ядра, интервал из счёта.
Безмассовый носитель — конус/связи (track31-doc §2: G_ret=θδ(s²)/2π весь на конусе, Гюйгенс); масса — хвост внутри.
Статический предел □A=J — Пуассон: поле неподвижного заряда кулоновское U∝1/r, т.е. U·r=const на больших r.
Замер: U·r по радиальным кольцам (движок ExchangeWorld field=True, TAU_COUNT). Экран Λ (§768) занижает U·r на малых r,
на больших r выходит на полный Кулон; разброс U·r по кольцам мал → 1/r. Дисперсия ω=|k| (динамическая часть □A=J) — propagator31/C11.
Запуск: python maxwell31.py  (RHO, HH, RC — мир-цилиндр)."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import regions as Wd
from goldlab.world.rules31 import ExchangeWorld

if __name__ == '__main__':
    T0 = time.time()
    rho = float(os.environ.get('RHO', '1.0')); H = float(os.environ.get('HH', '20.0')); Rc = float(os.environ.get('RC', '5.0'))
    X = Wd.gold31(rho, 'cylinder', H=H, Rc=Rc).X
    W = ExchangeWorld(X, rho, al=0.8, field=True, TAU_COUNT=True)
    U = W.UL; r = W.r; t = W.t
    sel = (r > 1.5) & (t > 0.3 * H) & (t < 0.7 * H)
    bins = np.arange(1.5, Rc - 0.25, 0.5); vals = []
    for i in range(len(bins) - 1):
        m = sel & (r >= bins[i]) & (r < bins[i + 1])
        if m.sum() > 5:
            ur = float((U[m] * r[m]).mean()); vals.append(ur)
            print('   r=%.2f: U*r=%.4f (n=%d)' % (0.5 * (bins[i] + bins[i + 1]), ur, m.sum()), flush=True)
    vals = np.array(vals); mean = float(vals.mean()); scat = float(vals.std() / abs(mean))
    print('maxwell31 C2 статический предел □A=J: U*r=%.4f, разброс/среднее=%.3f (Кулон U∝1/r: U*r=const); N=%d, %.0f с'
          % (mean, scat, W.n, time.time() - T0), flush=True)
    print('поле=count_field из порядка (без среза); безмассовый конус/связи + дисперсия ω=|k| propagator31 → □A=J; экран Λ §768 → A4', flush=True)
