"""Трек 3+1, блоки 7 и 9: запаздывание и магнетизм — поле между срезами на решётке счёта (журнал `track31-doc` §16).
Срез — решётка счёта (ā = 1); поле живёт от среза к срезу волновым уравнением того же оператора: φ̈ = Δφ + 4πρ, Ä = ΔA + 4πJ (Лоренц); мгновенный Пуассон (`poisson31`) —
его статический предел. Каждая мода решётки k — осциллятор с ω = |k| (точно в полосе), поэтому эволюция считается точно по модам (без шага по времени).
Заряд — гаусс ширины sw ~ шага (место источника на решётке счёта известно до ~0.6ā; точечная дельта решётки звенит у края полосы).
Опыт: заряд q покоился (статическое поле), в t = 0 начал двигаться со скоростью v вдоль x. Через время t:
  — внутри светового шара радиуса t вокруг точки старта поле равномерно движущегося заряда (Хевисайд: E = q(1 − v²)R/[X² + (1 − v²)ρ²]^{3/2}, B = v × E);
  — снаружи — ещё старое статическое поле (запаздывание);
  — сила на сопутствующий заряд F = q′(E + v × B) = qq′/(γρ²): магнитная часть v × B ослабляет отталкивание в γ² раз против E⊥ = γq/ρ²."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.lattice import moving_charge
from goldlab.physics.lattice_qm import heaviside_E # приборы: решётка + точная эволюция мод; Хевисайд — только эталон

if __name__ == '__main__':
    T0 = time.time(); Ng = int(os.environ.get('NG', '160')); v = float(os.environ.get('V', '0.6')); x0 = float(os.environ.get('X0', '-30')); t = float(os.environ.get('T', '40')); q = 1.0
    sw = float(os.environ.get('SW', '1.5')); f = moving_charge(Ng, v, x0, t, sw, q); xq = f['xq']; g2 = 1 - v * v; gam = 1 / math.sqrt(g2); i0 = lambda x: int(round(x)) % Ng
    print('решётка счёта %d³, v = %g (γ = %.3f), заряд стартовал в x = %g, время t = %g: заряд в x = %.1f; условие Лоренца выполнено до %.1e   %.0f с'
          % (Ng, v, gam, x0, t, xq, f['lorenz'], time.time() - T0), flush=True)
    xi = int(round(xq)); dx = xi - xq; rows = []
    for d in [4, 6, 8, 10, 12, 16]:                                                                            # поправка ящика — делением на покоящийся заряд тем же прибором
        Eex = heaviside_E(q, v, dx, d)[1]; Ec = heaviside_E(q, 0.0, dx, d)[1]; box = f['Eys'][i0(xi), d % Ng, 0] / Ec
        ey = f['Eyu'][i0(xi), d % Ng, 0] / box; bz = f['Bzu'][i0(xi), d % Ng, 0] / box; F = ey - v * bz
        Xl = d + dx; boxl = f['Exs'][i0(xi + d), 0, 0] / (q / Xl ** 2); elx = f['Exu'][i0(xi + d), 0, 0] / boxl; Elx = heaviside_E(q, v, Xl, 0.0)[0]
        rows.append((d, ey / Eex, bz / (v * Eex), F / (Eex * g2), elx / Elx))
    print('А. равномерное движение, v = %g: поперёк ρ = 4…16: E⊥/Хевисайд %s; B/(v·E⊥) %s; сила на сопутствующий заряд F/(qq′/γρ²) %s'
          % (v, ' '.join('%.4f' % r[1] for r in rows), ' '.join('%.4f' % r[2] for r in rows), ' '.join('%.4f' % r[3] for r in rows)), flush=True)
    print('   вдоль X = 4…16: E∥/Хевисайд %s (поле сжато к поперечной плоскости: E⊥/E∥ на равном расстоянии = γ³ = %.3f — воспроизведено, раз оба отношения = 1)'
          % (' '.join('%.4f' % r[4] for r in rows), gam ** 3), flush=True)
    print('Б. внезапный старт (жёсткий заряд), t = %g: световой шар радиуса %g вокруг места старта' % (t, t), flush=True)
    xs = int(round(x0)); out = []
    for d in [int(t) - 16, int(t) - 8, int(t) - 3, int(t) + 3, int(t) + 8]:
        e_static = -f['Eys0'][i0(xs), (-d) % Ng, 0]; e_now = -f['Ey'][i0(xs), (-d) % Ng, 0]; bc = e_static / (q / d ** 2)
        e_moving = heaviside_E(q, v, x0 - xq, d)[1] / (q / d ** 2)                                              # Хевисайд / Кулон в той же точке
        out.append((d, e_now / e_static, e_moving, e_now / (q / d ** 2) - (bc - 1)))                            # образы ящика ещё покоятся (их световые шары далеко) — вычитаются
    print('   точка над местом старта на расстоянии d: E_y / старое статическое (тот же прибор) %s; Хевисайд / Кулон (равномерное движение) %s; поле самого заряда (без покоящихся образов ящика) / Кулон %s   %.0f с'
          % (' '.join('d=%d: %.3f' % (o[0], o[1]) for o in out), ' '.join('%.3f' % o[2] for o in out), ' '.join('%.3f' % o[3] for o in out), time.time() - T0), flush=True)
