"""Живая петля пыли: текущие позиции → один радиальный профиль массы → сила и снос → собственное время.
Прежний play.simulate не заменяется: это отдельный сферически-средний решатель для контроля вещество ↔ срез (§603).
"""
import numpy as np


def _vel(p, m):
    return p / np.sqrt(m * m + np.einsum('ij,ij->i', p, p))[:, None]


def _profile(X, masses, kappa):
    """Одна и та же m(r) для ускорения и β. Собственная масса точки не входит в силу на неё:
    m_i = Σ_{r_j < r_i} m_j (у равных радиусов порядок стабилен). Возвращает F и векторный снос β·r̂."""
    n = len(X)
    if not n: return np.zeros((0, 3)), np.zeros((0, 3))
    rr = np.linalg.norm(X, axis=1); order = np.argsort(rr, kind='stable'); ro = rr[order]
    enclosed = np.cumsum(masses[order]) - masses[order]
    safe = np.maximum(ro, 1e-12)
    beta = np.sqrt(np.maximum(2 * kappa * enclosed / safe, 0.0))
    Fo = np.zeros((n, 3)); Bo = np.zeros((n, 3))
    good = ro > 1e-12
    Fo[good] = (masses[order[good]] * (-kappa * enclosed[good] / safe[good] ** 3))[:, None] * X[order[good]]
    Bo[good] = (beta[good] / safe[good])[:, None] * X[order[good]]
    F = np.zeros((n, 3)); B = np.zeros((n, 3)); F[order] = Fo; B[order] = Bo
    return F, B


def _profile_full3d(X, masses, kappa, soft=0.1, h=1.8):
    """Полный 3D (без сферического среднего): сила прямым суммированием со смягчением soft,
    снос — локальный Фридман H(x)=√(2κρ/3) из сглаженной плотности (ширина h), β=H·x (§613).
    Возвращает СИЛУ m·a (как _profile) и снос B. soft — физический минимальный масштаб:
    soft→0 сингулярен на близких парах (фиксированный шаг не сходится), рабочий диапазон soft≥0.1."""
    n = len(X)
    if not n: return np.zeros((0, 3)), np.zeros((0, 3))
    d = X[None, :, :] - X[:, None, :]                     # d[i,j] = x_j - x_i
    d2 = (d ** 2).sum(-1)
    r3 = (d2 + soft ** 2) ** 1.5
    np.fill_diagonal(r3, np.inf)
    acc = kappa * (masses[None, :, None] * d / r3[:, :, None]).sum(1)   # ускорение
    F = masses[:, None] * acc                              # сила m·a (convention _profile)
    W = np.exp(-d2 / (2 * h * h)) / (2 * np.pi * h * h) ** 1.5
    np.fill_diagonal(W, 0.0)
    rho = (masses[None, :] * W).sum(1)
    H = np.sqrt(np.maximum(2 * kappa * rho / 3, 0.0))
    B = H[:, None] * X
    return F, B


def simulate_slice(items, T=150.0, frames=30, kappa=5e-7, passes=3, tol=1e-8, box=80.0, sub=128,
                   mode='spherical', soft=0.1, h_drift=1.8):
    """Неявные трапеции с predictor–corrector: сила и снос вычисляются из одного профиля на каждом проходе.
    residual — абсолютная невязка положения после последнего прохода, а не разница к готовому решению.
    Координатное t сохранено; собственные времена частиц — отдельные величины, layers() не заменяются.
    mode='spherical' — радиальный профиль m(r) (§604, по умолчанию); mode='full3d' — полный 3D N-body
    со смягчением soft и плотностным сносом H(x)·x (§613); soft≥0.1 рабочий, soft→0 сингулярен.
    """
    from goldlab.lab import play as PL
    n = len(items)
    if not n: raise ValueError('пустая сцена')
    sorts = [it['sort'] for it in items]
    masses = np.array([PL.CAT[s]['mass'] for s in sorts], float)
    X = np.array([it.get('x', (0, 0, 0)) for it in items], float)
    V0 = np.array([it.get('v', (0, 0, 0)) for it in items], float)
    speed = np.minimum(np.linalg.norm(V0, axis=1), 0.995)
    V0 = V0 / np.maximum(np.linalg.norm(V0, axis=1), 1e-30)[:, None] * speed[:, None]
    P = masses[:, None] * V0 / np.sqrt(1 - speed * speed)[:, None]
    if sub < 1: raise ValueError('sub ≥ 1')
    dtf = T / frames; dt = dtf / sub; t = 0.0; tau = np.zeros(n)
    frames_out, times, proper, residuals = [], [], [], []
    trails = [[[0.0, *np.round(x, 3).tolist()]] for x in X]
    if mode == 'full3d':
        prof = lambda XX: _profile_full3d(XX, masses, kappa, soft, h_drift)
    else:
        prof = lambda XX: _profile(XX, masses, kappa)
    F0, B0 = prof(X)
    def snapshot():
        frames_out.append([[i, *np.round(X[i], 3).tolist()] for i in range(n)])
        times.append(float(t)); proper.append(tau.copy())
    snapshot()
    for _ in range(frames):
        for _ in range(sub):
            V = _vel(P, masses)
            # Предсказание уже содержит ускорение начала шага; поэтому трёх поправок хватает без подгонки.
            Xg = X + dt * V + 0.5 * dt * dt * F0 / masses[:, None]
            Pg = P.copy()
            for _ in range(passes):
                Fg, Bg = prof(Xg)
                Pg = P + 0.5 * dt * (F0 + Fg)
                Vg = _vel(Pg, masses)
                Xg = X + 0.5 * dt * (V + Vg)
            # Невязка именно уравнения шага после последнего прохода, не разница итераций.
            F1, B1 = prof(Xg)
            Pcheck = P + 0.5 * dt * (F0 + F1)
            Xcheck = X + 0.5 * dt * (V + _vel(Pcheck, masses))
            residuals.append(float(np.max(np.abs(Xcheck - Xg))))
            X, P = Xg, Pg; F0, B0 = F1, B1; t += dt
            V = _vel(P, masses); W = V - B0                         # расширяющаяся ветвь: v = w + β·r̂
            w2 = np.einsum('ij,ij->i', W, W)
            tau += dt * np.sqrt(np.maximum(1 - w2, 1e-12))
        for i in range(n): trails[i].append([round(t, 3), *np.round(X[i], 3).tolist()])
        snapshot()
    bodies = [dict(id=i, sort=sorts[i], label=sorts[i], anti=False, colour=None, m=float(masses[i]),
                   q=float(PL.CAT[sorts[i]]['Q']), born=0.0, died=None, trail=trails[i], stops=0, steps=frames * sub)
              for i in range(n)]
    return dict(bodies=bodies, frames=frames_out, events=[], T=T, dt=dtf, times=times, box=box,
                proper_times=[x.tolist() for x in proper], residual=max(residuals, default=0.0), residuals=residuals,
                passes=passes, tol=tol, sub=sub, mode=mode,
                notes=[('Полный 3D N-body: сила прямым суммированием (soft=%g), снос — локальный Фридман H(x)·x (h=%g); soft→0 сингулярен на близких парах (§613).' % (soft, h_drift)) if mode == 'full3d' else
                       'Сферически-средняя петля: m(r) и β(r) из одних текущих позиций, собственная масса точки из её силы исключена.',
                       'Три прохода неявных трапеций; residual — невязка положения после третьего. Собственные времена частиц отдельно, координатные слои сохранены.'])
