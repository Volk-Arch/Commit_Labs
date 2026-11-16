"""ИЗЛУЧЕНИЕ ДВОЙНОЙ ИЗ СЧЁТА ЗВЕНЬЕВ (журнал track31-doc §557–§559). Волна не вкладывается: поле в далёкой точке — счёт событий источника в её прошлом конусе (law),
в пределе Λr ≫ 1 ядро ΛJ₁(Λτ̂)/τ̂ сидит на конусе: h̄_μν = 4G Σ вес·T̂ / (u·ΔX) (Льенар — Вихерт).
Источники — звенья счёта, у каждого своё направление:
  звено цепочки (событие массы): вес m dτ, T̂ = u u (§557);
  звено пары (событие s тела j в прошлом конусе события a тела i — то, по которому a читает поле j, канон 05): вес −½ G m_i m_j dτ_a/(k·u_s), T̂ = k k/(k·u_s)², k = x_a − x_s (на конусе).
Орбита — круговая кеплерова (ньютоновский предел того же счёта). Сверка — квадруполь ОТО h̄_ij = 2G Q̈_ij/R и тяготеющая масса M + E_кин + E_пот.
Запуск: python gwpair_31.py [a = 100 1000 20]."""
import sys, numpy as np
ETA = np.diag([1., -1, -1, -1])

def _four(v):
    g = 1 / np.sqrt(1 - (v ** 2).sum(-1)); return g[..., None] * np.concatenate([np.ones(v.shape[:-1] + (1,)), v], -1), g

def run(a, m1=1.0, m2=0.5, G=1.0, links=('chain', 'pair'), norm='s'):
    M = m1 + m2; w = np.sqrt(G * M / a ** 3); rr = {1: (m2 / M * a, 0.0), 2: (m1 / M * a, np.pi)}; ms = {1: m1, 2: m2}
    def body(i, t):
        r, ph = rr[i]; c, s = np.cos(w * t + ph), np.sin(w * t + ph)
        return np.stack([r * c, r * s, 0 * c], -1), np.stack([-r * w * s, r * w * c, 0 * c], -1)
    def ret(i, X, T):
        t = T - np.linalg.norm(X, axis=-1)
        for _ in range(60): t = T - np.linalg.norm(X - body(i, t)[0], axis=-1)
        return t
    def link(kind, i, t):                                   # (место, скорость места, вес на dt, T̂)
        x, v = body(i, t); u, g = _four(v)
        if kind == 'chain': return x, v, ms[i] / g, np.einsum('...a,...b->...ab', u, u)
        j = 3 - i; ts = ret(j, x, t); xs, vs = body(j, ts); us, _ = _four(vs)
        k = np.concatenate([(t - ts)[..., None], x - xs], -1); ks = np.einsum('...a,ab,...b->...', k, ETA, us)
        kn = ks if norm == 's' else np.einsum('...a,ab,...b->...', k, ETA, u)
        return x, v, -0.5 * G * ms[i] * ms[j] / (g * ks), np.einsum('...a,...b->...ab', k, k) / kn[..., None, None] ** 2
    def field(d, R, T):
        X = np.broadcast_to(R * np.asarray(d, float), T.shape + (3,)); h = np.zeros(T.shape + (4, 4))
        for kind in links:
            for i in (1, 2):
                tr = ret(i, X, T); x, v, wt, Th = link(kind, i, tr); u, g = _four(v)
                D = np.einsum('...a,ab,...b->...', u, ETA, np.concatenate([(T - tr)[..., None], X - x], -1))
                h += 4 * G * (wt * g)[..., None, None] * Th / D[..., None, None]
        return h
    def Qdd(t):
        e = 1e-3 / w; Q = lambda t: sum(ms[i] * np.einsum('...a,...b->...ab', body(i, t)[0], body(i, t)[0]) for i in (1, 2))
        return (Q(t + e) - 2 * Q(t) + Q(t - e)) / e ** 2
    R = 1e5 * a; T = R + np.linspace(0, 2 * np.pi / w, 401); amp = lambda y: (y.max() - y.min()) / 2; out = {'v': w * a}
    for key, d, p, q in (('z', (0, 0, 1), 1, 2), ('x', (1, 0, 0), 2, 3)):
        Qa = Qdd(T - R); h = field(d, R, T)
        out[key] = amp(0.5 * (h[:, p, p] - h[:, q, q])) / amp(0.5 * (2 * G / R) * (Qa[:, p - 1, p - 1] - Qa[:, q - 1, q - 1]))
    Ek = 0.5 * (m1 * (rr[1][0] * w) ** 2 + m2 * (rr[2][0] * w) ** 2)
    out['mass'] = field((0, 0, 1), R, T[:1])[0, 0, 0] * R / (4 * G); out['mass_ref'] = M + Ek - G * m1 * m2 / a
    return out

if __name__ == '__main__':
    for a in [float(s) for s in (sys.argv[1:] or ['1000', '100', '20'])]:
        for lk, lab in ((('chain',), 'только цепочки'), (('chain', 'pair'), 'цепочки + звенья пар')):
            o = run(a, links=lk)
            print('a = %-6g v = %.4f  %-22s h₊/ОТО: ось %.4f, плоскость %.4f;  масса %.6f (M + E = %.6f)' % (a, o['v'], lab, o['z'], o['x'], o['mass'], o['mass_ref']))
