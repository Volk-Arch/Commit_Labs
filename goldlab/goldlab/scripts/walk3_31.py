"""§365 (Н4): честный движок 3+1, одна частица — прогулка уголками на срезе кристалла, прямое обобщение `qwalk_31` (§260).
Мир — периодический аппроксимант среза t = 0 кристалла 3+1 (τ → p/q, как `checks/dirac3p_31`, §266): точки оси x = a + b·p/q с тенью a − b·q/p, |тень| ≤ r; событие — тройка точек осей.
Нить — события с двумя равными координатами (счётная координата вдоль нити, как у оператора из порядка §192). Два мира одного аппроксиманта:
  «срез»    — тень события в шаре радиуса r (настоящий срез кристалла; нити разной густоты, сдвиги по разным осям не перестановочны);
  «решётка» — тень в кубе |тень_i| ≤ r (все тройки точек осей; ровная решётка счёта, все нити одинаковы).
Глубокие события слоя k — тень в шаре r·τ^−k — в обоих мирах одни и те же точки.
Состояние — четыре компоненты на событии: правый и левый (киральность) × спин вверх и вниз. Шаг прогулки:
  (1) поворот на событии: монета [[cos θ, −i sin θ], [−i sin θ, cos θ]] между правым и левым (та же, что в 1+1), только на глубоких событиях;
  (2) три сдвига по нитям осей: компонента со спином вдоль оси переходит к следующему событию нити, против оси — к предыдущему (у левых наоборот).
Порядок осей чередуется (x, y, z на нечётном шаге, z, y, x на чётном), чтобы шаг не выделял порядок: при одном порядке у света поправка первого порядка E² = k² − 2·k_x·k_y·k_z.
Без поворотов каждая компонента бежит по нитям на одно событие за шаг — свет. В однородном мире вдоль оси cos E = cos θ·cos k, как в 1+1.
Проверки: (а) без поворотов — свет; (б) масса = θ × доля глубоких (наклон фазы однородного состояния, k = 0); (в) закон дисперсии E² = m² + k²;
(г) проба: глубина по 4D-тени события, шаг времени — четвёртая координата счёта; (д) срез: как затухают свет (от импульса) и покоящаяся частица (от угла поворота), закон дисперсии на срезе;
(е) откуда это затухание: шаг по слову оси (одно на все нити) против тех же шагов вперемешку против среза.
Счёт — numpy или, если есть, видеокарта (CuPy). Запуск: python walk3_31.py   [PQ=21/13 TH=0.3 TM=4096 TD=1024 LAYERS=3 KB=8; QUICK=1 — 13/8 и короткие прогоны; LIGHT=1 — без (б)–(г); NOGPU=1]
Большие миры на видеокарте (§373): PQ=34/21 LAYERS=4 TM=8192 TD=2048 и PQ=55/34 с теми же ключами."""
import os, sys, time, math, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_D, '..', '..'))
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2
try:
    if os.environ.get('NOGPU'): raise ImportError
    import cupy as xp; xp.zeros(1).sum(); GPU = 'CuPy, ' + xp.cuda.runtime.getDeviceProperties(0)['name'].decode()
except Exception:
    xp = np; GPU = None
asnp = (lambda a: xp.asnumpy(a)) if GPU else (lambda a: a)
QUICK = bool(os.environ.get('QUICK')); p, q = [int(x) for x in os.environ.get('PQ', '13/8' if QUICK else '21/13').split('/')]
LAYERS = int(os.environ.get('LAYERS', '3')); TH = float(os.environ.get('TH', '0.3')); TM = int(os.environ.get('TM', '1024' if QUICK else '4096')); TD = int(os.environ.get('TD', '512' if QUICK else '1024'))
from goldlab.world import regions as Wd
r = Wd.r_for_density31(1.0); L = q + p * p / q

def axis_points():
    """точки одной оси в периоде: координата и тень, по возрастанию координаты"""
    A = 4 * int(L) + 10; a, b = np.meshgrid(np.arange(-A, A), np.arange(-A, A), indexing='ij'); x = a + b * p / q; s = a - b * q / p
    ok = (x >= 0) & (x < L - 1e-9) & (np.abs(s) <= r); v = sorted(set(zip(np.round(x[ok], 9), np.round(s[ok], 9)))); return np.array([u[0] for u in v]), np.array([u[1] for u in v])

class World:
    """события, нити (следующее и предыдущее событие вдоль каждой оси), глубокие слои"""
    def __init__(self, kind):
        self.kind = kind; x1, s1 = AX; N = len(x1); I3 = np.indices((N, N, N)).reshape(3, -1).T; S2 = (s1[I3] ** 2).sum(1)
        keep = np.ones(len(I3), bool) if kind == 'решётка' else S2 <= r * r + 1e-12
        self.N, self.n = N, int(keep.sum()); self.I3, self.S2, self.X = I3[keep], S2[keep], x1[I3[keep]]; self.grid = kind == 'решётка'
        G = np.full(N ** 3, -1, np.int64); G[keep] = np.arange(self.n); G = G.reshape(N, N, N); self.nxt, self.prv, self.nth = [], [], []
        for a in range(3):
            nx = np.full(self.n, -1, np.int64)
            for k in range(1, N + 1):
                todo = nx < 0
                if not todo.any(): break
                cand = np.roll(G, -k, axis=a).reshape(-1)[keep]; sel = todo & (cand >= 0); nx[sel] = cand[sel]
            pv = np.empty(self.n, np.int64); pv[nx] = np.arange(self.n)
            self.nxt.append(xp.asarray(nx)); self.prv.append(xp.asarray(pv)); self.nth.append(np.broadcast_to((G >= 0).sum(axis=a, keepdims=True), G.shape).reshape(-1)[keep])
        self.deep = [self.S2 <= (r * TAU ** (-k)) ** 2 + 1e-12 for k in range(5)]
    def fwd(self, f, a):                                                                   # значение приходит с предыдущего события нити (сдвиг вперёд)
        return xp.roll(f.reshape(self.N, self.N, self.N, -1), 1, axis=a).reshape(f.shape) if self.grid else f[self.prv[a]]
    def bwd(self, f, a):
        return xp.roll(f.reshape(self.N, self.N, self.N, -1), -1, axis=a).reshape(f.shape) if self.grid else f[self.nxt[a]]

SQ = 1 / math.sqrt(2)
if GPU:                                                                                    # те же формулы, что в shifts и coin ниже, одним проходом на видеокарте; psi[событие, 4, проба] подряд в памяти
    _O = lambda k: 'out[(st * 4 + %d) * B + b]' % k
    _HDR = ('long long st = i / B, b = i % B, p = prv[st], q = nxt[st]; T I(0, 1);'
            ' T up = psi[(p * 4) * B + b], dp = psi[(p * 4 + 1) * B + b], lup = psi[(p * 4 + 2) * B + b], ldp = psi[(p * 4 + 3) * B + b];'
            ' T un = psi[(q * 4) * B + b], dn = psi[(q * 4 + 1) * B + b], lun = psi[(q * 4 + 2) * B + b], ldn = psi[(q * 4 + 3) * B + b];')
    _BODY = ['T rp = up + dp, rm = un - dn, lp = lun + ldn, lm = lup - ldp; %s = (rp + rm) * 0.5; %s = (rp - rm) * 0.5; %s = (lp + lm) * 0.5; %s = (lp - lm) * 0.5;' % tuple(_O(k) for k in range(4)),
             'T rp = up - I * dp, rm = un + I * dn, lp = lun - I * ldn, lm = lup + I * ldp; %s = (rp + rm) * 0.5; %s = I * (rp - rm) * 0.5; %s = (lp + lm) * 0.5; %s = I * (lp - lm) * 0.5;' % tuple(_O(k) for k in range(4)),
             '%s = up; %s = dn; %s = lun; %s = ldp;' % tuple(_O(k) for k in range(4))]
    _KS = [xp.ElementwiseKernel('raw T psi, raw int64 prv, raw int64 nxt, int64 B', 'raw T out', _HDR + ' ' + body, 'walk3_shift%d' % a) for a, body in enumerate(_BODY)]
    _KC = xp.ElementwiseKernel('raw T psi, raw float64 c, raw float64 s, int64 B', 'raw T out',
                               'long long st = i / B, b = i % B; double cc = c[st], ss = s[st]; T I(0, 1);'
                               ' for (int k = 0; k < 2; k++) { T R = psi[(st * 4 + k) * B + b], Lf = psi[(st * 4 + 2 + k) * B + b]; out[(st * 4 + k) * B + b] = cc * R - I * ss * Lf; out[(st * 4 + 2 + k) * B + b] = cc * Lf - I * ss * R; }', 'walk3_coin')
def shifts(psi, W, order):
    """три сдвига по нитям в порядке order; psi[событие, 4, проба], компоненты (П↑, П↓, Л↑, Л↓)"""
    for a in order:
        u, d, lu, ld = psi[:, 0], psi[:, 1], psi[:, 2], psi[:, 3]
        if a == 0: rp, rm, lp, lm = (u + d) * SQ, (u - d) * SQ, (lu + ld) * SQ, (lu - ld) * SQ                  # спин вдоль ±x
        elif a == 1: rp, rm, lp, lm = (u - 1j * d) * SQ, (u + 1j * d) * SQ, (lu - 1j * ld) * SQ, (lu + 1j * ld) * SQ   # вдоль ±y
        else: rp, rm, lp, lm = u, d, lu, ld                                                                     # вдоль ±z
        rp, lm, rm, lp = W.fwd(rp, a), W.fwd(lm, a), W.bwd(rm, a), W.bwd(lp, a)                                 # правый «вдоль» и левый «против» — вперёд; остальные — назад
        if a == 0: psi = xp.stack([(rp + rm) * SQ, (rp - rm) * SQ, (lp + lm) * SQ, (lp - lm) * SQ], axis=1)
        elif a == 1: psi = xp.stack([(rp + rm) * SQ, 1j * (rp - rm) * SQ, (lp + lm) * SQ, 1j * (lp - lm) * SQ], axis=1)
        else: psi = xp.stack([rp, rm, lp, lm], axis=1)
    return psi
def coin(psi, c, s):
    """поворот: c, s — cos θ и sin θ по событиям (на неглубоких 1 и 0)"""
    R, Lf = psi[:, :2], psi[:, 2:]; return xp.concatenate([c * R - 1j * s * Lf, -1j * s * R + c * Lf], axis=1)
def run(W, mask, probes, T, tmask=None):
    """прогон: автокорреляции C[t, проба] = ⟨проба|ψ(t)⟩; mask — где разрешён поворот; tmask(t) — маска, зависящая от шага"""
    psi = xp.ascontiguousarray(xp.asarray(probes)); p0 = psi.conj(); C = np.zeros((T + 1, psi.shape[2]), complex); C[0] = asnp((p0 * psi).sum((0, 1)))
    def cs(m): m = xp.asarray(m.astype(float)); return (1 + m * (math.cos(TH) - 1))[:, None, None], (m * math.sin(TH))[:, None, None]
    c, s = cs(mask) if mask is not None else (None, None); B = psi.shape[2]; size = psi.shape[0] * B; buf = xp.empty_like(psi) if GPU else None
    for t in range(1, T + 1):
        if tmask is not None: c, s = cs(tmask(t - 1))
        if GPU:
            if c is not None: _KC(psi, c.ravel(), s.ravel(), B, buf, size=size); psi, buf = buf, psi
            for a in ((0, 1, 2) if t % 2 else (2, 1, 0)): _KS[a](psi, W.prv[a], W.nxt[a], B, buf, size=size); psi, buf = buf, psi
        else:
            if c is not None: psi = coin(psi, c, s)
            psi = shifts(psi, W, (0, 1, 2) if t % 2 else (2, 1, 0))
        if t % 2 == 0: C[t] = asnp((p0 * psi).sum((0, 1)))                                   # дальше нужны только чётные шаги (порядок осей чередуется)
    nrm = float(asnp((xp.abs(psi) ** 2).sum((0, 1))).max()); del psi, p0, c, s, buf
    if GPU: xp.get_default_memory_pool().free_all_blocks()
    return C, nrm
KB = int(os.environ.get('KB', '8'))
def runb(W, mask, probes, T):
    """то же, пачками по KB проб"""
    out = [run(W, mask, probes[:, :, i:i + KB], T) for i in range(0, probes.shape[2], KB)]; return np.concatenate([o[0] for o in out], axis=1), max(o[1] for o in out)
def slope(C):
    """энергия на шаг по наклону фазы автокорреляции на чётных шагах (состояние близко к собственному)"""
    ph = np.unwrap(np.angle(C[::2])); return -np.polyfit(np.arange(len(ph)), ph, 1)[0] / 2
# однородная прогулка: точный оператор 4×4 двух шагов при импульсе k (в единицах счёта) и повороте m
s1_, s2_, s3_ = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex); Z2 = np.zeros((2, 2))
def Uhom(k, m):
    Cn = np.block([[math.cos(m) * np.eye(2), -1j * math.sin(m) * np.eye(2)], [-1j * math.sin(m) * np.eye(2), math.cos(m) * np.eye(2)]])
    S = [np.block([[e, Z2], [Z2, e.conj().T]]) for e in (math.cos(ka) * np.eye(2) - 1j * math.sin(ka) * sg for ka, sg in zip(k, (s1_, s2_, s3_)))]
    return (S[0] @ S[1] @ S[2] @ Cn) @ (S[2] @ S[1] @ S[0] @ Cn)
def branch(k, m):
    """положительная ветвь однородной прогулки: энергия на шаг и спинор (ближайший к спину вверх)"""
    w, v = np.linalg.eig(Uhom(k, m)); E = -np.angle(w) / 2; o = [i for i in np.argsort(E) if E[i] > 1e-12] or list(np.argsort(-E)[:2])
    i = max(o[:2], key=lambda j: abs(v[0, j]) + abs(v[2, j])); return E[i], v[:, i] / np.linalg.norm(v[:, i])
def probes_of(W, ks, m, phys=False, kf=1.0, X=None):
    """пробы: плоская волна (по номеру узла на решётке; по координате на срезе; X — свои координаты событий) × спинор положительной ветви;
    kf — во сколько раз шаг нити длиннее шага счёта (для спинора)"""
    out = []
    for k in ks:
        kc = 2 * np.pi * np.array(k, float) / W.N * kf; ph = np.exp(2j * np.pi * (((W.X if X is None else X) / L if phys or X is not None else W.I3 / W.N) * np.array(k)).sum(1)); out.append(ph[:, None] * branch(kc, m)[1][None, :] / math.sqrt(W.n))
    return np.stack(out, axis=2)
def uniform(W):
    u0 = np.zeros((W.n, 4, 1), complex); u0[:, 0, 0] = u0[:, 2, 0] = 1 / math.sqrt(2 * W.n); return u0

AX = axis_points()
if __name__ == '__main__':
    WL, WS = World('решётка'), World('срез'); kq = 2 * np.pi / WL.N; kp = 2 * np.pi / L
    print('аппроксимант %d/%d: период L = %.3f, r = %.4f, точек на оси %d; решётка счёта %d³ = %d событий, срез %d событий; счёт: %s   %.0f с'
          % (p, q, L, r, WL.N, WL.N, WL.n, WS.n, GPU or ('numpy (видеокарта отключена: NOGPU)' if os.environ.get('NOGPU') else 'numpy (CuPy в окружении нет)'), time.time() - T0), flush=True)
    for W in (WL, WS):
        nt = W.nth[0]; print('   %-8s нити: длина %d–%d событий (медиана по событиям %d); доли глубоких слоёв 1–4: %s' % (W.kind + ':', nt.min(), nt.max(), np.median(nt), ' '.join('%.4f' % d.mean() for d in W.deep[1:])), flush=True)
    # (0) сверка движка: однородный поворот на решётке — энергия по прогону против точного оператора 4×4
    K0 = [(1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 0)]
    C, nrm = runb(WL, np.ones(WL.n, bool), probes_of(WL, K0, TH), 64); Em = np.array([slope(C[:, i]) for i in range(len(K0))]); Ex = np.array([branch(np.array(k) * kq, TH)[0] for k in K0])
    print('сверка движка (решётка, поворот везде θ = %.2f, 64 шага): наибольшее |E_прогон − E_точн| = %.1e; вдоль оси cos E − cos θ·cos k = %.1e; норма %.12f'
          % (TH, np.abs(Em - Ex).max(), abs(math.cos(Em[0]) - math.cos(TH) * math.cos(kq)), nrm), flush=True)
    C, nrm = run(WS, np.ones(WS.n, bool), uniform(WS), 64); print('   срез: норма после 64 шагов %.12f (сдвиги — перестановки событий); однородное состояние при повороте везде: E = %.12f (θ = %.2f)' % (nrm, slope(C[:, 0]), TH), flush=True)
    # (а) без поворотов — свет
    C, nrm = runb(WL, None, probes_of(WL, K0, 0.0), TD); E0 = np.array([slope(C[:, i]) for i in range(len(K0))]); kn = np.array([np.linalg.norm(k) for k in K0]) * kq
    print('(а) без поворотов, решётка счёта: |C(T)| = %.12f (плоская волна — точное собственное состояние); скорость E/|k|: (100) %.6f, (200) %.6f, (300) %.6f, (110) %.5f, (111) %.5f, (210) %.5f; при одном порядке осей (111) дало бы %.4f'
          % (np.abs(C[-1]).min(), E0[0] / kn[0], E0[1] / kn[1], E0[2] / kn[2], E0[3] / kn[3], E0[4] / kn[4], E0[5] / kn[5], math.sqrt(1 - 2 * kq / 3)), flush=True)
    vth = L / WS.nth[0]; qs = np.quantile(vth, [0.1, 0.5, 0.9]); C, nrm = run(WS, None, probes_of(WS, [(1, 0, 0)], 0.0, phys=True), TD)
    print('(а) без поворотов, срез: шаг «к следующему событию нити» в координатах среза: наименьший %.3f, по событиям 10 %% / медиана / 90 %% = %.3f / %.3f / %.3f, средний %.3f, ⟨v²⟩^½ = %.3f (на решётке у всех %.3f)'
          % (vth.min(), qs[0], qs[1], qs[2], vth.mean(), math.sqrt((vth ** 2).mean()), L / WL.N), flush=True)
    print('   плоская волна k = 2π/L на срезе: |C| через 20 / 50 / 200 шагов = %.3f / %.3f / %.3f (на решётке 1.000) — у нитей разная густота; как затухание зависит от импульса — в (д)' % (abs(C[20, 0]), abs(C[50, 0]), abs(C[200, 0])), flush=True)
    if not os.environ.get('LIGHT'):                                                      # LIGHT=1 — только сверка, свет и разделы про срез (д), (е): без долгих прогонов масс
        # (б) масса = θ × доля глубоких: наклон фазы однородного состояния (k = 0)
        rng = np.random.default_rng(2); res = {}
        for W in (WL, WS):
            for nm, mk in [('везде', np.ones(W.n, bool))] + [('глубокие слоя %d' % k, W.deep[k]) for k in range(1, LAYERS + 1)] + [('случайные, доля слоя 1', rng.random(W.n) < W.deep[1].mean()), ('случайные, доля слоя 2', rng.random(W.n) < W.deep[2].mean())]:
                t1 = time.time(); C, nrm = run(W, mk, uniform(W), TM); m = slope(C[:, 0]); f = mk.mean(); res[(W.kind, nm)] = (m, f)
                print('(б) %-8s %-24s доля %.5f: масса %.6f, θ·доля %.6f, отношение %.4f (по первым 64 шагам %.4f); |C(T)| = %.4f; %.0f шагов/с'
                      % (W.kind, nm + ':', f, m, TH * f, m / (TH * f), slope(C[:65, 0]) / (TH * f), abs(C[-1, 0]), TM / (time.time() - t1)), flush=True)
            m1, m2, m3 = (res[(W.kind, 'глубокие слоя %d' % k)][0] for k in (1, 2, 3)); print('   %s: ступени масс слой 1 → 2 → 3: ×%.3f, ×%.3f (τ³ = %.3f; по долям ×%.3f, ×%.3f)' % (W.kind, m1 / m2, m2 / m3, TAU ** 3, W.deep[1].mean() / W.deep[2].mean(), W.deep[2].mean() / W.deep[3].mean()), flush=True)
            if LAYERS > 3: print('   %s: ступень масс слой 3 → 4: ×%.3f (по долям ×%.3f)' % (W.kind, res[(W.kind, 'глубокие слоя 3')][0] / res[(W.kind, 'глубокие слоя 4')][0], W.deep[3].mean() / W.deep[4].mean()), flush=True)
        # (в) закон дисперсии на глубоких слоя 1
        KD = [(1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 0), (2, 2, 0), (2, 2, 2)]
        m1 = res[('решётка', 'глубокие слоя 1')][0]; C, nrm = runb(WL, WL.deep[1], probes_of(WL, KD, m1), TD); E = np.array([slope(C[:, i]) for i in range(len(KD))]); k2 = np.array([np.dot(k, k) for k in KD]) * kq ** 2
        lo = k2 < 0.3 ** 2; c2 = np.polyfit(k2[lo], E[lo] ** 2, 1); Eh = np.array([branch(np.array(k) * kq, m1)[0] for k in KD])
        print('(в) решётка, глубокие слоя 1 (m = %.5f): E(k): %s' % (m1, '; '.join('(%d%d%d) %.5f' % (k + (e,)) for k, e in zip(KD, E))), flush=True)
        print('   подгонка E² = m² + v²k² по %d точкам с |k| < 0.3: m = %.5f, v = %.4f; там же отклонение от √(m² + k²) до %.2f %%, от однородной прогулки с той же массой до %.2f %% (по всем восьми — до %.2f %%); |C(T)| ≥ %.3f'
              % (lo.sum(), math.sqrt(max(c2[1], 0)), math.sqrt(c2[0]), 100 * np.abs(E / np.sqrt(m1 ** 2 + k2) - 1)[lo].max(), 100 * np.abs(E / Eh - 1)[lo].max(), 100 * np.abs(E / Eh - 1).max(), np.abs(C[-1]).min()), flush=True)
        ms = res[('срез', 'глубокие слоя 1')][0]; KS = [(1, 0, 0), (2, 0, 0), (1, 1, 0), (1, 1, 1)]; C, nrm = runb(WS, WS.deep[1], probes_of(WS, KS, ms, phys=True), TD)
        Ecs = []
        for i in range(len(KS)):
            c_ = C[::2, i]; n_ = len(c_) - 1; A = np.abs(np.fft.fft(c_[:-1] * np.hanning(n_), 8 * n_)) ** 2; Ef = -np.fft.fftfreq(8 * n_) * np.pi; sel = (Ef > 0) & (Ef < 1.0); Ecs.append(Ef[sel][np.argmax(A[sel])])
        k2s = np.array([np.dot(k, k) for k in KS]) * kp ** 2; veff = np.sqrt(np.maximum(np.array(Ecs) ** 2 - ms ** 2, 0) / k2s)
        print('(в) срез, глубокие слоя 1 (m = %.5f): пик спектра E(k) при k = 2π/L·(100), (200), (110), (111): %s; v = √(E² − m²)/k = %s (шаг нити: медиана %.3f, ⟨v²⟩^½ = %.3f); |C| через 50 шагов %s'
              % (ms, ' '.join('%.4f' % e for e in Ecs), ' '.join('%.3f' % v for v in veff), qs[1], math.sqrt((vth ** 2).mean()), ' '.join('%.2f' % abs(C[50, i]) for i in range(len(KS)))), flush=True)
        # (г) проба: глубина по 4D-тени, шаг времени — четвёртая координата счёта (та же последовательность теней оси)
        s1 = AX[1]; Tg = min(TM, 2048)
        for k in (1, 2):
            rk2 = (r * TAU ** (-k)) ** 2; f4 = np.mean([(WL.S2 + s1[t] ** 2 <= rk2).mean() for t in range(WL.N)]); C, nrm = run(WL, None, uniform(WL), Tg, tmask=lambda t: WL.S2 + s1[t % WL.N] ** 2 <= rk2)
            print('(г) решётка, глубина по 4D-тени, слой %d: доля глубоких событий %.5f ((π²/32)·τ^−%d = %.5f): наклон фазы по первой и второй половине прогона %.6f и %.6f при θ·доля = %.6f; |C(T)| = %.3f'
                  % (k, f4, 4 * k, math.pi ** 2 / 32 * TAU ** (-4 * k), slope(C[:Tg // 2 + 1, 0]), slope(C[Tg // 2:, 0]), TH * f4, abs(C[-1, 0])), flush=True)
    # (д) срез: затухание света от импульса и покоящейся частицы от угла поворота
    def rate(C, lo=0.3):
        """скорость затухания |C| ~ exp(−Γt) по чётным шагам, пока |C| > lo"""
        a_ = np.abs(C[::2]); n_ = max(int(np.argmax(a_ < lo)) if (a_ < lo).any() else len(a_), 8); return -np.polyfit(2 * np.arange(n_), np.log(a_[:n_]), 1)[0]
    def slope_w(C, lo=0.3):
        """энергия по наклону фазы, пока |C| > lo (не меньше 8 чётных шагов)"""
        a_ = np.abs(C[::2]); n_ = max(int(np.argmax(a_ < lo)) if (a_ < lo).any() else len(a_), 8); return slope(C[:2 * n_ - 1])
    KL = [(1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 1, 1)]; C, nrm = runb(WS, None, probes_of(WS, KL, 0.0, phys=True), TD); kl = np.array([np.linalg.norm(k) for k in KL]) * kp
    Gl = np.array([rate(C[:, i]) for i in range(len(KL))]); vl = np.array([slope_w(C[:65, i]) for i in range(len(KL))]) / kl
    print('(д) срез, свет при |k| = %s вдоль (100), (200), (300), (111): скорость E/|k| = %s (средний шаг нити %.3f); затухание Γ = %s; Γ/k² = %s; в конце прогона |C(T)| = %s (от волны остаётся фон в сотые доли — она рассеяна, а не перестроена)'
          % (' '.join('%.4f' % x for x in kl), ' '.join('%.3f' % x for x in vl), vth.mean(), ' '.join('%.5f' % x for x in Gl), ' '.join('%.3f' % x for x in Gl / kl ** 2), ' '.join('%.3f' % abs(x) for x in C[-1])), flush=True)
    TH0 = TH; outd = []; outk = []; outl = []
    for th_ in ((0.3, 0.1) if QUICK else (0.3, 0.2, 0.1, 0.05)):
        TH = th_; Tm = int(min(max(TM, 4096), 600 / th_)); Tm += Tm % 2; C, nrm = run(WS, WS.deep[1], uniform(WS), Tm); m_ = slope(C[:129, 0]); outd.append((th_, m_ / (th_ * WS.deep[1].mean()), rate(C[:, 0]) / m_))
        C, nrm = runb(WS, WS.deep[1], probes_of(WS, KL, m_, phys=True, kf=vth.mean() * WS.N / L), min(TD, 512)); Ed = np.array([slope_w(C[:, i]) for i in range(len(KL))]); outk.append((th_, m_, Ed, Ed / np.sqrt(m_ ** 2 + (vl * kl) ** 2)))
        C, nrm = run(WL, WL.deep[1], uniform(WL), min(Tm, 2048)); outl.append((th_, slope(C[:, 0]) / (th_ * WL.deep[1].mean()), abs(C[-1, 0])))
    TH = TH0
    print('(д) срез, покоящаяся частица, поворот на глубоких слоя 1: θ — масса/(θ·доля) по первым 128 шагам — затухание Γ/m: %s (на решётке затухания нет)' % '; '.join('%.2f — %.4f — %.4f' % o for o in outd), flush=True)
    print('(д) решётка, та же покоящаяся частица: θ — масса/(θ·доля) — |C(T)|: %s' % '; '.join('%.2f — %.4f — %.4f' % o for o in outl), flush=True)
    for th_, m_, Ed, rt in outk:
        print('(д) срез, закон дисперсии при θ = %.2f (m = %.5f), те же k: E(k) = %s; отношение E/√(m² + E_свет²) со светом на срезе при том же k: %s' % (th_, m_, ' '.join('%.5f' % x for x in Ed), ' '.join('%.4f' % x for x in rt)), flush=True)
    # (е) откуда затухание на срезе: решётка счёта, свет, плоская волна по координате. Шаги нити идут по слову оси (длинный / короткий, порядок кристалла), одно слово на все нити;
    #     для сравнения — те же шаги вперемешку (одно случайное слово на все нити). На срезе слово у каждой нити своё (и своей густоты), а нить меняется на каждом шаге — это (д).
    x1 = AX[0]; sp = np.diff(np.append(x1, x1[0] + L)); kinds, cnt = np.unique(np.round(sp, 6), return_counts=True); xr = x1[0] + np.concatenate([[0.0], np.cumsum(np.random.default_rng(5).permutation(sp))[:-1]])
    oute = []
    for nm, X in (('по слову оси', WL.X), ('вперемешку', xr[WL.I3])):
        C, nrm = runb(WL, None, probes_of(WL, KL[:3], 0.0, X=X), TD); a_ = np.abs(C[::2]); oute.append((nm, [rate(C[:, i]) / kl[i] ** 2 for i in range(3)], a_[len(a_) // 4], a_[len(a_) // 2], a_[-1], a_.min(0)))
    print('(е) решётка счёта, свет, плоская волна по координате вдоль оси, |k| = %s; длины шага нити %s (число на период %s), полудисперсия %.4f' % (' '.join('%.4f' % x for x in kl[:3]), ' '.join('%.4f' % x for x in kinds), ' '.join('%d' % x for x in cnt), sp.var() / 2), flush=True)
    for nm, G, c1, c2, c3, cm in oute:
        print('(е)    шаги %-13s |C| через %d / %d / %d шагов: %s / %s / %s; наименьшее за прогон %s; Γ/k² = %s'
              % (nm + ':', TD // 4, TD // 2, TD, ' '.join('%.4f' % x for x in c1), ' '.join('%.4f' % x for x in c2), ' '.join('%.4f' % x for x in c3), ' '.join('%.4f' % x for x in cm), ' '.join('%.4f' % x for x in G)), flush=True)
    print('(е)    срез (у каждой нити своё слово, частица меняет нить на каждом шаге): Γ/k² = %s — из (д); полудисперсия длины шага по событиям %.3f' % (' '.join('%.3f' % x for x in (Gl / kl ** 2)[:3]), vth.var() / 2), flush=True)
    wd, vd = np.linalg.eig(Uhom((np.pi, 0, 0), TH)); print('удвоитель: в однородной прогулке при k = (π, 0, 0) ветви с энергиями на шаг %s (вторая копия частицы на краю зоны, как в 1+1, §334)' % ' '.join('%.3f' % x for x in sorted(set(np.round(np.abs(np.angle(wd)) / 2, 3)))), flush=True)
    print('прогулка 3+1: готово   %.0f с' % (time.time() - T0))
