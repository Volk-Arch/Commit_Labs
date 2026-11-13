"""§490 (было §470): рождение пар из моря в 1+1 на операторе порядка — мера без перескока через край зоны.
Цепочка из ядра (world/mir.py: события — core, глубина — iterate), нить замкнута в кольцо: производная по счёту на замкнутой нити (k = 2πn/N на (−π, π]),
поле — поток через кольцо, k → k + Φ(t)/N (перепада потенциала нет, §469). Масса β·θ на всех событиях или на глубоких. Вакуум — море.
ЧТО БЫЛО НЕ ТАК (§470). У производной по счёту дисперсия рвётся на |k| = π: состояние моря, которое поле проносит через край, скачком попадает в верхнюю зону — «ложная пара».
При массе на глубоких событиях кристалл смешивает импульсы, и разделить пары по конечному импульсу нельзя.
МЕРА БЕЗ ПЕРЕСКОКА — три условия сразу:
  (1) у моря нет «дна»: в начале заняты только состояния с энергией в (−ε_дна, 0), ε_дна = π − ΔK − запас; ΔK — полный сдвиг импульса за импульс поля. Тогда ни одно занятое
      состояние не доходит до края зоны, а до щели за ΔK < π/2 доходят только занятые — тоннелю дно не нужно;
  (2) пары — заселённость верхней зоны по ЭНЕРГИИ (базис H при текущем потоке) в окне (0, ε_окна) над щелью; импульс не используется;
  (3) скорость — «первый проход»: два импульса с одинаковым включением и выключением и разной длиной плато; пары считаются после плавного выключения (виртуальной поляризации нет),
      скорость = разность счётов / разность длин плато. При ΔK ≤ 0.9 отражённые от первой брэгговской щели кристалла (энергия 0.55, |k| ≈ 0.5) не успевают вернуться к главной щели.
Сверка — Швингер 1+1: пар на событие и единицу времени (E/2π)·e^{−π·щель²/E}; контроль — ровная масса с той же щелью.
Запуск: python pairs11_order.py N θ (глубокие|все) E1,E2,...   (переменные: DKR — сдвиг на включение, P1, P2 — сдвиги на коротком и длинном плато; FLOOR=1 — показать «пол» без меры; INST=1 — вторая мера: рост на плато в базисе текущего поля)."""
import os, sys, math, time, numpy as np
from scipy.special import jv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import mir
DT = 0.25; MARG = 0.25

class Ring:
    """кольцо из N событий цепочки ядра; H(Φ) = σ_x·k(Φ) + σ_z·масса, k — производная по счёту на замкнутой нити"""
    def __init__(self, N, mass):
        self.N = N; self.mass = np.asarray(mass, float); self.n = np.fft.fftfreq(N) * N; self.R = math.pi + float(np.abs(self.mass).max()) + 1e-9
    def k(self, phi): return (2 * np.pi * self.n / self.N + phi / self.N + np.pi) % (2 * np.pi) - np.pi
    def mul(self, v, phi):
        """H(Φ)·v; v — массив (N, 2, …)"""
        d = np.fft.ifft(self.k(phi).reshape((-1,) + (1,) * (v.ndim - 1)) * np.fft.fft(v, axis=0), axis=0); m = self.mass.reshape((-1,) + (1,) * (v.ndim - 2))
        return np.stack([d[:, 1] + m * v[:, 0], d[:, 0] - m * v[:, 1]], 1)
    def dense(self, phi):
        F = np.exp(2j * np.pi * np.outer(np.arange(self.N), self.n) / self.N) / math.sqrt(self.N); D = (F * self.k(phi)) @ F.conj().T     # тот же знак, что в mul (обратное БПФ)
        return np.kron(D, [[0, 1], [1, 0]]) + np.kron(np.diag(self.mass), [[1, 0], [0, -1]])
    def step(self, v, phi, dt=DT):
        """e^{−iH(Φ)dt}·v рядом Чебышёва (коэффициенты Бесселя) — точно до 10⁻¹²"""
        z = self.R * dt; c = [(2 - (j == 0)) * (-1j) ** j * jv(j, z) for j in range(40)]; t0 = v; t1 = self.mul(v, phi) / self.R; out = c[0] * t0 + c[1] * t1
        for j in range(2, 40):
            if abs(c[j]) < 1e-13: break
            t0, t1 = t1, 2 * self.mul(t1, phi) / self.R - t0; out = out + c[j] * t1
        return out

def chain_ring(N, theta, kind):
    x, s, r = mir.chain(N + 0.5); s = s[:N]; deep = mir.depth(s, r) >= 1; return Ring(N, np.where(deep, theta, 0.0) if kind == 'глубокие' else np.full(N, theta)), deep

def sea(ring, cut=None):
    e, W = np.linalg.eigh(ring.dense(0.0)); keep = (e < 0) & ((e > -cut) if cut is not None else True); return float(np.abs(e).min()), W[:, keep].reshape(ring.N, 2, -1)

def count(ring, P, phi, ew):
    """заселённость верхней зоны H(Φ): (в окне 0 < E < ε_окна, вся, энергии, заселённости)"""
    e, W = np.linalg.eigh(ring.dense(phi)); up = e > 0; occ = (np.abs(W[:, up].conj().T @ P.reshape(2 * ring.N, -1)) ** 2).sum(1); return float(occ[e[up] < ew].sum()), float(occ.sum()), e[up], occ

def ramp(Ef, dkr):
    R = max(4, int(round(2 * dkr / Ef / DT))); return np.sin(np.pi / 2 * (np.arange(R) + 0.5) / R) ** 2 * Ef

def first_pass(ring, Ef, dkr=0.2, p1=0.1, p2=0.5):
    """скорость рождения по первому проходу: (щель, пары после короткого и длинного импульса, вне окна, скорость на событие и единицу времени)"""
    DK = 2 * dkr + p2; gap, P = sea(ring, math.pi - DK - MARG); ew = gap + DK + MARG; up = ramp(Ef, dkr); T1, T2 = int(round(p1 / Ef / DT)), int(round(p2 / Ef / DT)); Phi = 0.0; res = []
    for E_ in up: P = ring.step(P, Phi + E_ * DT * ring.N / 2); Phi += E_ * DT * ring.N
    for i in range(T2 + 1):
        if i in (T1, T2):
            Q, Ph = P, Phi
            for E_ in up[::-1]: Q = ring.step(Q, Ph + E_ * DT * ring.N / 2); Ph += E_ * DT * ring.N
            res.append(count(ring, Q, Ph, ew)[:2])
        if i < T2: P = ring.step(P, Phi + Ef * DT * ring.N / 2); Phi += Ef * DT * ring.N
    (n1, _), (n2, a2) = res; return gap, n1, n2, a2 - n2, (n2 - n1) / ((T2 - T1) * DT * ring.N)

def inst_rate(ring, Ef, dkr=0.3, dkp=0.6, nread=10):
    """вторая мера (для сверки): рост заселённости верхней зоны в базисе текущего потока на плато поля — поляризация моря на плато постоянна, растут только настоящие пары.
    Возвращает (щель, заселённость окна по времени, скорость на событие по наклону последних двух третей плато)."""
    DK = dkr + dkp; gap, P = sea(ring, math.pi - DK - MARG); ew = gap + DK + MARG; up = ramp(Ef, dkr); T = int(round(dkp / Ef / DT)); Phi = 0.0; ts, ns = [], []
    for E_ in up: P = ring.step(P, Phi + E_ * DT * ring.N / 2); Phi += E_ * DT * ring.N
    for i in range(T + 1):
        if i % max(1, T // (nread - 1)) == 0: ts.append(i * DT); ns.append(count(ring, P, Phi, ew)[0])
        if i < T: P = ring.step(P, Phi + Ef * DT * ring.N / 2); Phi += Ef * DT * ring.N
    ts, ns = np.array(ts), np.array(ns); h = len(ts) // 3; return gap, ns, np.polyfit(ts[h:], ns[h:], 1)[0] / ring.N

def floor(ring, Ef, DK=1.2, dkr=0.25):
    """без меры (всё море, счёт всей верхней зоны по энергии) — чтобы показать ложные пары и их «пол» у щели: (энергии, заселённости)"""
    gap, P = sea(ring); up = ramp(Ef, dkr); T = int(round((DK - 2 * dkr) / Ef / DT)); Phi = 0.0
    for E_ in np.concatenate([up, np.full(T, Ef), up[::-1]]): P = ring.step(P, Phi + E_ * DT * ring.N / 2); Phi += E_ * DT * ring.N
    _, _, e, occ = count(ring, P, Phi, math.pi); return e, occ

def schwinger(E, gap): return E / (2 * math.pi) * math.exp(-math.pi * gap * gap / E)

def run(N, theta, kind, fields, log=print, **kw):
    ring, deep = chain_ring(N, theta, kind); rows = []
    for Ef in fields:
        T0 = time.time(); gap, n1, n2, out, g = first_pass(ring, Ef, **kw); rows.append((Ef, g, g / schwinger(Ef, gap)))
        log('   E = %.4f: пар после короткого и длинного импульса %.4f, %.4f (вне окна %.4f); скорость на событие %.3e, Швингер %.3e, отношение %.3f   %.0f с' % (Ef, n1, n2, out, g, schwinger(Ef, gap), rows[-1][2], time.time() - T0))
    sl = np.polyfit([1 / e for e, _, _ in rows], np.log([g / e for e, g, _ in rows]), 1)[0] if len(rows) > 1 and all(g > 0 for _, g, _ in rows) else float('nan')
    log('   наклон ln(Γ/E) по 1/E: %.4f; −π·щель² = %.4f; отношение %.3f' % (sl, -math.pi * gap ** 2, sl / (-math.pi * gap ** 2)))
    return gap, rows, sl / (-math.pi * gap ** 2)

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 377; TH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2; KIND = sys.argv[3] if len(sys.argv) > 3 else 'глубокие'
    kw = dict(dkr=float(os.environ.get('DKR', 0.2)), p1=float(os.environ.get('P1', 0.1)), p2=float(os.environ.get('P2', 0.5))); log = lambda s: print(s, flush=True)
    ring, deep = chain_ring(N, TH, KIND); gap, _ = sea(ring); FIELDS = [float(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else [math.pi * gap ** 2 / a for a in (5.5, 4.5, 3.5, 2.7, 2.0, 1.4)]
    log('кольцо из %d событий (глубоких %.3f), масса %.2f (%s), щель %.4f; сдвиги: включение %.2f, плато %.2f и %.2f' % (N, deep.mean(), TH, KIND, gap, kw['dkr'], kw['p1'], kw['p2']))
    if os.environ.get('INST') == '1':
        for nm, rg in (('масса на глубоких', ring), ('ровная масса с той же щелью', Ring(N, np.full(N, gap)))):
            for Ef in FIELDS: g_, ns, v = inst_rate(rg, Ef); log('   мера «на плато», %s, E = %.4f: пар в окне в начале и конце плато %.4f → %.4f; скорость на событие %.3e, Швингер %.3e, отношение %.3f' % (nm, Ef, ns[0], ns[-1], v, schwinger(Ef, g_), v / schwinger(Ef, g_)))
    elif os.environ.get('FLOOR') == '1':
        for Ef in FIELDS:
            e, occ = floor(ring, Ef); ed = np.arange(0.0, 3.21, 0.4); log('   без меры, E = %.4f, ΔK = 1.2: заселённость по энергии (шаг 0.4): %s; Швингер за импульс ≈ %.3f' % (Ef, ' '.join('%.3f' % occ[(e >= a) & (e < a + 0.4)].sum() for a in ed), schwinger(Ef, gap) * N * 0.95 / Ef))
    else:
        run(N, TH, KIND, FIELDS, log, **kw)
        if KIND == 'глубокие': log('контроль — ровная масса с той же щелью %.4f:' % gap); run(N, gap, 'все', FIELDS, log, **kw)
