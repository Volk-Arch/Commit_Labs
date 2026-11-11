"""§366 (Н5): честный 3+1, две частицы со сжатием — прогулка уголками пары на решётке счёта (одна частица — `walk3_31`, §365).
Состояние пары — Ψ[спин A, спин B, место A, место B]: 16 компонент на каждой паре мест. Шаг: повороты A и B на своих глубоких событиях, сдвиги A и B по нитям (как в `walk3_31`),
затем встреча: фаза e^{iγ}, когда обе частицы на одном событии (как в 1+1, `collide_31`, §334). Частицы различимы.
Правило встречи в мире 3+1: встреча — общее СОБЫТИЕ среза (тень в шаре); общее место решётки счёта, которое не событие, встречей не считается (meet — маска событий;
для сравнения считается и прежнее «любое общее место»).
Два хранения одной и той же прогулки:
  целиком — массив на всех парах мест (малый куб);
  сжато   — произведение двух одночастичных волн (два трёхмерных массива) плюс поправка Δ по блокам b³ × b³ пар мест. Без встреч Δ = 0 точно; встреча кладёт в Δ источник
            (e^{iγ} − 1)·ψ_A(x) ⊗ ψ_B(x) на диагонали. Блок заводится, когда в него приходит заметная норма, и выбрасывается, когда становится незаметным («заметно» — норма
            плюс удвоенное перекрытие с произведением выше порога); отброшенная норма печатается на каждом шаге. Память под блоки берётся один раз (CAPGB, ГБ), шаги идут на месте.
Детектор (rdet) — поглощающая оболочка вокруг места встречи: блоки, где хотя бы одна частица ушла от него дальше rdet мест, снимаются в счётчик (направления на частицы, норма,
перекрытие с произведением, набеги фазы — импульсы) и убираются из памяти — память ограничена объёмом внутри оболочки. Учёт нормы точный: 1 = ‖хранимое‖² + Σ по снятым и выброшенным блокам (‖блок‖² + 2 Re⟨ψ_A ⊗ ψ_B|блок⟩); у снятого вперёд
перекрытие отрицательно — это убыль нерассеянной волны, которой оплачено рассеянное.
Проверки: (1) 1+1 — тот же счёт, что `collide_31`; (2) малый куб: сжатое хранение против полного при обоих правилах встречи, учёт нормы с детектором; (3) без встреч пара остаётся
произведением двух одночастичных волн, запутанность рождают только встречи; (4) однородная среда: полный импульс сохраняется; (5) большой мир: два правила встречи и детектор.
Счёт — numpy или, если есть, видеокарта (CuPy). Запуск: python pair2_31.py   [QUICK=1 — короткие прогоны; NOGPU=1]
Ключи (5): PQ5=13/8 (мир 39³; 21/13 — 63³, 55/34 — 165³) B5=3 SIG5=2.5 K5=5 SEP5=16 (пакеты: ширина, импульс в 2π/N, начальное расстояние) EPS=1e-9 (порог блока) CAPGB=11 (память под блоки, ГБ)
TC5=16 (шагов в сравнении правил встречи; 0 — пропустить) T5=40 RDET=12 (шагов с детектором, 0 — пропустить, и радиус оболочки в местах) MEET5=events (all — прогон с детектором при правиле «любое общее место»)
SNAP5=12,20 (шаги, на которых снимаются импульсы рассеянной волны) DUMP5=файл.npz (счётчик детектора и ряды по шагам). Большой прогон на видеокарте (§373) — те же ключи без детектора."""
import os, sys, time, math, gc, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); sys.path.insert(0, os.path.join(_D, '..', '..'))
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; SQ = 1 / math.sqrt(2); QUICK = bool(os.environ.get('QUICK'))
try:
    if os.environ.get('NOGPU'): raise ImportError
    import cupy as xp; xp.zeros(1).sum(); GPU = 'CuPy'
except Exception:
    xp = np; GPU = None
asnp = (lambda a: xp.asnumpy(a)) if GPU else (lambda a: a)
def rot(u, d, a):                                                                         # спин в базис «вдоль / против оси a»
    if a == 0: return (u + d) * SQ, (u - d) * SQ
    if a == 1: return (u - 1j * d) * SQ, (u + 1j * d) * SQ
    return u, d
def unrot(pl, mi, a):
    if a == 0: return (pl + mi) * SQ, (pl - mi) * SQ
    if a == 1: return (pl + mi) * SQ, 1j * (pl - mi) * SQ
    return pl, mi
def coin(psi, sp, c, s):
    """поворот частицы со спиновой осью sp; c, s — cos θ и sin θ по её местам (форма — под компоненту без спиновой оси)"""
    X = xp.moveaxis(psi, sp, 0); out = xp.empty(X.shape, X.dtype)
    out[0] = c * X[0] - 1j * s * X[2]; out[1] = c * X[1] - 1j * s * X[3]; out[2] = -1j * s * X[0] + c * X[2]; out[3] = -1j * s * X[1] + c * X[3]; return xp.moveaxis(out, 0, sp)
def shift(psi, sp, lat, a):
    """сдвиг частицы (спиновая ось sp, оси мест lat) вдоль её оси a — на всём массиве"""
    if psi.shape[lat[a]] == 1: return psi                                                # вдоль оси одно место — сдвиг тождествен
    X = xp.moveaxis(psi, sp, 0); ax = lat[a] - 1 if lat[a] > sp else lat[a]
    rp, rm = rot(X[0], X[1], a); lp, lm = rot(X[2], X[3], a)
    rp, lm, rm, lp = xp.roll(rp, 1, ax), xp.roll(lm, 1, ax), xp.roll(rm, -1, ax), xp.roll(lp, -1, ax)
    u, d = unrot(rp, rm, a); lu, ld = unrot(lp, lm, a); return xp.moveaxis(xp.stack([u, d, lu, ld]), 0, sp)
def order(t): return (0, 1, 2) if t % 2 else (2, 1, 0)
def cs_of(mask, th, shape): m = xp.asarray(mask, dtype=float); return (1 + m * (math.cos(th) - 1)).reshape(shape), (m * math.sin(th)).reshape(shape)
def step1(psi, t, c, s):
    """шаг одной частицы: psi[спин, x, y, z]"""
    psi = coin(psi, 0, c, s)
    for a in order(t): psi = shift(psi, 0, (1, 2, 3), a)
    return psi
class Full:
    """пара целиком: Ψ[спин A, спин B, xA, yA, zA, xB, yB, zB]; meet — места, где общее место считается встречей (None — любое)"""
    def __init__(self, psiA, psiB, maskA, maskB, thA, thB, gamma, meet=None):
        self.psi = xp.einsum('axyz,bpqr->abxyzpqr', xp.asarray(psiA), xp.asarray(psiB)); sh = psiA.shape[1:]; self.sh = sh
        self.cA, self.sA = cs_of(maskA, thA, (1,) + sh + (1, 1, 1)); self.cB, self.sB = cs_of(maskB, thB, (1, 1, 1, 1) + sh); self.ph = np.exp(1j * gamma)
        sel = np.ones(int(np.prod(sh)), bool) if meet is None else np.asarray(meet, bool).ravel(); self.ix = tuple(xp.asarray(v.ravel()[sel]) for v in np.indices(sh))
    def step(self, t):
        p = coin(coin(self.psi, 0, self.cA, self.sA), 1, self.cB, self.sB)
        for a in order(t): p = shift(p, 0, (2, 3, 4), a)
        for a in order(t): p = shift(p, 1, (5, 6, 7), a)
        if self.ph != 1: i, j, k = self.ix; p[:, :, i, j, k, i, j, k] *= self.ph
        self.psi = p
    def norm(self): return float(asnp((xp.abs(self.psi) ** 2).sum()))
    def overlap(self, a, b): return complex(asnp(xp.einsum('axyz,bpqr,abxyzpqr->', a.conj(), b.conj(), self.psi)))
class Index:
    """место блока по его коду: отсортированные коды и поиск делением пополам (таблица на все пары блоков не нужна — мир может быть любого размера)"""
    def __init__(self): self.set(np.zeros(0, np.int64))
    def set(self, codes): self.p = np.argsort(codes, kind='stable'); self.c = np.asarray(codes, np.int64)[self.p]
    def find(self, q):
        q = np.asarray(q, np.int64)
        if not len(self.c): return np.full(len(q), -1, np.int64)
        i = np.minimum(np.searchsorted(self.c, q), len(self.c) - 1); return np.where(self.c[i] == q, self.p[i], -1)
class Sparse:
    """пара = произведение одночастичных волн + поправка по блокам: Ψ = ψ_A ⊗ ψ_B + Δ. Без встреч Δ = 0 точно; встреча кладёт в Δ источник (e^{iγ} − 1)·ψ_A(x) ⊗ ψ_B(x)
    на диагонали x_A = x_B (meet — на каких местах общее место считается встречей; None — на любых). Δ хранится блоками: data[блок, спин A, спин B, b³ мест A, b³ мест B],
    keys[блок] — номера блока A (3) и блока B (3), codes — их коды. Память под блоки берётся один раз (cap блоков); поворот, сдвиг и чистка идут на месте, порциями:
    сверх отведённого нужна шестая часть занятого (крайние слои при сдвиге). rdet, x0 — детектор: блоки, где хотя бы одна частица дальше rdet мест от места встречи x0, снимаются в счётчик det и убираются.
    Учёт нормы: 1 = ‖хранимое‖² + (det_n + 2 Re det_z) + (dropped + 2 Re zdrop) с точностью до перекрытий слоёв, отброшенных внутри сдвига (каждое не больше порога)."""
    def __init__(self, psiA, psiB, maskA, maskB, thA, thB, gamma, b, eps, cap=None, meet=None, rdet=None, x0=None):
        N = psiA.shape[1:]; self.N, self.b, self.eps = N, b, eps; self.NB = tuple(n // b for n in N); assert all(n % b == 0 for n in N)
        self.a, self.b_ = xp.asarray(psiA), xp.asarray(psiB); rd = self.a.real.dtype                # одинарная точность состояния — такие же маски (иначе всё уйдёт в двойную)
        self.c1A, self.c1B = tuple(f.astype(rd) for f in cs_of(maskA, thA, N)), tuple(f.astype(rd) for f in cs_of(maskB, thB, N))
        self.dims = self.NB * 2; tot = math.prod(int(x) for x in self.dims); self.cap = int(min(tot, cap or tot)); self.CH = max(1, 2 ** 28 // (16 * b ** 6 * self.a.itemsize))   # порция — четверть гигабайта
        self.keys = np.zeros((0, 6), np.int64); self.codes = np.zeros(0, np.int64); self.ix = Index(); self.data = xp.zeros((self.cap, 4, 4) + (b,) * 6, self.a.dtype)
        self.w = np.zeros(0); self.zb = np.zeros(0, complex)                                 # на конец шага: нормы блоков и перекрытия ⟨ψ_A ⊗ ψ_B|блок⟩
        self.dropped = 0.0; self.zdrop = 0j; self.skipped = 0.0; self.born = [0.0, 0.0]      # отброшено порогом (норма и перекрытие), непримененный источник ниже порога; born: сумма норм источника и она же × шаг
        self.rdet = rdet; self.k0 = None if x0 is None else np.array(x0) // b; self.det_n = 0.0; self.det_z = 0j; self.det = []   # детектор: радиус оболочки, блок места встречи; снятая норма, её перекрытие с произведением, записи
        self.MA = [self.bl1(f) for f in self.c1A]; self.MB = [self.bl1(f) for f in self.c1B]; self.ph = complex(np.exp(1j * gamma))
        self.Mm = None if meet is None else self.bl1(xp.asarray(np.asarray(meet), dtype=rd))  # маска встречи по блокам
        self.ijk = tuple(xp.asarray(v.ravel()) for v in np.indices((b, b, b))); self.allb = np.indices(self.NB).reshape(3, -1).T; self.dg = self.code(np.hstack([self.allb, self.allb]))
    def bl1(self, f):
        """[…, x, y, z] → [блок(3), …, b, b, b]"""
        b = self.b; return xp.moveaxis(xp.asarray(f).reshape(f.shape[:-3] + (self.NB[0], b, self.NB[1], b, self.NB[2], b)), (-6, -4, -2), (0, 1, 2))
    def code(self, k): return np.ravel_multi_index(tuple(np.asarray(k).reshape(-1, 6).T), self.dims)
    def chunks(self, n=None): n = len(self.keys) if n is None else n; return [(s, min(s + self.CH, n)) for s in range(0, n, self.CH)]
    def addkeys(self, cand):
        """завести блоки с данными кодами, которых ещё нет (в порядке появления); новый блок — нули"""
        cand = np.asarray(cand, np.int64); cand = cand[self.ix.find(cand) < 0]
        if not len(cand): return
        new = cand[np.sort(np.unique(cand, return_index=True)[1])]; n0 = len(self.keys); n1 = n0 + len(new)
        if n1 > self.cap: raise MemoryError('поправке нужно %d блоков, отведено %d' % (n1, self.cap))
        self.keys = np.concatenate([self.keys, np.array(np.unravel_index(new, self.dims)).T.reshape(-1, 6)]); self.codes = np.concatenate([self.codes, new]); self.ix.set(self.codes); self.data[n0:n1] = 0
    def remove(self, keep):
        """убрать блоки (keep — какие остаются): остальные сдвигаются к началу, место блока не больше прежнего"""
        idx = np.nonzero(keep)[0]; fresh = len(self.w) == len(keep); self.keys, self.codes = self.keys[keep], self.codes[keep]
        self.w, self.zb = (self.w[keep], self.zb[keep]) if fresh else (np.zeros(0), np.zeros(0, complex))   # нормы на конец шага — только если они сняты с нынешнего набора блоков
        for s, e in self.chunks():
            if idx[e - 1] != e - 1: self.data[s:e] = self.data[xp.asarray(idx[s:e])]
        self.ix.set(self.codes)
    def coin(self, P):
        """поворот частицы P на её глубоких событиях, на месте"""
        b = self.b; sp, M, c0, shp = (1, self.MA, 0, (-1, 1, b, b, b, 1, 1, 1)) if P == 'A' else (2, self.MB, 3, (-1, 1, 1, 1, 1, b, b, b))
        for s, e in self.chunks():
            kk = tuple(self.keys[s:e, c0:c0 + 3].T); c, sn = M[0][kk].reshape(shp), M[1][kk].reshape(shp); X = xp.moveaxis(self.data[s:e], sp, 0)
            for k in (0, 1): R = X[k].copy(); Lf = X[k + 2]; X[k] = c * R - 1j * sn * Lf; X[k + 2] = c * Lf - 1j * sn * R
    def shift(self, P, a):
        """сдвиг частицы P вдоль её оси a, на месте: спин — в базис «вдоль / против оси», внутри блока сдвиг на одно место, крайний слой уходит в соседний блок
        (блок заводится, если норма слоя выше порога; иначе слой отброшен), спин — обратно"""
        b = self.b; sp, la, kc = (1, 3 + a, a) if P == 'A' else (2, 6 + a, 3 + a); n = len(self.keys); D = self.data
        lay = lambda V, i: V[(slice(None),) * (la - 1) + (i,)]                              # слой i вдоль оси сдвига в компоненте V[блок, спин другой частицы, места]
        nF, nB = np.zeros(n), np.zeros(n)                                                    # нормы уходящих слоёв: вперёд идут (П вдоль, Л против), назад — (П против, Л вдоль)
        for s, e in self.chunks():
            X = xp.moveaxis(D[s:e], sp, 0); f2 = lambda V: asnp((xp.abs(V) ** 2).reshape(e - s, -1).sum(1))
            if a < 2:
                for j in (0, 2): u = X[j].copy(); X[j], X[j + 1] = rot(u, X[j + 1], a)
            nF[s:e] = f2(lay(X[0], b - 1)) + f2(lay(X[3], b - 1)); nB[s:e] = f2(lay(X[1], 0)) + f2(lay(X[2], 0))
        kF = self.keys.copy(); kF[:, kc] = (kF[:, kc] + 1) % self.NB[a]; kB = self.keys.copy(); kB[:, kc] = (kB[:, kc] - 1) % self.NB[a]; cF, cB = self.code(kF), self.code(kB)
        self.addkeys(np.concatenate([cF[nF > self.eps], cB[nB > self.eps]])); dF, dB = self.ix.find(cF), self.ix.find(cB); self.dropped += float(nF[dF < 0].sum() + nB[dB < 0].sum())
        Xall = xp.moveaxis(D[:len(self.keys)], sp, 0)
        for jj, dst, i0, i1 in (((0, 3), dF, b - 1, 0), ((1, 2), dB, 0, b - 1)):             # i0 — уходящий слой, i1 — слой соседа, куда он приходит
            BL = xp.empty((2, n, 4) + (b,) * 5, D.dtype); v = np.nonzero(dst >= 0)[0]; gv, gd = xp.asarray(v), xp.asarray(dst[v])
            for s, e in self.chunks(n):
                X = xp.moveaxis(D[s:e], sp, 0)
                for q, j in enumerate(jj):
                    V = X[j]; BL[q, s:e] = lay(V, i0)
                    for i in (range(b - 1, 0, -1) if i0 else range(b - 1)): lay(V, i)[...] = lay(V, i - 1 if i0 else i + 1)
                    lay(V, i1)[...] = 0
            for q, j in enumerate(jj):
                W = lay(Xall[j], i1)
                for s in range(0, len(v), 4 * self.CH): W[gd[s:s + 4 * self.CH]] = BL[q][gv[s:s + 4 * self.CH]]
            del BL
        if a < 2:
            for s, e in self.chunks():
                X = xp.moveaxis(D[s:e], sp, 0)
                for j in (0, 2): pl = X[j].copy(); X[j], X[j + 1] = unrot(pl, X[j + 1], a)
        if GPU: xp.get_default_memory_pool().free_all_blocks()
    def wz(self, pos=None, cross=True):
        """нормы блоков и (cross) их перекрытия с произведением ⟨ψ_A ⊗ ψ_B|блок⟩ — у блоков pos или у всех; одночастичные волны берутся на той же стадии шага, что и поправка"""
        n = len(self.keys) if pos is None else len(pos); w = np.zeros(n); zb = np.zeros(n, complex); A, B = (self.bl1(self.a), self.bl1(self.b_)) if cross else (None, None)
        for s in range(0, n, self.CH):
            e = min(s + self.CH, n); D = self.data[s:e] if pos is None else self.data[xp.asarray(pos[s:e])]; K = self.keys[s:e] if pos is None else self.keys[pos[s:e]]
            w[s:e] = asnp((xp.abs(D) ** 2).reshape(e - s, -1).sum(1))
            if cross: t = xp.einsum('naxyz,nabxyzpqr->nbpqr', A[tuple(K[:, :3].T)].conj(), D); zb[s:e] = asnp((B[tuple(K[:, 3:].T)].conj() * t).reshape(e - s, -1).sum(1))
        return w, zb
    def measure(self): self.w, self.zb = self.wz()                                         # состояние на конец шага
    def momenta(self, pos):
        """у блоков pos — ⟨Δ(x_A, x_B)|Δ(x_A + e, x_B ± e)⟩ вдоль трёх осей: сдвиг обеих частиц в одну сторону (фаза — полный импульс пары вдоль оси) и в разные
        (фаза — удвоенный относительный импульс). Сдвиг одной частицы на место даёт точный ноль: поправка живёт только на парах с чётной разностью мест по каждой оси"""
        b = self.b; out = np.zeros((len(pos), 6), complex); f1 = lambda X: asnp(X.reshape(X.shape[0], -1).sum(1)).astype(complex); lo, hi = slice(0, b - 1), slice(1, b)
        for s in range(0, len(pos), self.CH):
            D = self.data[xp.asarray(pos[s:s + self.CH])]
            for e in range(3):
                i0, i1, j0, j1 = ([slice(None)] * 9 for _ in range(4)); i0[3 + e], i0[6 + e], i1[3 + e], i1[6 + e] = lo, lo, hi, hi; j0[3 + e], j0[6 + e], j1[3 + e], j1[6 + e] = lo, hi, hi, lo
                out[s:s + self.CH, e] = f1(D[tuple(i0)].conj() * D[tuple(i1)]); out[s:s + self.CH, 3 + e] = f1(D[tuple(j0)].conj() * D[tuple(j1)])
        return out
    def detect(self, t):
        """детектор — поглощающая оболочка вокруг места встречи: блоки, где хотя бы одна частица дальше rdet мест от места встречи (по номерам блоков, с учётом кольца),
        снимаются в счётчик и убираются — после каждого сдвига, чтобы блоки за оболочкой не копились. Запись: шаг, номера блоков A и B, норма, перекрытие с произведением (на этой же стадии шага), импульсы (`momenta`) и норма соседей.
        Снимаемый блок только что заведён и тонок вдоль оси, по которой в него пришли, поэтому импульсы берутся у его соседей, оставшихся внутри оболочки"""
        b = self.b; NBa = np.array(self.NB); h = NBa // 2; far = lambda k: (((k - self.k0 + h) % NBa - h) ** 2).sum(1) * b ** 2 > self.rdet ** 2; out = far(self.keys[:, :3]) | far(self.keys[:, 3:])
        if not out.any(): return
        idx = np.nonzero(out)[0]; w, zb = self.wz(idx); P = []
        for q in range(6):
            for sg in (-1, 1): kk = self.keys[idx].copy(); kk[:, q] = (kk[:, q] + sg) % self.dims[q]; p = self.ix.find(self.code(kk)); p[(p >= 0) & out[np.maximum(p, 0)]] = -1; P.append(p)
        P = np.stack(P, 1); band = np.unique(P[P >= 0]); row = np.full(len(self.keys), -1); row[band] = np.arange(len(band)); cb = self.momenta(band); wb = self.wz(band, cross=False)[0]
        cor = np.zeros((len(idx), 6), complex); wn = np.zeros(len(idx))
        for c in range(12): v = P[:, c] >= 0; cor[v] += cb[row[P[v, c]]]; wn[v] += wb[row[P[v, c]]]
        self.det.append((np.full(len(idx), t), self.keys[idx].copy(), w, zb, cor, wn)); self.det_n += float(w.sum()); self.det_z += complex(zb.sum()); self.remove(~out)
    def step(self, t):
        for P in 'AB':                                                                       # одночастичные волны идут теми же стадиями, что и поправка: ψ_A ⊗ ψ_B — произведение на каждой стадии
            c, s = self.c1A if P == 'A' else self.c1B
            if P == 'A': self.a = coin(self.a, 0, c, s)
            else: self.b_ = coin(self.b_, 0, c, s)
            if len(self.keys): self.coin(P)
            for ax in order(t):
                if P == 'A': self.a = shift(self.a, 0, (1, 2, 3), ax)
                else: self.b_ = shift(self.b_, 0, (1, 2, 3), ax)
                if len(self.keys):
                    self.shift(P, ax)
                    if self.rdet is not None: self.detect(t)
        if self.ph != 1:
            A, B = self.bl1(self.a), self.bl1(self.b_); i, j, k = (v[None, :] for v in self.ijk); b3 = self.b ** 3
            sel = np.nonzero((self.keys[:, :3] == self.keys[:, 3:]).all(1))[0]
            if len(sel):                                                                     # встреча на уже рассеянной части
                f = self.ph if self.Mm is None else (1 + (self.ph - 1) * self.Mm[tuple(self.keys[sel, :3].T)].reshape(len(sel), b3))[:, :, None, None]
                self.data[xp.asarray(sel)[:, None], :, :, i, j, k, i, j, k] *= f
            dens = (xp.abs(A) ** 2).sum(3) * (xp.abs(B) ** 2).sum(3)
            if self.Mm is not None: dens = dens * self.Mm
            w = abs(self.ph - 1) ** 2 * asnp(dens.sum((3, 4, 5))).reshape(-1).astype(float)                    # норма источника по блокам
            src = np.nonzero((w > self.eps) | (self.ix.find(self.dg) >= 0))[0]; self.skipped += float(w.sum() - w[src].sum()); self.addkeys(self.dg[src]); self.born[0] += float(w.sum()); self.born[1] += float(w.sum()) * t
            if len(src):
                kk = tuple(self.allb[src].T); S = (self.ph - 1) * xp.einsum('nax,nbx->nxab', A[kk].reshape(len(src), 4, -1), B[kk].reshape(len(src), 4, -1))
                if self.Mm is not None: S = S * self.Mm[kk].reshape(len(src), b3)[:, :, None, None]
                self.data[xp.asarray(self.ix.find(self.dg[src]))[:, None], :, :, i, j, k, i, j, k] += S.astype(self.data.dtype)
        self.measure()
        keep = self.w > self.eps                                                             # блоки ниже порога выбрасываются; их норма и перекрытие с произведением идут в учёт
        if not keep.all(): self.dropped += float(self.w[~keep].sum()); self.zdrop += complex(self.zb[~keep].sum()); self.remove(keep)
        if GPU: xp.get_default_memory_pool().free_all_blocks()
    def stats(self):
        """норма хранимого; доля вне произведения по убыли вперёд, 1 − |1 + z|² (z — перекрытие всей поправки с произведением: в памяти + снятое + выброшенное);
        средняя дальность пары в поправке (в местах, по номерам блоков); норма поправки в памяти; невязка учёта нормы (хранимое + снятое + отброшенное − 1)"""
        if len(self.w) != len(self.keys): self.measure()
        z = complex(self.zb.sum()); nd = float(self.w.sum()); n = 1 + 2 * z.real + nd; zt = z + self.det_z + self.zdrop
        h = np.array(self.NB) // 2; d = (self.keys[:, :3] - self.keys[:, 3:] + h) % np.array(self.NB) - h
        far = float((self.w * np.sqrt((d ** 2).sum(1))).sum() / nd) * self.b if nd > 0 else 0.0
        return n, 1 - abs(1 + zt) ** 2, far, nd, n + self.det_n + 2 * self.det_z.real + self.dropped + 2 * self.zdrop.real - 1
    def norm(self): return self.stats()[0]
    def outside(self): return self.stats()[1]
    def full(self):
        N, b = self.N, self.b; out = xp.einsum('axyz,bpqr->abxyzpqr', self.a, self.b_)
        for i, k in enumerate(self.keys.tolist()):
            out[(slice(None), slice(None)) + tuple(slice(k[j] * b, (k[j] + 1) * b) for j in range(6))] += self.data[i]
        return out
    def kdist(self, P='A', pad=2):
        """распределение импульса частицы P в поправке: Σ по местам и спинам другой частицы |Фурье по местам P|² (сумма по спинам P), на сетке pad·n по каждой оси,
        n — сторона куба блоков, занятых P вокруг места встречи. Поправка живёт на парах с чётной разностью мест, поэтому распределение повторяется с периодом π по каждой оси.
        Возвращает (плотность[kx, ky, kz], импульсы сетки по оси); сумма плотности = норме взятых блоков. Нужен детектор (rdet, x0): сетка — куб оболочки"""
        b = self.b; NBa = np.array(self.NB); h = NBa // 2; cP, cO = (0, 3) if P == 'A' else (3, 0); d = (self.keys[:, cP:cP + 3] - self.k0 + h) % NBa - h; m = int(self.rdet // b)
        ins = np.nonzero((np.abs(d) <= m).all(1))[0]                                         # берутся блоки, где P внутри куба оболочки (встречи хвостов далеко от места встречи в снимок не идут)
        n = (2 * m + 1) * b; nf = pad * n; out = xp.zeros((nf,) * 3, self.a.real.dtype); grp = np.ravel_multi_index(tuple(self.keys[ins, cO:cO + 3].T), self.NB); o = np.argsort(grp, kind='stable'); st = np.nonzero(np.diff(np.concatenate([[-1], grp[o]])))[0]
        for g0, g1 in zip(st, list(st[1:]) + [len(o)]):                                      # блоки с одним и тем же блоком другой частицы
            j = ins[o[g0:g1]]; D = self.data[xp.asarray(j)]; D = D if P == 'A' else xp.moveaxis(D, (2, 6, 7, 8), (1, 3, 4, 5))    # [блок, спин P, спин др., места P (3), места др. (3)]
            F = xp.zeros((4, 4, n, n, n, b, b, b), D.dtype)
            for q, i in enumerate(j): x, y, z = (d[i] + m) * b; F[:, :, x:x + b, y:y + b, z:z + b] = D[q]
            for i3 in np.ndindex(b, b, b): out += (xp.abs(xp.fft.fftn(F[(slice(None),) * 5 + i3], s=(nf,) * 3, axes=(2, 3, 4))) ** 2).sum((0, 1))   # по местам другой частицы — по одному: память мала
        return asnp(out) / nf ** 3, 2 * np.pi * np.fft.fftfreq(nf)
    def counter(self):
        """счётчик детектора одной таблицей: шаг; векторы от места встречи на A и на B (в блоках) и кто из них за оболочкой; норма; перекрытие с произведением;
        полный импульс пары K = k_A + k_B (по модулю 2π) и относительный q = (k_A − k_B)/2 (по модулю π) вдоль трёх осей; seen — у блока нашлись соседи внутри оболочки;
        cohK, cohq — согласованность фазы внутри блока (1 — одна плоская волна, 0 — смесь: импульс по блоку не читается)"""
        if not self.det: return None
        t, K, w, z, cor, wn = (np.concatenate([d[i] for d in self.det]) for i in range(6)); NBa = np.array(self.NB); h = NBa // 2; coh = np.abs(cor) / np.maximum(wn, 1e-300)[:, None] / (1 - 1 / self.b) ** 2
        dA, dB = (((k - self.k0 + h) % NBa - h).astype(float) for k in (K[:, :3], K[:, 3:])); lim = (self.rdet / self.b) ** 2
        return dict(t=t, dA=dA, dB=dB, outA=(dA ** 2).sum(1) > lim, outB=(dB ** 2).sum(1) > lim, w=w, z=z, K=np.angle(cor[:, :3]), q=np.angle(cor[:, 3:]) / 2, seen=wn > 0, cohK=coh[:, :3].mean(1), cohq=coh[:, 3:].mean(1))
# однородная прогулка: спинор положительной ветви при импульсе k и повороте m (как в walk3_31)
s1_, s2_, s3_ = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex); Z2 = np.zeros((2, 2))
def Uhom(k, m):
    Cn = np.block([[math.cos(m) * np.eye(2), -1j * math.sin(m) * np.eye(2)], [-1j * math.sin(m) * np.eye(2), math.cos(m) * np.eye(2)]])
    S = [np.block([[e, Z2], [Z2, e.conj().T]]) for e in (math.cos(ka) * np.eye(2) - 1j * math.sin(ka) * sg for ka, sg in zip(k, (s1_, s2_, s3_)))]
    return (S[0] @ S[1] @ S[2] @ Cn) @ (S[2] @ S[1] @ S[0] @ Cn)
def branch(k, m, spin=None):
    """энергия на шаг и спинор положительной ветви (ближайший к заданному спинору, по умолчанию — спин вверх)"""
    w, v = np.linalg.eig(Uhom(k, m)); E = -np.angle(w) / 2; o = [i for i in np.argsort(E) if E[i] > 1e-12][:2]; ref = np.array([1, 0, 1, 0]) if spin is None else np.asarray(spin)
    V = v[:, o]; cf = V.conj().T @ ref; u = V @ cf; return E[o[0]], u / np.linalg.norm(u)
def packet(N, x0, k, m, sig, spin=None, dtype=complex):
    """волновой пакет: гауссова огибающая × плоская волна × спинор положительной ветви; N — размеры решётки"""
    g = np.indices(N).astype(float); env = np.ones(N); ph = np.zeros(N)
    for a in range(3):
        if N[a] > 1: d = (g[a] - x0[a] + N[a] / 2) % N[a] - N[a] / 2; env = env * np.exp(-d ** 2 / (2 * sig ** 2)); ph = ph + k[a] * g[a]
    psi = branch(np.array(k, float), m, spin)[1][:, None, None, None] * (env * np.exp(1j * ph))[None]; return (psi / np.linalg.norm(psi)).astype(dtype)

if __name__ == '__main__':
    print('пара 3+1: счёт — %s' % (GPU or ('numpy (видеокарта отключена: NOGPU)' if os.environ.get('NOGPU') else 'numpy (CuPy в окружении нет)')), flush=True)
    # (1) 1+1: тот же счёт, что collide_31 (L мест на кольце; спин вдоль оси x: правый бежит вправо, левый влево)
    L = int(os.environ.get('L1', '300' if QUICK else '600')); th = 0.34; p_ = 0.3; m = th * p_; k0 = 0.2; sig = L / 15; j = np.arange(L); deep = ((j * TAU) % 1.0) < p_; kk = 2 * np.pi * np.fft.fftfreq(L); KA, KB = np.meshgrid(kk, kk, indexing='ij')
    def kdist(psi): f = np.fft.fft(np.fft.fft(asnp(psi).reshape(4, 4, L, L), axis=2), axis=3); P = (np.abs(f) ** 2).sum((0, 1)); return P / P.sum()
    wrap = lambda x: np.angle(np.exp(1j * x)); dk = 4 / sig
    pair = lambda P, a: P[(np.abs(wrap(KA - a)) < dk) & (np.abs(wrap(KB + a)) < dk)].sum() + P[(np.abs(wrap(KA + a)) < dk) & (np.abs(wrap(KB - a)) < dk)].sum()
    sx = np.array([1, 1, 1, 1]) / 2.0                                                      # спин вдоль +x у правой и левой части
    for nm, mask, tm in (('однородно (θ·p везде)', np.ones(L, bool), m), ('кристалл (θ на глубоких)', deep, th)):
        A = packet((L, 1, 1), (L // 4, 0, 0), (k0, 0, 0), m, sig, sx); B = packet((L, 1, 1), (3 * L // 4, 0, 0), (-k0, 0, 0), m, sig, sx)
        W = Full(A, B, mask.reshape(L, 1, 1), mask.reshape(L, 1, 1), tm, tm, np.pi / 2); v = k0 / math.sqrt(k0 ** 2 + m ** 2); T = int(0.5 * L / v)
        for t in range(1, T + 1): W.step(t)
        P = kdist(W.psi); el, db = pair(P, k0), pair(P, np.pi - k0)
        print('(1) 1+1, L = %d, m = %.3f, k₀ = %.1f, %s: упруго {±k₀} %.3f, удвоитель {±(π − k₀)} %.3f, прочее %.3f; норма %.10f   %.0f с' % (L, m, k0, nm, el, db, 1 - el - db, W.norm(), time.time() - T0), flush=True)
    # мир 3+1: решётка счёта аппроксиманта 8/5 (25³ мест), глубокие слоя 1 — как в walk3_31; события среза — тень в шаре
    os.environ['PQ'] = '8/5'; import walk3_31 as w3
    WL = w3.World('решётка'); N = WL.N; deep = WL.deep[1].reshape(N, N, N); ev = WL.deep[0].reshape(N, N, N); th = 0.3; f1 = deep.mean(); gam = np.pi / 2
    def refs(A, B, mA, mB, T, thA=th, thB=th):
        """одночастичные волны A и B за T шагов (для сравнения с произведением)"""
        cA, cB = cs_of(mA, thA, A.shape[1:]), cs_of(mB, thB, B.shape[1:]); a, b = xp.asarray(A), xp.asarray(B)
        for t in range(1, T + 1): a, b = step1(a, t, *cA), step1(b, t, *cB)
        return a, b
    # (2) малый куб 10³ (b = 5): сжатое хранение против полного при обоих правилах встречи; учёт нормы с детектором
    n = 10; sh = (n, n, n); mk = deep[:n, :n, :n]; evk = ev[:n, :n, :n]; kq = 2 * np.pi / n; T2 = 6 if QUICK else 10
    A = packet(sh, (2.5, 5, 5), (kq, 0, 0), th * f1, 1.3); B = packet(sh, (7.5, 5, 5), (-kq, 0, 0), th * f1, 1.3); r2 = []
    for meet in (None, evk):
        F = Full(A, B, mk, mk, th, th, gam, meet); S0 = Sparse(A, B, mk, mk, th, th, gam, 5, -1.0, meet=meet)
        for t in range(1, T2 + 1): F.step(t); S0.step(t)
        r2.append((float(asnp(xp.abs(S0.full() - F.psi).max())), len(S0.keys), F.norm(), S0.norm(), 1 - abs(F.overlap(S0.a, S0.b_)) ** 2, S0.outside()))
        if meet is None:                                                                 # где живёт поправка: на парах мест с чётной разностью по каждой оси
            dn = asnp((xp.abs(F.psi - xp.einsum('axyz,bpqr->abxyzpqr', S0.a, S0.b_)) ** 2).sum((0, 1))); ii = np.indices(dn.shape); even = ((ii[0] - ii[3]) % 2 == 0) & ((ii[1] - ii[4]) % 2 == 0) & ((ii[2] - ii[5]) % 2 == 0); par = dn[even].sum() / dn.sum()
    S1 = Sparse(A, B, mk, mk, th, th, gam, 5, 1e-7, meet=evk); SD = Sparse(A, B, mk, mk, th, th, gam, 5, -1.0, meet=evk, rdet=2.0, x0=(5, 5, 5)); rmax = 0.0
    for t in range(1, T2 + 1): S1.step(t); SD.step(t); rmax = max(rmax, abs(SD.stats()[4]))
    d1 = float(asnp((xp.abs(S1.full() - F.psi) ** 2).sum()))
    print('(2) малый куб %d³ × %d³, %d шагов, поворот на глубоких, встреча e^{iπ/2}: сжато без порога против полного — наибольшая разность %.1e (встреча — любое общее место) и %.1e (только событие среза; событий %d из %d мест); блоков поправки %d из %d; '
          'вне произведения %.5f и %.5f; с порогом 10⁻⁷ (события): блоков %d, отброшено %.2e, ‖разность‖² = %.2e; нормы %.12f / %.12f / %.10f   %.0f с'
          % (n, n, T2, r2[0][0], r2[1][0], evk.sum(), evk.size, r2[1][1], (n // 5) ** 6, r2[0][4], r2[1][4], len(S1.keys), S1.dropped, d1, r2[1][2], r2[1][3], S1.norm(), time.time() - T0), flush=True)
    print('   учёт нормы с детектором (без порога; снимается всё, где хотя бы одна частица вне блока места встречи): хранимое + снятое − 1 по шагам не больше %.1e; снято %.5f, его перекрытие с произведением (удвоенное) %.5f' % (rmax, SD.det_n, 2 * SD.det_z.real), flush=True)
    print('   где живёт поправка: на парах мест с чётной разностью по каждой из трёх осей — доля её нормы там %.12f (таких пар восьмая часть; за шаг каждая частица сдвигается на место по каждой оси, чётность разности не меняется — остальные пары не встречаются)' % par, flush=True)
    # (3) без встреч пара — произведение; запутанность рождают только встречи (встреча — любое общее место: проверка движка)
    out = []
    for g_ in (0.0, gam):
        F = Full(A, B, mk, mk, th, th, g_); row = []
        for t in range(1, T2 + 1):
            F.step(t)
            if t in (1, T2 // 2, T2): a, b = refs(A, B, mk, mk, t); row.append(1 - abs(F.overlap(a, b)) ** 2)
        out.append(row)
    print('(3) доля нормы вне произведения одночастичных волн на шагах 1, %d, %d: без встреч (γ = 0) %s; со встречами (γ = π/2) %s' % (T2 // 2, T2, ' '.join('%.1e' % x for x in out[0]), ' '.join('%.4f' % x for x in out[1])), flush=True)
    A2 = packet(sh, (2.5, 5, 5), (kq, 0, 0), th * f1, 0.8); B2 = packet(sh, (7.5, 5, 5), (-kq, 0, 0), th * f1, 0.8); F = Full(A2, B2, mk, mk, th, th, gam); F.step(1); a, b = refs(A2, B2, mk, mk, 1)
    print('   узкие пакеты (σ = 0.8), ещё не встретились: после шага 1 вне произведения %.1e' % (1 - abs(F.overlap(a, b)) ** 2), flush=True)
    # (4) однородная среда: полный импульс сохраняется (сдвиг обеих частиц на одно место вдоль x)
    def Ttot(F): return complex(asnp(xp.vdot(F.psi, xp.roll(xp.roll(F.psi, 1, 2), 1, 5))))
    for nm, m_, t_ in (('однородно (θ·доля везде)', np.ones(sh, bool), th * f1), ('кристалл (θ на глубоких)', mk, th)):
        F = Full(A, B, m_, m_, t_, t_, gam); k0 = Ttot(F)
        for t in range(1, T2 + 1): F.step(t)
        k1 = Ttot(F); print('(4) %s: ⟨сдвиг пары⟩ до %.6f%+.6fi, после %.6f%+.6fi; изменение %.1e' % (nm, k0.real, k0.imag, k1.real, k1.imag, abs(k1 - k0)), flush=True)
    row = []; one = np.ones(sh, bool); a, b = refs(A, B, one, one, T2, th * f1, th * f1)
    for g_ in (0.1, 0.2, gam):
        F = Full(A, B, one, one, th * f1, th * f1, g_)
        for t in range(1, T2 + 1): F.step(t)
        row.append((1 - abs(F.overlap(a, b)) ** 2) / math.sin(g_ / 2) ** 2)
    print('   однородно, первое приближение теории рассеяния (доля вне произведения ∝ sin²(γ/2)): доля/sin²(γ/2) при γ = 0.1, 0.2, π/2 — %.5f %.5f %.5f' % tuple(row), flush=True)
    # (5) большой мир (целиком не помещается): правило встречи «только событие среза» против «любое общее место»; детектор
    def clean():
        gc.collect()
        if GPU: xp.get_default_memory_pool().free_all_blocks()
    F = S0 = S1 = SD = W = a = b = None; clean()
    E_ = os.environ.get; pq5 = tuple(int(x) for x in E_('PQ5', '13/8').split('/')); b5 = int(E_('B5', '3')); sig5 = float(E_('SIG5', '2.5')); k5 = int(E_('K5', '5')); sep = int(E_('SEP5', '16'))
    eps = float(E_('EPS', '1e-8' if QUICK else '1e-9')); cap = float(E_('CAPGB', '1.5')); Tc = int(E_('TC5', '10' if QUICK else '16')); T5 = int(E_('T5', '14' if QUICK else '24')); rdet = float(E_('RDET', '6' if QUICK else '12'))
    w3.p, w3.q = pq5; w3.L = w3.q + w3.p ** 2 / w3.q; w3.AX = w3.axis_points(); WL = w3.World('решётка'); N = WL.N; deep = WL.deep[1].reshape(N, N, N); ev = WL.deep[0].reshape(N, N, N); f1 = deep.mean()
    sh = (N, N, N); kq = 2 * np.pi / N; GB = 16 * b5 ** 6 * 8 / 2 ** 30; mid = N // 2; xa, xb = mid - sep // 2, mid + sep - sep // 2; tot = (N // b5) ** 6
    A = packet(sh, (xa, mid, mid), (k5 * kq, 0, 0), th * f1, sig5, dtype=np.complex64); B = packet(sh, (xb, mid, mid), (-k5 * kq, 0, 0), th * f1, sig5, dtype=np.complex64)
    print('(5) решётка %d³ × %d³ (аппроксимант %d/%d): пакеты σ = %g навстречу (k = ±%.3f, места %d и %d), поворот на глубоких слоя 1, фаза встречи π/2; порог блока %.0e; целиком — %.3g ГБ, блок %d³ × %d³ — %.2f МБ, всего блоков %d; событий среза %.1f %% мест'
          % (N, N, pq5[0], pq5[1], sig5, k5 * kq, xa, xb, eps, 16 * float(N) ** 6 * 8 / 2 ** 30, b5, b5, GB * 1024, tot, 100 * ev.mean()), flush=True)
    def run5(meet, rd, T, tag, snap=()):
        """прогон T шагов; строка на шаг: (шаг, перекрытие пакетов, блоков, норма поправки в памяти, снято детектором, отброшено порогом, вне произведения, невязка нормы, дальность)"""
        S = Sparse(A, B, deep, deep, th, th, gam, b5, eps, cap=int(cap / GB), meet=meet, rdet=rd, x0=(mid, mid, mid)); rows = []
        for t in range(1, T + 1):
            t1 = time.time()
            try: S.step(t)
            except MemoryError as er: print('   %s остановлено на шаге %d: %s (CAPGB = %g ГБ)' % (tag, t, er, cap), flush=True); break
            nb = len(S.keys); ov = float(asnp(((xp.abs(S.a) ** 2).sum(0) * (xp.abs(S.b_) ** 2).sum(0)).sum())); nrm, outp, far, nd, res = S.stats()
            rows.append((t, ov, nb, nd, S.det_n, S.dropped, outp, res, far, nrm, S.det_n + 2 * S.det_z.real, S.dropped + 2 * S.zdrop.real))
            if t in snap: S.snaps = getattr(S, 'snaps', []) + [(t, nd, [S.kdist(P) for P in 'AB'])]   # снимок импульсов рассеянной волны, что сейчас в памяти
            print('   %s шаг %2d: перекрытие пакетов %.2e; блоков %6d (%.2f ГБ); рассеяно: в памяти %.5f, в детекторе %.5f, отброшено порогом %.2e; вне произведения (по убыли вперёд) %.5f; учёт нормы: сумма − 1 = %+.1e   %.1f с'
                  % (tag, t, ov, nb, nb * GB, nd, S.det_n, S.dropped, outp, res, time.time() - t1), flush=True)
        assert S.data.dtype == np.complex64; return S, rows
    if Tc:
        S, ra = run5(None, None, Tc, 'любое общее место:'); srcA = S.born[0]; S = None; clean()
        S, re_ = run5(ev, None, Tc, 'только событие:    '); srcE = S.born[0]; S = None; clean()
        t_ = min(ra[-1][0], re_[-1][0]); a_, e_ = ra[t_ - 1], re_[t_ - 1]; pa, pe = a_[3] + a_[5], e_[3] + e_[5]
        print('(5а) правило встречи, шаг %d: рассеяно %.5f, если встреча — любое общее место, и %.5f, если только событие среза (отношение %.3f); из них в памяти %.5f и %.5f, отброшено порогом %.1e и %.1e; по убыли вперёд — %.5f и %.5f; '
              'сумма норм источника %.5f и %.5f (отношение %.3f — доля перекрытия пакетов, пришедшаяся на события)' % (t_, pa, pe, pe / pa, a_[3], e_[3], a_[5], e_[5], a_[6], e_[6], srcA, srcE, srcE / srcA), flush=True)
    if not T5: print('пара 3+1: готово   %.0f с' % (time.time() - T0)); sys.exit()
    allm = E_('MEET5', 'events') == 'all'; S, rows = run5(None if allm else ev, rdet, T5, 'детектор:', snap=[int(x) for x in E_('SNAP5', '10' if QUICK else '12,20').split(',')]); nbmax = max(r[2] for r in rows); t_, ov, nb, nd, dn, drp, outp, res, far, nrm, cnt, drc = rows[-1]
    print('(5б) детектор — оболочка радиуса %g мест вокруг места встречи, встреча — %s; %d шагов: наибольшее число блоков %d — %.2g %% от полного (сжатие ×%.3g)' % (rdet, 'любое общее место' if allm else 'только событие среза', t_, nbmax, 100 * nbmax / tot, tot / max(nbmax, 1)), flush=True)
    print('   итог: рассеяно всего %.5f = в детекторе %.5f + в памяти %.5f + отброшено порогом %.2e; вне произведения по убыли вперёд %.5f; учёт нормы: хранимое %.8f + снятое %.8f + отброшенное %.2e − 1 = %+.1e'
          % (dn + nd + drp, dn, nd, drp, outp, nrm, cnt, drc, res), flush=True)
    c = S.counter()
    if c is not None:
        nrm_ = lambda v: np.sqrt((v ** 2).sum(1)); w = c['w']; W = w.sum(); cA = c['dA'][:, 0] / np.maximum(nrm_(c['dA']), 1e-30); cB = -c['dB'][:, 0] / np.maximum(nrm_(c['dB']), 1e-30)
        late = c['outA'] & c['outB'] & (c['dA'] == c['dB']).all(1); fl = ~late; oA, oB = c['outA'] & fl, c['outB'] & fl                              # late — встреча уже за оболочкой: обе частицы в одном блоке вне её
        print('   из снятого %.5f: разлёт из-под оболочки %.5f; встречи за оболочкой (обе частицы в одном блоке вне её — хвосты пакетов, рассеянные кристаллом) %.5f' % (W, w[fl].sum(), w[late].sum()), flush=True)
        hist = lambda wt: np.histogram(np.concatenate([cA[oA], cB[oB]]), bins=8, range=(-1, 1), weights=np.concatenate([wt[oA], wt[oB]]))[0]; hb = hist(w); hz = hist(2 * c['z'].real)
        mm = int(rdet / b5) + 2; g = np.indices((2 * mm + 1,) * 3).reshape(3, -1).T - mm; g2 = (g ** 2).sum(1); lim = (rdet / b5) ** 2                  # блоки первого слоя за оболочкой: сами снаружи, сосед по оси — внутри
        first = (g2 > lim) & (np.min([((g + e) ** 2).sum(1) for e in np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])], 0) <= lim); cov = np.histogram(g[first, 0] / np.sqrt(g2[first]), bins=8, range=(-1, 1))[0]
        print('   угловое распределение разлёта (cos угла между направлением от места встречи на вышедшую частицу и её полётом до встречи; +1 — вперёд, −1 — назад), восемь равных полос от −1 до +1: доли нормы %s; блоков оболочки в полосе %s; '
              'на единицу телесного угла (среднее = 1): %s' % (' '.join('%.3f' % x for x in hb / hb.sum()), ' '.join('%d' % x for x in cov), ' '.join(('%.2f' % (x / hb.sum() / (n_ / cov.sum()))) if n_ else '—' for x, n_ in zip(hb, cov))), flush=True)
        print('   перекрытие снятого с произведением одночастичных волн (удвоенное; у нерассеянной волны это убыль) по тем же полосам: %s; всего по записям %.5f' % (' '.join('%+.5f' % x for x in hz), 2 * c['z'].real.sum()), flush=True)
        both = c['outA'] & c['outB'] & fl; one = fl & ~both; cab = (c['dA'] * c['dB']).sum(1) / np.maximum(nrm_(c['dA']) * nrm_(c['dB']), 1e-30); rin = np.where(c['outA'], nrm_(c['dB']), nrm_(c['dA'])) * b5
        print('   пара в разлёте: за оболочкой сразу обе частицы — %.3f нормы, у них cos угла между направлениями на A и на B в среднем %+.3f (−1 — строго в разные стороны); у остальных вторая частица в момент снятия в среднем в %.1f места от места встречи'
              % (w[both].sum() / max(w[fl].sum(), 1e-300), (w * cab)[both].sum() / max(w[both].sum(), 1e-300), (w * rin)[one].sum() / max(w[one].sum(), 1e-300)), flush=True)
        tr = np.where(c['outA'][:, None], c['dA'], c['dB'])[:, 1:]; ne = fl & (np.abs(tr[:, 0]) != np.abs(tr[:, 1])); print('   поперёк оси встречи: доля нормы с |y| > |z| у вышедшей частицы %.3f (ровно — 0.5)' % (w[ne & (np.abs(tr[:, 0]) > np.abs(tr[:, 1]))].sum() / w[ne].sum()), flush=True)
        ok = c['seen']; wk = w[ok]; Kn = np.abs(c['K'][ok]); qv = c['q'][ok]; qn = nrm_(qv); rel = (c['dA'] - c['dB'])[ok]; cqr = (qv * rel).sum(1) / np.maximum(qn * nrm_(rel), 1e-30); main = (Kn < np.pi / 2).all(1); cl = c['cohq'][ok] > 0.5
        print('   импульсы снятого (набег фазы на место у соседей внутри оболочки; измерено у %.3f снятой нормы): полный импульс пары K = k_A + k_B мал по всем осям (|K| < π/2) — %.3f нормы; средний |K| по осям %s; согласованность фазы %.2f'
              % (wk.sum() / W, wk[main].sum() / wk.sum(), ' '.join('%.3f' % ((wk * Kn[:, e]).sum() / wk.sum()) for e in range(3)), (wk * c['cohK'][ok]).sum() / wk.sum()), flush=True)
        print('   относительный импульс q = (k_A − k_B)/2 (входной %.3f вдоль оси встречи): согласованность фазы в среднем %.2f; читается (согласованность > 0.5) у %.3f нормы — там |q| в среднем %.3f, cos между q и линией A − B %.3f'
              % (k5 * kq, (wk * c['cohq'][ok]).sum() / wk.sum(), wk[cl].sum() / wk.sum(), (wk[cl] * qn[cl]).sum() / max(wk[cl].sum(), 1e-300), (wk[cl] * cqr[cl]).sum() / max(wk[cl].sum(), 1e-300)), flush=True)
        dt = np.bincount(c['t'].astype(int), weights=w, minlength=t_ + 1)[1:]; print('   снято по шагам (×10⁵): %s' % ' '.join('%.0f' % (1e5 * x) for x in dt), flush=True)
        if E_('DUMP5'): np.savez(E_('DUMP5'), rows=np.array(rows), **c)
    for ts, nds, kd in getattr(S, 'snaps', []):
        hk = np.zeros(8); hc = np.zeros(8); ring = 0.0; rad = np.zeros(6); tot_ = 0.0; fw = bw = 0.0
        for (dens, kax), sg in zip(kd, (1, -1)):                                             # у B «вперёд» — это −x
            kw = (kax + np.pi / 2) % np.pi - np.pi / 2; KX, KY, KZ = np.meshgrid(sg * kw, kw, kw, indexing='ij'); kn = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2); sel = (kn > 0.5) & (kn < 1.1)
            hk += np.histogram(KX[sel] / kn[sel], bins=8, range=(-1, 1), weights=dens[sel])[0]; hc += np.histogram(KX[sel] / kn[sel], bins=8, range=(-1, 1))[0]; ring += dens[sel].sum(); tot_ += dens.sum()
            rad += np.histogram(kn, bins=[0, 0.3, 0.5, 0.7, 0.9, 1.1, 9], weights=dens)[0]; near = lambda v: (np.abs(KX - v) < 0.3) & (np.abs(KY) < 0.3) & (np.abs(KZ) < 0.3); fw += dens[near(k5 * kq)].sum(); bw += dens[near(-k5 * kq)].sum()
        print('(5в) импульсы рассеянной волны на шаге %d (той её части, что в памяти: %.5f): распределение импульса одной частицы, приведённого к (−π/2, π/2] по каждой оси (период π — поправка живёт на парах с чётной разностью мест); '
              'доли по |k|: < 0.3 / 0.3–0.5 / 0.5–0.7 / 0.7–0.9 / 0.9–1.1 / > 1.1 — %s (входной |k| = %.3f; ровно по всей зоне было бы 0.004 0.013 0.029 0.052 0.081 0.820)' % (ts, nds, ' '.join('%.3f' % x for x in rad / tot_), k5 * kq), flush=True)
        print('   в кольце 0.5 < |k| < 1.1 (%.3f нормы) по cos угла между импульсом и полётом до встречи, восемь полос от −1 до +1, на единицу телесного угла (среднее = 1): %s; рядом с входным импульсом (±0.3 по осям) %.3f нормы, рядом с обратным %.3f'
              % (ring / tot_, ' '.join('%.2f' % x for x in (hk / hk.sum()) / (hc / hc.sum())), fw / tot_, bw / tot_), flush=True)
    print('пара 3+1: готово   %.0f с' % (time.time() - T0))
