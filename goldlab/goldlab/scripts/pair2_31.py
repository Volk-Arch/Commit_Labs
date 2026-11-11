"""§366 (Н5): честный 3+1, две частицы со сжатием — прогулка уголками пары на решётке счёта (одна частица — `walk3_31`, §365).
Состояние пары — Ψ[спин A, спин B, место A, место B]: 16 компонент на каждой паре мест. Шаг: повороты A и B на своих глубоких событиях, сдвиги A и B по нитям (как в `walk3_31`),
затем встреча: фаза e^{iγ}, когда обе частицы на одном событии (как в 1+1, `collide_31`, §334). Частицы различимы.
Два хранения одной и той же прогулки:
  целиком — массив на всех парах мест (малый куб);
  сжато   — произведение двух одночастичных волн (два трёхмерных массива) плюс поправка Δ по блокам b³ × b³ пар мест. Без встреч Δ = 0 точно; встреча кладёт в Δ источник
            (e^{iγ} − 1)·ψ_A(x) ⊗ ψ_B(x) на диагонали. Блок заводится, когда в него приходит норма больше порога, и выбрасывается, когда его норма падает ниже порога;
            отброшенная норма печатается на каждом шаге. Память под блоки берётся один раз (CAPGB, ГБ), шаги идут на месте — так считает и видеокарта.
Проверки: (1) 1+1 — тот же счёт, что `collide_31`; (2) малый куб: сжатое хранение против полного; (3) без встреч пара остаётся произведением двух одночастичных волн,
запутанность рождают только встречи; (4) однородная среда: полный импульс сохраняется; (5) прогон, который целиком не помещается.
Счёт — numpy или, если есть, видеокарта (CuPy). Запуск: python pair2_31.py   [QUICK=1 — короткие прогоны; NOGPU=1]
Большой прогон на видеокарте (§373): PQ5=13/8 B5=3 SIG5=2.5 K5=5 EPS=1e-9 CAPGB=11 T5=40 (EPS — порог блока, CAPGB — память под блоки, ГБ)."""
import os, sys, time, math, numpy as np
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
    """пара целиком: Ψ[спин A, спин B, xA, yA, zA, xB, yB, zB]"""
    def __init__(self, psiA, psiB, maskA, maskB, thA, thB, gamma):
        self.psi = xp.einsum('axyz,bpqr->abxyzpqr', xp.asarray(psiA), xp.asarray(psiB)); sh = psiA.shape[1:]; self.sh = sh
        self.cA, self.sA = cs_of(maskA, thA, (1,) + sh + (1, 1, 1)); self.cB, self.sB = cs_of(maskB, thB, (1, 1, 1, 1) + sh); self.ph = np.exp(1j * gamma)
        self.ix = tuple(xp.asarray(v.ravel()) for v in np.indices(sh))
    def step(self, t):
        p = coin(coin(self.psi, 0, self.cA, self.sA), 1, self.cB, self.sB)
        for a in order(t): p = shift(p, 0, (2, 3, 4), a)
        for a in order(t): p = shift(p, 1, (5, 6, 7), a)
        if self.ph != 1: i, j, k = self.ix; p[:, :, i, j, k, i, j, k] *= self.ph
        self.psi = p
    def norm(self): return float(asnp((xp.abs(self.psi) ** 2).sum()))
    def overlap(self, a, b): return complex(asnp(xp.einsum('axyz,bpqr,abxyzpqr->', a.conj(), b.conj(), self.psi)))
class Sparse:
    """пара = произведение одночастичных волн + поправка по блокам: Ψ = ψ_A ⊗ ψ_B + Δ. Без встреч Δ = 0 точно; встреча кладёт в Δ источник (e^{iγ} − 1)·ψ_A(x) ⊗ ψ_B(x)
    на диагонали x_A = x_B. Δ хранится блоками: data[блок, спин A, спин B, b³ мест A, b³ мест B], keys[блок] — номера блока A (3) и блока B (3), pos[код блока] — его место в data.
    Память под блоки берётся один раз (cap блоков); поворот, сдвиг и чистка идут на месте, порциями: сверх отведённого нужна шестая часть занятого (крайние слои при сдвиге)."""
    def __init__(self, psiA, psiB, maskA, maskB, thA, thB, gamma, b, eps, cap=None):
        N = psiA.shape[1:]; self.N, self.b, self.eps = N, b, eps; self.NB = tuple(n // b for n in N); assert all(n % b == 0 for n in N)
        blk = lambda f: xp.asarray(f).reshape(f.shape[:-3] + (self.NB[0], b, self.NB[1], b, self.NB[2], b))
        self.bl1 = lambda f: xp.moveaxis(blk(f), (-6, -4, -2), (0, 1, 2))                  # [блок(3), …, b, b, b]
        self.a, self.b_ = xp.asarray(psiA), xp.asarray(psiB); rd = self.a.real.dtype                # одинарная точность состояния — такие же маски (иначе всё уйдёт в двойную)
        self.c1A, self.c1B = tuple(f.astype(rd) for f in cs_of(maskA, thA, N)), tuple(f.astype(rd) for f in cs_of(maskB, thB, N))
        self.dims = self.NB * 2; tot = int(np.prod(self.dims)); self.cap = min(tot, cap or tot); self.CH = max(1, 2 ** 28 // (16 * b ** 6 * self.a.itemsize))   # порция — четверть гигабайта
        self.keys = np.zeros((0, 6), np.int64); self.pos = np.full(tot, -1, np.int32); self.data = xp.zeros((self.cap, 4, 4) + (b,) * 6, self.a.dtype); self.dropped = 0.0; self.born = [0.0, 0.0]   # born: сумма норм источника и она же × шаг
        self.MA = [self.bl1(f) for f in self.c1A]; self.MB = [self.bl1(f) for f in self.c1B]; self.ph = complex(np.exp(1j * gamma))
        self.ijk = tuple(xp.asarray(v.ravel()) for v in np.indices((b, b, b))); self.allb = np.indices(self.NB).reshape(3, -1).T; self.dg = self.code(np.hstack([self.allb, self.allb]))
    def code(self, k): return np.ravel_multi_index(tuple(np.asarray(k).reshape(-1, 6).T), self.dims)
    def chunks(self, n=None): n = len(self.keys) if n is None else n; return [(s, min(s + self.CH, n)) for s in range(0, n, self.CH)]
    def addkeys(self, cand):
        """завести блоки с данными кодами, которых ещё нет (в порядке появления); новый блок — нули"""
        cand = np.asarray(cand, np.int64); cand = cand[self.pos[cand] < 0]
        if not len(cand): return
        new = cand[np.sort(np.unique(cand, return_index=True)[1])]; n0 = len(self.keys); n1 = n0 + len(new)
        if n1 > self.cap: raise MemoryError('поправке нужно %d блоков, отведено %d' % (n1, self.cap))
        self.keys = np.concatenate([self.keys, np.array(np.unravel_index(new, self.dims)).T.reshape(-1, 6)]); self.pos[new] = np.arange(n0, n1); self.data[n0:n1] = 0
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
        self.addkeys(np.concatenate([cF[nF > self.eps], cB[nB > self.eps]])); dF, dB = self.pos[cF], self.pos[cB]; self.dropped += float(nF[dF < 0].sum() + nB[dB < 0].sum())
        Xall = xp.moveaxis(D[:len(self.keys)], sp, 0)
        for jj, dst, i0, i1 in (((0, 3), dF, b - 1, 0), ((1, 2), dB, 0, b - 1)):             # i0 — уходящий слой, i1 — слой соседа, куда он приходит
            BL = xp.empty((2, n, 4) + (b,) * 5, D.dtype); v = np.nonzero(dst >= 0)[0]; gv, gd = xp.asarray(v), xp.asarray(dst[v].astype(np.int64))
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
    def bnorm(self):
        """нормы блоков поправки"""
        return np.concatenate([np.zeros(0)] + [asnp((xp.abs(self.data[s:e]) ** 2).reshape(e - s, -1).sum(1)).astype(float) for s, e in self.chunks()])
    def step(self, t):
        self.a, self.b_ = step1(self.a, t, *self.c1A), step1(self.b_, t, *self.c1B)
        if len(self.keys):
            self.coin('A'); self.coin('B')
            for a in order(t): self.shift('A', a)
            for a in order(t): self.shift('B', a)
        if self.ph == 1: return
        i, j, k = (v[None, :] for v in self.ijk)
        sel = np.nonzero((self.keys[:, :3] == self.keys[:, 3:]).all(1))[0]
        if len(sel): self.data[xp.asarray(sel)[:, None], :, :, i, j, k, i, j, k] *= self.ph             # встреча на уже рассеянной части
        A, B = self.bl1(self.a), self.bl1(self.b_); w = abs(self.ph - 1) ** 2 * asnp(((xp.abs(A) ** 2).sum(3) * (xp.abs(B) ** 2).sum(3)).sum((3, 4, 5))).reshape(-1)   # норма источника по блокам
        src = np.nonzero((w > self.eps) | (self.pos[self.dg] >= 0))[0]; self.dropped += float(w.sum() - w[src].sum()); self.addkeys(self.dg[src]); self.born[0] += float(w.sum()); self.born[1] += float(w.sum()) * t
        if len(src):
            kk = tuple(self.allb[src].T); S = (self.ph - 1) * xp.einsum('nax,nbx->nxab', A[kk].reshape(len(src), 4, -1), B[kk].reshape(len(src), 4, -1))
            self.data[xp.asarray(self.pos[self.dg[src]].astype(np.int64))[:, None], :, :, i, j, k, i, j, k] += S.astype(self.data.dtype)
        if not len(self.keys): return
        w = self.bnorm(); keep = w > self.eps
        if not keep.all():                                                                   # блоки ниже порога выбрасываются, остальные сдвигаются к началу (место блока не больше прежнего)
            self.dropped += float(w[~keep].sum()); idx = np.nonzero(keep)[0]; self.pos[self.code(self.keys[~keep])] = -1; self.keys = self.keys[keep]
            for s, e in self.chunks():
                if idx[e - 1] != e - 1: self.data[s:e] = self.data[xp.asarray(idx[s:e])]
            self.pos[self.code(self.keys)] = np.arange(len(idx))
        if GPU: xp.get_default_memory_pool().free_all_blocks()
    def cross(self):
        """⟨ψ_A ⊗ ψ_B | Δ⟩"""
        A, B = self.bl1(self.a), self.bl1(self.b_); z = 0j
        for s, e in self.chunks():
            t = xp.einsum('naxyz,nabxyzpqr->nbpqr', A[tuple(self.keys[s:e, :3].T)].conj(), self.data[s:e]); z += complex(asnp((B[tuple(self.keys[s:e, 3:].T)].conj() * t).sum()))
        return z
    def stats(self):
        """норма пары, доля нормы вне произведения одночастичных волн и средняя дальность пары в поправке (в местах, по номерам блоков)"""
        z = self.cross(); w = self.bnorm(); n = 1 + 2 * z.real + float(w.sum()); h = np.array(self.NB) // 2; d = (self.keys[:, :3] - self.keys[:, 3:] + h) % np.array(self.NB) - h
        return n, 1 - abs(1 + z) ** 2 / n, (float((w * np.sqrt((d ** 2).sum(1))).sum() / w.sum()) * self.b if len(w) and w.sum() > 0 else 0.0)
    def norm(self): return self.stats()[0]
    def outside(self): return self.stats()[1]
    def full(self):
        N, b = self.N, self.b; out = xp.einsum('axyz,bpqr->abxyzpqr', self.a, self.b_)
        for i, k in enumerate(self.keys.tolist()):
            out[(slice(None), slice(None)) + tuple(slice(k[j] * b, (k[j] + 1) * b) for j in range(6))] += self.data[i]
        return out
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
    # мир 3+1: решётка счёта аппроксиманта 8/5 (25³ мест), глубокие слоя 1 — как в walk3_31
    os.environ['PQ'] = '8/5'; import walk3_31 as w3
    WL = w3.World('решётка'); N = WL.N; deep = WL.deep[1].reshape(N, N, N); th = 0.3; f1 = deep.mean(); gam = np.pi / 2
    def refs(A, B, mA, mB, T, thA=th, thB=th):
        """одночастичные волны A и B за T шагов (для сравнения с произведением)"""
        cA, cB = cs_of(mA, thA, A.shape[1:]), cs_of(mB, thB, B.shape[1:]); a, b = xp.asarray(A), xp.asarray(B)
        for t in range(1, T + 1): a, b = step1(a, t, *cA), step1(b, t, *cB)
        return a, b
    # (2) малый куб 10³ (b = 5): сжатое хранение против полного
    n = 10; sh = (n, n, n); mk = deep[:n, :n, :n]; kq = 2 * np.pi / n; T2 = 6 if QUICK else 10
    A = packet(sh, (2.5, 5, 5), (kq, 0, 0), th * f1, 1.3); B = packet(sh, (7.5, 5, 5), (-kq, 0, 0), th * f1, 1.3)
    F = Full(A, B, mk, mk, th, th, gam); S0 = Sparse(A, B, mk, mk, th, th, gam, 5, -1.0); S1 = Sparse(A, B, mk, mk, th, th, gam, 5, 1e-7)
    for t in range(1, T2 + 1): F.step(t); S0.step(t); S1.step(t)
    d0 = float(asnp(xp.abs(S0.full() - F.psi).max())); d1 = float(asnp((xp.abs(S1.full() - F.psi) ** 2).sum()))
    print('(2) малый куб %d³ × %d³, %d шагов, поворот на глубоких, встреча e^{iπ/2}: сжато без порога против полного — наибольшая разность %.1e (блоков поправки %d из %d); с порогом 10⁻⁷: блоков %d, отброшено %.2e, ‖разность‖² = %.2e; нормы %.12f / %.12f / %.10f   %.0f с'
          % (n, n, T2, d0, len(S0.keys), (n // 5) ** 6, len(S1.keys), S1.dropped, d1, F.norm(), S0.norm(), S1.norm(), time.time() - T0), flush=True)
    # (3) без встреч пара — произведение; запутанность рождают только встречи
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
    # (5) прогон, который целиком не помещается: по умолчанию решётка 25³ × 25³ (аппроксимант 8/5, блоки 5³ × 5³); PQ5=13/8 B5=3 — решётка 39³ × 39³
    F = S0 = S1 = W = a = b = None
    if GPU: xp.get_default_memory_pool().free_all_blocks()
    pq5 = tuple(int(x) for x in os.environ.get('PQ5', '8/5').split('/')); b5 = int(os.environ.get('B5', '5')); sig5 = float(os.environ.get('SIG5', '2.0')); k5 = int(os.environ.get('K5', '3'))
    if pq5 != (8, 5): w3.p, w3.q = pq5; w3.L = w3.q + w3.p ** 2 / w3.q; w3.AX = w3.axis_points(); WL = w3.World('решётка'); N = WL.N; deep = WL.deep[1].reshape(N, N, N); f1 = deep.mean()
    sh = (N, N, N); kq = 2 * np.pi / N; T5 = 8 if QUICK else int(os.environ.get('T5', '16')); eps = float(os.environ.get('EPS', '1e-7')); GB = 16 * b5 ** 6 * 8 / 2 ** 30; cap = float(os.environ.get('CAPGB', '1.5'))   # CAPGB — память под блоки поправки, ГБ
    xa, xb, mid = round(N * 0.28), round(N * 0.68), N // 2
    A = packet(sh, (xa, mid, mid), (k5 * kq, 0, 0), th * f1, sig5, dtype=np.complex64); B = packet(sh, (xb, mid, mid), (-k5 * kq, 0, 0), th * f1, sig5, dtype=np.complex64)
    S = Sparse(A, B, deep, deep, th, th, gam, b5, eps, cap=int(cap / GB)); tot = (N // b5) ** 6; full_gb = 16 * N ** 6 * 8 / 2 ** 30; nbmax = 0; nrm = 1.0; drp = 0.0; outp = 0.0; srcn = 0.0
    print('(5) решётка %d³ × %d³: пакеты σ = %g навстречу (k = ±%.3f, места %d и %d), поворот на глубоких слоя 1, встреча e^{iπ/2}; порог блока %.0e; целиком — %.0f ГБ, блок %d³ × %d³ — %.2f МБ'
          % (N, N, sig5, k5 * kq, xa, xb, eps, full_gb, b5, b5, GB * 1024), flush=True)
    for t in range(1, T5 + 1):
        t1 = time.time()
        try: S.step(t)
        except MemoryError as er: print('   остановлено на шаге %d: %s (CAPGB = %g ГБ)' % (t, er, cap), flush=True); break
        nb = len(S.keys); nbmax = max(nbmax, nb); ov = float(asnp(((xp.abs(S.a) ** 2).sum(0) * (xp.abs(S.b_) ** 2).sum(0)).sum())); nrm, outp, far = S.stats(); drp = S.dropped; srcn = S.born[0]; age = t - S.born[1] / S.born[0] if S.born[0] > 0 else 0.0
        print('   шаг %2d: перекрытие пакетов Σρ_Aρ_B = %.2e; блоков поправки %6d из %d (%.4f %%, %.2f ГБ); норма %.8f, отброшено всего %.2e, вне произведения %.5f, дальность пары в поправке %.1f при среднем возрасте %.1f   %.1f с'
              % (t, ov, nb, tot, 100 * nb / tot, nb * GB, nrm, drp, outp, far, age, time.time() - t1), flush=True)
    assert S.data.dtype == np.complex64
    print('   итог: наибольшее число блоков %d — %.4f %% от полного (сжатие ×%.0f); норма %.8f при отброшенном %.2e; вне произведения %.5f при сумме норм источника за прогон %.5f'
          % (nbmax, 100 * nbmax / tot, tot / max(nbmax, 1), nrm, drp, outp, srcn), flush=True)
    print('пара 3+1: готово   %.0f с' % (time.time() - T0))
