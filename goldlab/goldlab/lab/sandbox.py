"""ПЕСОЧНИЦА МИРА (первая версия, 23 окт.; журнал `track31-doc` §82). Шаг к цели: маленькое ядро + готовые предметы, которые кладут в кусок мира,
сталкивают или оставляют жить, а опыт — это сцена («что и как положить») плюс приборы из списка («что считать»).
Отдача (24 окт., П3): spec['recoil'] = True — ядра движутся (Верле), сила — от облака, ядер и поля; spec['Mp'] — масса нуклона в массах электрона.
Слои: правила — `engine31.RULES` (одни на весь мир); предметы — `catalog()` (собраны один раз по правилам и сохранены); сцена — `Scene` (кусок мира: решётка счёта
N³ с шагом ā); приборы — `INSTRUMENTS` (только чтение). Сейчас электроны ведутся независимо в поле ядер (без отталкивания электронов — его берут связанные задачи
движка: КВ, Гайтлер — Лондон, `engine_h2*`, `li_ci31`); ядра — точечные заряды из битов, неподвижные или на прямой.
Сценарий — словарь: {'world': {'N', 'm', 'kap'}, 'objects': [{'kind', 'pos', 'vel', 'state'}], 'run': {'T', 'dt', 'every'}, 'measure': [имена приборов]}."""
import os, math, json, time
import numpy as np
from goldlab.physics import engine31 as E
try:                                                                  # быстрое БПФ на всех ядрах (тот же результат, что np.fft, до округления)
    from scipy import fft as _sfft
    def fftn(a): return _sfft.fftn(a, workers=-1)
    def ifftn(a): return _sfft.ifftn(a, workers=-1)
except Exception:
    fftn, ifftn = np.fft.fftn, np.fft.ifftn

class _Kick:
    """exp(−½i·dt·V) с запоминанием: пока потенциал тот же (неподвижные ядра, без среднего поля), экспонента не пересчитывается."""
    def __init__(self, dt): self.dt = dt; self.c = {}
    def __call__(self, V):
        hit = self.c.get(id(V))
        if hit is not None and hit[0] is V: return hit[1]
        if len(self.c) > 8: self.c.clear()
        E_ = np.exp(-0.5j * self.dt * V); self.c[id(V)] = (V, E_); return E_

NOTE = None                                                          # пульт подставляет сюда функцию: сообщить на страницу, что идёт (например сборка предмета)
def _note(msg):
    if NOTE is not None:
        try: NOTE(msg)
        except Exception: pass

# ---------- предметы ----------
def catalog():
    """готовые предметы: собранные состояния (work/engine/objects) и частицы из битов (16 состояний одного поколения)."""
    out = []; d = os.path.join(E._DIR, 'objects')
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith('.npz'):
            try: meta = json.loads(str(np.load(os.path.join(d, f))['meta'])); out.append(dict(name=f[:-4], kind=meta.get('kind'), N=meta.get('N'), E=meta.get('E')))
            except Exception: pass
        elif f.endswith('.json'): out.append(dict(name=f[:-5], kind='json'))
    import itertools
    for bits in itertools.product((0, 1), repeat=5):
        if sum(bits) % 2 == 0: p = E.particle(list(bits)); out.append(dict(name=''.join(map(str, bits)), kind='частица ' + p['kind'], Q=str(p['Q']), Y=str(p['Y'])))
    return out

# ---------- сцена ----------
class Scene:
    def __init__(self, N=80, m=1.0, kap=0.25):
        self.W = E.World(N, m, kap); self.N, self.m, self.kap = N, m, kap; self.nuclei = []; self.electrons = []; self.field = None; self.t = 0.0; self.levels = None; self.absorb = None; self.vstride = 2; self.hartree = False; self.recoil = False; self.Mp = 1836.15; self.spins = False; self.phi = 0.0
    def add(self, kind, pos=(0, 0, 0), vel=(0, 0, 0), state=None, **kw):
        if kind in ('ядро', 'протон'):
            self.nuclei.append(dict(pos=np.array(pos, float), vel=np.array(vel, float), Z=float(-E.charge('p') * E.charge('e')), A=1.0))
        elif kind == 'водород':                                       # готовый атом: ядро + электрон в состоянии из каталога, перенесённый на узел pos
            self.add('ядро', pos, vel)
            if self.levels is None:
                U, obj = E.load('Hlev', self.N, self.m, self.kap)
                if U is None:
                    _note('собираю предмет «водород» для решётки %d³ — один раз (на 48³ — 1–2 мин, на 80³ — до 10 мин), потом он берётся готовым' % self.N)
                    U, obj = E.build_states(self.N, self.m, self.kap, k=5); _note('')
                # уровни n = 2 вырождены (симметрия куба), решатель мог найти не все: достраиваем перестановками осей и ортонормируем (как в Е2)
                cand = [np.transpose(U[..., i], pm) for i in range(1, U.shape[-1]) for pm in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0))]
                Bm = np.array([c.ravel() for c in cand]).T; Uq, Sq, _ = np.linalg.svd(Bm, full_matrices=False); r = int((Sq > 1e-6 * Sq[0]).sum())
                B = np.stack([U[..., 0].ravel()] + [Uq[:, k] for k in range(r)], -1); B, _ = np.linalg.qr(B)
                Hf = self.W.H(self.W.V_nucleus()); HB = np.stack([Hf(B[:, k]).real for k in range(B.shape[1])], -1); ev, C = np.linalg.eigh(B.T @ HB)   # Рэлей — Ритц в достроенном подпространстве
                self.levels = (B @ C).reshape(U.shape[:3] + (B.shape[1],)); self.levE = ev
            k = {'1s': 0}.get(state or '1s', state if isinstance(state, int) else 0)
            psi = np.roll(self.levels[..., k], tuple(int(round(p)) for p in pos), axis=(0, 1, 2)).astype(complex)
            if np.any(np.array(vel, float)): psi = psi * np.exp(1j * self.m * ((self.W.X - np.array(pos, float)) @ np.array(vel, float)))   # готовый атом в движении: электрон несёт импульс m·v (сдвиг Галилея)
            self.electrons.append(dict(psi=psi, home=len(self.nuclei) - 1))
        elif kind == 'ядро':                                          # ядро с зарядом Z (из битов: α = 2p + 2n → Z = 2)
            Zn = float(kw.get('Z', 1)); self.nuclei.append(dict(pos=np.array(pos, float), vel=np.array(vel, float), Z=Zn, A=float(kw.get('A', 1.0 if Zn == 1 else 2 * Zn))))
        elif kind in ('гелий', 'молекула H₂'):                        # готовые многоэлектронные предметы: собираются один раз (мнимое время, среднее поле) и кладутся сдвигом
            p0 = np.array(pos, float); sh = tuple(int(round(x)) for x in p0)
            if kind == 'гелий':
                self.nuclei.append(dict(pos=p0, vel=np.array(vel, float), Z=2.0, A=4.0)); orb = self.relaxed('He', [((0, 0, 0), 2.0)], 2)
            else:
                h = 3; dh = float(kw.get('stretch', 0.0)) / 2                 # stretch — растяжение связи (узлы) от равновесия предмета: ядра раздвинуты, облако — от собранного
                self.nuclei.append(dict(pos=p0 + np.array([-h - dh, 0, 0]), vel=np.array(vel, float), Z=1.0, A=1.0)); self.nuclei.append(dict(pos=p0 + np.array([h + dh, 0, 0]), vel=np.array(vel, float), Z=1.0, A=1.0))
                orb = self.relaxed('H2', [((-h, 0, 0), 1.0), ((h, 0, 0), 1.0)], 2)
            for _ in range(2): self.electrons.append(dict(psi=np.roll(orb, sh, axis=(0, 1, 2)).astype(complex), home=len(self.nuclei) - 1))
        elif kind == 'литий':                                         # готовый атом лития 1s²2s: ядро Z = 3 (3p + 4n), две орбитали среднего поля, кладутся сдвигом
            p0 = np.array(pos, float); sh = tuple(int(round(x)) for x in p0); self.nuclei.append(dict(pos=p0, vel=np.array(vel, float), Z=3.0, A=7.0))
            a, b = self.relaxed_li(); ph = np.exp(1j * self.m * ((self.W.X - p0) @ np.array(vel, float))) if np.any(np.array(vel, float)) else 1.0
            for orb, tag in ((a, '1s'), (a, '1s'), (b, '2s')): self.electrons.append(dict(psi=np.roll(orb, sh, axis=(0, 1, 2)).astype(complex) * ph, home=len(self.nuclei) - 1, tag=tag))
        elif kind == 'нейтрон':                                        # u + 2d: заряд 0 — электроны его не видят, летит свободно (сильного взаимодействия в песочнице нет)
            self.nuclei.append(dict(pos=np.array(pos, float), vel=np.array(vel, float), Z=0.0, A=1.0))
        elif kind in ('электрон', 'позитрон'):                         # волновой пакет: центр pos, импульс vel·m, ширина kw['w']; позитрон — те же биты наоборот, заряд +1
            w = kw.get('w', 4.0); X = self.W.X - np.array(pos); psi = np.exp(-(X ** 2).sum(-1) / (4 * w * w) + 1j * self.m * (X @ np.array(vel, float)))
            self.electrons.append(dict(psi=psi / np.linalg.norm(psi), home=None, q=1 if kind == 'электрон' else -1, tag=kind))
        elif kind == 'поле':                                           # однородное поле прибора F вдоль оси axis (условие опыта)
            self.field = (float(kw.get('F', 0.0)), int(kw.get('axis', 2)))
        elif kind == 'поглощающая граница':                            # прибор: края куска мира гасят уходящую волну (иначе она возвращается с другой стороны)
            wdt = float(kw.get('width', 8)); X = np.abs(self.W.X).max(-1).astype(float); ed = np.clip((X - (self.N / 2 - wdt)) / wdt, 0, 1); self.absorb = ed ** 2 * float(kw.get('strength', 0.05))
        else: raise ValueError(kind)
        return self
    def Vee(self, rho):
        """[порядок] поле электронной плотности: κ·(G ∗ ρ) — тот же оператор, что у ядра (отталкивание электронов, среднее поле Хартри без обмена)."""
        if not hasattr(self, '_Gq'): self._Gq = fftn(self.W.G)
        return self.kap * ifftn(self._Gq * fftn(rho)).real
    def relaxed(self, key, nucs, nE, steps=160, dt=0.5):
        """предмет с nE электронами в одной орбитали (синглет), собранный мнимым временем в среднем поле; кэш в памяти и в каталоге (work/engine/objects)."""
        fn = os.path.join(E._DIR, 'objects', '%s_hartree_N%d_m%g_k%g.npz' % (key, self.N, self.m, self.kap))
        if os.path.exists(fn): return np.load(fn)['psi']
        _note('собираю предмет «%s» для решётки %d³ — один раз, потом он берётся готовым' % ({'He': 'гелий', 'H2': 'молекула H₂'}.get(key, key), self.N))
        V = sum(self.W.V_nucleus(tuple(int(x) for x in p), Z=Z) for p, Z in nucs); X = self.W.X.astype(float)
        psi = sum(np.exp(-np.sqrt(((X - np.array(p)) ** 2).sum(-1)) * self.m * self.kap * Z) for p, Z in nucs); psi /= np.linalg.norm(psi)
        eT = np.exp(-dt * self.W.T)
        for k in range(steps):
            Vt = V + (nE - 1) * self.Vee(psi ** 2)
            psi = np.exp(-0.5 * dt * Vt) * psi; psi = ifftn(eT * fftn(psi)).real; psi = np.exp(-0.5 * dt * Vt) * psi; psi /= np.linalg.norm(psi)
        os.makedirs(os.path.dirname(fn), exist_ok=True); np.savez_compressed(fn, psi=psi, meta=json.dumps(dict(kind=key + ' (среднее поле)', N=self.N, m=self.m, kap=self.kap, nE=nE, nuclei=[[list(p), Z] for p, Z in nucs]), ensure_ascii=False))
        return psi
    def relaxed_li(self, Z=3.0, iters=40, mix=0.5):
        """литий 1s²2s в том же среднем поле, что и движение сцены (Хартри без обмена, своё отталкивание убрано):
        1s — основное состояние поля «ядро + другой 1s + 2s», 2s — второе s-состояние поля «ядро + оба 1s» ⇒ сцена стоит.
        Самосогласование точными собственными векторами решётки (без ошибки шага мнимого времени); кэш в каталоге (work/engine/objects)."""
        fn = os.path.join(E._DIR, 'objects', 'Li_hartree_N%d_m%g_k%g.npz' % (self.N, self.m, self.kap))
        if os.path.exists(fn): d = np.load(fn); return d['a'], d['b']
        from scipy.sparse.linalg import eigsh, LinearOperator
        _note('собираю предмет «литий» для решётки %d³ — один раз (на 80³ — до получаса), потом он берётся готовым' % self.N)
        W = self.W; sh = W.sh; n3 = int(np.prod(sh)); V = W.V_nucleus(Z=Z)
        def solve(Vloc, k, v0):
            mv = lambda v: (ifftn(W.T * fftn(v.reshape(sh))).real + Vloc * v.reshape(sh)).ravel()
            w, U = eigsh(LinearOperator((n3, n3), matvec=mv, dtype=float), k=k, which='SA', tol=1e-9, v0=None if v0 is None else v0.ravel())
            o = np.argsort(w); return w[o], [U[:, i].reshape(sh) for i in o]
        even = lambda f: float((f * np.roll(f[::-1], 1, axis=0)).sum() / (f * f).sum())        # чётность по x: s-состояние +1, p — −1
        Ja = Jb = np.zeros(sh); a = b = None
        for it in range(iters):
            _, (a1,) = solve(V + Ja + Jb, 1, a); w, U = solve(V + 2 * Ja, 4, b)
            ss = [f for f in U if even(f) > 0.9]                                                  # s-подобные по порядку энергии: основное, затем 2s
            b1 = ss[1] if len(ss) > 1 else U[1]
            a1 = a1 * np.sign(a1.ravel()[0]); b1 = b1 * np.sign(b1.ravel()[0])                       # знак: плюс на ядре
            da = 1.0 if a is None else 1 - abs(float((a * a1).sum())); db = 1.0 if b is None else 1 - abs(float((b * b1).sum())); a, b = a1, b1
            Ja = mix * self.Vee(a * a) + (1 - mix) * Ja if it else self.Vee(a * a); Jb = mix * self.Vee(b * b) + (1 - mix) * Jb if it else self.Vee(b * b)
            if it > 3 and max(da, db) < 1e-9: break
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        np.savez_compressed(fn, a=a, b=b, meta=json.dumps(dict(kind='Li 1s²2s (среднее поле, самосогласовано)', N=self.N, m=self.m, kap=self.kap, nE=3, iters=it + 1), ensure_ascii=False))
        return a, b
    def V(self, t):
        V = np.zeros(self.W.sh)
        for n in self.nuclei:
            R = n['pos'] + n['vel'] * t
            if not n['vel'].any() and np.allclose(R, np.round(R)): V += self.W.V_nucleus(tuple(int(r) for r in R), Z=n['Z'])
            else: V += E.coulomb_open(self.W, R, Z=n['Z'])
        if self.field: V += self.field[0] * self.W.X[..., self.field[1]]
        return V
    def Vmf(self, V):
        qs = [e.get('q', 1) for e in self.electrons]                     # q = +1 электрон, −1 позитрон: V — энергия электрона, у позитрона знак обратный
        if not self.hartree or len(self.electrons) < 2: return [V if q == 1 else -V for q in qs]   # тот же объект V — экспонента шага не пересчитывается
        hs = [self.Vee(np.abs(e['psi']) ** 2) for e in self.electrons]; Ht = sum(q * h for q, h in zip(qs, hs)); return [q * (V + Ht - q * h) for q, h in zip(qs, hs)]   # Vee линейно: Vee(Σρ) = ΣVee(ρ)
    def frame(self, axis=1):
        """срез плотности электронов через плоскость axis = 0 (по умолчанию y = 0) — кадр для просмотрщика."""
        p = sum(np.abs(e['psi']) ** 2 for e in self.electrons); return np.fft.fftshift(np.take(p, 0, axis=axis))
    # ---------- спины двух атомов (Боб, §111): H = J(R) S₁·S₂, J — Гайтлер — Лондон на той же решётке (как `bob31`) ----------
    def _J_table(self):
        if hasattr(self, '_Jt'): return self._Jt
        if self.levels is None: raise ValueError('спины: нужны готовые атомы водорода')
        a = self.levels[..., 0].real.copy(); a /= np.linalg.norm(a); a *= np.sign(a.sum()); E1 = float(self.levE[0]); W = self.W
        Gq = fftn(W.G).real; conv = lambda r: ifftn(fftn(r) * Gq).real; VA = W.V_nucleus(); phiA2 = conv(a * a); Rs = list(range(2, self.N // 2 - 2, 2)); Jl = []
        for R in Rs:
            b = np.roll(a, R, axis=0); VB = W.V_nucleus((R, 0, 0)); S = float((a * b).sum()); C = float((a * VB * a).sum()); X = float((a * VA * b).sum())
            J = self.kap * float((phiA2 * b * b).sum()); ab = a * b; K = self.kap * float((conv(ab) * ab).sum()); D = 2 * E1 + 2 * C + J; Ex = 2 * S * (E1 * S + X) + K
            Jl.append((D - Ex) / (1 - S * S) - (D + Ex) / (1 + S * S))
        Rs = np.array(Rs, float); Jl = np.array(Jl); pos = Jl > 0; fit = np.polyfit(Rs[pos][-4:], np.log(Jl[pos][-4:]), 1)
        self._Jt = (Rs, Jl, fit); return self._Jt
    def J_of(self, R):
        Rs, Jl, fit = self._J_table()
        return float(np.interp(R, Rs, Jl)) if R <= Rs[-1] else float(math.exp(fit[1] + fit[0] * R))
    def _spin_step(self, dt):
        if self.spins and len(self.nuclei) >= 2:
            a, b = self.nuclei[0], self.nuclei[1]
            Ra = a['R'] if 'R' in a else a['pos'] + a['vel'] * self.t; Rb = b['R'] if 'R' in b else b['pos'] + b['vel'] * self.t
            self.phi += self.J_of(float(np.linalg.norm(Rb - Ra))) * dt
    # ---------- отдача: ядра — классические точки с массой A·Mp (сила — от облака электронов, от других ядер и от поля) ----------
    def _nuc_fields(self):
        Vs = [E.coulomb_at(self.W, n['R'], Z=n['Z']) for n in self.nuclei]; V = sum(Vs) if Vs else np.zeros(self.W.sh)   # Фурье-сдвиг: поле строго сдвигается с ядром ⇒ сила Гельмана — Фейнмана = −∂E/∂R
        if self.field: V = V + self.field[0] * self.W.X[..., self.field[1]]
        return V, Vs
    def _forces(self, Vs):
        rho = sum(e.get('q', 1) * np.abs(e['psi']) ** 2 for e in self.electrons) if self.electrons else np.zeros(self.W.sh); F = []   # позитрон тянет ядро в обратную сторону
        rq = np.conj(fftn(rho)); P = self.W._P
        for a, (n, Vn) in enumerate(zip(self.nuclei, Vs)):
            Vq = fftn(Vn)                                                                              # ∇ₓV_n спектрально (согласовано с Фурье-сдвигом)
            f = np.array([float((rq * (1j * P[..., i] * Vq)).real.sum()) / rho.size for i in range(3)])  # F = ∫ρ ∇ₓV_n по Парсевалю (без обратных БПФ)
            for b, m in enumerate(self.nuclei):
                if b != a: d = n['R'] - m['R']; f = f + self.kap * n['Z'] * m['Z'] * d / np.linalg.norm(d) ** 3
            if self.field: f[self.field[1]] += n['Z'] * self.field[0]                               # заряд ядра противоположен электрону
            F.append(f)
        return F
    def energy_total(self, Vc):
        """полная энергия: электроны ⟨T + V⟩ (+ отталкивание в среднем поле) + отталкивание ядер + кинетика ядер."""
        Eel = 0.0
        for e in self.electrons:
            ps = e['psi']; Eel += float(np.vdot(ps.ravel(), self.W.H(e.get('q', 1) * Vc)(ps.ravel())).real)
        if self.hartree and len(self.electrons) > 1:
            rs = [np.abs(e['psi']) ** 2 for e in self.electrons]; qs = [e.get('q', 1) for e in self.electrons]
            Eel += 0.5 * sum(qs[i] * qs[j] * float((rs[i] * self.Vee(rs[j])).sum()) for i in range(len(rs)) for j in range(len(rs)) if i != j)
        Enn = sum(self.kap * a['Z'] * b['Z'] / np.linalg.norm(a['R'] - b['R']) for i, a in enumerate(self.nuclei) for b in self.nuclei[i + 1:])
        Ek = sum(0.5 * n['A'] * self.Mp * self.m * float(n['v'] @ n['v']) for n in self.nuclei)
        if self.field: Enn += sum(-n['Z'] * self.field[0] * n['R'][self.field[1]] for n in self.nuclei)
        return Eel + Enn + Ek
    def momentum_total(self):
        P = np.zeros(3)
        for e in self.electrons:
            ps = e['psi']; Fp = fftn(ps); from goldlab.instruments.lattice import kgrid; K = kgrid(self.N)
            P += np.array([float((np.abs(Fp) ** 2 * K[..., i]).sum() / (np.abs(Fp) ** 2).sum() * np.linalg.norm(ps) ** 2) for i in range(3)])
        return P + sum(n['A'] * self.Mp * self.m * n['v'] for n in self.nuclei)
    def _run_recoil(self, T, dt, every, measure, frames, progress):
        for n in self.nuclei:
            if 'R' not in n: n['R'] = n['pos'] + n['vel'] * self.t; n['v'] = n['vel'].astype(float).copy()
        eT = np.exp(-1j * dt * self.W.T); steps = int(round(T / dt)); hist = []; kick = _Kick(dt); mask = np.exp(-dt * self.absorb) if self.absorb is not None else None
        Vc, Vs = self._nuc_fields(); F = self._forces(Vs); Ms = [n['A'] * self.Mp * self.m for n in self.nuclei]; Vm = self.Vmf(Vc)
        for k in range(steps):
            if progress is not None and k % 20 == 0 and progress(k / steps) is False: raise RuntimeError('отменено')
            for n, f, M in zip(self.nuclei, F, Ms): n['v'] = n['v'] + 0.5 * dt * f / M
            if mask is not None: Vm = self.Vmf(Vc)                    # без поглощения |ψ|² после фазового полушага тот же — среднее поле с конца шага годится
            for e, Ve in zip(self.electrons, Vm): e['psi'] = kick(Ve) * e['psi']; e['psi'] = ifftn(eT * fftn(e['psi']))
            for n in self.nuclei: n['R'] = n['R'] + dt * n['v']
            self.t += dt; self._spin_step(dt); Vc, Vs = self._nuc_fields(); Vm = self.Vmf(Vc)
            for e, Ve in zip(self.electrons, Vm):
                e['psi'] = kick(Ve) * e['psi']
                if mask is not None: e['psi'] = e['psi'] * mask
            F = self._forces(Vs)
            for n, f, M in zip(self.nuclei, F, Ms): n['v'] = n['v'] + 0.5 * dt * f / M
            if frames is not None and (k % every == every - 1 or k == 0):
                vol = np.fft.fftshift(sum(np.abs(e['psi']) ** 2 for e in self.electrons))[::self.vstride, ::self.vstride, ::self.vstride] if getattr(self, 'volume', False) else None
                frames.append((self.t, self.frame(), [list(n['R']) for n in self.nuclei], vol))
            if measure and (k % every == every - 1 or k == steps - 1): hist.append(dict(t=self.t, **{m: INSTRUMENTS[m](self) for m in measure}))
        self._Vc = Vc
        return hist
    def run(self, T, dt=0.25, every=40, measure=(), frames=None, progress=None):
        if self.recoil and self.nuclei: return self._run_recoil(T, dt, every, measure, frames, progress)
        eT = np.exp(-1j * dt * self.W.T); n = int(round(T / dt)); hist = []; kick = _Kick(dt); Vc = self.V(self.t); mask = np.exp(-dt * self.absorb) if self.absorb is not None else None
        Vs = self.Vmf(Vc)
        for k in range(n):
            if progress is not None and k % 20 == 0 and progress(k / n) is False: raise RuntimeError('отменено')
            if mask is not None: Vs = self.Vmf(Vc)                    # без поглощения |ψ|² после фазового полушага тот же — среднее поле с конца шага годится
            for e, Ve in zip(self.electrons, Vs): e['psi'] = kick(Ve) * e['psi']; e['psi'] = ifftn(eT * fftn(e['psi']))
            self.t += dt; self._spin_step(dt); Vc = self.V(self.t) if any(nu['vel'].any() for nu in self.nuclei) else Vc; Vs = self.Vmf(Vc)
            for e, Ve in zip(self.electrons, Vs):
                e['psi'] = kick(Ve) * e['psi']
                if mask is not None: e['psi'] = e['psi'] * mask
            if frames is not None and (k % every == every - 1 or k == 0):
                vol = None
                if getattr(self, 'volume', False): vol = np.fft.fftshift(sum(np.abs(e['psi']) ** 2 for e in self.electrons))[::self.vstride, ::self.vstride, ::self.vstride]   # объём 40³ для 3D-вида
                frames.append((self.t, self.frame(), [list(nu['pos'] + nu['vel'] * self.t) for nu in self.nuclei], vol))
            if measure and (k % every == every - 1 or k == n - 1): hist.append(dict(t=self.t, **{m: INSTRUMENTS[m](self) for m in measure}))
        return hist

# ---------- приборы (выпадающий список «что считать») ----------
def _R(sc, k): n = sc.nuclei[k]; return n['R'] if 'R' in n else n['pos'] + n['vel'] * sc.t
def _side_B(sc):
    if len(sc.nuclei) < 2: return float('nan')
    a, b = _R(sc, 0), _R(sc, 1); u = (b - a) / np.linalg.norm(b - a); X = sc.W.X.astype(float)
    proj = ((X - (a + b) / 2) @ u); return float((np.abs(sc.electrons[0]['psi']) ** 2 * (proj > 0)).sum())
def _pops(sc):
    U = sc.levels; return [(float(sc.levE[j]), float(abs((U[..., j] * sc.electrons[0]['psi']).sum()) ** 2)) for j in range(U.shape[-1])] if U is not None else []
def _xmean(sc):
    p = np.abs(sc.electrons[0]['psi']) ** 2; return [float((p * sc.W.X[..., i]).sum()) for i in range(3)]
def _energy(sc):
    psi = sc.electrons[0]['psi']; Hf = sc.W.H(sc._nuc_fields()[0] if sc.recoil else sc.V(sc.t)); return float(np.vdot(psi.ravel(), Hf(psi.ravel())).real)
def _norm(sc): return float(sum(np.linalg.norm(e['psi']) ** 2 for e in sc.electrons))
def _near(sc, k=0, rad=None):
    rad = rad or 2.5 / (sc.m * sc.kap); R = _R(sc, k); X = sc.W.X.astype(float)
    return float((np.abs(sc.electrons[0]['psi']) ** 2 * (((X - R) ** 2).sum(-1) < rad * rad)).sum())
def _sep(sc): return float(np.linalg.norm(_R(sc, 0) - _R(sc, 1))) if len(sc.nuclei) > 1 else float('nan')
def _etot(sc): return sc.energy_total(sc._nuc_fields()[0]) if sc.recoil else float('nan')
def _ptot(sc): return [float(x) for x in sc.momentum_total()] if sc.recoil else []
def _phi(sc): return float(sc.phi)
def _conc(sc): return float(abs(math.sin(sc.phi)))
def _chsh(sc): return float(2 * math.sqrt(1 + math.sin(sc.phi) ** 2))
def _near2(sc): return _near(sc, 1) if len(sc.electrons) < 2 else float((np.abs(sc.electrons[1]['psi']) ** 2 * (((sc.W.X.astype(float) - _R(sc, 1)) ** 2).sum(-1) < (2.5 / (sc.m * sc.kap)) ** 2)).sum())
def _tagged(sc, tag): return [e for e in sc.electrons if e.get('tag') == tag]
def _outer_norm(sc): o = _tagged(sc, '2s'); return float(sum(np.linalg.norm(e['psi']) ** 2 for e in o)) if o else float('nan')
def _inner_norm(sc): o = _tagged(sc, '1s'); return float(np.mean([np.linalg.norm(e['psi']) ** 2 for e in o])) if o else float('nan')
def _outer_B(sc):
    o = _tagged(sc, '2s')
    if not o or len(sc.nuclei) < 2: return float('nan')
    X = sc.W.X.astype(float); return float((np.abs(o[0]['psi']) ** 2 * (((X - _R(sc, 1)) ** 2).sum(-1) < (2.5 / (sc.m * sc.kap)) ** 2)).sum())
def _pos_x(sc):
    o = _tagged(sc, 'позитрон')
    if not o: return float('nan')
    p = np.abs(o[0]['psi']) ** 2; return float((p * sc.W.X[..., 2]).sum() / p.sum()) * sc.m * sc.kap
def _el_shift(sc):
    o = [e for e in sc.electrons if e.get('q', 1) == 1 and e.get('home') is not None]
    if not o: return float('nan')
    p = np.abs(o[0]['psi']) ** 2; return float((p * sc.W.X[..., 2]).sum() / p.sum()) * sc.m * sc.kap
INSTRUMENTS = {'внешний электрон лития (2s): норма': _outer_norm, 'внутренний электрон лития (1s): норма': _inner_norm, 'внешний электрон лития у второго ядра (2.5 a₀)': _outer_B,
               'позитрон: положение вдоль z, a₀': _pos_x, 'электрон атома: сдвиг вдоль z, a₀': _el_shift, 'фаза обмена спинов φ': _phi, 'согласованность спинов': _conc, 'CHSH (наибольшее)': _chsh, 'второй электрон у второго ядра (2.5 a₀)': _near2, 'расстояние между ядрами': _sep, 'полная энергия (с отдачей)': _etot, 'полный импульс (с отдачей)': _ptot, 'заселённость у второго ядра': _side_B, 'заселённость у первого ядра (2.5 a₀)': _near, 'населённости уровней атома': _pops, 'среднее положение электрона': _xmean, 'энергия электрона': _energy, 'норма': _norm}

# ---------- готовые сцены (П2: опыт = сцена + приборы) ----------
SCENES = {
    'пролёт протона мимо водорода': dict(world=dict(N=80, kap=0.25), objects=[dict(kind='водород', pos=(0, 0, 0)), dict(kind='протон', pos=(12, 0, -37), vel=(0, 0, 0.5))],
                                        run=dict(T=148.0, dt=0.25, every=6), measure=['населённости уровней атома', 'норма'], ref='Е2 §51: P(1s) = 0.9073, P(n = 2) = 0.03181'),
    'перезарядка: водород и протон рядом': dict(world=dict(N=80, kap=0.25), objects=[dict(kind='водород', pos=(0, 0, 0)), dict(kind='протон', pos=(10, 0, 0))],
                                        run=dict(T=420.0, dt=0.25, every=16), measure=['заселённость у второго ядра'], ref='§82: период 331 против 2π/ΔE = 333'),
    'водород поляризуется в поле (Е1)': dict(world=dict(N=48, kap=0.25), objects=[dict(kind='водород', pos=(0, 0, 0)), dict(kind='поле', F=0.002 * 0.25 ** 3, axis=0)],
                                        run=dict(T=1100.0, dt=0.25, every=40), measure=['среднее положение электрона'], ref='Е1: поляризуемость 4.53 a₀³ (непрерывный 4.5): ⟨x⟩ = αF'),
    'молекула H₂ колеблется (Е3, отдача)': dict(world=dict(N=48, kap=0.25), objects=[dict(kind='молекула H₂', pos=(0, 0, 0), stretch=1.0)], hartree=True, recoil=True, Mp=20.0,
                                        run=dict(T=1400.0, dt=0.25, every=50), measure=['расстояние между ядрами', 'полная энергия (с отдачей)'], ref='период против 2π/ω из кривизны E(R) того же среднего поля'),
    'Боб: два атома запутывают спины при пролёте': dict(world=dict(N=48, kap=0.25), objects=[dict(kind='водород', pos=(0, 0, 0)), dict(kind='водород', pos=(15, 0, -16), vel=(0, 0, 0.025))],
                                        spins=True, hartree=True, run=dict(T=1280.0, dt=0.25, every=40), measure=['фаза обмена спинов φ', 'согласованность спинов', 'CHSH (наибольшее)', 'второй электрон у второго ядра (2.5 a₀)'],
                                        ref='Боб (§111): φ = ∫J(R(t))dt, C = |sin φ|, CHSH = 2√(1 + C²); J — Гайтлер — Лондон той же решётки (`bob31`)'),
    'сильное поле отрывает электрон': dict(world=dict(N=80, kap=0.25), objects=[dict(kind='водород', pos=(0, 0, 0)), dict(kind='поле', F=0.08 * 0.25 ** 3, axis=0),
                                        dict(kind='поглощающая граница', width=10, strength=0.05)], run=dict(T=480.0, dt=0.25, every=16),
                                        measure=['норма', 'заселённость у первого ядра (2.5 a₀)', 'среднее положение электрона'], ref='формула Ландау: w = (4/F)·e^{−2/(3F)} ат. ед.'),
    'литий в поле: первым уходит внешний электрон': dict(world=dict(N=80, kap=0.25), objects=[dict(kind='литий', pos=(0, 0, 0)), dict(kind='поле', F=0.015 * 0.25 ** 3, axis=0),
                                        dict(kind='поглощающая граница', width=10, strength=0.05)], hartree=True, run=dict(T=480.0, dt=0.25, every=16),
                                        measure=['внешний электрон лития (2s): норма', 'внутренний электрон лития (1s): норма'], ref='оболочки: 2s (отрыв 0.18 Ha) уходит, 1s (2.8 Ha) остаётся; порог надбарьерного отрыва 2s F = IE²/4 ≈ 0.008 ат. ед.'),
    'протон пролетает мимо лития и забирает внешний электрон': dict(world=dict(N=80, kap=0.25), objects=[dict(kind='литий', pos=(0, 0, 0)), dict(kind='протон', pos=(12, 0, -37), vel=(0, 0, 0.125)),
                                        dict(kind='поглощающая граница', width=8, strength=0.05)], hartree=True, run=dict(T=592.0, dt=0.25, every=16),
                                        measure=['внешний электрон лития у второго ядра (2.5 a₀)', 'внешний электрон лития (2s): норма', 'внутренний электрон лития (1s): норма'],
                                        ref='перезарядка Li(2s) + p → Li⁺ + H при 0.5 ат. ед. скорости, прицел 3 a₀; 1s не участвует'),
    'позитрон налетает на водород': dict(world=dict(N=80, kap=0.25), objects=[dict(kind='водород', pos=(0, 0, 0)), dict(kind='позитрон', pos=(0, 0, -26), vel=(0, 0, 0.25), w=4.0)],
                                        hartree=True, recoil=True, run=dict(T=160.0, dt=0.25, every=8),
                                        measure=['позитрон: положение вдоль z, a₀', 'электрон атома: сдвиг вдоль z, a₀', 'полная энергия (с отдачей)', 'норма'],
                                        ref='позитрон — биты электрона наоборот: ядро отталкивает, облако электрона тянется к нему (среднее поле; позитроний требует корреляции — здесь его нет)'),
}

def run_scenario(spec, progress=None):
    w = spec.get('world', {}); sc = Scene(w.get('N', 80), w.get('m', 1.0), w.get('kap', 0.25)); sc.hartree = bool(spec.get('hartree', False)); sc.volume = bool(spec.get('_volume', False)); sc.vstride = int(spec.get('_vstride', 2)); sc.recoil = bool(spec.get('recoil', False)); sc.Mp = float(spec.get('Mp', 1836.15)); sc.spins = bool(spec.get('spins', False))
    for o in spec['objects']: sc.add(o['kind'], o.get('pos', (0, 0, 0)), o.get('vel', (0, 0, 0)), o.get('state'), **{k: v for k, v in o.items() if k not in ('kind', 'pos', 'vel', 'state')})
    if spec.get('_skipped') is not None: pass
    r = spec.get('run', {}); return sc, sc.run(r.get('T', 100.0), r.get('dt', 0.25), r.get('every', 40), spec.get('measure', ()), frames=spec.get('_frames'), progress=progress)

def record(spec, name='сцена', progress=None):
    """прогнать сцену с кадрами и упаковать для страницы (тот же формат, что work/scenes.json)."""
    import base64
    spec = dict(spec); fr = []; spec['_frames'] = fr; sc, hist = run_scenario(spec, progress)
    F = np.array([f[1] for f in fr]); mx = float(F.max()) or 1.0; U8 = np.round(255 * np.sqrt(F / mx)).astype(np.uint8); ser = {}; tm = [h['t'] for h in hist]
    for key in spec.get('measure', ()):
        if key == 'населённости уровней атома':
            En2 = -0.125 * sc.kap ** 2; ser['P(1s)'] = [h[key][0][1] for h in hist]; ser['P(n = 2)'] = [sum(p for e, p in h[key] if abs(e - En2) < 0.15 * abs(En2)) for h in hist]
        elif key == 'среднее положение электрона': ser['⟨x⟩ / a₀'] = [h[key][0] * sc.m * sc.kap for h in hist]
        else: ser[key] = [h[key] for h in hist]
    extra = {}
    if fr and fr[0][3] is not None:
        Vv = np.array([f[3] for f in fr]); Vv = np.round(255 * np.sqrt(Vv / max(float(Vv.max()), 1e-30))).astype(np.uint8); extra = dict(vol=base64.b64encode(Vv.tobytes()).decode(), vshape=list(Vv.shape))
    return dict(**extra, name=name, ref=spec.get('ref', ''), check='', N=sc.N, a0=1 / (sc.m * sc.kap), t=[f[0] for f in fr], frames=base64.b64encode(U8.tobytes()).decode(), shape=list(U8.shape),
                nuclei=[f[2] for f in fr], tm=tm, series=ser, objects=[{k: (list(v) if isinstance(v, tuple) else v) for k, v in o.items()} for o in spec['objects']]), sc, hist

# ---------- страница песочницы (П4): генератор миров, сцены 3D, живая сцена ----------
def build_page(out, scenes=None, boot=''):
    """собирает самодостаточную страницу: шаблон sandbox_page.html + вшитые сцены (work/scenes.json)."""
    here = os.path.dirname(os.path.abspath(__file__)); tpl = open(os.path.join(here, 'sandbox_page.html'), encoding='utf-8').read()
    scenes = scenes or os.path.join(here, '..', 'work', 'scenes.json'); data = open(scenes, encoding='utf-8').read() if os.path.exists(scenes) else '[]'
    cf = os.path.join(here, '..', 'work', 'couplings.json'); coup = open(cf, encoding='utf-8').read() if os.path.exists(cf) else 'null'     # прибор связей (ctable31)
    sf = os.path.join(here, '..', 'work', 'strings.json'); strs = open(sf, encoding='utf-8').read() if os.path.exists(sf) else 'null'       # струна и её разрыв (strpage_31)
    sf = os.path.join(here, '..', 'work', 'strings.json'); strs = open(sf, encoding='utf-8').read() if os.path.exists(sf) else 'null'       # струна и её разрыв (strpage_31)
    html = tpl.replace('/*SCENES*/', data).replace('/*BOOT*/', boot).replace('/*COUPLINGS*/null', coup).replace('/*STRINGS*/null', strs).replace('/*STRINGS*/null', strs)
    if out is None: return html
    open(out, 'w', encoding='utf-8').write(html); return out

if __name__ == '__main__':
    import sys
    if '--page' in sys.argv: print('страница:', build_page(sys.argv[sys.argv.index('--page') + 1]))
