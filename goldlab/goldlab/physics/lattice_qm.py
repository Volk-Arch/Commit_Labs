"""ИЗВЕСТНАЯ КВАНТОВАЯ МЕХАНИКА НА РЕШЁТКЕ СЧЁТА — атом водорода, Дирак — Паули, два электрона, излучение, рассеяние, эталоны (разделы [решатель] и [эталон] прежнего instruments31).
Уравнения взяты готовыми; порядок задаёт только решётку.

СПИН-ПРИБОР G13 (§818): `dirac_pauli`/`dirac_pauli_B` — КАНОНИЧЕСКИЙ стационарный читатель спина (тонкая структура 2p½/2p3/2,
g-фактор): точный no-pair (малая компонента исключена), решёточный кулон G, точный импульс решётки, куб→SU(2) (j=3/2 Γ8).
Кристалл задаёт шаг ā=ρ^{-1/4} и a₀/ā (dirac_full_crystal31); сходимость к Дираку как ā². Марш-чтение спина на конечном мире
шумит (предел частот pencil §771, спин-сдвиг 2-го порядка мал) — точный спин читается СТАЦИОНАРНО этим no-pair прибором.
Спинор на ИРРЕГУЛЯРНОМ порядке (резольвента) — открытая G13: спин-орбита как поправка 2-го порядка с cos θ между сравнимыми
событиями из порядка (§38, корреляция 0.949), голономия/поворот Вигнера вокруг ромба (§37, algebra-doc); наивный численный
∇²U дискретного поля для Дарвина не годится (сингулярность у ядра). Иррегулярный спинор ломает вращательную симметрию (§652/653)."""
import os, sys, math, numpy as np
import scipy.fft as sf
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh, minres, cg
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn, spherical_yn, eval_legendre, gamma
from numpy.polynomial.legendre import leggauss
from goldlab.instruments.lattice import coulomb, kgrid

W = int(os.environ.get('WORKERS', '2')); CF = 4 / 3

I_C = 2.4427       # [решётка] (1/2π²)∫_зона d³q/q²: (−Δ)⁻¹ решётки в нуле, G(0) = I/ā

def hydrogen(Ng, m, kap, k=14):
    """[решатель] атом на решётке счёта: ядро — узел 0, поле −κG, кинетика p²/2m; нижние k уровней."""
    G = coulomb(Ng); P = kgrid(Ng); T = (P ** 2).sum(-1) / (2 * m); V = -kap * G
    mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + V * v.reshape(Ng, Ng, Ng)).ravel()
    return np.sort(eigsh(LinearOperator((Ng ** 3,) * 2, matvec=mv, dtype=float), k=k, which='SA', return_eigenvectors=False, tol=1e-10))

SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)

SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)

SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)

def dirac_pauli(Ng, m, kap, Es, idx, k=10, tol=1e-9, abar=1.0, ncv=None):
    """полный Дирак без складывания: малая компонента исключена точно — (E − m − V)φ = σ·p [1/(E + m − V)] σ·p φ (форма Паули, энергия внутри).
    λ_i(E) почти линейна (dλ/dE ~ κ²): спектр K(E) при трёх E — квадратичная интерполяция и самосогласование E = λ_i(E) для каждого уровня i из idx.
    Моря нет: исключение малой компоненты и есть «знак спектра» для связанных уровней.
    abar — шаг решётки (физический): p=kgrid/ā, G=coulomb/ā (G≈1/r); ā=1 — прежние единицы. Refinement ā→0 при фиксированных m,κ (§824/§835).
    ncv — число векторов Ланцоша (больше → чище вырожденные мультиплеты; §836 ncv=50 разрешил Γ6/Γ8). ИДЕНТИФИКАЦИЯ (§836): порядок
    1s½(Γ6×2), 2s½(Γ6×2, контакт |φ(0)|² велик), 2p½(Γ6×2, p-узел |φ(0)|² мал), 2p3/2(Γ8×4); тонкое расщепление = E(2p3/2)−E(2p½),
    НЕ lev[5]−lev[3] (то 2p½−2s½, §835 баг). s/p-характер = |φ_large(0)|² у ядра."""
    G = coulomb(Ng) / abar; P = kgrid(Ng) / abar; V = -kap * G
    sp = np.stack([np.stack([P[..., 2], P[..., 0] - 1j * P[..., 1]], -1), np.stack([P[..., 0] + 1j * P[..., 1], -P[..., 2]], -1)], -2)   # σ·p, 2×2
    def K(E):
        w = 1.0 / (E + m - V)
        def mv(v):
            f = np.fft.fftn(v.reshape(2, Ng, Ng, Ng), axes=(1, 2, 3)); f = np.einsum('xyzij,jxyz->ixyz', sp, f); g = np.fft.ifftn(f, axes=(1, 2, 3)) * w
            f = np.fft.fftn(g, axes=(1, 2, 3)); f = np.einsum('xyzij,jxyz->ixyz', sp, f); return (np.fft.ifftn(f, axes=(1, 2, 3)) + (V + m) * v.reshape(2, Ng, Ng, Ng)).ravel()
        return np.sort(eigsh(LinearOperator((2 * Ng ** 3,) * 2, matvec=mv, dtype=complex), k=k, which='SA', return_eigenvectors=False, tol=tol, ncv=ncv).real)
    L = np.array([K(E) for E in Es]); out = []
    for i in idx:
        c = np.polyfit(Es, L[:, i], 2); r = np.roots(c - np.array([0, 1, 0])); r = r[np.isreal(r)].real
        out.append(float(r[np.argmin(np.abs(r - L[1, i]))]))
    return out

def dirac_2p_split(Ng, m, kap, abar=1.0, ncv=50, tol=1e-9):
    """[решатель] Тонкое расщепление 2p3/2−2p½ с ИДЕНТИФИКАЦИЕЙ мультиплетов (§836, исправляет баг §835).
    p-состояния отделяются от s по |φ_large(0)|² у ядра (s_char: s~1e-3…1e-2, p~1e-8; порог 1e-5): среди p-уровней
    2p½ — первая двойка Γ6, 2p3/2 — первый квартет Γ8 (порядок 1s½, 2s½, 2p½, 2p3/2). Самосогласованные энергии
    dirac_pauli для идентифицированных индексов. НАИВНОЕ lev[5]−lev[3] = 2p½−2s½ (контактный сдвиг s-состояния,
    2s/2p½ вырождены в Дираке, §835) — НЕ использовать. Возвращает (расщепление, E2p½−m, E2p3/2−m)."""
    G = coulomb(Ng) / abar; P = kgrid(Ng) / abar; V = -kap * G
    sp = np.stack([np.stack([P[..., 2], P[..., 0] - 1j * P[..., 1]], -1), np.stack([P[..., 0] + 1j * P[..., 1], -P[..., 2]], -1)], -2)
    r1 = dirac_ref(1, 0.5, m, kap); r2 = dirac_ref(2, 0.5, m, kap); r3 = dirac_ref(2, 1.5, m, kap)
    E = 0.5 * (r2 + r3); w = 1.0 / (E + m - V)
    def mv(v):
        f = np.fft.fftn(v.reshape(2, Ng, Ng, Ng), axes=(1, 2, 3)); f = np.einsum('xyzij,jxyz->ixyz', sp, f); g = np.fft.ifftn(f, axes=(1, 2, 3)) * w
        f = np.fft.fftn(g, axes=(1, 2, 3)); f = np.einsum('xyzij,jxyz->ixyz', sp, f); return (np.fft.ifftn(f, axes=(1, 2, 3)) + (V + m) * v.reshape(2, Ng, Ng, Ng)).ravel()
    val, vec = eigsh(LinearOperator((2 * Ng ** 3,) * 2, matvec=mv, dtype=complex), k=12, which='SA', return_eigenvectors=True, tol=1e-10, ncv=ncv)
    o = np.argsort(val); vec = vec[:, o]
    vr = vec.reshape(2, Ng, Ng, Ng, 12); schar = np.abs(vr[0, 0, 0, 0, :]) ** 2 + np.abs(vr[1, 0, 0, 0, :]) ** 2
    p_idx = [i for i in range(12) if schar[i] < 1e-5]
    i2ph, i2p32 = p_idx[0], p_idx[2]
    u = m * kap * kap; Es = [r1 - 0.02 * u, E, r3 + 0.02 * u]
    lev = dirac_pauli(Ng, m, kap, Es, [i2ph, i2p32], k=12, tol=tol, abar=abar, ncv=ncv)
    return float(lev[1] - lev[0]), float(lev[0] - m), float(lev[1] - m)

def dirac_pauli_B(Ng, m, kap, Bz, Es, idx, k=10, tol=1e-10, q=1.0):
    """[решатель] то же, что dirac_pauli, в однородном магнитном поле B вдоль z: π = p − qA, A = (B/2)(−y, x, 0) (симметричная калибровка, ядро — узел 0);
    (E − m − V)φ = σ·π [1/(E + m − V)] σ·π φ. Импульс — точный импульс решётки (Фурье), A — умножение в узлах; спин и орбита связаны полем сами (Паули — без руки)."""
    G = coulomb(Ng); V = -kap * G; P = kgrid(Ng); x = np.fft.fftfreq(Ng, 1.0 / Ng); X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)
    Ax, Ay = -0.5 * Bz * X[..., 1], 0.5 * Bz * X[..., 0]
    def pi(v, i):
        f = np.fft.ifftn(P[..., i] * np.fft.fftn(v)); return f - q * (Ax if i == 0 else Ay if i == 1 else 0.0) * v
    def spi(u):                                                                                                 # σ·π на 2-спиноре u (2, Ng, Ng, Ng)
        a, b = u; px = [pi(a, i) for i in range(3)]; pb = [pi(b, i) for i in range(3)]
        return np.stack([px[2] + pb[0] - 1j * pb[1], px[0] + 1j * px[1] - pb[2]])
    def K(E):
        w = 1.0 / (E + m - V)
        mv = lambda v: (spi(w * spi(v.reshape(2, Ng, Ng, Ng))) + (V + m) * v.reshape(2, Ng, Ng, Ng)).ravel()
        return np.sort(eigsh(LinearOperator((2 * Ng ** 3,) * 2, matvec=mv, dtype=complex), k=k, which='SA', return_eigenvectors=False, tol=tol).real)
    L = np.array([K(E) for E in Es]); out = []
    for i in idx:
        c = np.polyfit(Es, L[:, i], 2); r = np.roots(c - np.array([0, 1, 0])); r = r[np.isreal(r)].real
        out.append(float(r[np.argmin(np.abs(r - L[1, i]))]))
    return out

def one_electron(Ng, m, nuc):
    """один электрон: nuc — [(узел, Z)]."""
    G = coulomb(Ng); x = np.arange(Ng); V = np.zeros((Ng,) * 3)
    for (s, Z) in nuc: V -= Z * G[np.ix_((x - s[0]) % Ng, (x - s[1]) % Ng, (x - s[2]) % Ng)]
    p = 2 * np.pi * np.fft.fftfreq(Ng); T = (p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2) / (2 * m)
    mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + V * v.reshape(Ng, Ng, Ng)).ravel()
    return eigsh(LinearOperator((Ng ** 3,) * 2, matvec=mv, dtype=float), k=1, which='SA', return_eigenvectors=False, tol=1e-10)[0], V

def two_electron(Ng, m, nuc, vec=False, sym=0):
    """два электрона, 6D: V(r1) + V(r2) + G(r1 − r2); float32, rfft по 6 осям. vec=True — вернуть и ψ(r1, r2) (Ng⁶).
    sym = +1 / −1: искать только в симметричных / антисимметричных по r1 ↔ r2 (спин-синглет / триплет по Паули); 0 — без ограничения (нижнее само симметрично)."""
    e1, V1 = one_electron(Ng, m, nuc); G = coulomb(Ng).astype(np.float32); V1 = V1.astype(np.float32)
    i = np.arange(Ng); d = (i[:, None] - i[None, :]) % Ng
    Vt = V1[:, :, :, None, None, None] + V1[None, None, None, :, :, :] + G[d[:, None, None, :, None, None], d[None, :, None, None, :, None], d[None, None, :, None, None, :]]
    p = (2 * np.pi * np.fft.fftfreq(Ng)).astype(np.float32); pr = (2 * np.pi * np.fft.rfftfreq(Ng)).astype(np.float32)
    q2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; q2r = p[:, None, None] ** 2 + p[None, :, None] ** 2 + pr[None, None, :] ** 2
    T = ((q2[:, :, :, None, None, None] + q2r[None, None, None, :, :, :]) / (2 * m)).astype(np.float32); sh = (Ng,) * 6
    def mv0(v):
        v = v.reshape(sh).astype(np.float32, copy=False)
        return (sf.irfftn(T * sf.rfftn(v, workers=W), s=sh, workers=W) + Vt * v).ravel()
    def P(v): v = v.reshape(sh); return (0.5 * (v + sym * v.transpose(3, 4, 5, 0, 1, 2))).ravel()
    mv = mv0 if sym == 0 else (lambda v: P(mv0(P(v))))
    if sym != 0:                                                                                               # чужая симметрия — сдвинуть вверх, чтобы не мешала
        mv1 = mv; mv = lambda v: mv1(v) + 10.0 * (v - P(v))
    if vec:
        e, U = eigsh(LinearOperator((Ng ** 6,) * 2, matvec=mv, dtype=np.float32), k=1, which='SA', tol=1e-6, ncv=8)
        return float(e[0]), e1, U[:, 0].reshape(sh)
    e = eigsh(LinearOperator((Ng ** 6,) * 2, matvec=mv, dtype=np.float32), k=1, which='SA', return_eigenvectors=False, tol=1e-6, ncv=8)[0]
    return float(e), e1

def atom_setup(Ng, m, kap):
    G = coulomb(Ng); P = kgrid(Ng); T = (P ** 2).sum(-1) / (2 * m); V = -kap * G; sh = (Ng,) * 3
    H = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(sh))) + V * v.reshape(sh)).ravel()
    pop = lambda v, i: np.fft.ifftn(P[..., i] * np.fft.fftn(v.reshape(sh)))                                     # p_i ψ (точный импульс решётки)
    x = np.fft.fftfreq(Ng, 1.0 / Ng); X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)                         # минимальные образы; ядро — узел 0
    return H, pop, X, V, sh

def atom_states(Ng, m, kap, k=5):
    H, pop, X, V, sh = atom_setup(Ng, m, kap)
    w, U = eigsh(LinearOperator((Ng ** 3,) * 2, matvec=lambda v: H(v).real, dtype=float), k=k, which='SA', tol=1e-11)
    o = np.argsort(w); return w[o], U[:, o], H, pop, X, sh

def fib_dirs(n):
    i = np.arange(n) + 0.5; th = np.arccos(1 - 2 * i / n); ph = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)

def decay_2p(Ng, m, kap, ndir=200):
    w, U, H, pop, X, sh = atom_states(Ng, m, kap, 4); E1 = w[0]; E2 = np.mean(w[1:4]); om = E2 - E1
    s1 = U[:, 0].reshape(sh); p2 = U[:, 1].reshape(sh)                                                              # любой из тройки 2p (Γ от m не зависит)
    pp = [pop(p2, i) for i in range(3)]
    dr = np.array([np.vdot(s1, X[..., i] * p2) for i in range(3)]); dp = np.array([np.vdot(s1, pp[i]) for i in range(3)])
    Gl = 4 * kap * om ** 3 / 3 * np.sum(np.abs(dr) ** 2); Gv = 4 * kap * om / (3 * m * m) * np.sum(np.abs(dp) ** 2)
    acc = 0.0; D = fib_dirs(ndir)
    for n in D:
        e1 = np.cross(n, [0.3, 0.5, 0.81]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); ph = np.exp(-1j * om * (X @ n))   # испускание: e^{−ik·r}
        for e in (e1, e2):
            acc += abs(np.vdot(s1, ph * sum(e[i] * pp[i] for i in range(3)))) ** 2
    Gf = kap * om / (2 * math.pi * m * m) * acc * 4 * math.pi / ndir
    return om, Gl, Gv, Gf, w

def bethe_log(Ng, m, kap, n=0, nk=36):
    w, U, H, pop, X, sh = atom_states(Ng, m, kap, 6 if n else 1); E = w[n]; psi = U[:, n].reshape(sh)
    if n:                                                                                                       # 2s — одиночный среди n = 2
        e2 = w[1:5]; d = [np.sum(np.abs(e2 - v) < 1e-6 * abs(v)) for v in e2]; j = 1 + int(np.nonzero(np.array(d) == 1)[0][0]); E = w[j]; psi = U[:, j].reshape(sh)
    Ry = m * kap * kap / 2; Dn = 2 * math.pi * kap * abs(psi[0, 0, 0]) ** 2
    ps = [pop(psi, i).ravel() for i in range(3)]; Hm = lambda v: H(v) - E * v
    ps = [q - np.vdot(psi.ravel(), q) * psi.ravel() for q in ps]; hq = [Hm(q) for q in ps]                       # без самого уровня
    Dl = sum(np.vdot(q, h).real for q, h in zip(ps, hq))                                                       # Σ|p|²Δ = ⟨p(H − E)p⟩ точно
    Emax = 3 * math.pi ** 2 / (2 * m) + 3; K = 1e4 * Emax; ks = np.logspace(math.log10(Ry * 1e-3), math.log10(K), nk)
    f = []
    for kq in ks:                                                                                               # f(k) = ⟨(H − E)p| (H − E + k)⁻¹ |p⟩ — без вычитания больших чисел
        A = LinearOperator((Ng ** 3,) * 2, matvec=lambda v: Hm(v) + kq * v, dtype=complex); s = 0.0
        for q, h in zip(ps, hq):
            x, info = minres(A, q, rtol=1e-10, maxiter=6000) if n else cg(A, q, rtol=1e-11, maxiter=6000)
            s += np.vdot(h, x).real
        f.append(s)
    f = np.array(f); I = np.trapezoid(f * ks, np.log(ks)) + f[0] * ks[0]
    num = Dl * math.log(K) - I; return num / Dl - math.log(Ry), Dl, Dn, E / Ry

def scatter_packet(Ng, m, g, mu, k0, s_par, s_perp, z0, dt=0.1, nbins=12, nframes=0):
    """[решётка + решатель] время на срезе: гаусс-пакет (импульс k₀ вдоль z) на решётке счёта, поле — Юкава того же оператора g·4π/(q² + μ²) у узла 0;
    расщепление по времени (кинетика точна). Рассеянная часть ψ − ψ_своб после пролёта: полное сечение P_s·2πσ_⊥², угловое — по направлениям импульса."""
    x = np.fft.fftfreq(Ng, 1.0 / Ng); p = 2 * np.pi * np.fft.fftfreq(Ng)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij'); PX, PY, PZ = np.meshgrid(p, p, p, indexing='ij'); P2 = PX ** 2 + PY ** 2 + PZ ** 2
    V = g * sf.ifftn(4 * math.pi / (P2 + mu * mu), workers=W).real
    psi = np.exp(-(X ** 2 + Y ** 2) / (4 * s_perp ** 2) - (Z - z0) ** 2 / (4 * s_par ** 2) + 1j * k0 * Z); psi /= np.sqrt((np.abs(psi) ** 2).sum())
    psi0 = psi.copy(); Tk = P2 / (2 * m); v = k0 / m; ns = int(round(2 * abs(z0) / v / dt)); eV = np.exp(-0.5j * dt * V); eT = np.exp(-1j * dt * Tk)
    frames, every = [], max(1, ns // nframes) if nframes else 0
    for it in range(ns):
        if every and it % every == 0: frames.append((it * dt, np.abs(psi) ** 2))
        psi = eV * sf.ifftn(eT * sf.fftn(eV * psi, workers=W), workers=W)
    pf = sf.ifftn(np.exp(-1j * Tk * ns * dt) * sf.fftn(psi0, workers=W), workers=W); ps = psi - pf; Ps = (np.abs(ps) ** 2).sum(); flu = 1 / (2 * math.pi * s_perp ** 2)
    if every: frames.append((ns * dt, np.abs(psi) ** 2)); frames.append((-1.0, np.abs(ps) ** 2))                     # последний кадр — рассеянная часть ψ − ψ_своб
    F = np.abs(sf.fftn(ps, workers=W)) ** 2; F /= F.sum(); kk = np.sqrt(P2); th = np.arccos(np.clip(np.where(kk > 0, PZ / np.maximum(kk, 1e-12), 1.0), -1, 1))
    edges = np.linspace(0, math.pi, nbins + 1); band = (kk > 0.3 * k0) & (kk < 1.7 * k0); dOm = 2 * math.pi * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    dP = np.array([F[band & (th >= edges[i]) & (th < edges[i + 1])].sum() for i in range(nbins)]) * Ps
    return dict(sigma=Ps / flu, dsig=dP / dOm / flu, edges=edges, dOm=dOm, norm=(np.abs(psi) ** 2).sum(), steps=ns, time=ns * dt, frames=frames)

def stern_gerlach(Ng, m, n, F, s, T, dt=0.05):
    """[решётка + решатель] прибор Штерна — Герлаха на решётке счёта: частица со спином (две компоненты), поле прибора — вдоль n с градиентом вдоль n
    (идеализация: H = p²/2m − F (n·r)(σ·n), сила ±F вдоль n у спина ±n; направление n — условие опыта, в т.ч. не по осям решётки). Пакет в покое (ширина s),
    время T; счётчики — полупространства n·r > 0 / < 0. Возвращает элементы измерения M₊, M₋ (2×2, в базисе z): M_ab = Σ_{r ∈ счётчик} ψ^(a)(r)†ψ^(b)(r),
    где ψ^(a) — эволюция начального спина a. Идеальный прибор: M± = (1 ± σ·n)/2."""
    n = np.asarray(n, float); n = n / np.linalg.norm(n); x = np.fft.fftfreq(Ng, 1.0 / Ng); X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)
    p = 2 * np.pi * np.fft.fftfreq(Ng); Tk = (p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2) / (2 * m)
    sn = n[0] * np.array([[0, 1], [1, 0]]) + n[1] * np.array([[0, -1j], [1j, 0]]) + n[2] * np.array([[1, 0], [0, -1]])
    ev, Q = np.linalg.eigh(sn); u = X @ n                                                                       # σ·n = Q diag(ev) Q†
    eT = np.exp(-1j * dt * Tk); g0 = np.exp(-(X ** 2).sum(-1) / (4 * s * s)); g0 /= np.linalg.norm(g0); out = []
    for a in range(2):
        c = Q.conj().T[:, a]                                                                                    # начальный спин a (базис z) в собственном базисе σ·n
        comps = []
        for k in range(2):                                                                                      # в собственном базисе σ·n уравнения расцепляются
            q = c[k] * g0.astype(complex); e2 = np.exp(0.5j * dt * F * u * ev[k])
            for _ in range(int(round(T / dt))): q = e2 * sf.ifftn(eT * sf.fftn(e2 * q, workers=W), workers=W)
            comps.append(q)
        psi = np.einsum('ak,kxyz->axyz', Q, np.array(comps)); out.append(psi)                                 # назад в базис z
    side = u > 0; M = []
    for msk in (side, ~side):
        M.append(np.array([[np.vdot(out[a][:, msk], out[b][:, msk]) for b in range(2)] for a in range(2)]))
    return M[0], M[1]

g0 = np.eye(4, dtype=complex); beta = np.diag([1, 1, -1, -1]).astype(complex)

def d2_slac(dj, a):
    """−∂² синк (SLAC) на ровной цепочке: символ k² во всей зоне |k| < π/a."""
    return np.where(dj == 0, math.pi ** 2 / (3 * a * a), 2 * (-1.0) ** dj / (np.where(dj == 0, 1, dj) ** 2 * a * a))

def lattice_ops(site, a):
    n = len(site); dn = site[:, None, :] - site[None, :, :]; L = np.zeros((n, n)); P = []
    for ax in range(3):
        o1, o2 = [q for q in range(3) if q != ax]; same = (dn[..., o1] == 0) & (dn[..., o2] == 0); dj = dn[..., ax]
        L += np.where(same, d2_slac(dj, a), 0.0)
        D1 = np.where(same & (dj != 0), (-1.0) ** dj / (np.where(dj == 0, 1, dj) * a), 0.0); P.append(-1j * D1)        # p = −i∂, символ k во всей зоне
    return L, P

def levels_groups(e, tol=2e-4):
    out = []; i = 0
    while i < len(e):
        j = i
        while j + 1 < len(e) and e[j + 1] - e[i] < tol: j += 1
        out.append((float(np.mean(e[i:j + 1])), j - i + 1)); i = j + 1
    return out

def dirac_np_grid(m, U, Kb, Lb=26.0, Ng=64, k=14, scalar=False):
    """эталон: 2-спинор положительной частоты в импульсах; H = E_p + A†·U·A, A = N(1; σ·p/(E + m)), полоса |p| ≤ K."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng); PX, PY, PZ = np.meshgrid(p, p, p, indexing='ij'); P2 = PX ** 2 + PY ** 2 + PZ ** 2
    E = np.sqrt(P2 + m * m); inb = P2 <= Kb ** 2; Nn = np.sqrt((E + m) / (2 * E)); f = Nn / (E + m)
    def mv(v):
        v = v.reshape(2, Ng, Ng, Ng) * inb; a1, a2 = v
        c = [Nn * a1, Nn * a2, f * (PZ * a1 + (PX - 1j * PY) * a2), f * ((PX + 1j * PY) * a1 - PZ * a2)]
        u = [np.fft.fftn(U * np.fft.ifftn(q, norm='ortho'), norm='ortho') for q in c]
        o1 = Nn * u[0] + f * (PZ * u[2] + (PX - 1j * PY) * u[3]); o2 = Nn * u[1] + f * ((PX + 1j * PY) * u[2] - PZ * u[3])   # A† (σ·p эрмитова)
        out = np.stack([np.where(inb, E * a1 + o1, 50.0 * v[0]), np.where(inb, E * a2 + o2, 50.0 * v[1])]); return out.ravel()
    if scalar:
        mv1 = lambda v: (np.where(inb, E, 50.0) * np.fft.fftn(v.reshape(Ng, Ng, Ng), norm='ortho') if False else None)
        def mvs(v):
            vf = np.fft.fftn(v.reshape(Ng, Ng, Ng), norm='ortho'); vk = vf * inb
            t1 = np.fft.ifftn(np.where(inb, E * vf, 50.0 * vf), norm='ortho'); t2 = np.fft.ifftn(np.fft.fftn(U * np.fft.ifftn(vk, norm='ortho'), norm='ortho') * inb, norm='ortho')
            return (t1 + t2).ravel()
        e = eigsh(LinearOperator((Ng ** 3, Ng ** 3), matvec=mvs, dtype=complex), k=k // 2, which='SA', return_eigenvectors=False); return np.sort(e.real)
    e = eigsh(LinearOperator((2 * Ng ** 3, 2 * Ng ** 3), matvec=mv, dtype=complex), k=k, which='SA', return_eigenvectors=False); return np.sort(e.real)

def g_dirac(n, kD, kap):
    """[эталон] g-фактор уровня Дирака (n, κ_D): g = κ_D(2κ_D E/m − 1)/(2j(j + 1)), j = |κ_D| − ½ (1s: Брейт; 2p½: κ_D = +1; 2p3/2: κ_D = −2)."""
    j = abs(kD) - 0.5; d = j + 0.5 - math.sqrt((j + 0.5) ** 2 - kap * kap); E = 1 / math.sqrt(1 + (kap / (n - d)) ** 2)
    return kD * (2 * kD * E - 1) / (2 * j * (j + 1))

def g_breit(kap, n=1):
    """[эталон] g-фактор связанного электрона 1s½ по Брейту (1928): g = (2/3)(1 + 2√(1 − κ²))."""
    return 2 / 3 * (1 + 2 * math.sqrt(1 - kap * kap))

def dirac_ref(n, j, m, kap):
    d = j + 0.5 - math.sqrt((j + 0.5) ** 2 - kap * kap); return m / math.sqrt(1 + (kap / (n - d)) ** 2)

def full_ratio(ka, nr=200, nt=48, nph=48, ndir=60):
    """непрерывная (a₀ = 1): Γ_полн/Γ_диполь для 2p → 1s при k·a₀ = 3κ/8 (вне диполя — эффект сильной связи, не решётки)."""
    # a0 = 1; ψ1s = e^{-r}/√π; ψ2p_z = z e^{-r/2}/√(32π); amplitude ⟨1s|e^{-ik·r} ε·∇|2p_z⟩
    r = np.linspace(1e-4, 40, nr * 10); wr = np.gradient(r)
    x, wt = leggauss(nt); th = np.arccos(x); ph = np.linspace(0, 2 * np.pi, nph, endpoint=False); wp = 2 * np.pi / nph
    R, TH, PH = np.meshgrid(r, th, ph, indexing='ij'); W = (wr[:, None, None] * wt[None, :, None] * wp) * R ** 2
    X = R * np.sin(TH) * np.cos(PH); Y = R * np.sin(TH) * np.sin(PH); Z = R * np.cos(TH)
    s1 = np.exp(-R) / math.sqrt(math.pi); N = 1 / math.sqrt(32 * math.pi); e = np.exp(-R / 2)
    g = [N * (-X * Z / (2 * R)) * e, N * (-Y * Z / (2 * R)) * e, N * (1 - Z * Z / (2 * R)) * e]           # ∇(z e^{-r/2})
    i = np.arange(ndir) + 0.5; tt = np.arccos(1 - 2 * i / ndir); pp = math.pi * (1 + 5 ** 0.5) * i
    acc = 0.0; acc0 = 0.0
    for a, b in zip(tt, pp):
        n = np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)]); e1 = np.cross(n, [0.3, 0.5, 0.81]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        phs = np.exp(-1j * ka * (n[0] * X + n[1] * Y + n[2] * Z))
        for ev in (e1, e2):
            f = sum(ev[j] * g[j] for j in range(3)) * s1 * W
            acc += abs((phs * f).sum()) ** 2; acc0 += abs(f.sum()) ** 2
    return acc / acc0

def partial_waves(k, m, g, mu, lmax=30, R=60.0):
    """фазы δ_l для −u''/2m + [l(l+1)/2mr² + V]u = k²/2m u (Нумеров по r до R, сшивка с j_l, y_l)."""
    N = 24000; r = np.linspace(R / N, R, N); h = r[1] - r[0]; V = g * np.exp(-mu * r) / r; out = []
    for l in range(lmax + 1):
        f = 2 * m * V + l * (l + 1) / r ** 2 - k * k; u = np.zeros(N); u[0] = r[0] ** (l + 1); u[1] = r[1] ** (l + 1)
        for i in range(1, N - 1):
            u[i + 1] = (2 * u[i] * (1 + 5 * h * h * f[i] / 12) - u[i - 1] * (1 - h * h * f[i - 1] / 12)) / (1 - h * h * f[i + 1] / 12)
            if abs(u[i + 1]) > 1e200: u[:i + 2] /= 1e200
        r1, r2 = r[-200], r[-1]; u1, u2 = u[-200], u[-1]
        j1, j2, y1, y2 = k * r1 * spherical_jn(l, k * r1), k * r2 * spherical_jn(l, k * r2), k * r1 * spherical_yn(l, k * r1), k * r2 * spherical_yn(l, k * r2)
        den = j1 * y2 - j2 * y1; a = (u1 * y2 - u2 * y1) / den; b = (j1 * u2 - j2 * u1) / den; out.append(math.atan(-b / a))   # u ∝ ĵ cosδ − n̂ sinδ
    return np.array(out)

def f_theta(k, d, th):
    l = np.arange(len(d)); c = (2 * l + 1) * np.exp(1j * d) * np.sin(d) / k
    return np.array([np.sum(c * eval_legendre(l, math.cos(t))) for t in th])

def heaviside_E(q, v, X, rho):
    """[эталон] поле равномерно движущегося точечного заряда (вдоль x): (E∥, E⊥) = q(1 − v²)(X, ρ)/[X² + (1 − v²)ρ²]^{3/2}."""
    g2 = 1 - v * v; d = (X * X + g2 * rho * rho) ** 1.5; return q * g2 * X / d, q * g2 * rho / d

def scatter_ref(m, g, mu, k0, s_par, edges, dOm):
    """[эталон] парциальные волны (Нумеров), |f|² усреднён по импульсам пакета вдоль пучка (гаусс σ_k = 1/2σ_∥): полное и угловое сечение."""
    ks = k0 + np.linspace(-3, 3, 13) / (2 * s_par); wk = np.exp(-0.5 * ((ks - k0) * 2 * s_par) ** 2); wk /= wk.sum()
    tg = np.linspace(0, math.pi, 721); fs = []; stot = 0.0
    for kq, wq in zip(ks, wk):
        d = partial_waves(kq, m, g, mu); fs.append(wq * np.abs(f_theta(kq, d, tg)) ** 2); stot += wq * 4 * math.pi / kq ** 2 * np.sum((2 * np.arange(len(d)) + 1) * np.sin(d) ** 2)
    fa = np.sum(fs, 0); nb = len(dOm)
    ds = np.array([np.trapezoid(fa[(tg >= edges[i]) & (tg <= edges[i + 1])] * np.sin(tg[(tg >= edges[i]) & (tg <= edges[i + 1])]), tg[(tg >= edges[i]) & (tg <= edges[i + 1])]) * 2 * math.pi / dOm[i] for i in range(nb)])
    return stot, ds

def two_slit(Nx, Ny, Nz, m, k0, d, w, hgt, z_wall, z_screen, s_perp, s_par, z0, V0=60.0, dt=0.05, absorb=10, nframes=0, open_=(1, 1), wall_t=2, marker=None):
    """[решётка + решатель] двухщелевой опыт на решётке счёта: пакет (импульс k₀ вдоль z) идёт на стенку z ∈ [z_wall, z_wall + wall_t) высоты V₀ (точный импульс решётки нелокален — сквозь тонкую стенку «прыгает»: толщина — условие опыта) с двумя
    прямоугольными щелями (ширина w по x, высота hgt по y, центры x = ±d/2). Кинетика — точный импульс решётки, шаг — расщепление; на краях окна — поглощающий
    слой −iη (ширина absorb, условие опыта: экран бесконечен). Экран — плоскость z_screen: копим поток j_z = Im(ψ* ∂_zψ)/m по всему времени ⇒ картина I(x, y).
    open_ = (левая, правая): 1 — щель открыта (контроль: одна щель — полос нет). Возвращает картину, кадры |ψ|², прошедшую долю.
    marker = θ: «наблюдатель» — у частицы спин (метка пути), в левой щели поле поворачивает его вокруг x на угол θ (Ω = θv/толщина, время пролёта щели);
    правая щель метку не трогает. Тогда на экране копится матрица потока F_ab(x, y) (a, b — компоненты спина): картина без чтения метки — tr F,
    с чтением метки в базисе e — e†Fe (стиратель: метку читают вдоль y)."""
    x = np.arange(Nx) - Nx // 2; y = np.arange(Ny) - Ny // 2; z = np.arange(Nz) - Nz // 2
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    px = 2 * np.pi * np.fft.fftfreq(Nx); py = 2 * np.pi * np.fft.fftfreq(Ny); pz = 2 * np.pi * np.fft.fftfreq(Nz)
    Tk = (px[:, None, None] ** 2 + py[None, :, None] ** 2 + pz[None, None, :] ** 2) / (2 * m)
    wall = (Z >= z_wall) & (Z < z_wall + wall_t); hole = (((np.abs(X + d / 2) <= w / 2) & bool(open_[0])) | ((np.abs(X - d / 2) <= w / 2) & bool(open_[1]))) & (np.abs(Y) <= hgt / 2)
    V = np.where(wall & ~hole, V0, 0.0).astype(complex)
    def ramp(c, N):                                                                                             # поглощение у краёв окна
        e = np.maximum(0, np.abs(c) - (N // 2 - absorb)) / absorb; return e ** 2
    eta = 2.0 * (ramp(X, Nx) + ramp(Y, Ny) + ramp(Z, Nz)); V = V - 1j * eta
    psi = np.exp(-(X ** 2 + Y ** 2) / (4 * s_perp ** 2) - (Z - z0) ** 2 / (4 * s_par ** 2) + 1j * k0 * Z); psi /= np.sqrt((np.abs(psi) ** 2).sum())
    eV = np.exp(-0.5j * dt * V); eT = np.exp(-1j * dt * Tk); v = k0 / m; ns = int(round((z_screen - z0 + 3 * s_par + 10) / v / dt))
    iz = int(np.argmin(np.abs(z - z_screen))); I = np.zeros((Nx, Ny)); frames = []; every = max(1, ns // nframes) if nframes else 0
    if marker is not None:                                                                                      # спинор: метка пути
        Ml = (wall & (np.abs(X + d / 2) <= w / 2) & (np.abs(Y) <= hgt / 2)).astype(float); a = dt * (marker * v / wall_t) / 4
        cM, sM = np.cos(a * Ml), np.sin(a * Ml); ps = np.stack([psi, np.zeros_like(psi)]); F = np.zeros((Nx, Ny, 2, 2), complex)
        def half(q): q = eV * q; return np.stack([cM * q[0] - 1j * sM * q[1], cM * q[1] - 1j * sM * q[0]])        # e^{−i dt/2 (V + (Ω/2)σ_x M)}
        for it in range(ns):
            if every and it % every == 0: frames.append((it * dt, (np.abs(ps) ** 2).sum(0)))
            ps = half(ps); ps = np.stack([sf.ifftn(eT * sf.fftn(q, workers=W), workers=W) for q in ps]); ps = half(ps)
            sl = ps[:, :, :, iz]; dz = np.stack([sf.ifft(1j * pz[None, None, :] * sf.fft(q, axis=2, workers=W), axis=2, workers=W)[:, :, iz] for q in ps])
            F += (np.einsum('axy,bxy->xyab', sl.conj(), dz) - np.einsum('axy,bxy->xyab', dz.conj(), sl)) / (2j * m) * dt
        if every: frames.append((ns * dt, (np.abs(ps) ** 2).sum(0)))
        I = np.einsum('xyaa->xy', F).real
        return dict(I=I, F=F, x=x, y=y, frames=frames, through=float(I.sum()), left=float((np.abs(ps) ** 2).sum()), steps=ns, wall=(wall & ~hole))
    for it in range(ns):
        if every and it % every == 0: frames.append((it * dt, np.abs(psi) ** 2))
        psi = eV * sf.ifftn(eT * sf.fftn(eV * psi, workers=W), workers=W)
        dz = sf.ifft(1j * pz[None, None, :] * sf.fft(psi, axis=2, workers=W), axis=2, workers=W)[:, :, iz]          # ∂_z точным импульсом
        I += (np.conj(psi[:, :, iz]) * dz).imag / m * dt
    if every: frames.append((ns * dt, np.abs(psi) ** 2))
    return dict(I=I, x=x, y=y, frames=frames, through=float(I.sum()), left=float((np.abs(psi) ** 2).sum()), steps=ns, wall=(wall & ~hole))

def line_packet(N, m, Vb, wb, x0, k0, s, t, dt=0.05, snaps=None):
    """[решётка + решатель] одна частица на прямой решётки счёта (ось среза): пакет из x0 с импульсом k₀ через барьер высоты Vb ширины wb у x = 0
    (делитель пучка — условие опыта), кинетика — точный импульс решётки, шаг — расщепление. Возвращает x и ψ(x, t). Двухчастичная задача без взаимодействия
    собирается из одночастичных: ψ(x1, x2) = u_A(x1)u_B(x2) ± u_B(x1)u_A(x2) (обмен — симметрия по перестановке, бозоны «+», фермионы «−»)."""
    x = np.arange(N) - N // 2; p = 2 * np.pi * np.fft.fftfreq(N); V = np.where(np.abs(x) < wb / 2, Vb, 0.0)
    psi = np.exp(-(x - x0) ** 2 / (4 * s * s) + 1j * k0 * x).astype(complex); psi /= np.linalg.norm(psi)
    eV = np.exp(-0.5j * dt * V); eT = np.exp(-1j * dt * p * p / (2 * m)); n = int(round(t / dt))
    want = {int(round(ts / dt)): ts for ts in (snaps or [])}; out = []                              # snaps — моменты, в которые сохранить ψ
    for it in range(n + 1):
        if it in want: out.append(psi.copy())
        if it < n: psi = eV * np.fft.ifft(eT * np.fft.fft(eV * psi))
    return (x, psi, out) if snaps is not None else (x, psi)
