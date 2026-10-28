"""Как бит формы видит полку (журнал `track31-doc` §240). Масса = v × d_полка × |форма(биты)| (§213); счёт §233: при одном профиле Хиггса отношение лептон/кварк на всех полках одно.
Полку бит может «увидеть» только через профиль части Хиггса по тонким меткам. Здесь:
(1) восприимчивость моря χ_{tt′} в канале спаривания (Намбу, второй порядок, точно по спектру 64 секторов) для частей 10 (U) и 15 (U·J) в пространстве 19 типов меток;
    профиль части Хиггса — самое выгодное морю направление БЕЗ среднего (постоянная часть — перенос окна, ненаблюдаема, §203; среднее по меткам = 0);
(2) масса семейства в первом порядке на полке k: проекция Δ = diag(prof_k·f) ⊗ M на нули всего мира (полюс, §230); по собственным подпространствам J на нулях — лептон и кварк;
(3) отношение 15/10 на каждой полке: λ_k(сорт) = собств. B15·B10⁻¹ ⇒ масса сорта ∝ |1 + x·λ_k(сорт)|, x — одно неизвестное отношение амплитуд частей Хиггса.
Проверка Дж. — Я. (лептон/кварк = 1, 3, 1/3 на полках 0, 1, 2): есть ли x, при котором это выходит (одно число на два отношения)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
src = open(os.path.join(_D, 'nambu_31.py'), encoding='utf-8').read(); src = src[:src.index("ab = np.abs(Y)")]
g = {'__file__': os.path.join(_D, 'nambu_31.py'), '__name__': 'nb'}; exec(compile(src, 'nambu_31.py', 'exec'), g)
Bs, hb, keys, Bc, partner, Umat, n, d, y2, tid, types, G = g['Bs'], g['hb'], g['keys'], g['Bc'], g['partner'], g['Umat'], g['n'], g['d'], g['y2'], g['tid'], g['types'], g['G']
r = g['g']['r']; TAU = (1 + 5 ** 0.5) / 2
J = sum(1j * G[2 * j] @ G[2 * j + 1] / 2 for j in range(3)); U = Umat(1)
pairs, _ = partner(sp.kron(sp.identity(n), sp.csr_matrix(U)).tocsr())
TYPES = [t for t in types if (tid == types.index(t)).sum() > 0]; T = len(TYPES); cnt = np.array([(tid == types.index(t)).sum() for t in TYPES])
rows_t = [np.concatenate([np.arange(l * d, l * d + d) for l in np.where(tid == types.index(t))[0]]) for t in TYPES]
Bcsr = {k: Bs[k].tocsr() for k in keys}; Bccsr = {k: Bc[k].tocsr() for k in keys}
eig = {k: la.eigh(hb[k]) for k in keys}
print('типов %d; собственные разложения 64 секторов готовы   %.0f с' % (T, time.time() - T0), flush=True)
def chi_of(M):
    chi = np.zeros((T, T)); Zs = []
    for k in keys:
        kp = pairs[k][0]; e1, V1 = eig[k]; e2, V2 = eig[kp]
        nz1 = np.abs(e1) > 1e-6; nz2 = np.abs(e2) > 1e-6                                # нули семейства — первый порядок, во второй не входят
        W = np.where((np.outer(e1, e2) > 0) & nz1[:, None] & nz2[None, :], 1.0 / (np.abs(e1)[:, None] + np.abs(e2)[None, :] + 1e-300), 0.0)
        Dt = []
        for rws in rows_t:
            Mbig = sp.kron(sp.identity(len(rws) // d), sp.csr_matrix(M)).tocsr()
            D = Bcsr[k][rws].conj().T @ (Mbig @ Bccsr[kp][rws]); D = D.toarray() if sp.issparse(D) else np.asarray(D)
            Dt.append(V1.conj().T @ D @ V2.conj())
        for i in range(T):
            WDi = W * Dt[i]
            for j in range(i, T):
                v = 0.5 * np.real(np.sum(WDi * Dt[j].conj())); chi[i, j] += v; chi[j, i] += v if i != j else 0
    return chi                                                                           # ΔE(f) ≈ −Σ c_t c_t′ χ_tt′ (f = Σ c_t·1_t)
prof = {}; CHI = {}
for nm, M in (('10', U), ('15', U @ J)):
    chi = chi_of(M); CHI[nm] = chi
    diag = np.diag(chi) / cnt
    # самое выгодное направление без среднего: максимум cᵀχc при Σ c_t·cnt_t = 0, Σ c_t² cnt_t = 1
    Wn = np.diag(1 / np.sqrt(cnt)); A = Wn @ chi @ Wn; v0 = np.sqrt(cnt) / np.sqrt(cnt.sum())
    Pm = np.eye(T) - np.outer(v0, v0); ev, EV = la.eigh(Pm @ A @ Pm); u = EV[:, -1]; c = Wn @ u
    c = c * np.sign(c[np.argmax(np.abs(c))])
    prof[nm] = c
    print('канал %s: χ_tt/n_t (выигрыш на метку типа, второй порядок) по |y′|²:' % nm, flush=True)
    o = np.argsort([y2[tid == types.index(t)][0] for t in TYPES])
    for i in o: print('   |y′|² = %.3f, тип %d%d%d%d: χ/n = %.4f; выгодный профиль без среднего c = %+.3f' % (y2[tid == types.index(TYPES[i])][0], *TYPES[i], diag[i], c[i]), flush=True)
    print('   самый выгодный профиль без среднего: выигрыш %.4f (на Σf² = 1); с постоянной частью было бы %.4f   %.0f с' % (ev[-1], la.eigvalsh(A)[-1], time.time() - T0), flush=True)
# нули всего мира и J на них
Z = []
for k in keys:
    e, V = eig[k]; z = np.abs(e) < 1e-8
    if z.any(): Z.append(Bs[k] @ V[:, z])
Z0 = np.concatenate(Z, 1)
fl = {nm: np.zeros(n) for nm in prof}
for nm in prof:
    for i, t in enumerate(TYPES): fl[nm][tid == types.index(t)] = prof[nm][i]
def Bmat(f, M):
    Dv = (sp.kron(sp.diags(f), sp.csr_matrix(M)) @ sp.csr_matrix(Z0.conj())).toarray(); return Z0.conj().T @ Dv
SAVE = {}
for nm_, M_ in (('10', U), ('15', U @ J)):
    for k in range(4):
        pk = np.clip(r * r * TAU ** (-2 * k) - y2, 0, None)
        SAVE['B%s_%d' % (nm_, k)] = np.array([Bmat(pk * (tid == types.index(t)), M_) for t in TYPES])
np.savez(os.path.join(_D, '..', '..', 'work', 'bitshelf.npz'), chi10=CHI['10'], chi15=CHI['15'], cnt=cnt, ytype=np.array([y2[tid == types.index(t)][0] for t in TYPES]), types=np.array(TYPES), **SAVE)
print('сохранено: work/bitshelf.npz (χ и проекции по типам и полкам)', flush=True)
print('полки: λ = собств. B15·B10⁻¹ (по сортам); масса сорта ∝ |1 + x·λ|', flush=True)
lam = []
for k in range(4):
    pk = np.clip(r * r * TAU ** (-2 * k) - y2, 0, None)
    B10 = Bmat(pk * fl['10'], U); B15 = Bmat(pk * fl['15'], U @ J)
    s10 = la.svdvals(B10); X = B15 @ la.pinv(B10, rtol=1e-10); ev = la.eigvals(X)
    lam.append(np.sort_complex(ev)); print('   полка %d: |B10| %s; λ: %s' % (k, ' '.join('%.3e' % s for s in s10[:8:2]), ' '.join('%+.3f%+.3fi' % (z.real, z.imag) for z in np.sort_complex(ev))), flush=True)
# лептон — собственное значение с наибольшим |Re| противоположного знака кварковым (по J: +3/2 против −1/2); берём по знаку относительно J на полке 1 — печатаем все и проверяем Дж. — Я. по сканированию x
def split(ev):                                                                           # кварк — значение кратности ≥ 3, лептон — отличное от него
    for v in ev:
        if (np.abs(ev - v) < 1e-3 * max(1, abs(v))).sum() >= 3: vq = v; break
    else: vq = np.median(ev)
    far = ev[np.abs(ev - vq) > 1e-3 * max(1, abs(vq))]; vl = far[0] if len(far) else vq; return vq, vl
sortlam = [split(l_) for l_ in lam]
for k in range(4): print('   полка %d: λ_кварк = %+.4f%+.4fi, λ_лептон = %+.4f%+.4fi' % (k, sortlam[k][0].real, sortlam[k][0].imag, sortlam[k][1].real, sortlam[k][1].imag))
target = np.array([1.0, 3.0, 1 / 3])
best = None
for x in np.concatenate([-np.logspace(-3, 3, 2000), np.logspace(-3, 3, 2000)]):
    rat = []
    for k in range(3):
        lq, ll = sortlam[k]; rat.append(abs(1 + x * ll) / abs(1 + x * lq))
    err = np.abs(np.log(np.array(rat) / target)).max()
    if best is None or err < best[0]: best = (err, x, rat)
print('Дж. — Я. (1, 3, 1/3 на полках 0, 1, 2): лучшее x = %+.4g ⇒ лептон/кварк = %s; наихудшее отклонение ×%.2f' % (best[1], ' '.join('%.3f' % v for v in best[2]), np.exp(best[0])))
print('бит и полка: готово   %.0f с' % (time.time() - T0))
