"""Уравнение щели для двух частей бидублета вместе (журнал `track31-doc` §242). Масштаб v даёт нелинейная часть (её нет, B5); форму конденсата — уже линейная:
на пороге конденсирует самый сильный совместный режим Δ = g·G·χ·Δ, и его вид (в том числе отношение x частей 15 и 10 по глубине) не зависит от общей силы g.
Каналы одной 16 (одно поле, лоренц-скаляр ⇒ внутренне симметрично ⇒ только 10 и 126 из 16·16; 120 — антисимметричное, на одном поле ноль):
  часть «10» — (1, 2, 2) ⊂ 10 SO(10): тонкая матрица U;  часть «15» — (15, 2, 2) ⊂ 126: тонкая матрица U·J (J — B − L).
Ядро у обрезки — выведенные обмены (§215, §225), меняем только ОТНОШЕНИЕ силы каналов G15/G10:
  калибровочный обмен SO(10): притяжение в канале R ∝ C₂(16) − C₂(R)/2 ⇒ 10: 27/8, 126: −5/8 (отталкивание) ⇒ G15/G10 = −5/27;
  гравитация (контакт, вкусо-слепая): G15/G10 = 1.
Восприимчивость моря χ — второй порядок Намбу точно по спектру 64 секторов (как `bitshelf_31`), теперь с перекрёстным членом 10 × 15 (кристалл ломает SU(4), он не обязан быть нулём).
Точное тождество: E(Δ) = E(Δᵀ) (спектр БдГ), а U антисимметрична и U·J симметрична ⇒ E(Δ₁₀, Δ₁₅) = E(Δ₁₀, −Δ₁₅) — все нечётные по части 15 члены (и перекрёстный χ) равны нулю.
Выход: перекрёстный член; режим на пороге для двух ядер и скан G15/G10; отношение x и лептон/кварк на полках 0, 1, 2, точка (проекции из `work/bitshelf.npz`); мишень Дж. — Я. 1, 3, 1/3."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
src = open(os.path.join(_D, 'bitshelf_31.py'), encoding='utf-8').read(); src = src[:src.index("prof = {}")]
g = {'__file__': os.path.join(_D, 'bitshelf_31.py'), '__name__': 'bs'}; exec(compile(src, 'bitshelf_31.py', 'exec'), g)
keys, eig, pairs, rows_t, Bcsr, Bccsr, U, J, d, T, cnt = (g[k] for k in ('keys', 'eig', 'pairs', 'rows_t', 'Bcsr', 'Bccsr', 'U', 'J', 'd', 'T', 'cnt'))
CH = [('10', U, np.sqrt(8.0)), ('15', U @ J, np.sqrt(np.trace(J @ J).real))]             # нормы: |U|² = 8, |UJ|² = tr J² = 6
print('U антисимм.: %s; U·J симм.: %s (тонкая часть; на одном поле обе разрешены с разной толстой частью — 10 и 126)' % (np.allclose(U, -U.T), np.allclose(U @ J, (U @ J).T)), flush=True)
chi = np.zeros((2 * T, 2 * T))
for k in keys:
    kp = pairs[k][0]; e1, V1 = eig[k]; e2, V2 = eig[kp]
    nz1 = np.abs(e1) > 1e-6; nz2 = np.abs(e2) > 1e-6
    W = np.where((np.outer(e1, e2) > 0) & nz1[:, None] & nz2[None, :], 1.0 / (np.abs(e1)[:, None] + np.abs(e2)[None, :] + 1e-300), 0.0)
    Dt = []
    for nm, M, nrm in CH:
        for rws in rows_t:
            Mbig = sp.kron(sp.identity(len(rws) // d), sp.csr_matrix(M / nrm)).tocsr()
            D = Bcsr[k][rws].conj().T @ (Mbig @ Bccsr[kp][rws]); D = D.toarray() if sp.issparse(D) else np.asarray(D)
            Dt.append(V1.conj().T @ D @ V2.conj())
    for i in range(2 * T):
        WDi = W * Dt[i]
        for j in range(i, 2 * T):
            v = 0.5 * np.real(np.sum(WDi * Dt[j].conj())); chi[i, j] += v
            if i != j: chi[j, i] += v
print('χ (2 × 19 типов, нормированные каналы) готова   %.0f с' % (time.time() - T0), flush=True)
c10, c15, cx = chi[:T, :T], chi[T:, T:], chi[:T, T:]
print('перекрёстный член 10 × 15: |χ₁₀,₁₅| / √(|χ₁₀||χ₁₅|) = %.3f (норма Фробениуса); след: χ₁₀ %.3f, χ₁₅ %.3f, χ₁₀,₁₅ %.3f' %
      (la.norm(cx) / np.sqrt(la.norm(c10) * la.norm(c15)), np.trace(c10), np.trace(c15), np.trace(cx)), flush=True)
np.savez(os.path.join(_D, '..', '..', 'work', 'gap2.npz'), chi=chi, cnt=cnt)
z = np.load(os.path.join(_D, '..', '..', 'work', 'bitshelf.npz')); yt = z['ytype']; o = np.argsort(yt)
def sorts(B):                                                                             # лептон — одно значение (×2), кварк — кратность ≥ 6
    sv = np.sort(la.svdvals(B))
    for v in sv:
        if (np.abs(sv - v) <= 1e-6 * max(sv.max(), 1e-300) + 1e-3 * v).sum() >= 6: q = v; break
    else: q = np.median(sv)
    far = sv[np.abs(sv - q) > 1e-3 * max(q, 1e-300)]; return (far.mean() if len(far) else q), q
def mode(r):                                                                              # режим на пороге: Δ_R(t) = g·G_R·(1/n_t)·Σ χ Δ, наибольшее собственное
    Gd = np.concatenate([np.ones(T), r * np.ones(T)]); n2 = np.concatenate([cnt, cnt])
    A = np.diag(Gd / n2) @ chi; ev, EV = la.eig(A); i = np.argmax(ev.real); v = EV[:, i].real; v = v / v[np.argmax(np.abs(v))]
    return ev[i].real, v[:T], v[T:]
def shelves(a10, a15):
    out = []
    for k in range(4):
        B = np.tensordot(a10 / CH[0][2], z['B10_%d' % k], 1) + np.tensordot(a15 / CH[1][2], z['B15_%d' % k], 1); l, q = sorts(B); out.append((l, q))
    return out
def report(tag, r):
    mu, a10, a15 = mode(r); sh = shelves(a10, a15)
    n10, n15 = np.sqrt((a10 ** 2 * cnt).sum()), np.sqrt((a15 ** 2 * cnt).sum()); x = n15 / n10 if n15 < 1e6 * n10 else np.inf
    R = [l / q for l, q in sh]; mq = [q for l, q in sh]
    print('%s (G15/G10 = %+.3f): собств. %.4f; доля части 15 по норме x = %.3g; лептон/кварк по полкам 0, 1, 2, точка = %s; масса кварка (отн. полке 0) %s' %
          (tag, r, mu, x, ' '.join('%.3f' % v for v in R), ' '.join('%.2e' % (v / mq[0]) for v in mq)), flush=True)
    return mu, x, R, a10, a15
mu_g, x_g, R_g, a10g, a15g = report('калибровочный обмен', -5 / 27)
print('   профиль части 10 по глубине: %s' % ' '.join('%+.2f' % v for v in a10g[o]))
print('   профиль части 15 по глубине: %s' % ' '.join('%+.2f' % v for v in a15g[o]))
mu_1, x_1, R_1, a10b, a15b = report('гравитация, вкусо-слепо', 1.0)
print('   профиль части 10 по глубине: %s' % ' '.join('%+.2f' % v for v in a10b[o]))
print('   профиль части 15 по глубине: %s' % ' '.join('%+.2f' % v for v in a15b[o]))
print('скан отношения G15/G10 (для понимания; само отношение — из ядра):')
tgt = np.log([1, 3, 1 / 3]); best = None
for r in np.concatenate([-np.logspace(-2, 1, 25)[::-1], np.logspace(-2, 1, 25)]):
    mu, a10, a15 = mode(r); sh = shelves(a10, a15); R = np.array([l / q for l, q in sh])
    err = np.abs(np.log(R[:3]) - tgt).max()
    if best is None or err < best[0]: best = (err, r, R)
    if abs(np.log10(abs(r)) * 4 - round(np.log10(abs(r)) * 4)) < 0.06: print('   G15/G10 = %+.3g: лептон/кварк %s' % (r, ' '.join('%.3f' % v for v in R)), flush=True)
print('лучшее по скану для Дж. — Я.: G15/G10 = %+.3g ⇒ %s; промах ×%.2f' % (best[1], ' '.join('%.3f' % v for v in best[2]), np.exp(best[0])))
print('щель двух частей: готово   %.0f с' % (time.time() - T0))
