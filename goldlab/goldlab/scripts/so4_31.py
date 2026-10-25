"""К7и: поле, нечётное при повороте на 90° в своей плоскости (Q_j = y_{2j}·y_{2j+1}·Γ), — масса поколений во втором порядке и какое направление поля выбирает
энергия моря (журнал `track31-doc` §139). Точный счёт (полная диагонализация) на 4 осях: две плоскости, в нуль-точке двойки (ε = 0.01) — два вида, нумеруемые плоскостями (аналог тройки).
(1) первый порядок на двойке = 0 по симметрии; второй — H_eff = −P V R V P (R — точное обращение вне двойки); масса вида a: α·g_a² + β·g_b², связь видов γ·g_a g_b.
(2) массы из полного спектра при g = (g, 0) и (g, g): закон g² ⇒ √m линеен по полю.
(3) энергия моря E(θ) = −½Σ|λ| при g = ρ(cos θ, sin θ): какое направление выгоднее — ось (одно поколение тяжёлое, второе безмассово) или диагональ (равные массы)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.optimize as so
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
from k10b_31 import edges
T0 = time.time(); r = 1.7654; c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c); k = 4; eps = 0.01
I = np.indices((m,) * k).reshape(k, -1).T; Qq = (cp[I] ** 2).sum(1); ok = Qq < r * r; I = I[ok]; w = (r * r - Qq[ok]) ** 2; w = w / w.sum()
H0, G, d = dense_dirac(c, I, w, k, 1.0); n = len(I); Y = c[I]
P = Y[:, 0] ** 2 * Y[:, 1] ** 2 + Y[:, 2] ** 2 * Y[:, 3] ** 2; P = P - P.mean(); Vp = np.kron(np.diag(P), np.eye(d)) @ G
Qx = [np.kron(np.diag(Y[:, 2*j] * Y[:, 2*j+1]), np.eye(d)) @ G for j in range(2)]
f = lambda M: np.sort(np.abs(la.eigvalsh(H0 - M * G - eps * Vp)))[0]
Md = so.minimize_scalar(f, bounds=(9.562, 9.585), method='bounded', options={'xatol': 1e-7}).x
H = H0 - Md * G - eps * Vp; lam, U = la.eigh(H); o = np.argsort(np.abs(lam)); lam, U = lam[o], U[:, o]
print('(0) нуль двойки M = %.5f; |λ| у нуля: %s' % (Md, ' '.join('%.1e' % abs(x) for x in lam[:12])), flush=True)
nd = 8; Vd = U[:, :nd]
E = edges(c, I); hop = []
for j in range(2):
    A = np.zeros((n, n))
    for i, jj, a_, h in E:
        if a_ in (2*j, 2*j+1): A[i, jj] = A[jj, i] = 1
    hop.append(np.kron(A, np.eye(d)))
B = [Vd.conj().T @ hp @ Vd for hp in hop]; B = [(b + b.conj().T)/2 for b in B]; _, W = la.eigh(B[0] + 1.7 * B[1]); Z = Vd @ W
lab = np.array([int(np.argmin([np.real(W[:, q].conj() @ B[j] @ W[:, q]) for j in range(2)])) for q in range(nd)])
print('(0) мод на вид:', np.bincount(lab, minlength=2).tolist(), flush=True)
print('(1) первый порядок max|P Q_j P| = %.1e' % max(np.abs(Z.conj().T @ Qq_ @ Z).max() for Qq_ in Qx), flush=True)
Rinv = U[:, nd:] @ np.diag(1 / lam[nd:]) @ U[:, nd:].conj().T
T = [[-(Z.conj().T @ Qx[i] @ Rinv @ Qx[l] @ Z) for l in range(2)] for i in range(2)]
A0, A1 = lab == 0, lab == 1
al = la.eigvalsh(((T[0][0] + T[0][0].conj().T)/2)[np.ix_(A0, A0)]); be = la.eigvalsh(((T[1][1] + T[1][1].conj().T)/2)[np.ix_(A0, A0)])
ga = la.svdvals((T[0][1] + T[1][0])[np.ix_(A0, A1)])
print('(1) вид 0: α (поле своей плоскости) — собств. числа %s; β (чужой) — %s; γ (связь видов) — сингулярные %s' % (' '.join('%+.4f' % x for x in al), ' '.join('%+.4f' % x for x in be), ' '.join('%.4f' % x for x in ga)), flush=True)
def masses(g):
    e = np.sort(np.abs(la.eigvalsh(H - g[0] * Qx[0] - g[1] * Qx[1])))
    return e
for g in (0.002, 0.004, 0.008):
    ea = masses((g, 0)); eb = masses((g, g))
    print('(2) g = %.3f: поле (g, 0): 8 низших |λ| %s; поле (g, g): %s' % (g, ' '.join('%.2e' % x for x in ea[:8]), ' '.join('%.2e' % x for x in eb[:8])), flush=True)
sc = [masses((g, 0))[4:8].mean() for g in (0.002, 0.004)]; print('(2) рост массы тяжёлого вида при удвоении поля: ×%.2f (g² ⇒ ×4)' % (sc[1] / sc[0]), flush=True)
E0 = -0.5 * np.abs(lam).sum(); res = {}
for rho in (0.004, 0.008, 0.016):
    th = np.linspace(0, np.pi / 2, 13); Es = []
    for t in th:
        Es.append(-0.5 * np.abs(la.eigvalsh(H - rho * np.cos(t) * Qx[0] - rho * np.sin(t) * Qx[1])).sum() - E0)
    Es = np.array(Es); res[rho] = Es
    print('(3) ρ = %.3f: ΔE(θ) от 0° до 90° (шаг 7.5°): %s; минимум при θ = %.1f°; разница ось − диагональ %.2e' % (rho, ' '.join('%.3e' % x for x in Es), np.degrees(th[np.argmin(Es)]), Es[0] - Es[6]), flush=True)
r1 = res[0.016]; print('К7и-итог. масса вида ∝ g^%.2f; ΔE(ось) − ΔE(диагональ) при ρ = 0.016: %.2e (%s)   %.0f с' % (np.log2(sc[1] / sc[0]), r1[0] - r1[6], 'выгоднее ось' if r1[0] < r1[6] else 'выгоднее диагональ', time.time() - T0))
