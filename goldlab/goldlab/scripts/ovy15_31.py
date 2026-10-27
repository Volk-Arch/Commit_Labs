"""Ступень 3д-3 (журнал `track31-doc` §177): канал 15 (B − L) дираковской юкавы — множитель «3» Джорджи — Ярлског на кубе.
Бесцветный канал §172 (4 ⊗ 4̄ ∋ 1) даёт кварк = лептон. Канал 15 (тот же бидублет из 126/(15,2,2), §119) несёт генератор B − L: в 4 SU(4) он ∝ diag(1/3, 1/3, 1/3, −1) — лептон в −3 раза к кварку.
На тонком спиноре B − L ∝ S₀ + S₁ + S₂ (S_j = (i/2)Γ_{2j}Γ_{2j+1}). Счёт: Y15_ab[φ] = Σ_ℓ φ(ℓ) z_aᵀ U† (S₀+S₁+S₂) z_b, φ = 1 и профиль стены f₁ (§174); по каждому поколению — элементы на парах C
(лептон / три кварка, разметка §172). Если цвет на нулях точен — отношение лептон/кварк = −3; отклонение — мера «одетости» цвета на решётке (флаг §172)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Gm = [np.array(g, complex) for g in G]
ns_ = la.null_space(np.vstack([np.kron(Gm[a].conj().T, np.eye(d)) - np.kron(np.eye(d), Gm[a]) for a in range(6)]))
U = ns_[:, 0].reshape(d, d, order='F'); U = U / np.sqrt(np.abs(U @ U.conj().T)[0, 0])
BL = sum(0.5j * Gm[2*j] @ Gm[2*j+1] for j in range(3))
rho, Mo = 0.2, 11.466; eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
orb_of = np.empty(n, int)
for o, orb in enumerate(orbits): orb_of[np.array(orb)] = o
osz = np.array([len(o) for o in orbits]); Dh = 1 / np.sqrt(osz)
Pi = np.load(os.path.join(_D, '..', '..', 'work', 'ovhpi_r0.2_M11.466.npz'))['Pi']; lam, V = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o_ = np.argsort(-lam)
f1 = (Dh * V[:, o_[0]])[orb_of]; f1 *= math.sqrt(n) / np.linalg.norm(f1); f2 = (Dh * V[:, o_[1]])[orb_of]; f2 *= math.sqrt(n) / np.linalg.norm(f2)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
def lepton(kk, j): return len(set((kk[p] - (4 if p == j else 0)) % 8 for p in range(3))) == 1
L = []; R = []
for kk, (h0, gg, _) in blk.items():
    Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
    e, Uq = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((Uq * np.sign(e)) @ Uq.conj().T)); z = Wh[sv < 1e-9].conj().T
    if z.shape[1] == 0: continue
    c7, Rr = la.eigh(z.conj().T @ gg @ z); z = z @ Rr; Vv = (Bs[kk] @ z).reshape(n, d, -1)
    for i in range(z.shape[1]): (L if c7[i] > 0 else R).append(dict(kk=kk, j=spec_j(kk), lep=lepton(kk, spec_j(kk)), v=Vv[:, :, i]))
Cv = lambda Vx: np.einsum('xy,ly->lx', U, Vx.conj())
# партнёр по C: правый нуль b с наибольшим ⟨z_b|C z_a⟩ для левого a
part = [int(np.argmax([abs(np.sum(b['v'].conj() * Cv(a['v']))) for b in R])) for a in L]
for nm, ph in (('φ = 1', np.ones(n)), ('стена f₁ (нечётная)', f1), ('стена f₂ (чётная)', f2)):
    out = []
    for g in range(3):
        vals = {}
        for ia, a in enumerate(L):
            if a['j'] != g: continue
            b = R[part[ia]]
            y1 = np.sum(ph[:, None] * Cv(a['v']).conj() * b['v'])
            y15 = np.sum(ph[:, None] * Cv(a['v']).conj() * np.einsum('xy,ly->lx', BL, b['v']))
            vals.setdefault('лептон' if a['lep'] else 'кварк', []).append((y1, y15))
        q = np.mean([v[1] / v[0] for v in vals.get('кварк', [])]) if all(abs(v[0]) > 1e-12 for v in vals.get('кварк', [])) else float('nan')
        l = vals['лептон'][0][1] / vals['лептон'][0][0] if abs(vals['лептон'][0][0]) > 1e-12 else float('nan')
        qs = ' '.join('%+.3f' % (v[1] / v[0]).real for v in vals['кварк']) if all(abs(v[0]) > 1e-12 for v in vals['кварк']) else '—'
        out.append('пок.%d: Y15/Y1 — кварки %s, лептон %+.3f; лептон/кварк %s' % (g, qs, np.real(l), '%+.2f' % np.real(l / q) if np.isfinite(q) and abs(q) > 1e-9 else '—'))
    print('%-20s %s' % (nm, ' | '.join(out)), flush=True)
print('3д-3: готово   %.0f с' % (time.time() - T0))
