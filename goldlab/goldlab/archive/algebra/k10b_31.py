"""К1 (полный спектр) и К2: дираков оператор на тонких направлениях (журнал `track31-doc` §115).
К1: K φ = m² W φ на всех метках (плотно) ⇒ сколько тонких мод легче обрезки 4D, и запутанность с полной башней.
К2: D = Σ_a Γ_a ⊗ ∇_a — Γ_a — матрицы Клиффорда тонкой тени (6D евклидовы, 8×8; они же действуют на биты: 4 ⊕ 4̄ по Γ₇ — это кварт SU(4) и сопряжённый), ∇_a — разность к ближайшей
существующей метке вдоль оси (мировое h), эрмитизация мерой W. Наивный оператор (Γ₇ антикоммутирует ⇒ киральность считается точно) и с членом Вильсона r = 1 (лечит удвоители, ломает Γ₇).
Критерий (как просила другая ИИ, переформулирован): нулевые моды есть? их киральности n₊, n₋ ⇒ складываются ли они в 4 ⊕ 4̄ (= одно поколение вместе с условием 16 из 32), не стирает ли
кинетика киральную половину."""
import os, sys, math, time, numpy as np
import scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set, thin_laplacian, s_mass
from g3_31 import stats
from worldgen31 import gammas

def edges(c, I):
    m = len(c); key = {tuple(v): i for i, v in enumerate(I)}; E = []
    for i, v in enumerate(I):
        for ax in range(I.shape[1]):
            for step in range(1, m):
                if v[ax] + step >= m: break
                u = v.copy(); u[ax] += step; j = key.get(tuple(u))
                if j is not None: E.append((i, j, ax, c[v[ax] + step] - c[v[ax]])); break
    return E

def dirac(c, I, w, wilson=0.0):
    G, _ = gammas(6); G = [np.array(g, complex) for g in G]; n = len(I); d = G[0].shape[0]
    g7 = np.eye(d, dtype=complex)
    for g in G: g7 = g7 @ g
    g7 = g7 * (1j ** 3); g7 = g7 / np.sqrt(np.abs((g7 @ g7)[0, 0]))                       # Γ₇ (нормировка ±1)
    E = edges(c, I); sq = np.sqrt(w); R, C, V = [], [], []
    bi, bj = np.meshgrid(np.arange(d), np.arange(d), indexing='ij'); bi, bj = bi.ravel(), bj.ravel()
    def put(a_, b_, blk):
        R.append(a_ * d + bi); C.append(b_ * d + bj); V.append(blk.ravel())
    for i, j, ax, h in E:
        kap = 0.5 * (w[i] + w[j]) / h / (sq[i] * sq[j]); blk = 1j * kap * G[ax] * 0.5
        put(i, j, blk); put(j, i, -blk)
        if wilson:
            kap2 = wilson * 0.5 * (w[i] + w[j]) / h ** 2
            put(i, i, kap2 / w[i] * g7); put(j, j, kap2 / w[j] * g7); put(i, j, -kap2 / (sq[i] * sq[j]) * g7); put(j, i, -kap2 / (sq[i] * sq[j]) * g7)
    Hb = sp.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n * d, n * d))
    H = Hb.tocsr(); H = 0.5 * (H + H.conj().T)
    return H, sp.kron(sp.identity(n, format="csr"), sp.csr_matrix(g7), format="csr"), d

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '0.24')); r, c, cp, I, w = thin_set(rho); e = stats(rho)
    K, W = thin_laplacian(c, I, w); Wd = W.diagonal(); Kn = (K.toarray() / np.sqrt(Wd)[:, None]) / np.sqrt(Wd)[None, :]
    ev = np.clip(la.eigvalsh(Kn), 0, None); m = np.sqrt(ev); cut = math.pi / e['a']
    Mg = np.linspace(0, 12, 49); sg = s_mass(Mg); fr = np.interp(m * e['a'], Mg, sg / sg[0], right=0.0)
    print('К1-полн. %d тонких мод: нулевых %d; легче π/a = %.2f — %d; масса верхней %.1f; Σ s(m a)/s(0) = %.0f ⇒ запутанность с полной башней a/ℓ_P = %.0f (Калуца — Клейн %.1f, нулевые моды 4.9)   %.0f с'
          % (len(m), int((m < 1e-4).sum()), cut, int((m < cut).sum()), m[-1], fr.sum(), 4.9 * math.sqrt(fr.sum()), e['a'] / 0.0402, time.time() - T0), flush=True)
    for wil in (0.0, 1.0):
        H, G7, d = dirac(c, I, w, wil); kk = 64
        vals, vecs = sla.eigsh(H, k=kk, sigma=1e-6, which='LM')
        o = np.argsort(np.abs(vals)); vals, vecs = vals[o], vecs[:, o]
        ch = np.real(np.array([np.vdot(vecs[:, k], G7 @ vecs[:, k]) for k in range(kk)]))
        z = np.abs(vals) < 1e-6 * max(1, np.abs(vals).max()); nz = int(z.sum())
        if nz:
            Vz = vecs[:, z]; cz = np.linalg.eigvalsh(Vz.conj().T @ (G7 @ Vz)); ch[np.nonzero(z)[0]] = np.sort(cz)
        print('К2. %s: размер %d; |собств. значения| у нуля: %s; нулевых мод %d (киральность Γ₇: n₊ = %d, n₋ = %d); у ближайших ненулевых ⟨Γ₇⟩ = %s   %.0f с'
              % ('наивный' if not wil else 'с членом Вильсона r = 1', H.shape[0], ' '.join('%.2e' % abs(v) for v in vals[:12]), nz, int(((ch > 0.5) & z).sum()), int(((ch < -0.5) & z).sum()),
                 ' '.join('%+.2f' % x for x in ch[nz:nz + 8]), time.time() - T0), flush=True)
