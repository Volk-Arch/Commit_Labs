"""МАТЕРИЯ ВЛОЖЕНИЯ ПРИ ШЕСТИ НАПРАВЛЕНИЯХ ТЕНИ (журнал track31-doc §585; к `slice-doc` §6–§7). Статический сферический срез в R^{1,3+N}: T = t, x⃗ = r·n̂, плоскости поворота
(A_j(r)cos ω_j t, A_j(r)sin ω_j t), прямые направления B_k(r). Материя вложения τ = diag(ε, p_r, p_t, p_t) свободна, только если нормальные части X_tt, X_rr, X_θθ лежат в плоскости
(ранг 2); ранг 3 ⇒ τ = 0 (Эйнштейн). Печатаем сингулярные числа (третье = 0 ⇔ τ есть). Запуск: python slicerank_31.py."""
import numpy as np

def svals(planes, Bs, r=7.0, th=np.pi / 2, ph=0.3, t=0.4):
    D = 4 + 2 * len(planes) + len(Bs); eta = np.diag([1] + [-1] * (D - 1))
    n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]); e_th = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)]); e_ph = np.array([-np.sin(ph), np.cos(ph), 0])
    Xt, Xr, Xth, Xph, Xtt, Xrr, Xthth = (np.zeros(D) for _ in range(7))
    Xt[0] = 1; Xr[1:4] = n; Xth[1:4] = r * e_th; Xph[1:4] = r * np.sin(th) * e_ph; Xthth[1:4] = -r * n; i = 4
    for A, A1, A2, w in planes:
        c, s = np.cos(w * t), np.sin(w * t); Xt[i:i + 2] = A * w * np.array([-s, c]); Xtt[i:i + 2] = -A * w * w * np.array([c, s])
        Xr[i:i + 2] = A1 * np.array([c, s]); Xrr[i:i + 2] = A2 * np.array([c, s]); i += 2
    for B1, B2 in Bs: Xr[i] = B1; Xrr[i] = B2; i += 1
    E = np.array([Xt, Xr, Xth, Xph]); gi = np.linalg.inv(E @ eta @ E.T); P = lambda v: v - (gi @ (E @ eta @ v)) @ E
    s = np.linalg.svd(np.array([P(Xtt), P(Xrr), P(Xthth)]), compute_uv=False); return s / s[0]

def cases(seed=1):
    rng = np.random.default_rng(seed); R = lambda: rng.uniform(0.2, 1.5); pl = (1, 0.3, 0.1, 0.8); b1, b2 = R(), R()
    return {'винт: поворот + B (§6)': svals([pl], [(R(), R())]),
            'поворот + прямая кривая в 2 направлениях': svals([pl], [(b1, b2), (2 * b1, 2 * b2)]),
            'поворот + изогнутая кривая (§6, четвёртое направление)': svals([pl], [(R(), R()), (R(), R())]),
            'поворот + 6 тонких направлений, общий изгиб': svals([pl], [(R(), R()) for _ in range(6)]),
            'поворот + 6 тонких, кривая прямая': svals([pl], [(k * 0.7, k * 0.2) for k in rng.uniform(0.2, 1, 6)]),
            'два поворота разной частоты + B': svals([pl, (0.6, 0.2, 0.05, 1.3)], [(0.5, 0.1)]),
            'два поворота одной частоты, A₂ ∝ A₁ + B': svals([pl, (0.6, 0.18, 0.06, 0.8)], [(0.5, 0.1)])}

if __name__ == '__main__':
    for k, s in cases().items(): print(f'{k}: третье сингулярное число {s[2]:.2e} ⇒ ' + ('τ есть (одна функция)' if s[2] < 1e-9 else 'τ = 0 (Эйнштейн)'))
