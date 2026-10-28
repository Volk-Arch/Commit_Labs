"""Масса = как часто цепочка поворачивает (журнал `track31-doc` §260; мысль пользователя: «безмассовая летит со светом, чем больше масса, тем меньше скорость»).
Самая простая машина — «шахматная доска» Фейнмана как дискретная квантовая прогулка в 1+1: на каждом шаге правый и левый бегуны по свету; в событии j цепочка может повернуть
с амплитудой sin θ_j (монета [[cos θ, −i sin θ], [−i sin θ, cos θ]]), затем сдвиг R → j+1, L → j−1. При θ = 0 — свет (E = ±k); при постоянном θ: cos E = cos θ · cos k ⇒ масса = θ.
Здесь повороты разрешены только на подмножестве событий плотности p: (а) «глубокие» — {jτ} < p (окно тени, гипероднородно; вложенные окна p_k = p₀τ^{−k}); (б) случайные той же плотности.
Масса — щель квазиэнергий у нуля (кольцо L); скорость — групповая, из движения волнового пакета с импульсом k₀. Проверки: m ≈ θ·p (линейно по частоте поворотов);
вложенные окна дают лестницу ×τ; структура против случайности (как dirac-doc §50); тяжелее ⇒ медленнее: v_g = cos θ_eff sin k / sin E."""
import os, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, time
TAU = (1 + 5 ** 0.5) / 2; T0 = time.time()
def walk_op(theta):
    L = len(theta); c, s = np.cos(theta), np.sin(theta)
    # состояние: [R_0..R_{L-1}, L_0..L_{L-1}]; монета на месте, затем сдвиг
    rows, cols, vals = [], [], []
    for j in range(L):
        jp, jm = (j + 1) % L, (j - 1) % L
        rows += [jp, jp, L + jm, L + jm]; cols += [j, L + j, j, L + j]; vals += [c[j], -1j * s[j], -1j * s[j], c[j]]
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * L, 2 * L))
def gap(theta):                                                                           # U нормален ⇒ (U − U†)/2i эрмитов с собств. sin E; наименьшее |E| у нуля
    E = np.angle(np.linalg.eigvals(walk_op(theta).toarray())); return float(np.abs(E).min())   # ветвь у E = π (удвоитель прогулки) — далеко от нуля
def vgroup(theta, k0, m_eff, sig=60.0, T=None):
    """пакет положительной энергии: огибающая × спинор однородной прогулки с θ = m_eff при импульсе k₀; скорость — наклон ⟨x⟩(t)."""
    L = len(theta); x = np.arange(L); x0 = L // 4; T = T or L // 3
    c, s = np.cos(m_eff), np.sin(m_eff); Uk = np.diag([np.exp(-1j * k0), np.exp(1j * k0)]) @ np.array([[c, -1j * s], [-1j * s, c]])
    w, v = np.linalg.eig(Uk); E = -np.angle(w); spin = v[:, np.argmin(np.abs(E - np.arccos(np.clip(c * np.cos(k0), -1, 1))))]
    env = np.exp(-(x - x0) ** 2 / (2 * sig ** 2)) * np.exp(1j * k0 * x); psi = np.concatenate([env * spin[0], env * spin[1]]); psi /= np.linalg.norm(psi)
    U = walk_op(theta); xs = []
    for t in range(T):
        psi = U @ psi
        if t % 10 == 0: pr = np.abs(psi[:L]) ** 2 + np.abs(psi[L:]) ** 2; xs.append((t, (pr * x).sum()))
    t_, xm = np.array(xs).T; return np.polyfit(t_[len(t_) // 3:], xm[len(t_) // 3:], 1)[0]
L = 1000; j = np.arange(L); frac = (j * TAU) % 1.0; rng = np.random.default_rng(1)
th = 0.3
print('кольцо L = %d, угол поворота θ = %.2f; масса = щель квазиэнергий у нуля' % (L, th))
print('постоянный поворот везде: щель %.4f (теория θ = %.4f)' % (gap(np.full(L, th)), th), flush=True)
print('плотность p | глубокие {jτ} < p: щель, щель/(θp) | случайные: щель, щель/(θp)')
for p in (0.5, 0.3, 0.2, 0.1, 0.05):
    t_deep = np.where(frac < p, th, 0.0); t_rand = np.where(rng.random(L) < p, th, 0.0)
    gd, gr = gap(t_deep), gap(t_rand)
    print('   %.2f | %.4f  %.3f | %.4f  %.3f   %.0f с' % (p, gd, gd / (th * p), gr, gr / (th * p), time.time() - T0), flush=True)
print('вложенные окна p_k = 0.5·τ^{−k}: щели и отношения соседних (ожидание τ = 1.618 при линейности):')
gs = []
for k in range(5):
    p = 0.5 * TAU ** (-k); gs.append(gap(np.where(frac < p, th, 0.0)))
print('   ' + ' '.join('%.4f' % g for g in gs) + ';  отношения ' + ' '.join('%.3f' % (gs[i] / gs[i + 1]) for i in range(4)), flush=True)
print('тяжелее ⇒ медленнее: закон дисперсии по спектральной функции (пики E(k) по плоским волнам), подгонка E² = m² + v²k²:')
for p in (0.5, 0.2):
    tt = np.where(frac < p, th, 0.0); w, V = np.linalg.eig(walk_op(tt).toarray()); E = -np.angle(w); out = []
    for n_ in (1, 2, 3, 5, 8, 12, 16, 24):
        k = 2 * np.pi * n_ / L; ph = np.exp(-1j * k * j); A = np.abs(ph @ V[:L]) ** 2 + np.abs(ph @ V[L:]) ** 2; q = np.argmax(np.where(E > 0, A, 0)); out.append((k, E[q]))
    ks, Es = np.array(out).T; c2 = np.polyfit(ks ** 2, Es ** 2, 1); v = np.sqrt(c2[0]); m = np.sqrt(max(c2[1], 0))
    print('   p = %.1f: m = %.4f (θp = %.4f), v = %.3f; групповая скорость v²k/E при k = %.3f: %.3f' % (p, m, th * p, v, ks[4], v * v * ks[4] / Es[4]), flush=True)
print('прогулка уголками: готово   %.0f с' % (time.time() - T0))
