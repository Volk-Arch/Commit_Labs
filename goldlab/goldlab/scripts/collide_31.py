"""§334: столкновение двух массивных частиц на кристалле (прогулка уголками 1+1, `qwalk_31`, §260). Частица — цепочка по свету, поворачивает с углом θ только на глубоких событиях
({jτ} < p ⇒ масса m = θ·p). Две различимые частицы, контактное взаимодействие: фаза e^{iγ}, когда обе на одном событии. Пакеты навстречу: импульсы +k₀ и −k₀.
Проверки: (1) полный импульс K = k_A + k_B сохраняется? (кристалл не однороден — закон сохранения импульса не точный); (2) упругая кинематика 1+1 для равных масс: после столкновения импульсы —
снова {+k₀, −k₀} (прошли или отразились), никаких других; (3) сравнение: повороты везде (однородная масса), на глубоких событиях (кристалл), в случайных местах той же плотности.
Энергия (квазиэнергия) сохраняется точно — прогулка не зависит от времени."""
import numpy as np, scipy.sparse as sp, time
TAU = (1 + 5 ** .5) / 2; T0 = time.time()
def walk_op(theta):
    L = len(theta); c, s = np.cos(theta), np.sin(theta); rows, cols, vals = [], [], []
    for j in range(L):
        jp, jm = (j + 1) % L, (j - 1) % L
        rows += [jp, jp, L + jm, L + jm]; cols += [j, L + j, j, L + j]; vals += [c[j], -1j * s[j], -1j * s[j], c[j]]
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * L, 2 * L))
def packet(L, x0, k0, m_eff, sig):
    x = np.arange(L); c, s = np.cos(m_eff), np.sin(m_eff)
    Uk = np.diag([np.exp(-1j * k0), np.exp(1j * k0)]) @ np.array([[c, -1j * s], [-1j * s, c]]); w, v = np.linalg.eig(Uk); E = -np.angle(w)
    spin = v[:, np.argmin(np.abs(E - np.arccos(np.clip(c * np.cos(k0), -1, 1))))]
    env = np.exp(-(x - x0) ** 2 / (2 * sig ** 2)) * np.exp(1j * k0 * x); psi = np.concatenate([env * spin[0], env * spin[1]]); return psi / np.linalg.norm(psi)
def kdist(psi2, L):
    a = psi2.reshape(2, L, 2, L); f = np.fft.fft(np.fft.fft(a, axis=1), axis=3); return (np.abs(f) ** 2).sum(axis=(0, 2))   # P(k_A, k_B)
import os
L = int(os.environ.get('L', '1200')); j = np.arange(L); p = 0.3; th = float(os.environ.get('TH', '0.17')); m = th * p; k0 = float(os.environ.get('K0', '0.1')); sig = L / 15; gamma = float(os.environ.get('GAMMA', str(np.pi / 2))); rng = np.random.default_rng(3)
# физический режим: масса и импульс много меньше обратного шага (комптоновская длина 1/m ≈ 20 шагов, длина волны 2π/k₀ ≈ 60 шагов)
deep = ((j * TAU) % 1.0) < p; rnd = np.zeros(L, bool); rnd[rng.choice(L, int(deep.sum()), replace=False)] = True
cases = {'однородно (θ·p везде)': np.full(L, m), 'кристалл (θ на глубоких)': th * deep, 'случайно (θ, та же доля)': th * rnd}
ks = 2 * np.pi * np.fft.fftfreq(L); KA, KB = np.meshgrid(ks, ks, indexing='ij'); contact = np.zeros((2 * L, 2 * L), bool)
for ca in range(2):
    for cb in range(2): contact[ca * L + j, cb * L + j] = True
print('масса m = θ·p = %.3f, импульсы ±%.2f, контакт e^{iπ/2}; L = %d; окно импульса ±%.3f' % (m, k0, L, 4 / sig))
for nm, theta in [(k_, v_) for k_, v_ in cases.items() if os.environ.get('CASE', '') in k_]:
    U = walk_op(theta); A = packet(L, L // 4, k0, m, sig); B = packet(L, 3 * L // 4, -k0, m, sig); psi = np.outer(A, B)
    P0 = kdist(psi, L); v = k0 / np.sqrt(k0 ** 2 + m ** 2); steps = int(0.5 * L / v)
    for t in range(steps):
        psi = U @ psi @ U.T if False else (U @ (U @ psi.T).T)     # ψ_AB → U_A ψ U_Bᵀ
        psi[contact] *= np.exp(1j * gamma)
    P1 = kdist(psi, L); P1 /= P1.sum(); P0 /= P0.sum()
    Kw = lambda P: np.sqrt((P * (np.angle(np.exp(1j * (KA + KB)))) ** 2).sum())
    dk = 4 / sig
    pair = lambda P, a: P[(np.abs(np.angle(np.exp(1j * (KA - a)))) < dk) & (np.abs(np.angle(np.exp(1j * (KB + a)))) < dk)].sum() + P[(np.abs(np.angle(np.exp(1j * (KA + a)))) < dk) & (np.abs(np.angle(np.exp(1j * (KB - a)))) < dk)].sum()
    near = lambda P: pair(P, k0); dbl = lambda P: pair(P, np.pi - k0)
    refl = P1[(np.angle(np.exp(1j * KA)) < 0)].sum()
    print('%-26s разброс полного импульса K: до %.4f, после %.4f | упруго {±k₀}: %.3f, удвоитель {±(π − k₀)}: %.3f, прочее %.3f | A отразилась: %.2f   %.0f с' % (nm, Kw(P0), Kw(P1), near(P1), dbl(P1), 1 - near(P1) - dbl(P1), refl, time.time() - T0), flush=True)
print('столкновение: готово')
