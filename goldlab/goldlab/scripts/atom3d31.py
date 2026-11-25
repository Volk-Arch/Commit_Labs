"""Трек 3+1, показ: водород на решётке счёта — орбитали 1s, 2s, 2p в 3D (журнал `track31-doc` §26; машина `levels31`, `instruments31.atom_states`).
Ядро — событие на узле 0, поле — (−Δ)⁻¹ решётки счёта, кинетика — точный импульс решётки. Нижние 5 состояний; из тройки 2p выбирается 2p_z
(наибольшее ⟨z²⟩ в подпространстве — поворот внутри вырожденной тройки, не подгонка). Эталон уровней — Ридберг −Ry/n²; окно здесь мало для n = 2 (§12: нужно L ≥ 45a₀),
поэтому 2s, 2p сдвинуты на проценты — это показ формы, числа уровней — в `levels31`."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.lattice_qm import atom_states
if __name__ == '__main__':
    T0 = time.time(); Ng = int(os.environ.get('NG', '48')); A = float(os.environ.get('A0', '2')); kap = 0.5; m = 1 / (kap * A); Ry = m * kap * kap / 2
    w, U, H, pop, X, sh = atom_states(Ng, m, kap, 8); U = U[:, :5]; w = w[:5]          # с запасом: вырожденная тройка 2p не теряется
    E = w / Ry; print('водород на решётке счёта %d³, a₀/ā = %g (окно %.0f a₀): уровни E/Ry = %s (Ридберг −1, −0.25 ×4)   %.0f с' % (Ng, A, Ng / A, ' '.join('%.4f' % v for v in E), time.time() - T0), flush=True)
    s1 = U[:, 0].reshape(sh); rest = U[:, 1:5]; c = rest[0, :].copy(); c /= np.linalg.norm(c)                    # 2s — единственная комбинация, не нулевая в ядре (узел 0)
    s2 = (rest @ c).reshape(sh); Q = np.linalg.svd(np.eye(4) - np.outer(c, c))[0][:, :3]; P = rest @ Q                   # тройка 2p — дополнение
    Z2 = (X[..., 2] ** 2).ravel(); ev, V = np.linalg.eigh(P.T @ (Z2[:, None] * P)); pz = (P @ V[:, -1]).reshape(sh)        # 2p_z — наибольшее ⟨z²⟩ в тройке (поворот, не подгонка)
    nrm = lambda f: np.abs(f) ** 2 / (np.abs(f) ** 2).sum()
    r = np.sqrt((X ** 2).sum(-1)); rm = [float((nrm(f) * r).sum() / A) for f in (s1, s2, pz)]
    print('   ⟨r⟩/a₀: 1s %.3f (1.5), 2s %.3f (6), 2p %.3f (5) — окно %.0f a₀ мало для n = 2 (точные уровни — levels31)' % (*rm, Ng / A), flush=True)
    if os.environ.get('VOLSAVE'):
        np.savez_compressed(os.environ['VOLSAVE'], s1=np.fft.fftshift(nrm(s1)).astype(np.float32), s2=np.fft.fftshift(nrm(s2)).astype(np.float32),
                            pz=np.fft.fftshift(nrm(pz)).astype(np.float32), E=E, A=A, Ng=Ng)
