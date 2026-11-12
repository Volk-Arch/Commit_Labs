"""Трек 3+1, показ: рассеяние пакета на решётке счёта во времени (журнал `track31-doc` §26; машина `scat31`, `instruments31.scatter_packet`).
Пакет (импульс k₀ вдоль z) пролетает мимо центра Юкавы того же оператора; кадры |ψ|² и в конце — рассеянная часть ψ − ψ_своб (сферическая волна).
Окно здесь меньше, чем в `scat31` (там 160³–192³ и сечение 0.982 от непрерывного) — показ; сечение печатается для сверки."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.lattice_qm import scatter_packet, scatter_ref
if __name__ == '__main__':
    T0 = time.time(); Ng = int(os.environ.get('NG', '72')); m, g, mu, k0 = 1.0, 0.4, 0.5, 1.0; sp, sl, z0 = 7.0, 5.0, -20.0
    r = scatter_packet(Ng, m, g, mu, k0, sl, sp, z0, 0.1, nframes=int(os.environ.get('NF', '10')))
    st, _ = scatter_ref(m, g, mu, k0, sl, r['edges'], r['dOm'])
    print('рассеяние на решётке счёта %d³ (показ): норма %.8f, полное сечение %.3f против непрерывного %.3f (%.3f; большое окно scat31 — 0.982)   %.0f с'
          % (Ng, r['norm'], r['sigma'], st, r['sigma'] / st, time.time() - T0), flush=True)
    if os.environ.get('VOLSAVE'):
        F = r['frames']; np.savez_compressed(os.environ['VOLSAVE'], frames=np.array([np.fft.fftshift(f) for _, f in F], dtype=np.float32), times=np.array([t for t, _ in F]), Ng=Ng)
