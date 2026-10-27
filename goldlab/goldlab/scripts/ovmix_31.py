"""К7н: смешивание нейтрино из формы куба (журнал `track31-doc` §160). Берёт матрицу масс первого порядка на нулях перекрытия (`ov6y_31`, ρ = 0.2, M = 11.7 — фон «2 + 1»;
файлы work/ov6y_r0.2_M11.7.*). Хиггс-наклон даёт массу одной комбинации поколений (юкава ранга 1 через лишнюю семью, §153); её состав по плоскостям — третий столбец матрицы
смешивания нейтрино, если дираковская масса нейтрино — от того же Хиггса, а заряженные лептоны диагональны по плоскостям (S₂ у них сломана: μ ≠ τ). Печать: угол пары (θ₂₃)
и доля одиночной плоскости (sin θ₁₃) для Хиггса поровну по плоскостям, по другим осям и случайного направления."""
import os, sys, json, numpy as np, scipy.linalg as la
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work'); tag = os.environ.get('TAG', 'r0.2_M11.7')
if not os.path.exists(os.path.join(W, 'ov6y_%s.npy' % tag)):
    import subprocess; subprocess.run([sys.executable, '-W', 'ignore', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ov6y_31.py')], env=dict(os.environ, RHO='0.2', MO='11.7'), check=True, capture_output=True)
Mc = np.load(os.path.join(W, 'ov6y_%s.npy' % tag)); J = json.load(open(os.path.join(W, 'ov6y_%s.json' % tag))); lab = np.array(J['lab']); chi = np.array(J['chi'])
L = np.where(chi > 0)[0]; R = np.where(chi < 0)[0]; rng = np.random.default_rng(3)
dirs = [('Хиггс поровну по плоскостям (оси 0,2,4)', [1, 0, 1, 0, 1, 0]), ('поровну, оси 1,3,5', [0, 1, 0, 1, 0, 1]), ('только плоскость 0', [1, 0, 0, 0, 0, 0])] + \
       [('случайное направление %d' % i, list(rng.normal(size=6))) for i in range(3)]
for nm, n in dirs:
    n = np.array(n, float); n /= np.linalg.norm(n); M = np.tensordot(n, Mc, 1)[np.ix_(L, R)]; u, s, vh = la.svd(M); k = s > 1e-9
    w = [(np.abs(u[:, k][lab[L] == j]) ** 2).sum() for j in (0, 1, 2)]
    th23 = np.degrees(np.arctan(np.sqrt(w[1] / w[0]))) if w[0] > 0 else 90.0; s13 = np.sqrt(w[2] / sum(w))
    print('%-40s: масс %d; доли плоскостей в массивной комбинации %.4f / %.4f / %.1e ⇒ угол пары (θ₂₃) %.3f°, sin θ₁₃ = %.1e' % (nm, k.sum(), w[0] / sum(w), w[1] / sum(w), w[2] / sum(w), th23, s13), flush=True)
print('К7н-итог. готово')
