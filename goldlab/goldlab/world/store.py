"""МИР ОДНИМ ФАЙЛОМ (журнал track31-doc §514). Мир один — кристалл ядра (world/core.py) с центром окна в нуле; он считается один раз и лежит в work/world/,
а все опыты, приборы и вставленные частицы берут его отсюда. Куски разного размера — вложенные куски того же мира (то же окно, тот же сдвиг), а не разные миры.
  мир11 — пространственный срез 1+1 (цепочка): места x, тени x′, радиус окна r, глубина (сколько шагов ×τ тень переживает в окне).
  мир31 — ромб 3+1: события X и их тени S, глубина, счёты прошлого и будущего P, F, время и радиус из счёта t̂, r̂, размерность d;
          срез (world/slice.py): антицепь A, оператор «общее будущее» Q, моды V и k(λ), полоса разрешения, расстояния на срезе из порядка σ̂.
Порядок между двумя событиями — одно сравнение координат (core.precedes), его не храним.
Запуск: python -m goldlab.world.store — построить оба файла (мир31 ~5–10 мин один раз)."""
import os, time
import numpy as np
from goldlab.world import core, iterate
from goldlab.world.core import TAU

ROOT = os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work'))
DIR = os.path.join(ROOT, 'world')
W11 = dict(L=2400.0, rho=1.0)                         # мир11: 2400 событий цепочки (сцены берут первые L)
W31 = dict(rho=1.0, h=12.0, R=9.0, T=3.0)             # мир31: ромб полувысоты 12, срез радиуса 9, слой 3 (как atom31s, mol31s)

def depth(S2, r, kmax=12):
    """глубина события: сколько шагов ×τ его тень переживает в окне — единая backward-ветка world.iterate.depth_backward."""
    return iterate.depth_backward(S2, r, kmax)

def _path(name): os.makedirs(DIR, exist_ok=True); return os.path.join(DIR, name + '.npz')
_MEM = {}

def build11(L=W11['L'], rho=W11['rho']):
    from goldlab.world.mir import chain
    x, s, r = chain(L, rho)                                       # единый построитель цепочки 1+1 (mir.chain); прежняя локальная копия удалена
    out = dict(x=x, s=s, r=np.array(r), depth=depth(s * s, r), L=np.array(L), rho=np.array(rho)); np.savez(_path('мир11'), **out); return out

def build31(rho=W31['rho'], h=W31['h'], R=W31['R'], T=W31['T'], name='мир31'):
    from goldlab.world.slice import slice_build
    T0 = time.time(); r = core.r_for_density(rho, 4); X, S = core.crystal([(-h, h)] * 4, r, shadow=True)
    keep = np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= h; X, S = X[keep], S[keep]; o = np.argsort(X[:, 0], kind='stable'); X, S = X[o], S[o]
    B = slice_build(rho, h, R, T, X=X, full=True)
    out = {k: np.asarray(v) for k, v in B.items()}; out.update(S=S, depth=depth((S * S).sum(1), r), r=np.array(r), rho=np.array(rho), h=np.array(h), R=np.array(R), T=np.array(T))
    np.savez(_path(name), **out); print('%s: %d событий, срез %d, %.0f с' % (name, len(X), int(B['nA']), time.time() - T0), flush=True); return out

def bent_name(M, Rs, omega=0.25, seed=0): return 'мир31_масса%g_R%g_w%g_s%d_ромб_счёт' % (M, Rs, omega, seed)          # _ромб: ромб порядка мира (§536); _счёт: форма среза из счёта тела (§541)

def build_bent31(M, Rs, omega=0.25, seed=0, rho=W31['rho'], h=W31['h'], R=W31['R'], T=W31['T']):
    """мир31 с вставленной массой M (шар радиуса Rs в центре): срез изогнут так, как задаёт тело (law.slice_shape — темп из счёта тела, сферы — по массе внутри, §541; G — мира),
    события — то же правило окна на изогнутом срезе (world.bent.world_on_cut), порядок — «разность в конусе» в объемлющем R^{1,7}. M = 0 — тот же кусок без массы
    (тот же поворот и сдвиг решётки, seed): разность миров — только масса. Срез и моды — тем же прибором, что у мира31."""
    from goldlab.world.slice import slice_build
    from goldlab.world.bent import world_on_cut
    from goldlab.world.law import slice_shape
    T0 = time.time(); tab = slice_shape(M, Rs, omega, r_out=h + 8)
    from goldlab.world.bent import diamond_size
    X = world_on_cut(tab, omega, np.zeros(4), diamond_size(tab, np.zeros(4), h), rho, seed=seed, diamond=True)   # ромб порядка того же собственного 4-объёма (§536); уже по времени
    B = slice_build(rho, h, R, T, X=X, full=True); out = {k: np.asarray(v) for k, v in B.items()}
    out['XA'] = out['XA'][:, :4]; out['xc'] = out['xc'][:4]                                   # места на срезе: (t, x, y, z) точки среза; тени — только для порядка
    out.update(tabr=tab['r'], tabf=tab['f'], tabh=tab['h'], M=np.array(M), Rs=np.array(Rs), omega=np.array(omega), seed=np.array(seed), rho=np.array(rho), h=np.array(h), R=np.array(R), T=np.array(T))
    name = bent_name(M, Rs, omega, seed); np.savez(_path(name), **out)
    print('%s: %d событий, срез %d, %.0f с' % (name, len(X), int(B['nA']), time.time() - T0), flush=True); return out

def load(name):
    """мир из файла (строится при первом обращении)."""
    if name in _MEM: return _MEM[name]
    p = _path(name)
    if not os.path.exists(p):
        if name.startswith('мир31_масса'):
            import re; M, Rs, w, s = re.match(r'мир31_масса([0-9.e-]+)_R([0-9.]+)_w([0-9.]+)_s(\d+)_ромб_счёт', name).groups(); build_bent31(float(M), float(Rs), float(w), int(s))
        elif name.startswith('мир31_h'):                                                   # больший кусок того же мира: мир31_h16_R13 (§592)
            import re; h, R = re.match(r'мир31_h([0-9.]+)_R([0-9.]+)', name).groups(); build31(h=float(h), R=float(R), name=name)
        else: {'мир11': build11, 'мир31': build31}[name]()
    z = np.load(p, allow_pickle=True); d = {k: z[k] for k in z.files}; _MEM[name] = d; return d

def chain(L=200.0):
    """кусок мира11 [0, L): (x, x′, r, глубина) — тот же, что mir.chain(L) + mir.depth."""
    w = load('мир11'); m = w['x'] < L - 1e-9; return w['x'][m], w['s'][m], float(w['r']), w['depth'][m]

if __name__ == '__main__':
    build11(); build31()
