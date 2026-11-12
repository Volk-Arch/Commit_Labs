"""ПОКАЗ 3D — упаковка объёмов для пульта (не физика: только как отдать поле на экран).
Объём (n_x × n_y × n_z, вещественный ≥ 0) → центр-кадрирование и усреднение блоками до ≤ nmax по оси → uint8 (0…255 от максимума кадра или общего максимума),
base64. Результат опыта может нести список `volumes`: {title, shape, frames: [base64], labels: [подпись кадра], step (ā на воксель), markers: [{p: [x, y, z], c, r, label}],
note}. Координаты маркеров — в вокселях показа (после усреднения), начало — угол объёма."""
import base64, numpy as np

def shrink(a, nmax=40):
    """усреднение блоками b×b×b так, чтобы каждая ось ≤ nmax (b — общий целый шаг; тонкие оси, короче b, не усредняются); обрезка хвостов, не делящихся на b."""
    b = max(1, int(np.ceil(max(a.shape) / nmax))); bb = [b if s >= b else 1 for s in a.shape]
    sh = [s // k * k for s, k in zip(a.shape, bb)]; a = a[:sh[0], :sh[1], :sh[2]]
    return a.reshape(sh[0] // bb[0], bb[0], sh[1] // bb[1], bb[1], sh[2] // bb[2], bb[2]).mean((1, 3, 5)), b

def pack(frames, nmax=40, common=True, gamma=1.0):
    """кадры → (shape, [base64], b, vmax). common: один масштаб на все кадры (видно, как поле убывает)."""
    S = [shrink(np.asarray(f, float), nmax) for f in frames]; arrs = [s[0] for s in S]; b = S[0][1]
    vmax = max(float(a.max()) for a in arrs) if common else None; out = []
    for a in arrs:
        m = vmax if common else float(a.max()); q = np.clip(a / max(m, 1e-300), 0, 1) ** gamma
        out.append(base64.b64encode((q * 255 + 0.5).astype(np.uint8).tobytes(order='C')).decode())
    return list(arrs[0].shape), out, b, vmax

def crop(a, n):
    """центральный кусок не больше n по каждой оси (без усреднения — шаг сохраняется)."""
    sl = tuple(slice(max(0, (s - n) // 2), max(0, (s - n) // 2) + min(s, n)) for s in a.shape); return a[sl]

def volume(title, frames, labels=None, step=1.0, markers=None, note='', nmax=40, common=True, gamma=1.0, origin=None, solid=None, thr=None):
    """один объём для результата опыта. origin — координата (ā) угла объёма до усреднения; маркеры — в ā, переводятся в воксели показа.
    solid — булев объём той же формы (стенка, препятствие): рисуется серым неподвижно."""
    shape, fr, b, vmax = pack(frames, nmax, common, gamma)
    o = np.zeros(3) if origin is None else np.asarray(origin, float)
    mk = [dict(m, p=[float(v) for v in (np.asarray(m['p'], float) - o) / (b * step) + 0.5 / b - 0.5]) for m in (markers or [])]   # узел i → воксель (i + ½)/b − ½
    out = {'title': title, 'shape': shape, 'frames': fr, 'labels': labels or [''] * len(fr), 'step': b * step, 'markers': mk, 'note': note}
    if thr is not None: out['thr'] = int(thr)                                                   # порог показа по умолчанию (0…255)
    if solid is not None:
        sm, _ = shrink(np.asarray(solid, float), nmax); out['solid'] = base64.b64encode(((sm > 0.5) * 255).astype(np.uint8).tobytes(order='C')).decode()
    return out

def center(a):
    """периодический объём с началом в узле 0 → сдвиг так, чтобы узел 0 был в центре (минимальные образы)."""
    return np.fft.fftshift(a)
