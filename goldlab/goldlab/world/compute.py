"""ЕДИНЫЙ ПЕРЕКЛЮЧАТЕЛЬ ВЫЧИСЛЕНИЙ CPU / GPU + FP32 (§839/§848).
Зависит только от стандартной библиотеки и numpy/scipy (cupy опционально) — без импортов из других слоёв goldlab.
Используется движком (world/engine), КХД-ядром (physics/ymcrystal) и приборами (instruments/resolvent)."""
import os
import numpy as np


def resolve_backend(backend=None, fast='gpu'):
    """ЕДИНЫЙ переключатель (§848): backend=None → env GOLDLAB_BACKEND (default 'auto'); 'auto' → fast (быстрый путь
    метода: марши/море 'gpu', стохастическая баня/струна 'cpu'); 'gpu'/'cpu' — явное переопределение всех.
    GPU→cpu fallback если cupy не установлен. Один env на все опыты; дефолт 'auto' = быстрый способ per-method."""
    if backend is None:
        backend = os.environ.get('GOLDLAB_BACKEND', 'auto')
    if backend == 'auto':
        backend = fast
    if backend == 'gpu':
        try:
            import cupy  # noqa: F401
        except ImportError:
            backend = 'cpu'
    return backend


def march_backend(backend=None, dtype=None, fast='gpu'):
    """REUSABLE backend марша (§839/§848): возвращает (xp, solve_triangular, dtype) — xp=numpy (CPU) или cupy (GPU).
    backend=None/auto → единый переключатель GOLDLAB_BACKEND (auto=быстрый путь fast, §848). GPU complex64 по умолчанию
    (FP64 на consumer GPU ~30× медленнее FP32); CPU complex128 (точная сверка) / complex64 для больших миров (rel err 4e-7).
    Марш memory-bound (перечитывание Vm), рычаг GPU — пропускная способность памяти + FP32, не numba (§839)."""
    backend = resolve_backend(backend, fast)
    if backend == 'gpu':
        import cupy as xp
        from cupyx.scipy.linalg import solve_triangular
        return xp, solve_triangular, (dtype or xp.complex64)
    from scipy.linalg import solve_triangular
    return np, solve_triangular, (dtype or np.complex128)


_resolve_backend = resolve_backend
_march_backend = march_backend
