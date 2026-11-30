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


def set_backend(mode):
    """Переключить глобальный GOLDLAB_BACKEND ('auto'|'gpu'|'cpu') на лету из студии (§912)."""
    mode = str(mode or 'auto').lower()
    if mode not in ('auto', 'gpu', 'cpu'):
        raise ValueError(f'неизвестный режим backend: {mode}')
    os.environ['GOLDLAB_BACKEND'] = mode
    return resolve_backend(None)


def device_info():
    """Сводка доступного железа (GPU VRAM + CPU RAM) для переключателя и калькулятора размера мира (§912)."""
    import ctypes
    ram_total_gb = 16.0; ram_avail_gb = 8.0
    try:
        if os.name == 'nt':
            class _MS(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('sullAvailExtendedVirtual', ctypes.c_ulonglong)]
            ms = _MS(); ms.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                ram_total_gb = ms.ullTotalPhys / (1024 ** 3)
                ram_avail_gb = ms.ullAvailPhys / (1024 ** 3)
        elif hasattr(os, 'sysconf'):
            pages = os.sysconf('SC_PHYS_PAGES'); psize = os.sysconf('SC_PAGE_SIZE')
            ram_total_gb = pages * psize / (1024 ** 3)
            ram_avail_gb = ram_total_gb * 0.6
    except Exception:
        pass
    gpu_ok = False; gpu_name = 'нет GPU (только CPU)'; vram_total_gb = 0.0; vram_free_gb = 0.0
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            gpu_ok = True
            props = cp.cuda.runtime.getDeviceProperties(0)
            gpu_name = props['name'].decode('utf-8', 'ignore') if isinstance(props['name'], bytes) else str(props['name'])
            free_b, tot_b = cp.cuda.runtime.memGetInfo()
            vram_free_gb = free_b / (1024 ** 3); vram_total_gb = tot_b / (1024 ** 3)
    except Exception:
        pass
    mode = os.environ.get('GOLDLAB_BACKEND', 'auto')
    active = resolve_backend(None)
    return dict(
        mode=mode, active=active, gpu_ok=gpu_ok, gpu_name=gpu_name,
        vram_total_gb=round(vram_total_gb, 2), vram_free_gb=round(vram_free_gb, 2),
        ram_total_gb=round(ram_total_gb, 2), ram_avail_gb=round(ram_avail_gb, 2),
        cpu_cores=os.cpu_count() or 4,
    )


def estimate_world(H=12.0, R=4.0, rho=1.5, box=30.0, backend=None):
    """Предрасчёт числа событий и памяти для 4 режимов (живой мир / большой мир / 2-тельный / 3-тельный Такер),
    чтобы сразу видеть, влезет ли мир в доступную VRAM/RAM (§912)."""
    import math
    info = device_info()
    b_eff = resolve_backend(backend)
    avail_mb = (info['vram_free_gb'] if b_eff == 'gpu' else info['ram_avail_gb']) * 1024.0
    N_cyl = int(max(10, rho * H * math.pi * R * R))
    N_big = int(max(10, rho * (2 * H) * (4.0 / 3.0) * math.pi * (R ** 3)))
    # Память в МБ:
    # 1) pair_sparse: матрица G (N×N complex64 на GPU = 8*N² байт; complex128 CPU = 16*N²) + рёбра E≈180N
    bp = 8 if b_eff == 'gpu' else 16
    mem_pair_mb = (2.2 * N_cyl * N_cyl * bp + 180 * N_cyl * bp) / (1024 ** 2)
    # 2) three_body_tucker (r=16): G + факторы O(rN)
    mem_tucker_mb = (1.5 * N_cyl * N_cyl * bp + 3 * 16 * N_cyl * bp) / (1024 ** 2)
    # 3) packet_march_fast (1 частица O(N log N)): 3D FFT M=96 (~28 МБ) + связи E
    mem_fast1_mb = 32.0 + (N_cyl * 400.0) / (1024 ** 2)
    # 4) Большой мир (формула O(N)): ~48 байт на событие
    mem_big_mb = (N_big * 48.0) / (1024 ** 2)
    # Рекомендуемый максимум N для квантового марша (чтобы занимало <= 70% доступной памяти)
    max_n_quantum = int(math.sqrt(max(avail_mb * 0.7 * (1024 ** 2) / (2.2 * bp), 100.0)))
    max_R_at_H = math.sqrt(max(max_n_quantum / max(rho * H * math.pi, 1e-6), 0.25))
    return dict(
        backend=b_eff, avail_mb=round(avail_mb, 1),
        N_cyl=N_cyl, N_big=N_big, box=float(box),
        mem_pair_mb=round(mem_pair_mb, 1), mem_tucker_mb=round(mem_tucker_mb, 1),
        mem_fast1_mb=round(mem_fast1_mb, 1), mem_big_mb=round(mem_big_mb, 1),
        fits_pair=(mem_pair_mb <= avail_mb * 0.8),
        fits_tucker=(mem_tucker_mb <= avail_mb * 0.8),
        fits_fast1=(mem_fast1_mb <= avail_mb * 0.85),
        fits_big=(mem_big_mb <= info['ram_avail_gb'] * 1024.0 * 0.75),
        max_n_quantum=max_n_quantum, max_R_at_H=round(max_R_at_H, 2),
        device=info,
    )
