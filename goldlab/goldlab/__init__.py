"""goldlab — физика из причинного порядка на золотом кристалле: единое ядро, реестр опытов, пульт.
Модули: worlds (миры), causal (порядок и связи), propagate (пропагаторы и вакуум), fields (поля и срез),
observe (наблюдаемые и теория для сравнения), experiments (реестр опытов), store (прогоны), server (пульт)."""
__version__ = '0.1'

import sys as _sys
for _st in (_sys.stdout, _sys.stderr):                      # Windows: консоль cp1251/cp866 не печатает θ, π, ₂ — вывод в UTF-8, лишнее — заменой
    try: _st.reconfigure(encoding='utf-8', errors='replace')
    except Exception: pass
