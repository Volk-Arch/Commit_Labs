"""Запуск лаборатории goldlab: python -m goldlab [--port 8765] [--no-browser] [--lan] — пульт опытов в браузере.
Самопроверка: python -m goldlab.lab.selftest [--quick] [--only id]. Просмотрщик без сервера: python -m goldlab --export viewer.html."""
from goldlab.lab.server import main
if __name__ == '__main__':
    main()
