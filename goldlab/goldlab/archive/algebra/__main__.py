"""Запуск лаборатории goldlab на своём компьютере: python -m goldlab [--port 8765] [--no-browser] [--lan].
Открывается лаборатория (goldlab/lab/page.html): конструктор (мир → что положить → приборы → посчитать), мир 1+1 и тень, готовые сцены, опыты реестра, числа мира."""
import sys
from .server import main
if __name__ == '__main__':
    main()
