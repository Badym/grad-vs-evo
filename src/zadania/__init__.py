"""Lista zadań. Nowe zadanie: nowy plik i jedna linia tutaj."""

from src.zadania.cancer import Cancer
from src.zadania.cyfry import Cyfry
from src.zadania.iris import Iris
from src.zadania.ksiezyce import Ksiezyce
from src.zadania.rysunki import Rysunki
from src.zadania.wine import Wine
from src.zadania.xor import Xor

ZADANIA = {
    "xor": Xor,
    "ksiezyce": Ksiezyce,
    "iris": Iris,
    "wine": Wine,
    "cancer": Cancer,
    "cyfry": Cyfry,
    "rysunki": Rysunki,
}
