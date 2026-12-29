"""Lista metod. Nowa metoda: nowy plik i jedna linia tutaj.

Każda metoda to funkcja (siec, zadanie, budzet, generator, **ustawienia), która
co krok zwraca (yield): zużyte ewaluacje, błąd i wyjścia aktualnie najlepszej sieci.
Jedna ewaluacja = jedno przejście jednej sieci w przód przez dane uczące.
"""

from src.metody.genetyczny import ucz_genetycznie
from src.metody.gradient import ucz_adamem

METODY = {"adam": ucz_adamem, "ga": ucz_genetycznie}
