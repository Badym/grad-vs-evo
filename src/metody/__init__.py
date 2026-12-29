"""Lista metod. Nowa metoda: nowy plik i jedna linia tutaj.

Każda metoda to funkcja (siec, zadanie, budzet, generator, **ustawienia), która
co krok zwraca (yield): zużyte ewaluacje, błąd i wagi aktualnie najlepszej sieci.
Jedna ewaluacja = jedno przejście jednej sieci w przód przez dane uczące.
"""

from src.metody.genetyczny import ucz_genetycznie
from src.metody.gradient import ucz_adamem, ucz_gradientem_zastepczym
from src.metody.strategia import ucz_strategia

METODY = {
    "adam": ucz_adamem,
    "adam_zastepczy": ucz_gradientem_zastepczym,  # ma sens tylko w sieci z włącznikami
    "ga": ucz_genetycznie,
    "es": ucz_strategia,
}
