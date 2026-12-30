"""Lista metod. Nowa metoda: nowy plik i jedna linia tutaj.

Każda metoda to funkcja (siec, zadanie, budzet, generator, **ustawienia), która
co krok zwraca (yield): zużyte ewaluacje, błąd i wagi aktualnie najlepszej sieci.
Jedna ewaluacja = jedno przejście jednej sieci w przód przez dane uczące.
"""

from src.metody.genetyczny import ucz_genetycznie
from src.metody.gradient import ucz_adamem, ucz_gradientem_zastepczym, ucz_sgd
from src.metody.losowanie import ucz_losowaniem
from src.metody.neat import ucz_neatem
from src.metody.nowosc import ucz_genetycznie_za_nowosc, ucz_reinforce_za_nowosc
from src.metody.reinforce import ucz_reinforce
from src.metody.strategia import ucz_strategia
from src.siec import Siec
from src.siec_neat import SiecNeat

METODY = {
    "adam": ucz_adamem,
    "sgd": ucz_sgd,
    "adam_zastepczy": ucz_gradientem_zastepczym,  # ma sens tylko w sieci z włącznikami
    "reinforce": ucz_reinforce,  # gradient bez klucza odpowiedzi
    "reinforce_nowosc": ucz_reinforce_za_nowosc,
    "ga": ucz_genetycznie,
    "ga_nowosc": ucz_genetycznie_za_nowosc,
    "es": ucz_strategia,
    "neat": ucz_neatem,  # sam buduje sieć, więc nie korzysta ze wspólnej
    "losowanie": ucz_losowaniem,  # punkt odniesienia
}
# Używane tylko tam, gdzie nie ma klucza odpowiedzi, czyli w autku i labiryncie.
TYLKO_JAZDA = ("reinforce", "reinforce_nowosc", "ga_nowosc", "losowanie")
WSPOLNA_SIEC = [m for m in METODY if m not in TYLKO_JAZDA and m != "neat"]


def siec_dla(metoda, warstwy, aktywacja="tanh"):
    """Wszystkie metody uczą tę samą sieć. Tylko NEAT zna z niej same wejścia i wyjścia."""
    return SiecNeat(warstwy) if metoda == "neat" else Siec(warstwy, aktywacja)
