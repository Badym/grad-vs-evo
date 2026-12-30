"""Lista zadań. Nowe zadanie: nowy plik i jedna linia tutaj."""

from src.zadania.autko import Autko, AutkoKoniec, AutkoMeta
from src.zadania.cancer import Cancer
from src.zadania.cyfry import Cyfry
from src.zadania.iris import Iris
from src.zadania.ksiezyce import Ksiezyce
from src.zadania.labirynt import Labirynt, LabiryntPulapka
from src.zadania.obraz import (
    Buzka,
    Kwiat,
    Pagoda,
    Szachownica,
    Szachownica2,
    Szachownica4,
    Szachownica16,
    Twarz,
    TwarzWazna,
)
from src.zadania.parzystosc import Parzystosc
from src.zadania.rysunki import Rysunki
from src.zadania.wine import Wine
from src.zadania.xor import Xor

ZADANIA = {
    "xor": Xor,
    "parzystosc": Parzystosc,
    "ksiezyce": Ksiezyce,
    "iris": Iris,
    "wine": Wine,
    "cancer": Cancer,
    "cyfry": Cyfry,
    "rysunki": Rysunki,
    # Jazda po torze; różnią się tylko tym, za co są punkty.
    "autko_droga": Autko,
    "autko_koniec": AutkoKoniec,
    "autko_meta": AutkoMeta,
    # Labirynty tej samej długości; różnią się tym, czy po drodze jest pułapka.
    "labirynt_prosty": Labirynt,
    "labirynt_pulapka": LabiryntPulapka,
    # Malowanie; różnią się tylko obrazem.
    "obraz_buzka": Buzka,
    "obraz_kwiat": Kwiat,
    "obraz_pagoda": Pagoda,
    # Coraz drobniejszy wzór i ta sama buźka z różną ceną szczegółów.
    "obraz_szachownica_2": Szachownica2,
    "obraz_szachownica_4": Szachownica4,
    "obraz_szachownica_8": Szachownica,
    "obraz_szachownica_16": Szachownica16,
    "obraz_twarz": Twarz,
    "obraz_twarz_wazna": TwarzWazna,
}

# Zadania z kluczem odpowiedzi, które można uczyć na żywo w interfejsie.
NAZWY_ZADAN = {
    "xor": "XOR", "parzystosc": "Parzystość", "ksiezyce": "Dwa księżyce", "iris": "Iris",
    "wine": "Wine", "cancer": "Breast Cancer", "cyfry": "Odręczne cyfry",
    "rysunki": "Bazgroły (Quick, Draw!)",
}
