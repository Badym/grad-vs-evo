"""Hodowla obrazów: algorytm genetyczny, w którym zamiast błędu ocenia człowiek.

Każdy obraz to jedna sieć z porównania E8. Człowiek wybiera te, które mu się podobają,
a sieci, które je malują, zostają rodzicami. Pomysł jest z Picbreedera (Secretan i in., 2011).
"""

import hashlib
from functools import cache
from pathlib import Path

import torch

from src import obrazy
from src.metody import METODY
from src.metody.genetyczny import potomstwo
from src.siec import Siec
from src.zadania import ZADANIA
from src.zadania.obraz import Obraz
from src.zapis import zapisz_bezpiecznie

FOLDER = Path(__file__).parent.parent / "checkpoints" / "hodowla"
SIEC = Siec([10, 32, 32, 3])
ILE = 12  # obrazów w jednym pokoleniu
NAJWYZEJ_BEZ_ZMIAN = 6  # żeby zawsze było miejsce na dzieci
LOSOWE = "losowe"
SILY = {"Małe": 0.05, "Średnie": 0.1, "Duże": 0.2}  # o ile mutacja zmienia wagi


def nazwa(start):
    """Pod tą nazwą hodowla jest zapisana. Każde własne zdjęcie ma swoją."""
    if start != obrazy.WLASNE:
        return start
    kolory = obrazy.ostatnie_wlasne().numpy().tobytes()
    return f"{start}_{hashlib.sha256(kolory).hexdigest()[:10]}"


def zacznij(start, licznik=0):
    """Pierwsze pokolenie. licznik: numer losowania, z każdym kliknięciem rośnie."""
    generator = torch.Generator().manual_seed(licznik)
    if start == LOSOWE:
        # Dwa razy większe wagi niż na początku nauki, bo z małych wychodzą szare plamy.
        osobniki = SIEC.losowe_wagi(ILE, generator) * 2
    else:
        osobniki = _dzieci(_namalowany_gradientem(start), SILY["Średnie"], generator)
    return {"licznik": licznik, "pokolenia": [{"osobniki": osobniki, "wybrane": []}]}


def nastepne(hodowla, wybrane, sila_mutacji):
    """Dokłada pokolenie: wybrane obrazy zostają bez zmian, a reszta to ich dzieci."""
    if not wybrane:
        raise ValueError("trzeba wybrać choć jeden obraz")
    *starsze, ostatnie = hodowla["pokolenia"]
    licznik = hodowla["licznik"] + 1
    generator = torch.Generator().manual_seed(licznik)
    osobniki = _dzieci(ostatnie["osobniki"][wybrane], sila_mutacji, generator)
    return {
        "licznik": licznik,
        "pokolenia": [
            *starsze, ostatnie | {"wybrane": list(wybrane)}, {"osobniki": osobniki, "wybrane": []}
        ],
    }


def cofnij(hodowla):
    """Wraca do poprzedniego pokolenia. Licznik zostaje, więc kolejne dzieci będą inne."""
    *starsze, poprzednie, _ = hodowla["pokolenia"]
    return hodowla | {"pokolenia": [*starsze, poprzednie | {"wybrane": []}]}


def _dzieci(rodzice, sila_mutacji, generator):
    bez_zmian = rodzice[:NAJWYZEJ_BEZ_ZMIAN]
    ile = ILE - len(bez_zmian)
    mama, tata = torch.randint(len(rodzice), (2, ile), generator=generator)
    dzieci = potomstwo(rodzice[mama], rodzice[tata], sila_mutacji, generator)
    return torch.cat([bez_zmian, dzieci])


def _namalowany_gradientem(start):
    """Sieć, która umie już malować ten obraz: zapisana na stronie albo szybko nauczona."""
    if start == obrazy.WLASNE:
        return _szybko_naucz(Obraz(0, obrazy.ostatnie_wlasne()))
    klatki = obrazy.wczytaj(obrazy.nauka(start, 10000, 0))
    return klatki[-1]["stan"]["adam"]["wagi"] if klatki else _naucz_gotowy(start)


@cache
def _naucz_gotowy(start):
    return _szybko_naucz(ZADANIA[f"obraz_{start}"](0))


def _szybko_naucz(zadanie):
    nauka = METODY["adam"](SIEC, zadanie, 2000, torch.Generator().manual_seed(0), krok_uczenia=0.01)
    *_, (_, _, wagi) = nauka
    return wagi


def zapisz(nazwa, hodowla):
    zapisz_bezpiecznie(FOLDER / f"{nazwa}.pt", hodowla)


def wczytaj(nazwa):
    """Ostatnia hodowla o tej nazwie albo None, gdy jeszcze jej nie było."""
    try:
        return torch.load(FOLDER / f"{nazwa}.pt", weights_only=True)  # tylko liczby
    except Exception:  # nie ma pliku albo jest uszkodzony: strona ma działać dalej
        return None
