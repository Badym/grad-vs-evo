"""Przeprowadza jedno porównanie: każda metoda, wiele powtórzeń, równy budżet."""

import json
import platform
import time
from datetime import datetime

import pandas as pd
import torch

from src.metody import METODY
from src.siec import Siec
from src.zadania import ZADANIA


def uruchom(config):
    """Zwraca tabelę z przebiegiem uczenia i wagi z pierwszego powtórzenia do mapy."""
    torch.set_num_threads(1)  # przy tak małych sieciach jeden wątek jest najszybszy
    rodzaj_zadania = ZADANIA[config["zadanie"]]
    siec = Siec(config["siec"])
    wiersze = []
    wagi_do_mapy = {}

    for metoda, ustawienia in config["metody"].items():
        # Rozgrzewka: pierwsze użycie PyTorcha jest wolne i psułoby pomiar czasu.
        for _ in METODY[metoda](siec, rodzaj_zadania(), 500, torch.Generator()):
            pass

        for ziarno in range(config["powtorzenia"]):
            zadanie = rodzaj_zadania(ziarno)
            generator = torch.Generator().manual_seed(ziarno)
            przebieg = METODY[metoda](
                siec, zadanie, config["budzet"], generator, **(ustawienia or {})
            )
            czas = 0.0
            start = time.perf_counter()
            for ewaluacje, blad, wagi in przebieg:
                if ewaluacje % config["zapis_co"] == 0:
                    # Sprawdzanie i zapis nie wliczają się do czasu uczenia.
                    czas += time.perf_counter() - start
                    ucz, test = zadanie.trafnosc(siec, wagi)
                    wiersze.append(
                        (metoda, ziarno, ewaluacje, blad.item(), ucz, test, czas)
                    )
                    if ziarno == 0 and ewaluacje in config.get("mapa", []):
                        wagi_do_mapy[metoda, ewaluacje] = wagi.clone()
                    start = time.perf_counter()
        print(f"  {metoda}: gotowe ({config['powtorzenia']} powtórzeń)")

    kolumny = [
        "metoda", "ziarno", "ewaluacje", "blad", "trafnosc_ucz", "trafnosc", "czas_s",
    ]
    return pd.DataFrame(wiersze, columns=kolumny), wagi_do_mapy


def podsumuj(wyniki, prog=1.0):
    """Jedna linia na metodę: ile razy się udało, jak szybko, z jakim wynikiem.

    Zadanie jest rozwiązane, gdy trafność na danych testowych osiąga `prog`.
    """
    linie = []
    for metoda, dane in wyniki.groupby("metoda", sort=False):
        koniec = dane.groupby("ziarno").last()
        momenty = moment_rozwiazania(dane, prog)
        linie.append(
            {
                "metoda": metoda,
                "rozwiazane": f"{(koniec['trafnosc'] >= prog).sum()}/{len(koniec)}",
                "ewaluacje_do_rozwiazania": momenty.median(),
                "trafnosc": koniec["trafnosc"].median(),
                "trafnosc_min": koniec["trafnosc"].min(),
                "blad_koncowy": koniec["blad"].median(),
                "czas_s": koniec["czas_s"].median(),
            }
        )
    return pd.DataFrame(linie)


def moment_rozwiazania(dane, prog):
    """Pierwszy zapis, w którym każde powtórzenie osiągnęło próg."""
    return dane[dane["trafnosc"] >= prog].groupby("ziarno")["ewaluacje"].min()


def opis_uruchomienia(config):
    """Ustawienia, sprzęt i wersje, żeby wynik dało się powtórzyć."""
    opis = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "procesor": platform.processor(),
        "system": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    return json.dumps(opis, ensure_ascii=False, indent=2)
