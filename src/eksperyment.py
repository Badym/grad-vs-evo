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
    """Zwraca tabelę z przebiegiem uczenia wszystkich metod i powtórzeń."""
    torch.set_num_threads(1)  # przy tak małych sieciach jeden wątek jest najszybszy
    zadanie = ZADANIA[config["zadanie"]]()
    siec = Siec(config["siec"])
    wiersze = []

    for metoda, ustawienia in config["metody"].items():
        # Rozgrzewka: pierwsze użycie PyTorcha jest wolne i psułoby pomiar czasu.
        for _ in METODY[metoda](siec, zadanie, 500, torch.Generator()):
            pass

        for ziarno in range(config["powtorzenia"]):
            generator = torch.Generator().manual_seed(ziarno)
            przebieg = METODY[metoda](
                siec, zadanie, config["budzet"], generator, **(ustawienia or {})
            )
            start = time.perf_counter()
            for ewaluacje, blad, wyjscia in przebieg:
                if ewaluacje % config["zapis_co"] == 0:
                    czas = time.perf_counter() - start
                    trafnosc = zadanie.trafnosc(wyjscia).item()
                    wiersze.append(
                        (metoda, ziarno, ewaluacje, blad.item(), trafnosc, czas)
                    )
        print(f"  {metoda}: gotowe ({config['powtorzenia']} powtórzeń)")

    kolumny = ["metoda", "ziarno", "ewaluacje", "blad", "trafnosc", "czas_s"]
    return pd.DataFrame(wiersze, columns=kolumny)


def podsumuj(wyniki):
    """Jedna linia na metodę: ile razy się udało, jak szybko, z jakim błędem."""
    linie = []
    for metoda, dane in wyniki.groupby("metoda", sort=False):
        koniec = dane.groupby("ziarno").last()
        rozwiazane = koniec["trafnosc"] == 1
        # Moment rozwiązania: od tego zapisu trafność już nie spada poniżej 100%.
        momenty = dane.groupby("ziarno")[["ewaluacje", "trafnosc"]].apply(_moment)
        linie.append(
            {
                "metoda": metoda,
                "rozwiazane": f"{rozwiazane.sum()}/{len(koniec)}",
                "ewaluacje_do_rozwiazania": momenty[rozwiazane].median(),
                "blad_koncowy": koniec["blad"].median(),
                "czas_s": koniec["czas_s"].median(),
            }
        )
    return pd.DataFrame(linie)


def _moment(dane):
    zle = dane[dane["trafnosc"] < 1]
    dobre = dane if zle.empty else dane[dane["ewaluacje"] > zle["ewaluacje"].max()]
    return dobre["ewaluacje"].min()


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
