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


def uruchom(config, ziarna=None):
    """Zwraca tabelę z przebiegiem uczenia, wagi do mapy (z pierwszego powtórzenia)
    i końcowe wagi każdego powtórzenia. Z podanymi `ziarna` liczy tylko je, po cichu."""
    torch.set_num_threads(1)  # przy tak małych sieciach jeden wątek jest najszybszy
    rodzaj_zadania = ZADANIA[config["zadanie"]]
    siec = Siec(config["siec"], config.get("aktywacja", "tanh"))
    wiersze = []
    wagi_do_mapy = {}
    wagi_koncowe = {}

    for metoda, ustawienia in config["metody"].items():
        # Rozgrzewka: pierwsze użycie PyTorcha jest wolne i psułoby pomiar czasu.
        for _ in METODY[metoda](siec, rodzaj_zadania(), 500, torch.Generator()):
            pass

        for ziarno in ziarna or range(config["powtorzenia"]):
            zadanie = rodzaj_zadania(ziarno)
            generator = torch.Generator().manual_seed(ziarno)
            przebieg = METODY[metoda](
                siec, zadanie, config["budzet"], generator, **(ustawienia or {})
            )
            czas = 0.0
            najlepszy_blad = float("inf")
            start = time.perf_counter()
            for ewaluacje, blad, wagi in przebieg:
                if ewaluacje % config["zapis_co"] == 0:
                    # Sprawdzanie i zapis nie wliczają się do czasu uczenia.
                    czas += time.perf_counter() - start
                    ucz, test = zadanie.trafnosc(siec, wagi)
                    blad_wal = zadanie.blad_walidacji(siec, wagi)
                    wiersze.append(
                        (metoda, ziarno, ewaluacje, blad.item(), blad_wal, ucz, test, czas)
                    )
                    # Zostaje sieć z najlepszego próbnego egzaminu,
                    # a gdy zadanie go nie ma (nan), sieć z końca uczenia.
                    if not blad_wal >= najlepszy_blad:
                        najlepszy_blad = blad_wal
                        wagi_koncowe[metoda, ziarno] = wagi.clone()
                    if ziarno == 0 and ewaluacje in config.get("mapa", []):
                        wagi_do_mapy[metoda, ewaluacje] = wagi.clone()
                    start = time.perf_counter()
        if ziarna is None:
            print(f"  {metoda}: gotowe ({config['powtorzenia']} powtórzeń)")

    kolumny = [
        "metoda", "ziarno", "ewaluacje", "blad", "blad_wal", "trafnosc_ucz", "trafnosc",
        "czas_s",
    ]
    return pd.DataFrame(wiersze, columns=kolumny), wagi_do_mapy, wagi_koncowe


def podsumuj(wyniki, prog=1.0):
    """Jedna linia na metodę: ile razy się udało, jak szybko, z jakim wynikiem.

    Zadanie jest rozwiązane, gdy trafność na danych testowych osiąga `prog`.
    Gdy jest walidacja, liczy się sieć z najlepszego próbnego egzaminu,
    a gdy jej nie ma, sieć z końca uczenia.
    """
    linie = []
    for metoda, dane in wyniki.groupby("metoda", sort=False):
        koniec = dane.groupby("ziarno").last()
        walidacja = ma_walidacje(dane)
        wybrane = koniec
        if walidacja:
            wybrane = dane.loc[dane.groupby("ziarno")["blad_wal"].idxmin()]
        # Powtórzenie, które nie doszło do progu, liczy się jako nieskończenie długie.
        momenty = moment_rozwiazania(dane, prog)
        momenty = momenty.reindex(koniec.index).fillna(float("inf"))
        do_rozwiazania = momenty.median()
        linia = {
            "metoda": metoda,
            "rozwiazane": f"{(wybrane['trafnosc'] >= prog).sum()}/{len(wybrane)}",
            "ewaluacje_do_rozwiazania": (
                do_rozwiazania if do_rozwiazania < float("inf") else float("nan")
            ),
            "trafnosc": wybrane["trafnosc"].median(),
            "trafnosc_min": wybrane["trafnosc"].min(),
            "blad_koncowy": wybrane["blad"].median(),
            "czas_s": koniec["czas_s"].median(),
        }
        if walidacja:
            linia["trafnosc_srednia"] = wybrane["trafnosc"].mean()
            linia["ewaluacje_wybrane"] = wybrane["ewaluacje"].median()
            linia["trafnosc_srednia_bez_walidacji"] = koniec["trafnosc"].mean()
        linie.append(linia)
    return pd.DataFrame(linie)


def ma_walidacje(wyniki):
    return "blad_wal" in wyniki and wyniki["blad_wal"].notna().any()


def moment_rozwiazania(dane, prog):
    """Dla każdego powtórzenia: pierwszy zapis, w którym osiągnęło próg."""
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
