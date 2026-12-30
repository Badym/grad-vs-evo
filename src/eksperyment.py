"""Przeprowadza jedno porównanie: każda metoda, wiele powtórzeń, równy budżet."""

import json
import platform
from datetime import datetime

import pandas as pd
import torch

from src.metody import METODY, siec_dla
from src.zadania import ZADANIA


def uruchom(config, ziarna=None):
    """Zwraca tabelę z przebiegiem uczenia, wagi do mapy (z pierwszego powtórzenia)
    i końcowe wagi każdego powtórzenia. Z podanymi `ziarna` liczy tylko je, po cichu."""
    torch.set_num_threads(1)  # przy tak małych sieciach jeden wątek jest najszybszy
    rodzaj_zadania = ZADANIA[config["zadanie"]]
    wiersze = []
    wagi_do_mapy = {}
    wagi_koncowe = {}

    for metoda, ustawienia in config["metody"].items():
        siec = siec_dla(metoda, config["siec"], config.get("aktywacja", "tanh"))
        for ziarno in ziarna or range(config["powtorzenia"]):
            zadanie = rodzaj_zadania(ziarno)
            generator = torch.Generator().manual_seed(ziarno)
            przebieg = METODY[metoda](
                siec, zadanie, config["budzet"], generator, **(ustawienia or {})
            )
            if hasattr(zadanie, "az_do_mety"):  # labirynt: po dojściu nie ma czego uczyć
                przebieg = zadanie.az_do_mety(przebieg, config["budzet"])
            najlepszy_blad = float("inf")
            for ewaluacje, blad, wagi in przebieg:
                if ewaluacje % config["zapis_co"] == 0:
                    ucz, test = zadanie.trafnosc(siec, wagi)
                    blad_wal = zadanie.blad_walidacji(siec, wagi)
                    wiersze.append(
                        (metoda, ziarno, ewaluacje, blad.item(), blad_wal, ucz, test)
                    )
                    if blad_wal < najlepszy_blad:  # zostaje sieć z najlepszego egzaminu
                        najlepszy_blad = blad_wal
                        wagi_koncowe[metoda, ziarno] = wagi.clone()
                    if ziarno == 0 and ewaluacje in config.get("mapa", []):
                        wagi_do_mapy[metoda, ewaluacje] = wagi.clone()
        if ziarna is None:
            print(f"  {metoda}: gotowe ({config['powtorzenia']} powtórzeń)")

    kolumny = [
        "metoda", "ziarno", "ewaluacje", "blad", "blad_wal", "trafnosc_ucz", "trafnosc",
    ]
    return pd.DataFrame(wiersze, columns=kolumny), wagi_do_mapy, wagi_koncowe


def podsumuj(wyniki, prog=1.0):
    """Jedna linia na metodę: ile razy się udało, jak szybko, z jakim wynikiem.

    Zadanie jest rozwiązane, gdy trafność na danych testowych osiąga `prog`.
    Liczy się sieć z najlepszego próbnego egzaminu, czyli z walidacji.
    """
    linie = []
    for metoda, dane in wyniki.groupby("metoda", sort=False):
        koniec = dane.groupby("ziarno").last()
        wybrane = dane.loc[dane.groupby("ziarno")["blad_wal"].idxmin()]
        # Powtórzenie, które nie doszło do progu, liczy się jako nieskończenie długie.
        momenty = moment_rozwiazania(dane, prog)
        momenty = momenty.reindex(koniec.index).fillna(float("inf"))
        do_rozwiazania = momenty.median()
        linie.append(
            {
                "metoda": metoda,
                "rozwiazane": f"{(wybrane['trafnosc'] >= prog).sum()}/{len(wybrane)}",
                "ewaluacje_do_rozwiazania": (
                    do_rozwiazania if do_rozwiazania < float("inf") else float("nan")
                ),
                "trafnosc": wybrane["trafnosc"].median(),
                "trafnosc_min": wybrane["trafnosc"].min(),
                "blad_koncowy": wybrane["blad"].median(),
                "trafnosc_srednia": wybrane["trafnosc"].mean(),
                "ewaluacje_wybrane": wybrane["ewaluacje"].median(),
                "trafnosc_srednia_bez_walidacji": koniec["trafnosc"].mean(),
            }
        )
    return pd.DataFrame(linie)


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
