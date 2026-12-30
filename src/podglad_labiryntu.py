"""Nauka robotów z podglądem: zapamiętuje, gdzie skończył każdy robot i jak szły wybrane."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.metody import METODY
from src.siec import Siec
from src.zadania import ZADANIA
from src.zapis import zapisz_bezpiecznie

GLOWNY = Path(__file__).parent.parent
FOLDER = GLOWNY / "checkpoints" / "labirynt"
POROWNANIE = GLOWNY / "porownania" / "e9_labirynt"
ROBOTY = 50
MOMENTY = [50, 100, 250, 500, 1000, 1500, 2000, 3000, 4000, 5000]  # w ewaluacjach
CO_ILE = 2  # co który krok zapamiętać położenie robota


def nauka(rodzaj, metoda, ziarno):
    """Opis jednej nauki, z ustawieniami dobranymi w porównaniu E9."""
    config = yaml.safe_load((POROWNANIE / "config.yaml").read_text(encoding="utf-8"))
    strojenie = pd.read_csv(POROWNANIE / "strojenie.csv").query(
        "wybrane and labirynt == @rodzaj and metoda == @metoda"
    )
    ustawienia = dict(config["strojenie"].get("stale", {}).get(metoda, {}))
    ustawienia[strojenie["ustawienie"].item()] = float(strojenie["wartosc"].item())
    return {
        "labirynt": rodzaj, "metoda": metoda, "ustawienia": ustawienia,
        "warstwy": config["siec"], "budzet": config["budzet"], "ziarno": ziarno,
    }


def zadanie_nauki(nauka):
    return ZADANIA[f"labirynt_{nauka['labirynt']}"](nauka["ziarno"])


def ucz_z_podgladem(nauka):
    """Uczy i co 50 ewaluacji zwraca (yield) ich liczbę i stan nauki.

    Stan: gdzie skończył każdy robot, jak szło ostatnie 50 w wybranych momentach
    i jak idzie najlepszy dotąd robot.
    """
    siec, zadanie = Siec(nauka["warstwy"]), zadanie_nauki(nauka)
    przejedz, trasy, konce = zadanie.przejedz, [], []

    def przejedz_i_zapamietaj(siec, wagi, szum=None, generator=None):
        spacer = przejedz(siec, wagi, szum, generator)
        if len(wagi) > 1:  # bez środka strategii ewolucyjnej
            trasa = spacer.trasa[:, :, 0]
            # W gradiencie ostatni robot idzie bez szumu, tylko do wykresu.
            trasa = trasa if szum is None else trasa[:, :-1]
            konce.append(trasa[-1])
            trasy.extend(trasa[CO_ILE - 1 :: CO_ILE].unbind(1))
            del trasy[:-ROBOTY]
        return spacer

    zadanie.przejedz = przejedz_i_zapamietaj
    stan = {"momenty": {}, "do_mety": None}
    przebieg = METODY[nauka["metoda"]](
        siec, zadanie, nauka["budzet"], torch.Generator().manual_seed(nauka["ziarno"]),
        **nauka["ustawienia"],
    )
    for ewaluacje, blad, wagi in zadanie.az_do_mety(przebieg, nauka["budzet"]):
        doszedl = blad == 0
        if ewaluacje % 50 and not doszedl:
            continue
        if doszedl or ewaluacje in MOMENTY:
            stan["momenty"][ewaluacje] = {
                "trasy": [t.clone() for t in trasy], "ile_koncow": sum(map(len, konce)),
            }
        stan["konce"] = torch.cat(konce)
        stan["najlepsza"] = wagi.clone()
        if doszedl:
            stan["do_mety"] = ewaluacje
        yield ewaluacje, stan
        if doszedl:
            break
    spacer = przejedz(siec, stan["najlepsza"])
    stan["trasa"], stan["blad"] = spacer.trasa[:, 0, 0], zadanie.blad(spacer).item()
    yield nauka["budzet"], stan


def plik(nauka):
    """Te same ustawienia to zawsze ten sam plik."""
    skrot = hashlib.sha256(json.dumps(nauka, sort_keys=True).encode()).hexdigest()[:10]
    return FOLDER / f"{nauka['labirynt']}_{nauka['metoda']}_{nauka['ziarno']}_{skrot}.pt"


def zapisz(nauka, stan):
    zapisz_bezpiecznie(plik(nauka), stan)


def wczytaj(nauka):
    """Stan zapisanej nauki albo None, gdy trzeba ją dopiero przeprowadzić."""
    try:
        return torch.load(plik(nauka), weights_only=True)  # tylko liczby, żadnego kodu
    except Exception:  # nie ma pliku albo jest uszkodzony: strona ma działać dalej
        return None


def przygotuj_strone(config, ziarna):
    """Uczy wszystkie metody w kilku labiryntach, żeby na stronie były od razu gotowe."""
    nauki = {
        (rodzaj, metoda, ziarno): nauka(rodzaj, metoda, ziarno)
        for rodzaj in config["labirynty"] for metoda in config["strojenie"]["metody"]
        for ziarno in ziarna
    }
    with ProcessPoolExecutor(5) as pula:
        list(pula.map(ucz_i_zapisz, nauki.values()))
    return {klucz: wczytaj(n) for klucz, n in nauki.items()}


def ucz_i_zapisz(nauka):
    torch.set_num_threads(1)
    *_, (_, stan) = ucz_z_podgladem(nauka)
    zapisz(nauka, stan)
