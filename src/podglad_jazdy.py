"""Uczenie autka z podglądem dla strony: co pewien czas zapamiętuje całą grupę autek."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.jazda import TYLKO_WYNIK
from src.metody import METODY
from src.siec import Siec
from src.zadania import ZADANIA
from src.zadania.autko import KROK_CZASU, przejedz
from src.zapis import zapisz_bezpiecznie

GLOWNY = Path(__file__).parent.parent
FOLDER = GLOWNY / "checkpoints" / "autko"
POROWNANIE = GLOWNY / "porownania" / "e6_autko"
AUTKA = 50
MOMENTY = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000]  # w ewaluacjach
SZUM = 0.5  # tak samo jak w ucz_reinforce


def nauka(punkty, metoda, budzet, ziarno):
    """Opis jednej nauki, z ustawieniami dobranymi w porównaniu E6."""
    if metoda in TYLKO_WYNIK and punkty == "koniec":
        punkty = "droga"  # to dokładnie ta sama nauka
    config = yaml.safe_load((POROWNANIE / "config.yaml").read_text(encoding="utf-8"))
    strojenie = pd.read_csv(POROWNANIE / "strojenie.csv").query(
        "wybrane and punkty == @punkty and metoda == @metoda"
    )
    ustawienia = dict(config["strojenie"].get("stale", {}).get(metoda, {}))
    ustawienia[strojenie["ustawienie"].item()] = float(strojenie["wartosc"].item())
    return {
        "punkty": punkty, "metoda": metoda, "ustawienia": ustawienia,
        "warstwy": config["siec"], "budzet": budzet, "ziarno": ziarno,
    }


def ucz_z_podgladem(nauka):
    """Uczy i co 50 ewaluacji zwraca (yield) ich liczbę i stan nauki.

    Stan to autka z wybranych momentów, historia wyników na nowych torach
    i sieć z najlepszego próbnego egzaminu.
    """
    siec = Siec(nauka["warstwy"])
    zadanie = ZADANIA[f"autko_{nauka['punkty']}"](nauka["ziarno"])
    ocen, ostatnie = zadanie.ocen, {}

    def ocen_i_zapamietaj(siec, wagi):
        if len(wagi) > 1:  # cała grupa, a nie sam środek strategii ewolucyjnej
            ostatnie["wagi"] = wagi
        return ocen(siec, wagi)

    zadanie.ocen = ocen_i_zapamietaj
    stan = {"autka": {}, "historia": []}
    najmniejszy = float("inf")
    przebieg = METODY[nauka["metoda"]](
        siec, zadanie, nauka["budzet"], torch.Generator().manual_seed(nauka["ziarno"]),
        **nauka["ustawienia"],
    )
    for ewaluacje, blad, wagi in przebieg:
        if ewaluacje % 50:
            continue
        if ewaluacje in MOMENTY:
            # W gradiencie jest jedna sieć, a autka różnią się losowymi zmianami ruchów.
            stan["autka"][ewaluacje] = ostatnie.get("wagi", wagi.expand(AUTKA, -1)).clone()
        blad_wal = zadanie.blad_walidacji(siec, wagi)
        _, egzamin = zadanie.trafnosc(siec, wagi)
        stan["historia"].append((ewaluacje, egzamin, blad.item()))
        if blad_wal < najmniejszy:
            najmniejszy = blad_wal
            stan |= {
                "najlepsza": wagi.clone(), "egzamin": egzamin,
                "do_mety": zadanie.do_mety(siec, wagi),
            }
        yield ewaluacje, stan


def plik(nauka):
    """Te same ustawienia to zawsze ten sam plik."""
    skrot = hashlib.sha256(json.dumps(nauka, sort_keys=True).encode()).hexdigest()[:10]
    return FOLDER / f"{nauka['punkty']}_{nauka['metoda']}_ziarno{nauka['ziarno']}_{skrot}.pt"


def zapisz(nauka, stan):
    zapisz_bezpiecznie(plik(nauka), stan)


def wczytaj(nauka):
    """Stan zapisanej nauki albo None, gdy trzeba ją dopiero przeprowadzić."""
    try:
        return torch.load(plik(nauka), weights_only=True)  # tylko liczby, żadnego kodu
    except Exception:  # nie ma pliku albo jest uszkodzony: strona ma działać dalej
        return None


def przygotuj_strone(config):
    """Uczy pierwsze powtórzenie porównania z podglądem, żeby było od razu na stronie."""
    nauki = []
    for punkty, metody in config["punkty"].items():
        nauki += [nauka(punkty, metoda, config["budzet"], 0) for metoda in metody]
    with ProcessPoolExecutor(5) as pula:
        list(pula.map(ucz_i_zapisz, nauki))


def ucz_i_zapisz(nauka):
    torch.set_num_threads(1)
    *_, (_, stan) = ucz_z_podgladem(nauka)
    zapisz(nauka, stan)


# --- Trasy do animacji ---


def przejazdy(warstwy, wagi, tor, szum=None):
    """Trasa każdego autka na jednym torze: {"t": [x, y, x, y, ...], "wynik": ..., "czas": ...}.

    Położenia są w decymetrach, co 0,2 s, żeby strona nie musiała wczytywać za dużo.
    """
    generator = torch.Generator().manual_seed(0)
    jazda = przejedz(Siec(warstwy), wagi, tor, szum, generator)
    start = (tor.srodek[0, 0] * 10).round().int().tolist()
    autka = []
    for nr in range(len(wagi)):
        ruchy = int(jazda.trwa[:, nr, 0].sum())
        trasa = (jazda.trasa[:ruchy, nr, 0] * 10).round().int()
        co_drugi = torch.cat([trasa[1::2], trasa[-1:]]) if ruchy % 2 else trasa[1::2]
        autka.append({
            "t": start + co_drugi.flatten().tolist(),
            "wynik": jazda.wynik[nr, 0].item(), "czas": ruchy * KROK_CZASU,
        })
    return autka


def zarys(tor):
    """Linia środkowa toru, co dwa metry, w decymetrach."""
    return (tor.srodek[0, ::2] * 10).round().int().flatten().tolist()
