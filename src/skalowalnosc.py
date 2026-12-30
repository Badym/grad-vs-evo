"""Porównania ze strojeniem: jedna sieć albo to samo zadanie i coraz większa sieć.

Dla każdej sieci:
1. strojenie: każda metoda dostaje tyle samo prób dobrania ustawień,
   a o wyborze decyduje walidacja (na innych ziarnach niż właściwe porównanie),
2. właściwe porównanie z najlepszymi ustawieniami,
3. osobny pomiar czasu, gdy nic innego się nie liczy.
"""

import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from src.eksperyment import podsumuj, uruchom
from src.metody import METODY, siec_dla
from src.zadania import ZADANIA

PROCESY = 5  # ile powtórzeń liczyć naraz (każde na jednym rdzeniu)


def uruchom_skalowalnosc(config):
    """Zwraca przebiegi uczenia, tabelę strojenia, podsumowanie i pusty słownik wag:
    przy tylu sieciach końcowe wagi nie są zapisywane."""
    sieci = {ukryte: warstwy(config, ukryte) for ukryte in config["ukryte"]}
    wyniki, strojenie, podsumowanie, _ = _policz(config, sieci)
    return wyniki, strojenie, podsumowanie, {}


def uruchom_strojone(config):
    """To samo dla jednej sieci. Zwraca też końcowe wagi każdego powtórzenia."""
    *tabele, wagi_koncowe = _policz(config, {0: config["siec"]})
    wyniki, strojenie, podsumowanie = (t.drop(columns="ukryte") for t in tabele)
    wagi_koncowe = {(m, z): wagi for (_, m, z), wagi in wagi_koncowe.items()}
    return wyniki, strojenie, podsumowanie, wagi_koncowe


def wybrane_ustawienia(strojenie):
    """Co wygrało w strojeniu, np. {"adam": {"krok_uczenia": 0.01}}."""
    wybrane = _najlepsze_ustawienia(strojenie.assign(ukryte=0))
    return {metoda: ustawienia for (_, metoda), ustawienia in wybrane.items()}


def _policz(config, sieci):
    with ProcessPoolExecutor(PROCESY) as pula:
        strojenie = _strojenie(pula, config, sieci)
        print("  strojenie: gotowe")
        wybrane = _najlepsze_ustawienia(strojenie)
        prace = [
            (config, ukryte, siec, metoda, wybrane[ukryte, metoda], ziarno)
            for ukryte, siec in sieci.items()
            for metoda in config["strojenie"]["metody"]
            for ziarno in range(config["powtorzenia"])
        ]
        przebiegi, wagi_koncowe = [], {}
        for (_, ukryte, *_), (przebieg, wagi) in zip(prace, pula.map(_jedno_uczenie, prace)):
            przebiegi.append(przebieg)
            for (metoda, ziarno), w in wagi.items():
                wagi_koncowe[ukryte, metoda, ziarno] = torch.from_numpy(w)
        wyniki = pd.concat(przebiegi, ignore_index=True)
        print("  porównanie: gotowe")

    linie = []
    for ukryte, dane in wyniki.groupby("ukryte"):
        tabela = podsumuj(dane, config["prog"])
        tabela.insert(1, "ukryte", ukryte)
        wagi = [siec_dla(metoda, sieci[ukryte]).liczba_wag for metoda in tabela["metoda"]]
        tabela.insert(2, "wagi", wagi)
        linie.append(tabela)
    podsumowanie = pd.concat(linie, ignore_index=True)
    podsumowanie["czas_s"] = zmierz_czasy(config, strojenie, podsumowanie)
    print("  pomiar czasu: gotowe")
    return wyniki, strojenie, podsumowanie, wagi_koncowe


def warstwy(config, ukryte):
    zadanie = ZADANIA[config["zadanie"]]
    return [zadanie.WEJSCIA, ukryte, zadanie.WYJSCIA]


def _strojenie(pula, config, sieci):
    prace = []
    for ukryte, siec in sieci.items():
        for metoda, siatka in config["strojenie"]["metody"].items():
            ((nazwa, wartosci),) = siatka.items()
            for wartosc in wartosci:
                for ziarno in config["strojenie"]["ziarna"]:
                    prace.append((config, ukryte, siec, metoda, {nazwa: wartosc}, ziarno))
    linie = []
    for praca, (wynik, _) in zip(prace, pula.map(_jedno_uczenie, prace)):
        _, ukryte, _, metoda, ustawienia, ziarno = praca
        ((nazwa, wartosc),) = ustawienia.items()
        najlepszy = wynik.loc[wynik["blad_wal"].idxmin()]
        linie.append((ukryte, metoda, nazwa, wartosc, ziarno, najlepszy["blad_wal"]))
    kolumny = ["ukryte", "metoda", "ustawienie", "wartosc", "ziarno", "blad_wal"]
    tabela = pd.DataFrame(linie, columns=kolumny)
    klucz = ["ukryte", "metoda", "ustawienie", "wartosc"]
    srednie = tabela.groupby(klucz, as_index=False)["blad_wal"].mean()
    najlepsze = srednie.groupby(["ukryte", "metoda"])["blad_wal"].idxmin()  # remis: pierwsze
    srednie["wybrane"] = srednie.index.isin(najlepsze)
    return srednie


def _najlepsze_ustawienia(strojenie):
    return {
        (linia["ukryte"], linia["metoda"]): {linia["ustawienie"]: linia["wartosc"]}
        for _, linia in strojenie[strojenie["wybrane"]].iterrows()
    }


def _niestrojone(config, metoda):
    """Ustawienia z pliku config.yaml, które są takie same w każdej próbie."""
    return config["strojenie"].get("stale", {}).get(metoda, {})


def _jedno_uczenie(praca):
    config, ukryte, siec, metoda, ustawienia, ziarno = praca
    ustawienia = _niestrojone(config, metoda) | ustawienia
    wyniki, _, wagi_koncowe = uruchom(
        {
            "zadanie": config["zadanie"], "siec": siec, "budzet": config["budzet"],
            "aktywacja": config.get("aktywacja", "tanh"),
            "zapis_co": config["zapis_co"], "metody": {metoda: ustawienia},
        },
        ziarna=[ziarno],
    )
    wyniki.insert(0, "ukryte", ukryte)
    # Zwykłe tablice, bo tensorów nie da się bezpiecznie przekazać między procesami.
    return wyniki, {klucz: wagi.numpy() for klucz, wagi in wagi_koncowe.items()}


def zmierz_czasy(config, strojenie, podsumowanie):
    """Czas całego budżetu dla każdego wiersza podsumowania, wszystko w jednej serii."""
    if "ukryte" not in podsumowanie:
        strojenie, podsumowanie = (t.assign(ukryte=0) for t in (strojenie, podsumowanie))
    wybrane, czasy = _najlepsze_ustawienia(strojenie), []
    for ukryte, metoda in zip(podsumowanie["ukryte"], podsumowanie["metoda"]):
        ksztalt = config.get("siec") or warstwy(config, ukryte)
        siec = siec_dla(metoda, ksztalt, config.get("aktywacja", "tanh"))
        czasy.append(_zmierz_czas(config, siec, metoda, wybrane[ukryte, metoda]))
    return czasy


def _zmierz_czas(config, siec, metoda, ustawienia):
    """Mierzy krótki kawałek uczenia i przelicza na cały budżet (w sekundach)."""
    torch.set_num_threads(1)
    probka = config.get("probka_czasu", 1000)  # ile ewaluacji mierzyć
    zadanie = ZADANIA[config["zadanie"]]()
    ustawienia = _niestrojone(config, metoda) | ustawienia
    czasy = []
    for _ in range(3):  # mediana z trzech, żeby pojedyncze zacięcie nie przeszkadzało
        przebieg = METODY[metoda](siec, zadanie, 2 * probka, torch.Generator(), **ustawienia)
        for ewaluacje, *_ in przebieg:
            if ewaluacje == probka:  # pierwsza połowa to rozgrzewka
                start = time.perf_counter()
        czasy.append(time.perf_counter() - start)
    return sorted(czasy)[1] * config["budzet"] / probka
