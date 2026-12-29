"""Skalowalność: to samo zadanie, coraz większa sieć.

Dla każdej wielkości sieci:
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
from src.metody import METODY
from src.siec import Siec
from src.zadania import ZADANIA

PROCESY = 5  # ile powtórzeń liczyć naraz (każde na jednym rdzeniu)


def uruchom_skalowalnosc(config):
    """Zwraca przebiegi uczenia, tabelę strojenia i podsumowanie."""
    sieci = {ukryte: warstwy(config, ukryte) for ukryte in config["ukryte"]}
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
        wyniki = pd.concat(pula.map(_jedno_uczenie, prace), ignore_index=True)
        print("  porównanie: gotowe")

    linie = []
    for ukryte, dane in wyniki.groupby("ukryte"):
        siec = Siec(sieci[ukryte])
        tabela = podsumuj(dane, config["prog"])
        tabela["czas_s"] = [
            _zmierz_czas(config, siec, metoda, wybrane[ukryte, metoda])
            for metoda in tabela["metoda"]
        ]
        tabela.insert(1, "ukryte", ukryte)
        tabela.insert(2, "wagi", siec.liczba_wag)
        linie.append(tabela)
    print("  pomiar czasu: gotowe")
    return wyniki, strojenie, pd.concat(linie, ignore_index=True)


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
    for praca, wynik in zip(prace, pula.map(_jedno_uczenie, prace)):
        _, ukryte, _, metoda, ustawienia, ziarno = praca
        ((nazwa, wartosc),) = ustawienia.items()
        najlepszy = wynik.loc[wynik["blad_wal"].idxmin()]
        linie.append((ukryte, metoda, nazwa, wartosc, ziarno, najlepszy["blad_wal"]))
    kolumny = ["ukryte", "metoda", "ustawienie", "wartosc", "ziarno", "blad_wal"]
    tabela = pd.DataFrame(linie, columns=kolumny)
    klucz = ["ukryte", "metoda", "ustawienie", "wartosc"]
    srednie = tabela.groupby(klucz, as_index=False)["blad_wal"].mean()
    najmniejszy = srednie.groupby(["ukryte", "metoda"])["blad_wal"].transform("min")
    srednie["wybrane"] = srednie["blad_wal"] == najmniejszy
    return srednie


def _najlepsze_ustawienia(strojenie):
    return {
        (linia["ukryte"], linia["metoda"]): {linia["ustawienie"]: linia["wartosc"]}
        for _, linia in strojenie[strojenie["wybrane"]].iterrows()
    }


def _jedno_uczenie(praca):
    config, ukryte, siec, metoda, ustawienia, ziarno = praca
    wyniki, _, _ = uruchom(
        {
            "zadanie": config["zadanie"], "siec": siec, "budzet": config["budzet"],
            "zapis_co": config["zapis_co"], "metody": {metoda: ustawienia},
        },
        ziarna=[ziarno],
    )
    wyniki.insert(0, "ukryte", ukryte)
    return wyniki


def _zmierz_czas(config, siec, metoda, ustawienia, probka=1000):
    """Mierzy krótki kawałek uczenia i przelicza na cały budżet (w sekundach)."""
    torch.set_num_threads(1)
    zadanie = ZADANIA[config["zadanie"]]()
    czasy = []
    for _ in range(3):  # mediana z trzech, żeby pojedyncze zacięcie nie przeszkadzało
        przebieg = METODY[metoda](siec, zadanie, 2 * probka, torch.Generator(), **ustawienia)
        for ewaluacje, *_ in przebieg:
            if ewaluacje == probka:  # pierwsza połowa to rozgrzewka
                start = time.perf_counter()
        czasy.append(time.perf_counter() - start)
    return sorted(czasy)[1] * config["budzet"] / probka
