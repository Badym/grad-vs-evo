"""O ile szybciej uczą metody, gdy mają do dyspozycji kilka rdzeni procesora?

Ewolucja: populacja jest dzielona na równe części, a każdą ocenia osobny rdzeń.
Gradient: jest jedna sieć, więc PyTorch sam dzieli między rdzenie mnożenie macierzy.
Mierzymy tylko czas. Na wynik uczenia liczba rdzeni nie wpływa.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import torch

from src.metody import METODY
from src.siec import Siec
from src.zadania import ZADANIA

GRADIENT = ("adam", "sgd")


class PodzielonaOcena:
    """To samo zadanie, tylko populację ocenia kilka rdzeni naraz."""

    def __init__(self, zadanie, pula, rdzenie):
        self._zadanie, self._pula, self._rdzenie = zadanie, pula, rdzenie

    def __getattr__(self, nazwa):  # wszystko poza oceną jest bez zmian
        return getattr(self._zadanie, nazwa)

    def ocen(self, siec, wagi):
        czesci = self._pula.map(
            lambda czesc: self._zadanie.ocen(siec, czesc), wagi.chunk(self._rdzenie)
        )
        return torch.cat(list(czesci))


def uruchom_rdzenie(config):
    """Zwraca tabelę: sieć, metoda, liczba rdzeni, czas 1000 ewaluacji i przyspieszenie."""
    linie = []
    for opis in config["sieci"]:
        siec, zadanie = Siec(opis["siec"]), ZADANIA[opis["zadanie"]]()
        for _ in range(config["powtorzenia"]):
            # Liczby rdzeni na zmianę, żeby nagrzewanie procesora nie dotyczyło tylko jednej.
            for rdzenie in config["rdzenie"]:
                for metoda in config["metody"]:
                    czas = _zmierz(metoda, siec, zadanie, rdzenie, opis["probka"])
                    linie.append((opis["nazwa"], siec.liczba_wag, metoda, rdzenie, czas))
        print(f"  {opis['nazwa']}: gotowe")
    klucz = ["siec", "wagi", "metoda", "rdzenie"]
    pomiary = pd.DataFrame(linie, columns=[*klucz, "czas_1000_s"])
    tabela = pomiary.groupby(klucz, sort=False, as_index=False).median()
    jeden = tabela[tabela["rdzenie"] == 1].set_index(["siec", "metoda"])["czas_1000_s"]
    na_jednym = pd.MultiIndex.from_frame(tabela[["siec", "metoda"]]).map(jeden)
    tabela["przyspieszenie"] = na_jednym / tabela["czas_1000_s"]
    return pomiary, tabela


def _zmierz(metoda, siec, zadanie, rdzenie, probka):
    """Czas 1000 ewaluacji w sekundach, przeliczony z krótkiej próbki."""
    wczesniej = torch.get_num_threads()
    try:
        # Przy ewolucji każdy wątek liczy swoją część populacji na jednym rdzeniu.
        torch.set_num_threads(rdzenie if metoda in GRADIENT else 1)
        with ThreadPoolExecutor(rdzenie, initializer=torch.set_num_threads, initargs=(1,)) as pula:
            if metoda not in GRADIENT and rdzenie > 1:
                zadanie = PodzielonaOcena(zadanie, pula, rdzenie)
            generator = torch.Generator().manual_seed(0)
            for ewaluacje, *_ in METODY[metoda](siec, zadanie, 2 * probka, generator):
                if ewaluacje == probka:  # pierwsza połowa to rozgrzewka
                    start = time.perf_counter()
            return (time.perf_counter() - start) * 1000 / probka
    finally:
        torch.set_num_threads(wczesniej)
