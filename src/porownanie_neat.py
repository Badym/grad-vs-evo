"""NEAT na zadaniach z E1 i E2: czy sam znajdzie mniejszą sieć niż ta dobrana ręcznie?

Zadanie, budżet, powtórzenia i ziarna strojenia są czytane z gotowych porównań, więc NEAT
dostaje dokładnie te same warunki co pozostałe metody. Ich wyników nie liczymy od nowa.
"""

import pandas as pd
import yaml

from src.siec import Siec
from src.siec_neat import SiecNeat
from src.skalowalnosc import uruchom_strojone
from src.statystyka import porownaj_metody
from src.zadania import ZADANIA


def uruchom_neat(config, porownania, results):
    """Zwraca przebiegi, strojenie, podsumowanie, rozmiary sieci, testy i końcowe wagi."""
    przebiegi, strojenia, podsumowania, rozmiary, testy, wagi = [], [], [], [], [], {}
    for nazwa in config["porownania"]:
        wzor = wczytaj_ustawienia(porownania, nazwa)
        wyniki, strojenie, tabela, koncowe = uruchom_strojone(
            wzor | {"strojenie": wzor["strojenie"] | {"metody": {"neat": config["neat"]}}}
        )
        rozmiar = _rozmiary(wzor["siec"], koncowe)
        # „wagi” to w tabeli wielkość sieci, więc dla NEAT mediana z powtórzeń.
        tabela["wagi"] = rozmiar["wagi"].median()
        tabela["ukryte_neurony"] = rozmiar["ukryte"].median()
        tabela["wagi_recznej_sieci"] = Siec(wzor["siec"]).liczba_wag
        test = _porownaj_z_innymi(wyniki, wzor, results / nazwa / "przebieg.csv")
        wagi |= {(nazwa, ziarno): w for (_, ziarno), w in koncowe.items()}
        for lista, t in (
            (przebiegi, wyniki), (strojenia, strojenie), (podsumowania, tabela),
            (rozmiary, rozmiar), (testy, test),
        ):
            t.insert(0, "zadanie", nazwa)
            lista.append(t)
        print(f"  {nazwa}: gotowe")
    tabele = [
        pd.concat(lista, ignore_index=True)
        for lista in (przebiegi, strojenia, podsumowania, rozmiary, testy)
    ]
    return *tabele, wagi


def wczytaj_ustawienia(porownania, nazwa):
    tekst = (porownania / nazwa / "config.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(tekst)


def _rozmiary(warstwy, koncowe):
    siec = SiecNeat(warstwy)
    linie = [
        (ziarno, siec.ile_wag(w).item(), siec.ile_ukrytych(w))
        for (_, ziarno), w in koncowe.items()
    ]
    return pd.DataFrame(linie, columns=["ziarno", "wagi", "ukryte"])


def _porownaj_z_innymi(wyniki, wzor, plik):
    """NEAT z każdą z pozostałych metod, na tych samych podziałach danych."""
    if not plik.exists():
        raise FileNotFoundError(f"brak {plik}: najpierw uruchom to porównanie")
    zadanie = ZADANIA[wzor["zadanie"]]()
    inne = pd.read_csv(plik)
    inne = inne[inne["metoda"].isin(wzor["strojenie"]["metody"])]
    razem = pd.concat([wyniki, inne], ignore_index=True)
    test = porownaj_metody(razem, len(zadanie.x), len(zadanie.x_test), wzgledem="neat")
    if zadanie.x_test is zadanie.x:  # sieć widziała wszystkie przykłady, nie ma czego testować
        test["p_wilcoxon"] = test["p_z_poprawka"] = float("nan")
    elif zadanie.nowe_punkty(1, 0) is not None:  # każde powtórzenie ma zupełnie nowe dane
        test["p_z_poprawka"] = float("nan")
    return test
