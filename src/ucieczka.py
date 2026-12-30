"""Porównanie E9: robot w labiryncie, z pułapką po drodze albo bez niej."""

import pandas as pd

from src.siec import Siec
from src.skalowalnosc import uruchom_strojone
from src.statystyka import porownaj_metody
from src.zadania import ZADANIA

LABIRYNTY = {"prosty": "Bez pułapki", "pulapka": "Z pułapką"}


def uruchom_labirynty(config):
    """Zwraca przebiegi, strojenie, podsumowanie, testy i końcowe wagi."""
    zebrane, wagi = ([], [], [], []), {}
    for rodzaj in config["labirynty"]:
        print(f" labirynt: {LABIRYNTY[rodzaj]}")
        wyniki, strojenie, tabela, koncowe = uruchom_strojone(
            config | {"zadanie": f"labirynt_{rodzaj}"}
        )
        tabela["inne_starty"] = [_inne_starty(config, rodzaj, m, koncowe) for m in tabela["metoda"]]
        # Każde powtórzenie to nowy labirynt, więc wystarcza zwykły test Wilcoxona.
        testy = porownaj_metody(wyniki, 1, 1).drop(columns="p_z_poprawka", errors="ignore")
        for lista, nowa in zip(zebrane, (wyniki, strojenie, tabela, testy)):
            nowa.insert(0, "labirynt", rodzaj)
            lista.append(nowa)
        wagi |= {(rodzaj, *klucz): w for klucz, w in koncowe.items()}
    return *(pd.concat(lista, ignore_index=True) for lista in zebrane), wagi


def _inne_starty(config, rodzaj, metoda, wagi):
    """Jak często robot dochodzi do mety, gdy rusza z trochę innego miejsca niż w nauce."""
    siec, zadanie = Siec(config["siec"]), ZADANIA[f"labirynt_{rodzaj}"]
    wyniki = [zadanie(z).inne_starty(siec, wagi[metoda, z]) for z in range(config["powtorzenia"])]
    return sum(wyniki) / len(wyniki)
