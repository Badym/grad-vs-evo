"""Porównanie E6: autko na torze, trzy sposoby dawania punktów."""

import pandas as pd

from src.siec import Siec
from src.skalowalnosc import uruchom_strojone, wybrane_ustawienia
from src.statystyka import porownaj_metody
from src.zadania import ZADANIA
from src.zadania.autko import PUNKTY

# Te metody widzą tylko sumę punktów, więc nie robi im różnicy, kiedy punkty przychodzą.
TYLKO_WYNIK = ("ga", "es", "losowanie")


def uruchom_jazde(config):
    """Zwraca przebiegi, strojenie, podsumowanie, testy, ustawienia i końcowe wagi."""
    przebiegi, strojenia, podsumowania, testy, ustawienia, wagi = [], [], [], [], {}, {}
    # Zawsze w kolejności z PUNKTY: "koniec" korzysta z wyników policzonych dla "droga".
    for punkty in [p for p in PUNKTY if p in config["punkty"]]:
        metody = config["punkty"][punkty]
        print(f" punkty: {PUNKTY[punkty]}")
        siatki = {m: config["strojenie"]["metody"][m] for m in metody}
        wyniki, strojenie, tabela, koncowe = uruchom_strojone(
            config
            | {
                "zadanie": f"autko_{punkty}",
                "strojenie": config["strojenie"] | {"metody": siatki},
            }
        )
        wybrane = wybrane_ustawienia(strojenie)
        if punkty == "koniec" and przebiegi:
            # Reszta metod uczyłaby się dokładnie tak samo jak przy punktach za drogę.
            droga, tabela_drogi = przebiegi[0], podsumowania[0]
            dolozone = droga[droga["metoda"].isin(TYLKO_WYNIK)]
            wyniki = pd.concat([wyniki, dolozone], ignore_index=True)
            tabela = pd.concat([tabela, tabela_drogi[tabela_drogi["metoda"].isin(TYLKO_WYNIK)]])
            wybrane |= {m: u for (_, m), u in ustawienia.items() if m in TYLKO_WYNIK}
            koncowe |= {(m, z): w for (p, m, z), w in wagi.items() if m in TYLKO_WYNIK}
        stale = config["strojenie"].get("stale", {})
        ustawienia |= {(punkty, m): stale.get(m, {}) | u for m, u in wybrane.items()}
        wagi |= {(punkty, *klucz): w for klucz, w in koncowe.items()}
        tabela = tabela.assign(
            do_mety=[_do_mety(config, punkty, m, koncowe) for m in tabela["metoda"]]
        )
        # Tory do nauki są w każdym powtórzeniu nowe, więc powtórzenia są niezależne
        # i zwykły test Wilcoxona wystarcza.
        test = porownaj_metody(wyniki, 1, 1).drop(columns="p_z_poprawka", errors="ignore")
        zebrane = (przebiegi, wyniki), (strojenia, strojenie), (podsumowania, tabela), (testy, test)
        for lista, nowa in zebrane:
            lista.append(nowa.drop(columns="punkty", errors="ignore"))
            lista[-1].insert(0, "punkty", punkty)
    tabele = [pd.concat(t, ignore_index=True) for t in (przebiegi, strojenia, podsumowania, testy)]
    return *tabele, ustawienia, wagi


def _do_mety(config, punkty, metoda, wagi):
    """Średnio na jakiej części torów z egzaminu autko dojechało do mety."""
    siec, zadanie = Siec(config["siec"]), ZADANIA[f"autko_{punkty}"]()
    wyniki = [zadanie.do_mety(siec, wagi[metoda, z]) for z in range(config["powtorzenia"])]
    return sum(wyniki) / len(wyniki)
