"""Zbiorczy wynik: te same metody na wielu zbiorach naraz. Korzysta z gotowych porównań."""

import pandas as pd

from src.statystyka import porownaj_na_zbiorach


def uruchom_zbiorcze(config, porownania):
    """Zwraca tabelę (zbiór, metoda, trafność, miejsce) i porównanie każdej pary metod."""
    trafnosci = pd.DataFrame(
        {zbior["nazwa"]: _srednie(zbior, porownania) for zbior in config["zbiory"]}
    ).T.reindex(columns=config["metody"])
    if trafnosci.isna().any(axis=None):
        raise ValueError("w którymś porównaniu brakuje metody")
    miejsca, p, krytyczna = porownaj_na_zbiorach(trafnosci)

    linie = [
        (zbior, metoda, trafnosci.loc[zbior, metoda], miejsca.loc[zbior, metoda])
        for zbior in trafnosci.index
        for metoda in trafnosci.columns
    ]
    tabela = pd.DataFrame(linie, columns=["zbior", "metoda", "trafnosc_srednia", "miejsce"])

    srednie, pary = miejsca.mean(), []
    for nr, a in enumerate(srednie.index):
        for b in srednie.index[nr + 1 :]:
            roznica = abs(srednie[a] - srednie[b])
            pary.append((a, b, srednie[a], srednie[b], roznica, krytyczna, roznica > krytyczna))
    kolumny = [
        "metoda_a", "metoda_b", "srednie_miejsce_a", "srednie_miejsce_b", "roznica",
        "roznica_krytyczna", "istotna",
    ]
    return tabela, pd.DataFrame(pary, columns=kolumny).assign(p_friedmana=p)


def _srednie(zbior, porownania):
    """Średnia trafność na teście każdej metody w jednym gotowym porównaniu."""
    tabela = pd.read_csv(porownania / zbior["porownanie"] / "podsumowanie.csv")
    if "ukryte" in zbior:  # porównanie z wieloma wielkościami sieci: bierzemy jedną
        tabela = tabela[tabela["ukryte"] == zbior["ukryte"]]
    return tabela.set_index("metoda")["trafnosc_srednia"]
