"""Czy różnica między metodami jest prawdziwa, czy to przypadek?"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, mannwhitneyu, studentized_range, t, wilcoxon


def porownaj_metody(wyniki, ile_nauki, ile_testu, wzgledem=None):
    """Porównuje trafność każdej pary metod na tych samych podziałach danych.
    Z podaną metodą `wzgledem` porównuje tylko ją z każdą z pozostałych.

    Dwa testy; p poniżej 0,05 zwykle uznaje się za różnicę istotną:
    - Wilcoxona: zakłada, że powtórzenia są niezależne,
    - t z poprawką (Nadeau, Bengio 2003): uwzględnia, że każde powtórzenie dzieli
      te same dane, więc powtórzenia są do siebie podobne. Jest ostrożniejszy.
    Oba p są już po poprawce Holma, bo przy wielu parach łatwiej o przypadkową różnicę.
    """
    wybrane = wyniki.loc[wyniki.groupby(["metoda", "ziarno"])["blad_wal"].idxmin()]
    tabela = wybrane.pivot(index="ziarno", columns="metoda", values="trafnosc")
    metody = list(wyniki["metoda"].unique())
    linie = []
    for nr, a in enumerate(metody):
        for b in metody[nr + 1 :]:
            if wzgledem and wzgledem not in (a, b):
                continue
            # Zaokrąglenie, żeby np. 29/30 - 29/30 było dokładnym zerem.
            roznice = (tabela[a] - tabela[b]).round(9)
            linie.append(
                {
                    "metoda_a": a,
                    "metoda_b": b,
                    "srednia_roznica": roznice.mean(),
                    "a_lepsza": (roznice > 0).sum(),
                    "b_lepsza": (roznice < 0).sum(),
                    "remis": (roznice == 0).sum(),
                    "p_wilcoxon": wilcoxon(roznice).pvalue if roznice.any() else 1.0,
                    "p_z_poprawka": _t_z_poprawka(roznice, ile_testu / ile_nauki),
                }
            )
    testy = pd.DataFrame(linie)
    if testy.empty:  # jedna metoda, więc nie ma żadnej pary
        return testy
    for kolumna in ("p_wilcoxon", "p_z_poprawka"):
        testy[kolumna] = _holm(testy[kolumna])
    return testy


def porownaj_osobne_nauki(wyniki, kolumna):
    """Porównuje pary metod, gdy każda nauka jest osobna i nic nie łączy ich w pary.

    Test Manna-Whitneya, p po poprawce Holma. `a_lepsza` to część par nauk, w których
    metoda a miała więcej (remis liczy się za pół).
    """
    grupy = {m: dane[kolumna] for m, dane in wyniki.groupby("metoda", sort=False)}
    linie = []
    for a, b in combinations(grupy, 2):
        test = mannwhitneyu(grupy[a], grupy[b], alternative="two-sided")
        linie.append({
            "miara": kolumna, "metoda_a": a, "metoda_b": b,
            "srednia_roznica": grupy[a].mean() - grupy[b].mean(),
            "a_lepsza": test.statistic / (len(grupy[a]) * len(grupy[b])), "p": test.pvalue,
        })
    testy = pd.DataFrame(linie)
    testy["p"] = _holm(testy["p"])
    return testy


def _holm(p):
    """Najmniejsze p mnoży przez liczbę par, następne przez o jeden mniej i tak dalej."""
    rosnaco = p.sort_values()
    return (rosnaco * np.arange(len(p), 0, -1)).cummax().clip(upper=1)


def _t_z_poprawka(roznice, test_do_nauki):
    ile = len(roznice)
    wariancja = roznice.var(ddof=1)
    if wariancja == 0:
        return 1.0 if roznice.mean() == 0 else 0.0
    wynik = roznice.mean() / np.sqrt((1 / ile + test_do_nauki) * wariancja)
    return 2 * t.sf(abs(wynik), ile - 1)


def porownaj_na_zbiorach(trafnosci):
    """Porównuje metody na wielu zbiorach naraz (Demšar 2006).

    trafnosci: jeden wiersz to zbiór, jedna kolumna to metoda. Zwraca:
    - miejsca metod na każdym zbiorze (1 to najlepsza, przy remisie średnia miejsc),
    - p testu Friedmana: czy metody w ogóle się różnią,
    - różnicę krytyczną Nemenyiego: o tyle muszą się różnić średnie miejsca dwóch metod,
      żeby uznać jedną za lepszą.
    """
    miejsca = trafnosci.round(9).rank(axis=1, ascending=False)
    p = friedmanchisquare(*trafnosci.round(9).to_numpy().T).pvalue
    zbiory, metody = trafnosci.shape
    q = studentized_range.ppf(0.95, metody, np.inf) / np.sqrt(2)
    return miejsca, p, q * np.sqrt(metody * (metody + 1) / (6 * zbiory))
