"""Czy różnica między metodami jest prawdziwa, czy to przypadek?"""

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon


def porownaj_metody(wyniki, ile_nauki, ile_testu):
    """Porównuje trafność każdej pary metod na tych samych podziałach danych.

    Dwa testy; p poniżej 0,05 zwykle uznaje się za różnicę istotną:
    - Wilcoxona: zakłada, że powtórzenia są niezależne,
    - t z poprawką (Nadeau, Bengio 2003): uwzględnia, że każde powtórzenie dzieli
      te same dane, więc powtórzenia są do siebie podobne. Jest ostrożniejszy.
    """
    wybrane = wyniki.loc[wyniki.groupby(["metoda", "ziarno"])["blad_wal"].idxmin()]
    tabela = wybrane.pivot(index="ziarno", columns="metoda", values="trafnosc")
    metody = list(wyniki["metoda"].unique())
    linie = []
    for nr, a in enumerate(metody):
        for b in metody[nr + 1 :]:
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
    return pd.DataFrame(linie)


def _t_z_poprawka(roznice, test_do_nauki):
    ile = len(roznice)
    wariancja = roznice.var(ddof=1)
    if wariancja == 0:
        return 1.0 if roznice.mean() == 0 else 0.0
    wynik = roznice.mean() / np.sqrt((1 / ile + test_do_nauki) * wariancja)
    return 2 * t.sf(abs(wynik), ile - 1)
