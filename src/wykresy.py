"""Wszystkie wykresy w jednym stylu. Metoda ma zawsze ten sam kolor."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FuncFormatter,
    LogFormatterMathtext,
    MaxNLocator,
    NullLocator,
    PercentFormatter,
)

from src.siec import Siec  # noqa: E402
from src.zadania import ZADANIA  # noqa: E402

STYL = {
    "adam": ("Gradient (Adam)", "#257de0"),
    "ga": ("Ewolucja (algorytm genetyczny)", "#f47230"),
}
GRUPY = [("grupa 0", "#00b894", "o"), ("grupa 1", "#6a4ce2", "^")]
TEKST, TEKST_CICHY, SIATKA = "#191919", "#666666", "#e4e4e4"


def wykres_bledu(wyniki, podsumowanie, tytul, sciezka):
    """Błąd na danych uczących względem liczby ewaluacji."""
    rys, os = _przebieg(wyniki, "blad", tytul, podsumowanie)
    os.set_yscale("log")
    os.yaxis.set_major_formatter(LogFormatterMathtext())
    os.yaxis.set_minor_locator(NullLocator())
    os.set_ylabel("Błąd na danych uczących (skala log.)", color=TEKST_CICHY)
    os.legend(frameon=False, labelcolor=TEKST, loc="best")
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_trafnosci(wyniki, tytul, sciezka):
    """Trafność na danych testowych względem liczby ewaluacji."""
    rys, os = _przebieg(wyniki, "trafnosc", tytul)
    os.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    os.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    os.set_ylabel("Trafność na danych testowych", color=TEKST_CICHY)
    os.legend(frameon=False, labelcolor=TEKST, loc="lower right")
    rys.savefig(sciezka)
    plt.close(rys)


def _przebieg(wyniki, kolumna, tytul, podsumowanie=None):
    """Linia: mediana, pas: środkowa połowa powtórzeń, kropka: zadanie rozwiązane."""
    momenty = {}
    opis_kropki = ""
    if podsumowanie is not None:
        momenty = podsumowanie.set_index("metoda")["ewaluacje_do_rozwiazania"]
        opis_kropki = ", kropka: zadanie rozwiązane"
    rys, os = plt.subplots(figsize=(8, 4.8), dpi=160, layout="constrained")

    for metoda, dane in wyniki.groupby("metoda", sort=False):
        nazwa, kolor = STYL[metoda]
        kwantyle = dane.groupby("ewaluacje")[kolumna].quantile([0.25, 0.5, 0.75])
        kwantyle = kwantyle.unstack()
        os.fill_between(
            kwantyle.index, kwantyle[0.25], kwantyle[0.75],
            color=kolor, alpha=0.12, linewidth=0,
        )
        os.plot(kwantyle.index, kwantyle[0.5], color=kolor, linewidth=2, label=nazwa)
        if momenty.get(metoda, 0) > 0:  # puste, gdy metoda nie rozwiązała zadania
            y = np.interp(momenty[metoda], kwantyle.index, kwantyle[0.5])
            os.plot(
                momenty[metoda], y, "o", color=kolor, markersize=10,
                markeredgecolor="white", markeredgewidth=2, clip_on=False, zorder=5,
            )

    powtorzenia = wyniki["ziarno"].nunique()
    os.set_xlim(0, wyniki["ewaluacje"].max())
    os.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
    os.set_xlabel("Liczba ewaluacji (przejść sieci w przód)", color=TEKST_CICHY)
    os.set_title(
        f"Linia: mediana z {powtorzenia} powtórzeń, pas: środkowa połowa wyników"
        f"{opis_kropki}",
        loc="left", fontsize=9.5, color=TEKST_CICHY,
    )
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)

    os.grid(axis="y", color=SIATKA, linewidth=0.8)
    os.set_axisbelow(True)
    os.spines[["top", "right", "left"]].set_visible(False)
    os.spines["bottom"].set_color(SIATKA)
    os.tick_params(colors=TEKST_CICHY, length=0)
    return rys, os


def mapa_podzialu(wagi_do_mapy, config, sciezka):
    """Jak sieć dzieli płaszczyznę na dwie grupy w kolejnych momentach uczenia.

    Działa dla zadań z dwoma wejściami. Pokazuje pierwsze powtórzenie (ziarno 0).
    """
    siec = Siec(config["siec"])
    zadanie = ZADANIA[config["zadanie"]](0)
    metody, momenty = list(config["metody"]), config["mapa"]

    lewy, dolny = (zadanie.x.min(dim=0).values - 0.3).tolist()
    prawy, gorny = (zadanie.x.max(dim=0).values + 0.3).tolist()
    os_x, os_y = torch.linspace(lewy, prawy, 200), torch.linspace(dolny, gorny, 200)
    siatka = torch.cartesian_prod(os_y, os_x).flip(1)  # kolumny: x, y

    rys, pola = plt.subplots(
        len(metody), len(momenty), figsize=(2.6 * len(momenty), 2.5 * len(metody) + 0.9),
        dpi=160, layout="constrained", squeeze=False, sharex=True, sharey=True,
    )
    for wiersz, metoda in zip(pola, metody):
        for pole, moment in zip(wiersz, momenty):
            wagi = wagi_do_mapy[metoda, moment]
            wynik = siec.policz(wagi, siatka).reshape(200, 200)
            pole.contourf(
                os_x, os_y, wynik, levels=[-np.inf, 0, np.inf],
                colors=[GRUPY[0][1], GRUPY[1][1]], alpha=0.16,
            )
            pole.contour(os_x, os_y, wynik, levels=[0], colors=[TEKST], linewidths=1.5)
            for numer, (nazwa, kolor, znak) in enumerate(GRUPY):
                punkty = zadanie.x[zadanie.y[:, 0] == numer]
                pole.scatter(
                    punkty[:, 0], punkty[:, 1], s=16, color=kolor, marker=znak,
                    edgecolors="white", linewidths=0.4, label=nazwa,
                )
            _, test = zadanie.trafnosc(siec, wagi)
            opis = f"{moment} ewaluacji: {test:.1%}".replace(".", ",")
            pole.set_title(opis, fontsize=9.5, color=TEKST)
            pole.set(xticks=[], yticks=[])
            pole.spines[:].set_color(SIATKA)
        wiersz[0].set_ylabel(STYL[metoda][0].replace(" (", "\n("), color=TEKST)

    rys.suptitle(
        "Jak sieć dzieli punkty w trakcie uczenia (w tytułach: trafność na danych testowych)",
        x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=TEKST,
    )
    uchwyty, nazwy = pola[0][0].get_legend_handles_labels()
    rys.legend(
        uchwyty, nazwy, loc="outside lower left", ncols=2, frameon=False,
        labelcolor=TEKST, markerscale=1.6,
    )
    rys.savefig(sciezka)
    plt.close(rys)
