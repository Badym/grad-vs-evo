"""Wszystkie wykresy w jednym stylu. Metoda ma zawsze ten sam kolor."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, NullLocator  # noqa: E402

STYL = {
    "adam": ("Gradient (Adam)", "#257de0"),
    "ga": ("Ewolucja (algorytm genetyczny)", "#f47230"),
}
TEKST, TEKST_CICHY, SIATKA = "#191919", "#666666", "#e4e4e4"


def wykres_bledu(wyniki, podsumowanie, tytul, sciezka):
    """Błąd względem liczby ewaluacji: mediana i środkowa połowa powtórzeń.

    Kropka pokazuje, kiedy (mediana) metoda rozwiązała zadanie.
    """
    momenty = podsumowanie.set_index("metoda")["ewaluacje_do_rozwiazania"]
    rys, os = plt.subplots(figsize=(8, 4.8), dpi=160, layout="constrained")

    for metoda, dane in wyniki.groupby("metoda", sort=False):
        nazwa, kolor = STYL[metoda]
        kwantyle = dane.groupby("ewaluacje")["blad"].quantile([0.25, 0.5, 0.75])
        kwantyle = kwantyle.unstack()
        os.fill_between(
            kwantyle.index, kwantyle[0.25], kwantyle[0.75],
            color=kolor, alpha=0.12, linewidth=0,
        )
        os.plot(kwantyle.index, kwantyle[0.5], color=kolor, linewidth=2, label=nazwa)
        if momenty[metoda] > 0:  # puste, gdy metoda nie rozwiązała zadania
            y = np.interp(momenty[metoda], kwantyle.index, kwantyle[0.5])
            os.plot(
                momenty[metoda], y, "o", color=kolor, markersize=10,
                markeredgecolor="white", markeredgewidth=2, clip_on=False, zorder=5,
            )

    powtorzenia = wyniki["ziarno"].nunique()
    os.set_yscale("log")
    os.set_xlim(0, wyniki["ewaluacje"].max())
    os.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
    os.yaxis.set_major_formatter(LogFormatterMathtext())
    os.yaxis.set_minor_locator(NullLocator())
    os.set_xlabel("Liczba ewaluacji (przejść sieci w przód)", color=TEKST_CICHY)
    os.set_ylabel("Błąd (skala logarytmiczna)", color=TEKST_CICHY)
    os.set_title(
        f"Linia: mediana z {powtorzenia} powtórzeń, pas: środkowa połowa wyników, "
        "kropka: zadanie rozwiązane",
        loc="left", fontsize=9.5, color=TEKST_CICHY,
    )
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)

    os.grid(axis="y", color=SIATKA, linewidth=0.8)
    os.set_axisbelow(True)
    os.spines[["top", "right", "left"]].set_visible(False)
    os.spines["bottom"].set_color(SIATKA)
    os.tick_params(colors=TEKST_CICHY, length=0)
    os.legend(frameon=False, labelcolor=TEKST)

    rys.savefig(sciezka)
    plt.close(rys)
