"""Wszystkie wykresy w jednym stylu. Metoda ma zawsze ten sam kolor."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FuncFormatter,
    LogFormatterMathtext,
    LogLocator,
    MaxNLocator,
    NullLocator,
    PercentFormatter,
)

from src.siec import Siec  # noqa: E402
from src.zadania import ZADANIA  # noqa: E402

STYL = {
    "adam": ("Gradient (Adam)", "#257de0"),
    "adam_zastepczy": ("Gradient zastępczy (Adam)", "#a8328f"),
    "ga": ("Ewolucja (algorytm genetyczny)", "#f47230"),
    "es": ("Strategia ewolucyjna", "#8a6d00"),
}
GRUPY = [("grupa 0", "#00b894", "o"), ("grupa 1", "#6a4ce2", "^")]
ZNAKI_KLAS = [("#00b894", "o"), ("#6a4ce2", "^"), ("#f2a600", "s")]
NIEBIESKI = LinearSegmentedColormap.from_list(
    "niebieski", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0f4a96"]
)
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


def wykres_walidacji(wyniki, tytul, sciezka):
    """Błąd na próbnym egzaminie. Gdy zaczyna rosnąć, sieć się przeucza."""
    rys, os = _przebieg(wyniki, "blad_wal", tytul)
    os.set_ylim(bottom=0)
    os.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}".replace(".", ",")))
    os.set_ylabel("Błąd na danych walidacyjnych", color=TEKST_CICHY)
    os.legend(frameon=False, labelcolor=TEKST, loc="best")
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_pomylek(wagi_koncowe, config, sciezka):
    """Co sieć odpowiadała dla każdej prawdziwej klasy, razem ze wszystkich powtórzeń."""
    siec = Siec(config["siec"], config.get("aktywacja", "tanh"))
    rodzaj = ZADANIA[config["zadanie"]]
    metody, klasy = list(config["metody"]), rodzaj.KLASY
    duzo = len(klasy) > 5  # wtedy krótsze liczby, bez zer i mniejszym drukiem
    bok = 5.6 if duzo else 4.6
    rys, pola = plt.subplots(
        1, len(metody), figsize=(bok * len(metody), bok - 0.2), dpi=160,
        layout="constrained", squeeze=False,
    )
    for pole, metoda in zip(pola[0], metody):
        ile = np.zeros((len(klasy), len(klasy)))
        for ziarno in range(config["powtorzenia"]):
            zadanie = rodzaj(ziarno)
            wagi = wagi_koncowe[metoda, ziarno]
            odpowiedzi = zadanie.odpowiedzi(siec, wagi, zadanie.x_test)
            np.add.at(ile, (zadanie.y_test.numpy(), odpowiedzi.numpy()), 1)
        udzial = ile / ile.sum(axis=1, keepdims=True)
        pole.imshow(udzial, cmap=NIEBIESKI, vmin=0, vmax=1)
        for wiersz, kolumna in np.ndindex(udzial.shape):
            wartosc = udzial[wiersz, kolumna]
            napis = f"{wartosc:.1%}".replace(".", ",")
            if duzo:
                napis = f"{wartosc:.0%}" if wartosc >= 0.01 else ""
            pole.text(
                kolumna, wiersz, napis, ha="center", va="center",
                color="white" if wartosc > 0.5 else TEKST, fontsize=8 if duzo else 11,
            )
        pole.set_xticks(range(len(klasy)), klasy, rotation=45 if duzo else 0)
        pole.set_yticks(range(len(klasy)), klasy)
        pole.set_xlabel("Odpowiedź sieci", color=TEKST_CICHY)
        pole.set_ylabel("Prawdziwa klasa", color=TEKST_CICHY)
        pole.set_title(STYL[metoda][0], fontsize=11, color=TEKST)
        pole.tick_params(colors=TEKST_CICHY, length=0)
        pole.spines[:].set_visible(False)
    rys.suptitle(
        f"Kogo sieć z kim myli (dane testowe, {config['powtorzenia']} powtórzeń)",
        x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEKST,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def rysuj_pomylki(pole, siec, wagi, zadanie):
    """Dane testowe na dwóch wybranych cechach, z zaznaczonymi pomyłkami sieci."""
    a, b = zadanie.NA_RYSUNKU
    nauka, test = zadanie.surowe[zadanie.numery["nauka"]], zadanie.surowe[zadanie.numery["test"]]
    pole.scatter(nauka[:, a], nauka[:, b], s=14, color=SIATKA, label="dane do nauki")
    for numer, (nazwa, (kolor, znak)) in enumerate(zip(zadanie.KLASY, ZNAKI_KLAS)):
        swoje = test[zadanie.y_test == numer]
        pole.scatter(
            swoje[:, a], swoje[:, b], s=44, color=kolor, marker=znak,
            edgecolors="white", linewidths=0.6, label=nazwa,
        )
    zle = zadanie.odpowiedzi(siec, wagi, zadanie.x_test) != zadanie.y_test
    pole.scatter(
        test[zle, a], test[zle, b], s=150, facecolors="none",
        edgecolors="#dc3c3d", linewidths=1.6,
    )
    pole.set_xlabel(zadanie.CECHY[a], color=TEKST_CICHY, fontsize=9)
    pole.set_ylabel(zadanie.CECHY[b], color=TEKST_CICHY, fontsize=9)
    pole.tick_params(colors=TEKST_CICHY, length=0, labelsize=8)
    pole.spines[:].set_color(SIATKA)
    pole.legend(frameon=False, fontsize=8, labelcolor=TEKST, loc="upper left")


def rysuj_obrazki(rysunek, siec, wagi, zadanie, wiersze=4, kolumny=6):
    """Kilka obrazków testowych, a nad każdym odpowiedź sieci."""
    ile = wiersze * kolumny
    odpowiedzi = zadanie.odpowiedzi(siec, wagi, zadanie.x_test)
    # Co któryś obrazek, bo dane testowe są ułożone klasami.
    numery = torch.linspace(0, len(zadanie.x_test) - 1, ile).long()
    # Wszystkie obrazki są na jednym polu: tak rysuje się dużo szybciej.
    bok_y, bok_x = zadanie.OBRAZEK
    # Odstępy, a nad obrazkiem miejsce na napis.
    krok_y, krok_x = 1.5 * bok_y, 1.1875 * bok_x
    druk = 11 if max(map(len, zadanie.KLASY)) < 3 else 8
    pole = rysunek.subplots()
    for nr, numer in enumerate(numery):
        y, x = nr // kolumny * krok_y, nr % kolumny * krok_x
        odpowiedz, prawda = odpowiedzi[numer].item(), zadanie.y_test[numer].item()
        dobrze = odpowiedz == prawda
        ramka = (x, x + bok_x, y + bok_y, y)
        pole.imshow(
            zadanie.x_test[numer].reshape(zadanie.OBRAZEK).numpy(), cmap="Greys",
            vmin=0, vmax=1, extent=ramka, interpolation="nearest",
        )
        pole.add_patch(
            Rectangle(
                (x, y), bok_x, bok_y, fill=False, linewidth=1 if dobrze else 2,
                edgecolor=SIATKA if dobrze else "#dc3c3d",
            )
        )
        pole.text(
            x + bok_x / 2, y - bok_y / 16, zadanie.KLASY[odpowiedz] + ("" if dobrze else " ✗"),
            ha="center", va="bottom", fontsize=druk, color=TEKST if dobrze else "#dc3c3d",
            fontweight="normal" if dobrze else "bold",
        )
    pole.set_xlim(-bok_x / 16, kolumny * krok_x - bok_x / 8)
    pole.set_ylim((wiersze * 1.5 - 7 / 16) * bok_y, -7 / 16 * bok_y)
    pole.set_axis_off()


def wykres_obrazkow(wagi_koncowe, config, sciezka):
    """Odpowiedzi każdej metody na te same obrazki testowe (pierwsze powtórzenie)."""
    siec = Siec(config["siec"], config.get("aktywacja", "tanh"))
    zadanie, metody = ZADANIA[config["zadanie"]](0), list(config["metody"])
    rys = plt.figure(figsize=(4.6 * len(metody), 4.6), dpi=160, layout="constrained")
    for czesc, metoda in zip(rys.subfigures(1, len(metody), squeeze=False)[0], metody):
        wagi = wagi_koncowe[metoda, 0]
        _, test = zadanie.trafnosc(siec, wagi)
        rysuj_obrazki(czesc, siec, wagi, zadanie)
        opis = f"{STYL[metoda][0]}: {test:.1%}".replace(".", ",")
        czesc.suptitle(opis, fontsize=11, color=TEKST)
    rys.suptitle(
        "Odpowiedzi sieci na rysunki, których nie widziały (czerwony krzyżyk to pomyłka)",
        x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEKST,
    )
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


def wykres_skalowalnosci(wyniki, podsumowanie, tytul, sciezka):
    """Trafność na teście względem wielkości sieci."""
    wybrane = wyniki.loc[wyniki.groupby(["ukryte", "metoda", "ziarno"])["blad_wal"].idxmin()]
    kwantyle = wybrane.groupby(["metoda", "ukryte"])["trafnosc"].quantile([0.25, 0.5, 0.75])
    kwantyle = kwantyle.unstack()
    wagi = podsumowanie.drop_duplicates("ukryte").set_index("ukryte")["wagi"]
    rys, os = _os_wielkosci(wagi, tytul, "Linia: mediana, pas: środkowa połowa powtórzeń")
    kolejnosc = kwantyle[0.5].unstack("metoda").rank(axis=1, method="first")
    for metoda in wyniki["metoda"].unique():
        nazwa, kolor = STYL[metoda]
        dane = kwantyle.loc[metoda]
        os.fill_between(wagi[dane.index], dane[0.25], dane[0.75], color=kolor, alpha=0.12, lw=0)
        _linia_z_punktami(os, wagi[dane.index], dane[0.5], nazwa, kolor)
        for ukryte, y in dane[0.5].items():
            # Najlepszy wynik ma podpis nad punktem, najgorszy pod, a środkowy obok.
            miejsce = (9, -15)
            if kolejnosc.loc[ukryte, metoda] == kolejnosc.shape[1]:
                miejsce = (0, 9)
            elif kolejnosc.loc[ukryte, metoda] == 1:
                miejsce = (0, -18)
            os.annotate(
                f"{y:.0%}", (wagi[ukryte], y), miejsce, textcoords="offset points",
                ha="left" if miejsce[0] else "center", fontsize=9, color=TEKST,
            )
    os.set_ylim(0, 1.08)
    os.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    os.set_ylabel("Trafność na danych testowych", color=TEKST_CICHY)
    os.legend(frameon=False, labelcolor=TEKST, loc="lower right")
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_czasu(podsumowanie, tytul, sciezka):
    """Czas uczenia względem wielkości sieci."""
    wagi = podsumowanie.drop_duplicates("ukryte").set_index("ukryte")["wagi"]
    rys, os = _os_wielkosci(wagi, tytul, "Czas zużycia całego budżetu na jednym rdzeniu")
    for metoda, dane in podsumowanie.groupby("metoda", sort=False):
        _linia_z_punktami(os, dane["wagi"], dane["czas_s"], *STYL[metoda])
    os.set_yscale("log")
    os.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    os.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}".replace(".", ",")))
    os.yaxis.set_minor_locator(NullLocator())
    os.set_ylabel("Czas w sekundach (skala log.)", color=TEKST_CICHY)
    os.legend(frameon=False, labelcolor=TEKST, loc="upper left")
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_krzywych(wyniki, podsumowanie, tytul, sciezka):
    """Trafność w trakcie uczenia, osobne pole dla każdej wielkości sieci."""
    wagi = podsumowanie.drop_duplicates("ukryte").set_index("ukryte")["wagi"]
    rys, pola = plt.subplots(
        1, len(wagi), figsize=(2.5 * len(wagi), 3.4), dpi=160, layout="constrained",
        sharey=True,
    )
    for pole, (ukryte, ile) in zip(pola, wagi.items()):
        dane = wyniki[wyniki["ukryte"] == ukryte]
        for metoda, swoje in dane.groupby("metoda", sort=False):
            nazwa, kolor = STYL[metoda]
            mediana = swoje.groupby("ewaluacje")["trafnosc"].median()
            pole.plot(mediana.index, mediana, color=kolor, linewidth=2, label=nazwa)
        pole.set_title(f"{_liczba(ile)} wag", fontsize=10, color=TEKST)
        pole.set_xlim(0, wyniki["ewaluacje"].max())
        pole.set_xticks([0, wyniki["ewaluacje"].max() / 2])
        pole.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _liczba(x)))
        pole.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        _wyczysc_osie(pole)
    pola[0].set_ylim(0, 1)
    pola[0].set_ylabel("Trafność na danych testowych", color=TEKST_CICHY)
    pola[0].set_xlabel("Liczba ewaluacji", color=TEKST_CICHY)
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEKST)
    uchwyty, nazwy = pola[0].get_legend_handles_labels()
    rys.legend(
        uchwyty, nazwy, loc="outside lower left", ncols=len(nazwy), frameon=False,
        labelcolor=TEKST,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def _os_wielkosci(wagi, tytul, podtytul):
    rys, os = plt.subplots(figsize=(8, 4.8), dpi=160, layout="constrained")
    os.set_xscale("log")
    os.set_xticks(wagi, [_liczba(ile) for ile in wagi])
    os.xaxis.set_minor_locator(NullLocator())
    os.set_xlabel("Liczba wag w sieci (skala log.)", color=TEKST_CICHY)
    os.set_title(podtytul, loc="left", fontsize=9.5, color=TEKST_CICHY)
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)
    _wyczysc_osie(os)
    return rys, os


def _linia_z_punktami(os, x, y, nazwa, kolor):
    os.plot(
        x, y, "-o", color=kolor, linewidth=2, markersize=8, markeredgecolor="white",
        markeredgewidth=1.5, label=nazwa,
    )


def _wyczysc_osie(os):
    os.grid(axis="y", color=SIATKA, linewidth=0.8)
    os.set_axisbelow(True)
    os.spines[["top", "right", "left"]].set_visible(False)
    os.spines["bottom"].set_color(SIATKA)
    os.tick_params(colors=TEKST_CICHY, length=0)


def _liczba(x):
    return f"{x:,.0f}".replace(",", " ")


def rysuj_podzial(pole, siec, wagi, zadanie, wielkosc_punktu=16, dane=None):
    """Jeden obrazek: tło to odpowiedź sieci, czarna linia to granica, znaki to dane.

    Domyślnie pokazuje dane uczące; w `dane` można podać inne punkty (x, y).
    """
    x, y = dane or (zadanie.x, zadanie.y)
    wszystkie = torch.cat([zadanie.x, x])
    lewy, dolny = (wszystkie.min(dim=0).values - 0.3).tolist()
    prawy, gorny = (wszystkie.max(dim=0).values + 0.3).tolist()
    os_x, os_y = torch.linspace(lewy, prawy, 200), torch.linspace(dolny, gorny, 200)
    siatka = torch.cartesian_prod(os_y, os_x).flip(1)  # kolumny: x, y
    wynik = siec.policz(wagi, siatka).reshape(200, 200)

    pole.contourf(
        os_x, os_y, wynik, levels=[-np.inf, 0, np.inf],
        colors=[GRUPY[0][1], GRUPY[1][1]], alpha=0.16,
    )
    if wynik.min() < 0 < wynik.max():  # inaczej sieć wszędzie odpowiada tak samo
        pole.contour(os_x, os_y, wynik, levels=[0], colors=[TEKST], linewidths=1.5)
    for numer, (nazwa, kolor, znak) in enumerate(GRUPY):
        punkty = x[y[:, 0] == numer]
        pole.scatter(
            punkty[:, 0], punkty[:, 1], s=wielkosc_punktu, color=kolor, marker=znak,
            edgecolors="white", linewidths=0.4, label=nazwa,
        )
    pole.set(xticks=[], yticks=[])
    pole.spines[:].set_color(SIATKA)


def mapa_podzialu(wagi_do_mapy, config, sciezka):
    """Jak sieć dzieli płaszczyznę na dwie grupy w kolejnych momentach uczenia.

    Działa dla zadań z dwoma wejściami. Pokazuje pierwsze powtórzenie (ziarno 0).
    """
    siec = Siec(config["siec"], config.get("aktywacja", "tanh"))
    zadanie = ZADANIA[config["zadanie"]](0)
    metody, momenty = list(config["metody"]), config["mapa"]

    rys, pola = plt.subplots(
        len(metody), len(momenty), figsize=(2.6 * len(momenty), 2.5 * len(metody) + 0.9),
        dpi=160, layout="constrained", squeeze=False, sharex=True, sharey=True,
    )
    for wiersz, metoda in zip(pola, metody):
        for pole, moment in zip(wiersz, momenty):
            wagi = wagi_do_mapy[metoda, moment]
            rysuj_podzial(pole, siec, wagi, zadanie)
            _, test = zadanie.trafnosc(siec, wagi)
            opis = f"{moment} ewaluacji: {test:.1%}".replace(".", ",")
            pole.set_title(opis, fontsize=9.5, color=TEKST)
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
