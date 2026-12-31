"""Wszystkie wykresy w jednym stylu. Metoda ma zawsze ten sam kolor."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FuncFormatter,
    LogFormatterMathtext,
    LogLocator,
    MaxNLocator,
    NullLocator,
    PercentFormatter,
)

from src.siec import Siec  # noqa: E402
from src.siec_neat import SiecNeat  # noqa: E402
from src.zadania import ZADANIA  # noqa: E402
from src.zadania.autko import PUNKTY, przejedz  # noqa: E402
from src.zadania.obraz import BOK, namaluj  # noqa: E402
from src.zadania.tory import KRATKA, KRATKI, POL_SZEROKOSCI, ZASIEG_MAPY  # noqa: E402

STYL = {
    "adam": ("Gradient (Adam)", "#257de0"),
    "sgd": ("Gradient (SGD)", "#00a08a"),
    "adam_zastepczy": ("Gradient zastępczy (Adam)", "#a8328f"),
    "reinforce": ("Gradient (REINFORCE)", "#257de0"),
    "ppo": ("Gradient (PPO)", "#257de0"),
    "reinforce_nowosc": ("Gradient za nowość", "#00a08a"),
    "ga": ("Ewolucja (algorytm genetyczny)", "#f47230"),
    "ga_nowosc": ("Ewolucja za nowość", "#7a3fb0"),
    "es": ("Strategia ewolucyjna", "#8a6d00"),
    "neat": ("NEAT (sam buduje sieć)", "#7a3fb0"),
    "losowanie": ("Losowanie, bez uczenia", "#3d3d3d"),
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
    wiersze, kolumny = _uklad(len(metody))
    rys, pola = plt.subplots(
        wiersze, kolumny, figsize=(bok * kolumny, (bok - 0.2) * wiersze), dpi=160,
        layout="constrained", squeeze=False,
    )
    for pole, metoda in zip(pola.flat, metody):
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
    wiersze, kolumny = _uklad(len(metody))
    rys = plt.figure(figsize=(4.6 * kolumny, 4.6 * wiersze), dpi=160, layout="constrained")
    for czesc, metoda in zip(rys.subfigures(wiersze, kolumny, squeeze=False).flat, metody):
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


def _uklad(ile):
    """Wiersze i kolumny. Cztery pola obok siebie byłyby za małe, więc idą dwa na dwa."""
    return (2, 2) if ile == 4 else (1, ile)


def rysuj_parzystosc(pole, siec, wagi, zadanie):
    """Wszystkie przykłady i odpowiedzi sieci. Kolor to odpowiedź, przekreślenie to pomyłka."""
    odpowiedzi = (siec.policz(wagi, zadanie.x)[0, :, 0] > 0).long()
    dobre = odpowiedzi == zadanie.y[:, 0]
    for nr, (x, odpowiedz, dobra) in enumerate(zip(zadanie.x, odpowiedzi, dobre)):
        kolumna, wiersz = divmod(nr, 8)
        pole.add_patch(
            Rectangle(
                (kolumna + 0.04, wiersz + 0.08), 0.92, 0.84,
                color=("#ddf4ee", "#e5dffa")[odpowiedz], linewidth=0,
            )
        )
        pole.text(
            kolumna + 0.5, wiersz + 0.5, " ".join(str(int(v)) for v in x), ha="center",
            va="center", fontsize=9, color=TEKST,
        )
        if not dobra:
            pole.plot(
                [kolumna + 0.06, kolumna + 0.94], [wiersz + 0.5] * 2, color="#dc3c3d", lw=2
            )
    pole.set(xlim=(0, 4), ylim=(8, 0), xticks=[], yticks=[])
    pole.spines[:].set_visible(False)


def wykres_miejsc(tabela, krytyczna, tytul, sciezka):
    """Średnie miejsce każdej metody na wielu zbiorach i różnica, która już coś znaczy."""
    miejsca = tabela.pivot(index="zbior", columns="metoda", values="miejsce")
    kolejnosc = miejsca.mean().sort_values(ascending=False).index  # najlepsza na górze
    rys, os = plt.subplots(figsize=(8, 4.2), dpi=160, layout="constrained")
    for y, metoda in enumerate(kolejnosc):
        nazwa, kolor = STYL[metoda]
        ile = miejsca[metoda].value_counts()
        os.scatter(ile.index, [y] * len(ile), s=60 * ile, color=kolor, alpha=0.25, linewidth=0)
        srednia = miejsca[metoda].mean()
        os.plot(srednia, y, "D", color=kolor, markersize=10, mec="white", mew=2, zorder=5)
        os.annotate(
            f"{srednia:.1f}".replace(".", ","), (srednia, y), (0, 12), ha="center",
            textcoords="offset points", fontsize=10, color=TEKST,
        )
    os.set_yticks(range(len(kolejnosc)), [STYL[m][0] for m in kolejnosc])
    gora = len(kolejnosc) - 0.3
    os.plot([1, 1 + krytyczna], [gora] * 2, "|-", color=TEKST, linewidth=2, markersize=9)
    os.text(
        1 + krytyczna + 0.08, gora, f"różnica krytyczna: {krytyczna:.1f}".replace(".", ","),
        va="center", fontsize=9.5, color=TEKST,
    )
    os.set(xlim=(0.7, len(kolejnosc) + 0.3), ylim=(-0.6, gora + 0.35))
    os.set_xticks(range(1, len(kolejnosc) + 1))
    os.set_xlabel("Miejsce (1 to najlepsza metoda na danym zbiorze)", color=TEKST_CICHY)
    os.set_title(
        f"Romb: średnie miejsce z {len(miejsca)} zbiorów, koła: na ilu zbiorach takie miejsce",
        loc="left", fontsize=9.5, color=TEKST_CICHY,
    )
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)
    _wyczysc_osie(os)
    os.grid(axis="x", color=SIATKA, linewidth=0.8)
    os.grid(axis="y", visible=False)
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_rozmiarow(rozmiary, podsumowanie, nazwy, tytul, sciezka):
    """Ile wag ma sieć znaleziona przez NEAT, a ile ta dobrana ręcznie."""
    rys, os = plt.subplots(figsize=(8, 0.62 * len(nazwy) + 1.6), dpi=160, layout="constrained")
    kolor = STYL["neat"][1]
    for y, zadanie in enumerate(reversed(list(nazwy))):
        swoje = rozmiary[rozmiary["zadanie"] == zadanie]["wagi"]
        linia = podsumowanie.set_index("zadanie").loc[zadanie]
        reczna, mediana = linia["wagi_recznej_sieci"], linia["wagi"]
        os.plot([mediana, reczna], [y, y], color=SIATKA, linewidth=3, zorder=1)
        os.scatter(swoje.clip(lower=1), [y] * len(swoje), s=26, color=kolor, alpha=0.22, lw=0)
        os.plot(
            max(mediana, 1), y, "o", color=kolor, markersize=10, mec="white", mew=2,
            label="NEAT: mediana (blade kropki: powtórzenia)" if y == 0 else None,
        )
        os.plot(
            reczna, y, "D", color=TEKST_CICHY, markersize=8, mec="white", mew=1.5,
            label="sieć dobrana ręcznie" if y == 0 else None,
        )
        # Gdy obie sieci są podobnej wielkości, podpisy odsuwają się od siebie.
        blisko = max(mediana, reczna) < 1.3 * min(mediana, reczna)
        for x, strona in ((min(mediana, reczna), "right"), (max(mediana, reczna), "left")):
            os.annotate(
                f"{x:g}".replace(".", ","), (max(x, 1), y), (0, 9), textcoords="offset points",
                ha=strona if blisko else "center", fontsize=9.5, color=TEKST,
            )
    os.set_xscale("log")
    os.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    os.set_yticks(range(len(nazwy)), reversed(list(nazwy.values())))
    os.set_ylim(-0.6, len(nazwy) - 0.35)
    os.set_xlabel("Liczba wag, czyli połączeń razem z biasami (skala log.)", color=TEKST_CICHY)
    _wyczysc_osie(os)
    os.grid(axis="x", color=SIATKA, linewidth=0.8)
    os.grid(axis="y", visible=False)
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)
    rys.legend(
        *os.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False,
        labelcolor=TEKST, fontsize=9.5,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_trafnosci_zadan(trafnosci, nazwy, tytul, sciezka):
    """Średnia trafność wielu metod na wielu zadaniach. trafnosci: zadania w wierszach."""
    rys, os = plt.subplots(figsize=(8, 0.75 * len(nazwy) + 1.6), dpi=160, layout="constrained")
    metody = list(trafnosci.columns)
    for nr, metoda in enumerate(metody):
        nazwa, kolor = STYL[metoda]
        # Metody są lekko rozsunięte w pionie, żeby kropki się nie zasłaniały.
        y = np.arange(len(nazwy))[::-1] + (len(metody) / 2 - nr - 0.5) * 0.15
        os.plot(
            trafnosci.loc[list(nazwy), metoda], y, "o", color=kolor, label=nazwa,
            markersize=9 if metoda == "neat" else 7, mec="white", mew=1,
        )
    for y in range(1, len(nazwy)):
        os.axhline(y - 0.5, color=SIATKA, linewidth=0.8)
    os.set_yticks(range(len(nazwy)), reversed(list(nazwy.values())))
    os.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    os.set_xlabel("Średnia trafność", color=TEKST_CICHY)
    _wyczysc_osie(os)
    os.grid(axis="x", color=SIATKA, linewidth=0.8)
    os.grid(axis="y", visible=False)
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)
    rys.legend(
        *os.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
        labelcolor=TEKST, fontsize=9.5,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_przyspieszenia(tabela, tytul, sciezka):
    """Ile razy szybciej liczy każda metoda na wielu rdzeniach, osobne pole dla każdej sieci."""
    sieci = tabela.drop_duplicates("siec")[["siec", "wagi"]]
    rys, pola = plt.subplots(
        1, len(sieci), figsize=(3.6 * len(sieci), 4.2), dpi=160, layout="constrained",
        sharey=True, squeeze=False,
    )
    rdzenie = sorted(tabela["rdzenie"].unique())
    for pole, (nazwa, wagi) in zip(pola.flat, sieci.values):
        pole.plot(rdzenie, rdzenie, "--", color=TEKST_CICHY, linewidth=1.2, label="ideał")
        for metoda, dane in tabela[tabela["siec"] == nazwa].groupby("metoda", sort=False):
            _linia_z_punktami(pole, dane["rdzenie"], dane["przyspieszenie"], *STYL[metoda])
        pole.set_title(f"{nazwa}: {_liczba(wagi)} wag", fontsize=11, color=TEKST)
        pole.set_xticks(rdzenie)
        pole.set_xlabel("Liczba rdzeni", color=TEKST_CICHY)
        _wyczysc_osie(pole)
    pola[0, 0].set_ylim(bottom=0)
    pola[0, 0].set_ylabel("Ile razy szybciej niż na jednym", color=TEKST_CICHY)
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)
    rys.legend(
        *pola[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4,
        frameon=False, labelcolor=TEKST, fontsize=9.5,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_sieci(sieci, sciezka):
    """Rysunki sieci znalezionych przez NEAT. sieci: lista (tytuł, zadanie, zapis sieci)."""
    rys, pola = plt.subplots(
        1, len(sieci), figsize=(4.4 * len(sieci), 4.4), dpi=160, layout="constrained",
        squeeze=False,
    )
    for pole, (tytul, zadanie, wagi) in zip(pola.flat, sieci):
        rysuj_siec_neat(pole, zadanie, wagi)
        pole.set_title(tytul, fontsize=11, color=TEKST)
    rys.suptitle(
        "Sieci, które zbudował NEAT (pierwsze powtórzenie)",
        x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEKST,
    )
    rys.supxlabel(
        "Linia ciągła: waga dodatnia, przerywana: ujemna. Im grubsza, tym większa waga.",
        fontsize=9.5, color=TEKST_CICHY,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def rysuj_siec_neat(pole, zadanie, wagi):
    """Wejścia po lewej, wyjścia po prawej, a ukryte neurony tym dalej, im później liczone."""
    siec = SiecNeat([zadanie.WEJSCIA, zadanie.WYJSCIA])
    tabela = siec.tabela(wagi)[0]
    zrodla, ukryte = siec.stala + 1, siec.ile_ukrytych(wagi)
    poziom = [0] * zrodla
    for nr in range(ukryte):
        skad = tabela[: zrodla + nr, nr].nonzero()[:, 0].tolist()
        poziom.append(1 + max(poziom[s] for s in skad))
    ostatni = max(poziom) + 1
    miejsca = {}
    for p in range(ostatni):
        swoje = [nr for nr, q in enumerate(poziom) if q == p]
        for i, nr in enumerate(swoje):
            # Lekki skos, żeby linie między dalszymi poziomami nie szły przez neurony.
            miejsca[nr] = (p, 1 - (i + 0.5 + 0.12 * p) / len(swoje))
    for i in range(siec.wyjscia):
        miejsca["wyjscie", i] = (ostatni, 1 - (i + 0.5) / siec.wyjscia)
    najwieksza = tabela.abs().max().item() or 1
    for skad, dokad in tabela.nonzero().tolist():
        cel = zrodla + dokad if dokad < ukryte else ("wyjscie", dokad - ukryte)
        (x1, y1), (x2, y2) = miejsca[skad], miejsca[cel]
        waga = tabela[skad, dokad].item()
        pole.plot(
            [x1, x2], [y1, y2], "-" if waga > 0 else "--", color="#8c8c8c", zorder=1,
            linewidth=0.8 + 3 * abs(waga) / najwieksza,
        )
    wejscia = getattr(zadanie, "CECHY", None) or [f"wejście {i + 1}" for i in range(siec.wejscia)]
    wyjscia = getattr(zadanie, "KLASY", None) or ["odpowiedź"]
    for klucz, (x, y) in miejsca.items():
        ukryty = isinstance(klucz, int) and klucz >= zrodla
        pole.plot(
            x, y, "o", markersize=15, color=STYL["neat"][1] if ukryty else "white",
            mec=STYL["neat"][1], mew=1.8, zorder=3,
        )
        if ukryty:
            continue
        if isinstance(klucz, tuple):
            napis = wyjscia[klucz[1]]
        else:
            napis = "stała 1" if klucz == siec.stala else wejscia[klucz]
        pole.annotate(
            napis, (x, y), (0, -13), textcoords="offset points", ha="center", va="top",
            fontsize=8.5, color=TEKST, zorder=4,
        )
    pole.set_xlim(-0.45, ostatni + 0.45)
    pole.set_ylim(-0.1, 1.05)
    pole.set_axis_off()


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
            # Przy czterech metodach dwa środkowe by się nakładały, więc są tylko w tabeli.
            miejsce = (9, -15)
            if kolejnosc.loc[ukryte, metoda] == kolejnosc.shape[1]:
                miejsce = (0, 9)
            elif kolejnosc.loc[ukryte, metoda] == 1:
                miejsce = (0, -18)
            elif kolejnosc.shape[1] > 3:
                continue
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


# --- Autko na torze ---

ZA_CO = {punkty: f"Punkty {opis}" for punkty, opis in PUNKTY.items()}


def rysuj_tor(pole, tory, nr):
    """Jezdnia i linia startu. Osie w metrach."""
    os = (np.arange(KRATKI) + 0.5) * KRATKA - ZASIEG_MAPY
    pole.contourf(os, os, tory.mapa(nr), levels=[0, np.inf], colors=["#dcdcda"])
    start, dalej = tory.srodek[nr, 0], tory.srodek[nr, 2]
    wzdluz = (dalej - start) / (dalej - start).norm()
    w_poprzek = torch.stack([-wzdluz[1], wzdluz[0]]) * POL_SZEROKOSCI
    pole.plot(*torch.stack([start - w_poprzek, start + w_poprzek]).T, color=TEKST, lw=2.5)
    najdalej = tory.srodek[nr].abs().max().item() + 2 * POL_SZEROKOSCI
    pole.set(xlim=(-najdalej, najdalej), ylim=(-najdalej, najdalej))
    pole.set_aspect("equal")
    pole.set_axis_off()


def wykres_tras(wagi, config, sciezka):
    """Przejazdy sieci z pierwszego powtórzenia po tym samym, nieznanym im torze."""
    siec, zadanie = Siec(config["siec"]), ZADANIA["autko_droga"]()
    tory, nr = zadanie.wszystkie, len(zadanie.wszystkie) - zadanie.EGZAMIN  # pierwszy z egzaminu
    wiersze, metody = ["droga", "meta"], config["punkty"]["droga"]
    rys, pola = plt.subplots(
        len(wiersze), len(metody), figsize=(3.4 * len(metody), 3.5 * len(wiersze)), dpi=160,
        layout="constrained",
    )
    for wiersz, punkty in zip(pola, wiersze):
        for pole, metoda in zip(wiersz, metody):
            jazda = przejedz(siec, wagi[punkty, metoda, 0], tory)
            trasa = jazda.trasa[jazda.trwa[:, 0, nr], 0, nr]
            wynik = jazda.wynik[0, nr].item()
            rysuj_tor(pole, tory, nr)
            pole.plot(*trasa.T, color=STYL[metoda][1], linewidth=2)
            if wynik < 1:
                pole.plot(*trasa[-1], "X", color="#dc3c3d", markersize=11, markeredgecolor="white")
            opis = "dojechało do mety" if wynik >= 1 else f"{wynik:.0%} okrążenia"
            pole.set_title(f"{STYL[metoda][0]}\n{opis}", fontsize=10, color=TEKST)
        wiersz[0].text(
            -0.06, 0.5, ZA_CO[punkty], rotation=90, va="center", ha="center", fontsize=10.5,
            fontweight="bold", color=TEKST, transform=wiersz[0].transAxes,
        )
    rys.suptitle(
        "Jazda po nowym torze (pierwsze powtórzenie, czerwony krzyżyk: koniec jazdy)",
        x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEKST,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_jazdy(wyniki, tytul, sciezka):
    os_y = "Przejechana część okrążenia, nowe tory"
    wykres_powtorzen(wyniki, "punkty", ZA_CO, os_y, tytul, sciezka)


def wykres_krzywych_jazdy(wyniki, tytul, sciezka):
    os_y = "Przejechana część okrążenia, nowe tory"
    wykres_krzywych_grup(wyniki, "punkty", ZA_CO, os_y, tytul, sciezka)


# --- Robot w labiryncie ---


def rysuj_labirynt(pole, labirynt):
    """Ściany, start (kółko) i meta (zielone pole)."""
    pole.add_patch(Rectangle(labirynt.meta, 1, 1, color="#bfe8cf", linewidth=0))
    pionowe, poziome = labirynt.sciany.tolist()
    for x, od, do in pionowe:
        pole.plot([x, x], [od, do], color=TEKST, linewidth=1.6, solid_capstyle="round")
    for y, od, do in poziome:
        pole.plot([od, do], [y, y], color=TEKST, linewidth=1.6, solid_capstyle="round")
    x, y = labirynt.start
    pole.plot(x + 0.5, y + 0.5, "o", markersize=9, markerfacecolor="none", markeredgecolor=TEKST)
    pole.set_aspect("equal")
    pole.set_axis_off()


def wykres_labiryntow(stany, labirynty, podpisy, budzet, sciezka):
    """Gdzie kończyły wszystkie roboty w trakcie nauki i jak idzie najlepszy z nich.

    stany: {(rodzaj, metoda): zapis nauki}, labirynty: {rodzaj: labirynt}
    """
    metody = list(dict.fromkeys(m for _, m in stany))
    rys, pola = plt.subplots(
        len(labirynty), len(metody), figsize=(2.5 * len(metody), 2.95 * len(labirynty)), dpi=160,
        layout="constrained",
    )
    for wiersz, (rodzaj, labirynt) in zip(pola, labirynty.items()):
        for pole, metoda in zip(wiersz, metody):
            stan, (nazwa, kolor) = stany[rodzaj, metoda], STYL[metoda]
            rysuj_labirynt(pole, labirynt)
            pole.scatter(*stan["konce"].T, s=5, color=kolor, alpha=0.25, linewidths=0, zorder=3)
            start = torch.tensor([[v + 0.5 for v in labirynt.start]])
            pole.plot(*torch.cat([start, stan["trasa"]]).T, color=kolor, linewidth=2.2, zorder=4)
            ile = stan["do_mety"]
            opis = f"meta po {_liczba(ile)}" if ile else f"nie doszedł ({_liczba(budzet)})"
            pole.set_title(f"{nazwa.replace(' (', chr(10) + '(')}\n{opis}", fontsize=9, color=TEKST)
        wiersz[0].text(
            -0.05, 0.5, podpisy[rodzaj], rotation=90, va="center", ha="center", fontsize=10.5,
            fontweight="bold", color=TEKST, transform=wiersz[0].transAxes,
        )
    rys.suptitle(
        "Kropki: gdzie kończyły roboty w trakcie nauki. Linia: najlepszy robot. "
        "Liczba: ile było prób",
        x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEKST,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_dojsc(tabela, podpisy, powtorzenia, tytul, sciezka):
    """Ile razy robot doszedł do mety, osobno dla każdego rodzaju labiryntu."""
    rys, pola = plt.subplots(
        1, len(podpisy), figsize=(11, 3.9), dpi=160, layout="constrained", sharey=True
    )
    for pole, (rodzaj, podpis) in zip(pola, podpisy.items()):
        dane = tabela[tabela["labirynt"] == rodzaj].iloc[::-1]
        ile = dane["rozwiazane"].str.split("/").str[0].astype(int)
        nazwy = [STYL[m][0] for m in dane["metoda"]]
        pole.barh(nazwy, ile, height=0.62, color=[STYL[m][1] for m in dane["metoda"]])
        for y, liczba in enumerate(ile):
            pole.annotate(
                str(liczba), (liczba, y), xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=11, fontweight="bold", color=TEKST,
            )
        pole.set_title(podpis, loc="left", fontsize=11, color=TEKST)
        pole.set_xlim(0, powtorzenia * 1.06)
        pole.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]))
        pole.grid(axis="x", color=SIATKA, linewidth=0.8)
        pole.set_axisbelow(True)
        pole.spines[["top", "right", "bottom"]].set_visible(False)
        pole.spines["left"].set_color(SIATKA)
        pole.tick_params(colors=TEKST_CICHY, length=0)
        pole.tick_params(axis="y", colors=TEKST)
    podpis = f"W ilu labiryntach z {powtorzenia} robot doszedł do mety"
    rys.supxlabel(podpis, fontsize=10, color=TEKST_CICHY)
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_dochodzenia(wyniki, podpisy, tytul, sciezka):
    """W ilu labiryntach robot już doszedł do mety po danej liczbie ewaluacji."""
    ile_powtorzen = wyniki["ziarno"].nunique()
    rys, pola = plt.subplots(
        1, len(podpisy), figsize=(11, 4.2), dpi=160, layout="constrained", sharey=True
    )
    for pole, (rodzaj, podpis) in zip(pola, podpisy.items()):
        for metoda, dane in wyniki[wyniki["labirynt"] == rodzaj].groupby("metoda", sort=False):
            nazwa, kolor = STYL[metoda]
            doszly = (dane["blad_wal"] == 0).groupby(dane["ewaluacje"]).sum()
            pole.step(doszly.index, doszly, where="post", color=kolor, linewidth=2, label=nazwa)
        pole.set_title(podpis, loc="left", fontsize=11, color=TEKST)
        pole.set_xlim(0, wyniki["ewaluacje"].max())
        pole.set_ylim(-0.3, ile_powtorzen + 0.3)
        pole.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _liczba(x)))
        pole.xaxis.set_major_locator(MaxNLocator(nbins=5))
        pole.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        pole.set_xlabel("Liczba ewaluacji", color=TEKST_CICHY)
        _wyczysc_osie(pole)
    pola[0].set_ylabel(f"Rozwiązane labirynty (z {ile_powtorzen})", color=TEKST_CICHY)
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)
    uchwyty, nazwy = pola[0].get_legend_handles_labels()
    rys.legend(uchwyty, nazwy, loc="outside lower left", ncols=3, frameon=False, labelcolor=TEKST)
    rys.savefig(sciezka)
    plt.close(rys)


# --- Kilka grup wyników obok siebie: sposoby dawania punktów albo obrazy ---


def wykres_powtorzen(wyniki, kolumna, grupy, os_y, tytul, sciezka):
    """Wynik na egzaminie: kropka to jedno powtórzenie, kreska to średnia.

    grupy: {wartość w kolumnie: podpis}
    """
    wyniki = wyniki.reset_index(drop=True)
    wybrane = wyniki.loc[wyniki.groupby([kolumna, "metoda", "ziarno"])["blad_wal"].idxmin()]
    metody = list(wyniki["metoda"].unique())
    rys, os = plt.subplots(figsize=(10.5, 4.8), dpi=160, layout="constrained")
    for grupa, ktora in enumerate(grupy):
        for nr, metoda in enumerate(metody):
            nazwa, kolor = STYL[metoda]
            y = wybrane[(wybrane[kolumna] == ktora) & (wybrane["metoda"] == metoda)]["trafnosc"]
            srodek = grupa + (nr - (len(metody) - 1) / 2) * 0.23
            x = srodek + np.linspace(-0.08, 0.08, len(y))
            os.scatter(
                x, y, s=26, color=kolor, alpha=0.55, linewidths=0, clip_on=False,
                label=nazwa if grupa == 0 else None,
            )
            os.plot([srodek - 0.095, srodek + 0.095], [y.mean()] * 2, color=TEKST, linewidth=2)
            os.annotate(
                f"{y.mean():.0%}", (srodek, 1.05), ha="center", fontsize=10, color=TEKST,
                fontweight="bold",
            )
    os.set_xticks(range(len(grupy)), grupy.values(), color=TEKST)
    os.set_ylim(0, 1.12)
    os.set_yticks(np.arange(0, 1.01, 0.2))
    os.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    os.set_ylabel(os_y, color=TEKST_CICHY)
    os.set_title(
        "Kropka: jedno powtórzenie, kreska i liczba u góry: średnia",
        loc="left", fontsize=9.5, color=TEKST_CICHY,
    )
    rys.suptitle(tytul, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEKST)
    _wyczysc_osie(os)
    os.tick_params(axis="x", colors=TEKST)
    rys.legend(loc="outside lower left", ncols=len(metody), frameon=False, labelcolor=TEKST)
    rys.savefig(sciezka)
    plt.close(rys)


def wykres_krzywych_grup(wyniki, kolumna, grupy, os_y, tytul, sciezka):
    """Wynik na nowych danych w trakcie uczenia, osobne pole dla każdej grupy."""
    rys, pola = plt.subplots(
        1, len(grupy), figsize=(11, 4), dpi=160, layout="constrained", sharey=True
    )
    for pole, (ktora, podpis) in zip(pola, grupy.items()):
        for metoda, dane in wyniki[wyniki[kolumna] == ktora].groupby("metoda", sort=False):
            nazwa, kolor = STYL[metoda]
            kwantyle = dane.groupby("ewaluacje")["trafnosc"].quantile([0.25, 0.5, 0.75]).unstack()
            pole.fill_between(
                kwantyle.index, kwantyle[0.25], kwantyle[0.75], color=kolor, alpha=0.12, lw=0
            )
            pole.plot(kwantyle.index, kwantyle[0.5], color=kolor, linewidth=2, label=nazwa)
        pole.set_title(podpis, fontsize=10.5, color=TEKST)
        pole.set_xlim(0, wyniki["ewaluacje"].max())
        pole.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _liczba(x)))
        pole.xaxis.set_major_locator(MaxNLocator(nbins=3))
        pole.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        _wyczysc_osie(pole)
    pola[0].set_ylim(0, 1.02)
    pola[0].set_ylabel(os_y, color=TEKST_CICHY)
    pola[0].set_xlabel("Liczba ewaluacji", color=TEKST_CICHY)
    rys.suptitle(
        f"{tytul} (linia: mediana, pas: środkowa połowa powtórzeń)",
        x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEKST,
    )
    uchwyty, nazwy = pola[0].get_legend_handles_labels()
    rys.legend(
        uchwyty, nazwy, loc="outside lower left", ncols=len(nazwy), frameon=False,
        labelcolor=TEKST,
    )
    rys.savefig(sciezka)
    plt.close(rys)


# --- Malowanie obrazu ---

OBRAZY = {
    "buzka": "Buźka", "kwiat": "Kwiat", "pagoda": "Pagoda",
    "szachownica_2": "Szachownica 2 na 2", "szachownica_4": "Szachownica 4 na 4",
    "szachownica_8": "Szachownica 8 na 8", "szachownica_16": "Szachownica 16 na 16",
    "twarz": "Twarz", "twarz_wazna": "Twarz, szczegóły\nważne 10 razy",
}


# Co jest napisane pod namalowanym obrazem: opis i sposób liczenia.
MIARY = {
    "podobieństwo": (
        "podobieństwo na punktach, których sieć nie widziała",
        lambda zadanie, siec, wagi: f"{zadanie.trafnosc(siec, wagi)[1]:.1%}",
    ),
    "wyrazistość": (
        "jak mocno widać oczy i uśmiech, oryginał to 100%",
        lambda zadanie, siec, wagi: f"{zadanie.wyrazistosc(siec, wagi):.0%}",
    ),
}


def widziane_punkty(zadanie):
    """Obraz z białymi dziurami tam, gdzie sieć nie zna koloru: (BOK, BOK, 3)."""
    kolory = torch.ones_like(zadanie.kolory)
    kolory[zadanie.numery["nauka"]] = zadanie.y
    return kolory.reshape(BOK, BOK, 3)


def wykres_obrazow(wagi, config, sciezka, miara="podobieństwo"):
    """Co namalowała każda metoda (pierwsze powtórzenie, wybrane w próbnym egzaminie)."""
    siec, metody = Siec(config["siec"]), list(config["strojenie"]["metody"])
    rys, pola = _pola_na_obrazy(len(config["obrazy"]), 2 + len(metody))
    for wiersz, obraz in zip(pola, config["obrazy"]):
        zadanie = ZADANIA[f"obraz_{obraz}"](0)
        wiersz[0].imshow(zadanie.kolory.reshape(BOK, BOK, 3))
        wiersz[1].imshow(widziane_punkty(zadanie))
        wiersz[0].set_ylabel(OBRAZY[obraz], color=TEKST, fontsize=11, fontweight="bold")
        for pole, metoda in zip(wiersz[2:], metody):
            _namalowane(pole, siec, wagi[obraz, metoda, 0], zadanie, miara)
    podpisy = ["Oryginał", "To widziała sieć"] + [STYL[m][0].replace(" (", "\n(") for m in metody]
    for pole, podpis in zip(pola[0], podpisy):
        pole.set_title(podpis, fontsize=10.5, color=TEKST)
    _zapisz_obrazy(rys, "Co namalowała sieć po całej nauce", sciezka, miara)


def wykres_malowania(klatki, zadanie, warstwy, sciezka, momenty=(50, 200, 1000, 3000, 10000)):
    """Ten sam obraz w kolejnych momentach nauki, każda metoda w osobnym wierszu."""
    siec, wybrane = Siec(warstwy), [k for k in klatki if k["ewaluacje"] in momenty]
    metody = list(klatki[0]["stan"])
    rys, pola = _pola_na_obrazy(len(metody), len(wybrane))
    for wiersz, metoda in zip(pola, metody):
        for pole, klatka in zip(wiersz, wybrane):
            _namalowane(pole, siec, klatka["stan"][metoda]["wagi"], zadanie)
        wiersz[0].set_ylabel(STYL[metoda][0].replace(" (", "\n("), color=TEKST, fontsize=10.5)
    for pole, klatka in zip(pola[0], wybrane):
        pole.set_title(f"po {_liczba(klatka['ewaluacje'])} próbach", fontsize=10.5, color=TEKST)
    _zapisz_obrazy(rys, "Jak obraz powstaje w trakcie nauki", sciezka)


def _pola_na_obrazy(wiersze, kolumny):
    return plt.subplots(
        wiersze, kolumny, figsize=(2.2 * kolumny, 2.35 * wiersze + 0.9), dpi=160,
        layout="constrained", squeeze=False,
    )


def _namalowane(pole, siec, wagi, zadanie, miara="podobieństwo"):
    pole.imshow(namaluj(siec, wagi)[0])
    podpis = MIARY[miara][1](zadanie, siec, wagi)
    pole.set_xlabel(podpis.replace(".", ","), color=TEKST, fontsize=10)


def _zapisz_obrazy(rys, tytul, sciezka, miara="podobieństwo"):
    for pole in rys.axes:
        pole.set(xticks=[], yticks=[])
        pole.spines[:].set_visible(False)
    rys.suptitle(
        f"{tytul} (pod obrazem: {MIARY[miara][0]})",
        x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=TEKST,
    )
    rys.savefig(sciezka)
    plt.close(rys)


# --- Chodzący robot ---


def wykres_nauki_robota(przebieg, tytul, sciezka):
    """Próbny egzamin w trakcie nauki. Każda metoda ma swoje pole, bo linie mocno skaczą."""
    metody = list(przebieg["metoda"].unique())
    rys, pola = plt.subplots(
        1, len(metody), figsize=(11, 4.2), dpi=160, layout="constrained",
        sharex=True, sharey=True, squeeze=False,
    )
    for pole, metoda in zip(pola[0], metody):
        nazwa, kolor = STYL[metoda]
        swoje = przebieg[przebieg["metoda"] == metoda]
        for _, dane in swoje.groupby("ziarno"):
            pole.plot(
                dane["ewaluacje"] / 1e6, dane["droga"], linewidth=1, color=_rozjasnij(kolor, 0.45)
            )
        srodek = swoje.groupby("ewaluacje")["droga"].median()
        pole.plot(srodek.index / 1e6, srodek, linewidth=2.6, color=kolor)
        pole.set_title(nazwa, loc="left", fontsize=11, color=TEKST)
        pole.set_xlim(left=0)
        pole.set_ylim(0, 1.03)
        pole.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        _wyczysc_osie(pole)
    pola[0][0].set_ylabel("Przebyta część trasy (próbny egzamin)", color=TEKST_CICHY)
    rys.supxlabel("Miliony kroków symulatora", fontsize=10, color=TEKST_CICHY)
    rys.suptitle(
        f"{tytul}\n", x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEKST,
    )
    rys.text(
        0.012, 0.9, "Cienka linia: jedno powtórzenie, gruba: środkowy wynik (mediana)",
        fontsize=9.5, color=TEKST_CICHY,
    )
    rys.savefig(sciezka)
    plt.close(rys)


def _rozjasnij(kolor, ile):
    """Miesza kolor z bielą. Bez przezroczystości, żeby sylwetki nie zlewały się ze sobą."""
    return tuple(c + ile * (1 - c) for c in to_rgb(kolor))


def wykres_chodu(spacery, ziemia, ksztalty, sciezka, co_ile=10, szerokosc=26):
    """Sylwetki robota co kilka klatek, żeby było widać, jak stawia nogi.

    spacery: {metoda: nagrany spacer}, ziemia: [(x, y), ...]
    """
    rys, pola = plt.subplots(
        len(spacery), 1, figsize=(11, 2.1 * len(spacery) + 0.4), dpi=160,
        layout="constrained", squeeze=False,
    )
    x_ziemi, y_ziemi = np.array(ziemia).T
    for pole, (metoda, spacer) in zip(pola[:, 0], spacery.items()):
        nazwa, kolor = STYL[metoda]
        klatki = np.array(spacer["klatki"]).reshape(len(spacer["klatki"]), 5, 3)
        od = klatki[0, 4, 0] - 2
        widoczne = klatki[klatki[:, 4, 0] < od + szerokosc][::co_ile]
        for nr, klatka in enumerate(widoczne):
            for czesc in (0, 1, 4, 2, 3):  # dalsza noga, tułów, bliższa noga
                x, y, kat = klatka[czesc]
                obrot = np.array([[np.cos(kat), np.sin(kat)], [-np.sin(kat), np.cos(kat)]])
                rogi = np.array(ksztalty[czesc]) @ obrot + (x, y)
                pole.add_patch(Polygon(
                    rogi, facecolor=_rozjasnij(kolor, 0.55 if czesc < 2 else 0), zorder=2 + nr,
                    edgecolor="white", linewidth=0.8,
                ))
        pole.fill_between(x_ziemi, y_ziemi, 0, color="#dfe8db", zorder=1)
        pole.set_xlim(od, od + szerokosc)
        pole.set_ylim(2.4, 6.6)
        pole.set_aspect("equal")
        pole.set(xticks=[], yticks=[])
        pole.spines[:].set_visible(False)
        pole.set_title(
            f"{nazwa}: na tej trasie przeszedł {spacer['droga']:.0%}", loc="left", fontsize=11,
            color=TEKST,
        )
    rys.suptitle(
        "Jak chodzi najlepsza sieć (początek trasy, sylwetka co 0,6 s)",
        x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEKST,
    )
    rys.savefig(sciezka)
    plt.close(rys)
