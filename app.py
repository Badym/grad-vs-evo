"""Interfejs w przeglądarce. Uruchomienie: uv run streamlit run app.py"""

import math
import re
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch
import yaml
from matplotlib.figure import Figure

from src.na_zywo import ucz_na_zywo
from src.siec import Siec
from src.wykresy import GRUPY, STYL, rysuj_podzial, rysuj_pomylki
from src.zadania import ZADANIA

POROWNANIA = Path(__file__).parent / "porownania"
WYKRESY = [
    ("mapa.png", "Mapa podziału"),
    ("trafnosc.png", "Trafność"),
    ("blad.png", "Błąd"),
    ("walidacja.png", "Próbny egzamin"),
    ("pomylki.png", "Pomyłki"),
]
# Ile sekund czekać po każdej klatce uczenia na żywo.
TEMPO = {"Bardzo wolno": 1.2, "Wolno": 0.5, "Szybko": 0.0}
NAZWY_ZADAN = {
    "xor": "XOR", "ksiezyce": "Dwa księżyce", "iris": "Iris",
    "wine": "Wine", "cancer": "Breast Cancer",
}


# --- Wczytywanie gotowych porównań ---


def wczytaj_porownania():
    """Każdy folder z ustawieniami i wynikami pojawia się w interfejsie sam."""
    gotowe = {}
    for plik in sorted(POROWNANIA.glob("*/podsumowanie.csv")):
        folder = plik.parent
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        gotowe[folder.name] = {
            "folder": folder,
            "nazwa": config["tytul"].split(":")[0],
            "config": config,
            "wyniki": pd.read_csv(plik),
            "opis": wczytaj_opis(folder / "README.md"),
        }
    # Kolejność jak w pracy: najpierw XOR, potem reszta.
    return dict(sorted(gotowe.items(), key=lambda p: (p[0][:2], p[0] != "e1_xor", p[0])))


def wczytaj_opis(plik):
    """Dzieli README porównania na części: {"Pytanie": ..., "Wniosek": ...}."""
    if not plik.exists():
        return {}
    tekst = plik.read_text(encoding="utf-8")
    tekst = re.sub(r"!\[[^\]]*\]\([^)]*\)\n*", "", tekst)  # obrazki pokazujemy osobno
    tekst = re.sub(r"\[([^\]]+)\]\((?!http)[^)]*\)", r"\1", tekst)  # linki do plików
    czesci = [czesc.split("\n", 1) for czesc in tekst.split("\n## ")[1:]]
    return {tytul.strip(): tresc.strip() for tytul, tresc in czesci}


def liczba(x):
    return f"{x:,.0f}".replace(",", " ")


def procent(x):
    return f"{x:.1%}".replace(".", ",")


# --- Zakładki ---


def pokaz_przeglad(porownania):
    st.subheader("Wszystkie porównania")
    st.write("Mediana z powtórzeń. Im mniej ewaluacji i im wyższa trafność, tym lepiej.")
    wiersze = []
    for porownanie in porownania.values():
        for _, wynik in porownanie["wyniki"].iterrows():
            wiersze.append(
                {
                    "Porównanie": porownanie["nazwa"],
                    "Metoda": STYL[wynik["metoda"]][0],
                    "Ewaluacje do rozwiązania": liczba(wynik["ewaluacje_do_rozwiazania"]),
                    "Rozwiązane": wynik["rozwiazane"],
                    "Trafność": procent(wynik["trafnosc"]),
                    "Czas uczenia": f"{wynik['czas_s']:.2f} s".replace(".", ","),
                }
            )
    st.dataframe(pd.DataFrame(wiersze), hide_index=True, width="stretch")
    st.caption(
        "Ewaluacja to jedno przejście jednej sieci w przód przez dane uczące. "
        "Ustawienia metod nie były jeszcze strojone, więc to wyniki wstępne."
    )


def pokaz_wyniki(porownania):
    wybrane = st.selectbox(
        "Porównanie", list(porownania), format_func=lambda n: porownania[n]["nazwa"]
    )
    porownanie = porownania[wybrane]
    opis = porownanie["opis"]

    if "Pytanie" in opis:
        st.markdown(f"**Pytanie.** {opis['Pytanie']}")

    dostepne = [(p, n) for p, n in WYKRESY if (porownanie["folder"] / p).exists()]
    for zakladka, (plik, _) in zip(st.tabs([n for _, n in dostepne]), dostepne):
        zakladka.image(str(porownanie["folder"] / plik), width=950)

    for tytul in ("Wynik", "Wniosek", "Na co uważać"):
        if tytul in opis:
            st.subheader(tytul)
            st.markdown(opis[tytul])
    with st.expander("Ustawienia i jak powtórzyć"):
        st.markdown(opis.get("Ustawienia", ""))
        st.code(f"uv run python run.py {wybrane}", language=None)


def pokaz_na_zywo():
    st.write("Wybierz ustawienia i patrz, jak obie metody uczą tę samą sieć.")
    lewa, srodek, prawa = st.columns(3)
    zadanie = lewa.selectbox(
        "Zadanie", list(ZADANIA), index=list(ZADANIA).index("ksiezyce"),
        format_func=lambda z: NAZWY_ZADAN.get(z, z),
    )
    metody = lewa.multiselect(
        "Metody", list(STYL), default=list(STYL), format_func=lambda m: STYL[m][0]
    )
    neurony = srodek.slider("Neurony ukryte", 1, 32, 8)
    budzet = srodek.select_slider(
        "Budżet (ewaluacje)", [1000, 2000, 5000, 10000, 20000], value=5000,
        format_func=liczba,
    )
    ziarno = prawa.number_input(
        "Ziarno losowości", 0, 9999, 0, help="Inna liczba to inne dane i inny start."
    )
    siec = Siec([ZADANIA[zadanie].WEJSCIA, neurony, ZADANIA[zadanie].WYJSCIA])
    prawa.metric("Liczba wag w sieci", siec.liczba_wag)

    tempo = st.radio("Tempo animacji", list(TEMPO), index=1, horizontal=True)
    start = st.button("Start", type="primary", disabled=not metody)
    miejsce = st.empty()
    miejsce_na_nowe = st.empty()  # znika na czas uczenia
    # Przycisk pod mapami prosi o naukę od nowa, z dodatkowymi punktami.
    powtorka = st.session_state.pop("powtorka", None)
    if start or powtorka:
        if powtorka:
            siec, dane, metody, budzet, ziarno, nazwa, przed = powtorka
        else:
            dane, nazwa, przed = ZADANIA[zadanie](ziarno), NAZWY_ZADAN[zadanie], {}
        ustawienia = (
            f"{nazwa}, {siec.liczba_wag} wag, ziarno {ziarno}, "
            f"przykładów do nauki: {len(dane.x)}"
        )
        historia = []
        for ewaluacje, stan in ucz_na_zywo(siec, dane, metody, budzet, ziarno):
            for metoda, s in stan.items():
                historia.append((STYL[metoda][0], ewaluacje, s["test"], s["blad"]))
            ekran = (siec, dane, budzet, ewaluacje, stan, historia, ustawienia, przed)
            with miejsce.container():
                pokaz_stan(*ekran)
            st.session_state["ostatni"] = ekran  # zostaje też po zatrzymaniu
            st.session_state["ostatnia_nauka"] = (ziarno, nazwa)
            time.sleep(TEMPO[tempo])
    elif "ostatni" in st.session_state:
        with miejsce.container():
            pokaz_stan(*st.session_state["ostatni"])
    if "ostatni" in st.session_state:
        siec, dane, budzet, _, stan, *_ = st.session_state["ostatni"]
        with miejsce_na_nowe.container():
            if dane.WEJSCIA == 2:
                pokaz_nowe_dane(siec, dane, budzet, stan)
            else:
                pokaz_wlasny_przyklad(siec, dane, stan)
    st.caption(
        "To pokaz jednego uruchomienia, zawsze do końca budżetu. Wyniki do pracy pochodzą z wielu powtórzeń "
        "(zakładka Wyniki)."
    )


def pokaz_stan(siec, zadanie, budzet, ewaluacje, stan, historia, ustawienia, przed):
    st.progress(
        ewaluacje / budzet,
        f"{ustawienia}: {liczba(ewaluacje)} z {liczba(budzet)} ewaluacji",
    )
    for kolumna, (metoda, s) in zip(st.columns(max(2, len(stan))), stan.items()):
        kolumna.markdown(f"**{STYL[metoda][0]}**")
        a, b = kolumna.columns(2)
        zmiana = None
        if metoda in przed:
            zmiana = f"{(s['test'] - przed[metoda]) * 100:+.1f} pkt proc.".replace(".", ",", 1)
        a.metric(
            "Trafność na nowych", procent(s["test"]), zmiana,
            help=f"Na danych, których sieć nie widziała ({len(zadanie.x_test)} przykładów).",
        )
        b.metric("Trafność na uczących", procent(s["ucz"]))
        rysunek = Figure(figsize=(4.2, 3.4), dpi=110, layout="constrained")
        pole = rysunek.subplots()
        if zadanie.WEJSCIA == 2:
            malo_punktow = len(zadanie.x) < 20
            rysuj_podzial(pole, siec, s["wagi"], zadanie, 160 if malo_punktow else 22)
        else:
            rysuj_pomylki(pole, siec, s["wagi"], zadanie)
        kolumna.pyplot(rysunek)
    if zadanie.WEJSCIA > 2:
        st.caption(
            "Kolorowe znaki to dane testowe, a czerwone kółko to pomyłka sieci. Sieć widzi "
            f"wszystkie {zadanie.WEJSCIA} cechy, na rysunku mieszczą się tylko dwie."
        )

    tabela = pd.DataFrame(historia, columns=["Metoda", "Ewaluacje", "Trafność", "Błąd"])
    lewa, prawa = st.columns(2)
    lewa.altair_chart(
        wykres_na_zywo(tabela, "Trafność", "Trafność na nowych danych", budzet)
    )
    prawa.altair_chart(wykres_na_zywo(tabela, "Błąd", "Błąd na danych uczących", budzet))


def przygotuj_powtorke(siec, zadanie, budzet, stan, nowe):
    """Dokłada nowe punkty do danych uczących i prosi o naukę od nowa."""
    ziarno, nazwa = st.session_state["ostatnia_nauka"]
    przed = {metoda: s["test"] for metoda, s in stan.items()}
    wieksze = zadanie.z_dodatkowymi(*nowe)
    st.session_state["powtorka"] = (
        siec, wieksze, list(stan), budzet, ziarno, nazwa, przed,
    )
    # Te punkty sieć już pozna, więc do sprawdzania trzeba wylosować inne.
    st.session_state["losowanie"] += 1


def pokaz_nowe_dane(siec, zadanie, budzet, stan):
    """Nauczona sieć odpowiada na punkty, których nigdy nie widziała."""
    st.divider()
    st.subheader("Sprawdź na nowych danych")
    st.write(
        "Tutaj sieć już się nie uczy, tylko odpowiada, dlatego granica stoi w miejscu. "
        "Żeby się zmieniła, daj sieciom te punkty do nauki."
    )

    kolumny = st.columns(3)
    ile = kolumny[0].slider("Ile nowych punktów", 10, 300, 100, step=10)
    losowanie = st.session_state.setdefault("losowanie", 0)
    if kolumny[0].button("Wylosuj inne punkty"):
        losowanie = st.session_state["losowanie"] = losowanie + 1
    nowe = zadanie.nowe_punkty(ile, losowanie)
    if nowe is not None:
        kolumny[0].button(
            "Naucz sieci od nowa z tymi punktami", type="primary",
            on_click=przygotuj_powtorke, args=(siec, zadanie, budzet, stan, nowe),
        )

    od = (zadanie.x.min(dim=0).values - 0.25).tolist()
    do = (zadanie.x.max(dim=0).values + 0.25).tolist()
    srodek = [round((a + b) / 2, 2) for a, b in zip(od, do)]
    poziomo = kolumny[1].slider("Twój punkt: poziomo", od[0], do[0], srodek[0])
    pionowo = kolumny[2].slider("Twój punkt: pionowo", od[1], do[1], srodek[1])
    moj = torch.tensor([[poziomo, pionowo]])

    if nowe is None:
        st.info(
            "XOR ma tylko 4 przykłady, więc nie ma czego losować. "
            "Możesz za to przesuwać swój punkt."
        )
    for kolumna, (metoda, s) in zip(st.columns(max(2, len(stan))), stan.items()):
        kolumna.markdown(f"**{STYL[metoda][0]}**")
        szansa = torch.sigmoid(siec.policz(s["wagi"], moj)).item()
        grupa = int(szansa > 0.5)
        pewnosc = max(szansa, 1 - szansa)
        kolor = ("zielona", "fioletowa")[grupa]
        kolumna.write(
            f"Twój punkt (gwiazdka): **grupa {grupa}, {kolor}**, "
            f"pewność {procent(pewnosc)}"
        )

        rysunek = Figure(figsize=(4.2, 3.4), dpi=110, layout="constrained")
        pole = rysunek.subplots()
        rysuj_podzial(pole, siec, s["wagi"], zadanie, 160 if nowe is None else 22, nowe)
        if nowe is not None:
            x, y = nowe
            zle = ((siec.policz(s["wagi"], x)[0] > 0) != (y > 0))[:, 0]
            kolumna.write(f"Nowe punkty: **{ile - zle.sum()} z {ile} dobrze**")
            pole.scatter(
                x[zle, 0], x[zle, 1], s=110, facecolors="none",
                edgecolors="#dc3c3d", linewidths=1.6,
            )
        pole.scatter(
            *moj[0], s=260, marker="*", color=GRUPY[grupa][1],
            edgecolors="#191919", linewidths=1.4, zorder=5,
        )
        kolumna.pyplot(rysunek)
    if nowe is not None:
        st.caption("Czerwone kółko to pomyłka: sieć przypisała punkt do złej grupy.")


def pokaz_wlasny_przyklad(siec, zadanie, stan):
    """Użytkownik podaje cechy, np. wymiary kwiatka, a nauczone sieci zgadują klasę."""
    st.divider()
    st.subheader("Podaj własny przykład")
    st.write("Ustaw cechy i zobacz, co odpowiedzą sieci. Teraz już się nie uczą.")
    # Cechy bez suwaka mają wartość typową, czyli medianę ze wszystkich danych.
    przyklad = zadanie.surowe.median(dim=0).values
    suwaki = zadanie.NA_SUWAKACH
    for numer, kolumna in zip(suwaki, st.columns(len(suwaki))):
        dane = zadanie.surowe[:, numer]
        od, do = dane.min().item(), dane.max().item()
        cyfry = -math.floor(math.log10((do - od) / 20))  # np. krok 0,1 dla centymetrów
        przyklad[numer] = kolumna.slider(
            zadanie.CECHY[numer], round(od, cyfry), round(do, cyfry),
            round(dane.median().item(), cyfry), step=10.0**-cyfry,
        )
    if len(suwaki) < zadanie.WEJSCIA:
        st.caption(
            f"Suwaki zmieniają {len(suwaki)} z {zadanie.WEJSCIA} cech. "
            "Pozostałe mają wartości typowe (mediana)."
        )
    x = zadanie.standaryzuj(przyklad[None])
    for kolumna, (metoda, s) in zip(st.columns(max(2, len(stan))), stan.items()):
        szanse = torch.softmax(siec.policz(s["wagi"], x)[0, 0], dim=0).tolist()
        najlepsza = szanse.index(max(szanse))
        kolumna.markdown(f"**{STYL[metoda][0]}**: to **{zadanie.KLASY[najlepsza]}**")
        for klasa, szansa in zip(zadanie.KLASY, szanse):
            kolumna.progress(szansa, f"{klasa}: {procent(szansa)}")


def wykres_na_zywo(tabela, kolumna, tytul, budzet):
    if kolumna == "Trafność":
        skala, os = alt.Scale(domain=[0.4, 1]), alt.Axis(format="%", title=None)
    else:
        potegi = [10.0**-k for k in range(10)]
        skala = alt.Scale(type="log")
        os = alt.Axis(
            values=potegi, title=None,
            labelExpr="replace(format(datum.value, '~f'), '.', ',')",
        )
    kolory = {nazwa: kolor for nazwa, kolor in STYL.values()}
    obecne = [nazwa for nazwa in kolory if nazwa in set(tabela["Metoda"])]
    return (
        alt.Chart(tabela, title=tytul, height=380)
        .mark_line(strokeWidth=2, clip=True)
        .encode(
            x=alt.X(
                "Ewaluacje",
                scale=alt.Scale(domain=[0, budzet]),
                axis=alt.Axis(labelExpr="replace(datum.label, ',', ' ')", grid=False),
            ),
            y=alt.Y(kolumna, scale=skala, axis=os),
            color=alt.Color(
                "Metoda",
                scale=alt.Scale(domain=obecne, range=[kolory[n] for n in obecne]),
                legend=alt.Legend(orient="bottom", title=None, labelLimit=300),
            ),
            tooltip=["Metoda", "Ewaluacje", alt.Tooltip(kolumna, format=".4f")],
        )
    )


def pokaz_wyjasnienie():
    st.markdown(
        """
Sieć neuronowa to pudełko z pokrętłami, czyli **wagami**. Uczenie to ustawianie
pokręteł tak, żeby odpowiedzi były dobre. Porównujemy dwa sposoby.
"""
    )
    lewa, prawa = st.columns(2)
    lewa.markdown(
        """
#### Gradient
Jeden uczeń z nauczycielem.

1. Sieć odpowiada na przykłady.
2. Liczymy błąd.
3. Propagacja wsteczna mówi, w którą stronę przekręcić każdą wagę.
4. Adam poprawia wszystkie wagi naraz.
"""
    )
    prawa.markdown(
        """
#### Ewolucja
Pięćdziesięciu uczniów bez nauczyciela.

1. Każda z 50 sieci rozwiązuje zadanie.
2. Najlepsze zostają rodzicami.
3. Dzieci dostają wagi po obojgu rodzicach.
4. Mutacja lekko zmienia wagi dzieci.
5. Dwie najlepsze sieci przechodzą dalej bez zmian.
"""
    )
    st.markdown(
        """
#### Słowniczek
- **Ewaluacja**: jedna sieć raz odpowiada na wszystkie przykłady uczące. Obie metody
  mają ich tyle samo.
- **Trafność na nowych**: ile odpowiedzi jest dobrych na danych, których sieć nie
  widziała. XOR ma tylko 4 przykłady, więc tam nowych danych nie ma.
- **Próbny egzamin (walidacja)**: osobne dane, które podpowiadają, kiedy przestać uczyć.
- **Przeuczenie**: na danych uczących jest coraz lepiej, a na nowych coraz gorzej.
- **Ziarno**: numer losowania. To samo ziarno daje zawsze ten sam wynik.
"""
    )


def main():
    st.set_page_config(page_title="Gradient a ewolucja", layout="wide")
    st.title("Gradient a ewolucja")
    st.caption("Porównanie dwóch sposobów uczenia sieci neuronowych")

    porownania = wczytaj_porownania()
    przeglad, wyniki, na_zywo, wyjasnienie = st.tabs(
        ["Przegląd", "Wyniki", "Na żywo", "Jak to działa"]
    )
    with przeglad:
        pokaz_przeglad(porownania)
    with wyniki:
        pokaz_wyniki(porownania)
    with wyjasnienie:
        pokaz_wyjasnienie()
    with na_zywo:  # na końcu, bo uczenie trwa, a reszta strony ma być już gotowa
        pokaz_na_zywo()


main()
