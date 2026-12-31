"""Interfejs w przeglądarce. Uruchomienie: uv run streamlit run app.py"""

import math
import re
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch
import yaml
from matplotlib.figure import Figure

from src.metody import WSPOLNA_SIEC
from src.na_zywo import ucz_na_zywo
from src.rysowanie import na_obrazek, pole_do_rysowania
from src.siec import Siec
from src.strona_autko import pokaz_autko
from src.strona_hodowla import pokaz_hodowle
from src.strona_labirynt import pokaz_labirynt
from src.strona_obraz import pokaz_obraz
from src.strona_robot import pokaz_robota
from src.ucieczka import LABIRYNTY
from src.wykresy import (
    GRUPY,
    OBRAZY,
    STYL,
    rysuj_obrazki,
    rysuj_parzystosc,
    rysuj_podzial,
    rysuj_pomylki,
)
from src.zadania import NAZWY_ZADAN, ZADANIA
from src.zadania.autko import PUNKTY
from src.zapis import wczytaj, zapisane, zapisz

POROWNANIA = Path(__file__).parent / "porownania"
WYKRESY = [
    ("obrazy.png", "Obrazy"),
    ("malowanie.png", "Krok po kroku"),
    ("twarz.png", "Twarz"),
    ("trasy.png", "Trasy"),
    ("chod.png", "Chód"),
    ("wyniki.png", "Wyniki"),
    ("miejsca.png", "Miejsca metod"),
    ("skalowalnosc.png", "Wielkość sieci"),
    ("rozmiar.png", "Rozmiar sieci"),
    ("sieci.png", "Znalezione sieci"),
    ("przyspieszenie.png", "Wiele rdzeni"),
    ("przyklady.png", "Przykłady"),
    ("krzywe.png", "Przebieg uczenia"),
    ("czas.png", "Czas"),
    ("mapa.png", "Mapa podziału"),
    ("trafnosc.png", "Trafność"),
    ("blad.png", "Błąd"),
    ("walidacja.png", "Próbny egzamin"),
    ("pomylki.png", "Pomyłki"),
]
# Ile sekund czekać po każdej klatce uczenia na żywo.
TEMPO = {"Bardzo wolno": 1.2, "Wolno": 0.5, "Szybko": 0.0}
# Większe sieci potrzebują delikatniejszych ustawień.
STARTOWE = {"neurony": 8, "budzet": 5000, "adam": 0.01, "sgd": 0.3, "ga": 0.3, "es": 0.1}
STARTOWE_ZADAN = {
    "parzystosc": {"neurony": 10, "budzet": 10000, "sgd": 1.0, "ga": 0.1, "es": 0.3},
    "cyfry": {"neurony": 32, "ga": 0.03, "es": 0.03},
    "rysunki": {"neurony": 64, "budzet": 2000, "adam": 0.001, "ga": 0.01, "es": 0.01},
}
NEURONY = {"tanh": "płynne (tanh)", "skok": "włączniki (-1 albo 1)"}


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
    return {nazwa: gotowe[nazwa] for nazwa in sorted(gotowe, key=miejsce_na_liscie)}


def miejsce_na_liscie(folder):
    """Kolejność jak w pracy: E1 zaczyna się od XOR, E10 jest po E9, a zbiorczy wynik na końcu."""
    numer = re.match(r"e(\d+)_", folder)
    return int(numer[1]) if numer else math.inf, folder != "e1_xor", folder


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
    if pd.isna(x):
        return "nie osiągnięto"
    return f"{x:,.0f}".replace(",", " ")


def procent(x):
    return f"{x:.1%}".replace(".", ",")


# --- Zakładki ---


def pokaz_przeglad(porownania):
    st.subheader("Wszystkie porównania")
    st.write("Mediana z powtórzeń. Im mniej ewaluacji i im wyższa trafność, tym lepiej.")
    wiersze = []
    for porownanie in porownania.values():
        if porownanie["config"].get("rodzaj") in ("zbiorcze", "rdzenie"):  # inne tabele
            continue
        for _, wynik in porownanie["wyniki"].iterrows():
            wagi = wynik.get("wagi")
            if wagi is None:
                wagi = Siec(porownanie["config"]["siec"]).liczba_wag
            nazwa = porownanie["nazwa"]
            if "zadanie" in wynik:  # NEAT: jedno porównanie, wiele zadań
                nazwa += f": {porownania[wynik['zadanie']]['nazwa']}"
            if "punkty" in wynik:
                nazwa += f", punkty {PUNKTY[wynik['punkty']]}"
            if "labirynt" in wynik:
                nazwa += f": {LABIRYNTY[wynik['labirynt']].lower()}"
            if "obraz" in wynik:
                nazwa += f": {OBRAZY[wynik['obraz']].lower()}".replace("\n", " ")
            wiersze.append(
                {
                    "Porównanie": nazwa,
                    "Wagi": liczba(wagi),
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
        "W Autku trafność to średnia przejechana część okrążenia na nowych torach. "
        "W Labiryncie to przebyta część drogi do mety. "
        "U Chodzącego robota to przebyta część trasy, a zamiast ewaluacji liczą się pojedyncze "
        "kroki symulatora. "
        "W Obrazie i Szczegółach to podobieństwo na punktach, których sieć nie widziała. "
        "W każdym porównaniu ustawienia metod są strojone, każda metoda dostaje tyle samo prób."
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
    st.write("Wybierz ustawienia i patrz, jak różne metody uczą tę samą sieć.")
    lewa, srodek, prawa = st.columns(3)
    zadanie = lewa.selectbox(
        "Zadanie", list(NAZWY_ZADAN), index=list(NAZWY_ZADAN).index("ksiezyce"),
        format_func=NAZWY_ZADAN.get,
    )
    aktywacja = lewa.radio(
        "Rodzaj neuronów", list(NEURONY), format_func=NEURONY.get, horizontal=True,
        help="Włącznik daje tylko -1 albo 1, więc zwykły gradient przez niego nie przechodzi.",
    )
    startowe = STARTOWE | STARTOWE_ZADAN.get(zadanie, {})
    # W sieci z płynnymi neuronami gradient zastępczy niczym się nie różni od zwykłego.
    do_wyboru = [m for m in WSPOLNA_SIEC if aktywacja == "skok" or m != "adam_zastepczy"]
    metody = lewa.multiselect(
        "Metody", do_wyboru, format_func=lambda m: STYL[m][0],
        # Więcej metod można włączyć samemu, ale wtedy animacja jest mniej czytelna.
        default=[
            m for m in do_wyboru if m != "sgd" and (m != "es" or zadanie == "rysunki")
        ],
    )
    neurony = srodek.slider("Neurony ukryte", 1, 128, startowe["neurony"])
    budzet = srodek.select_slider(
        "Budżet (ewaluacje)", [1000, 2000, 5000, 10000, 20000],
        value=startowe["budzet"],
        format_func=liczba,
    )
    ziarno = prawa.number_input(
        "Ziarno losowości", 0, 9999, 0, help="Inna liczba to inne dane i inny start."
    )
    siec = Siec([ZADANIA[zadanie].WEJSCIA, neurony, ZADANIA[zadanie].WYJSCIA], aktywacja)
    prawa.metric("Liczba wag w sieci", siec.liczba_wag)

    with st.expander("Ustawienia metod"):
        a, b, c, d = st.columns(4)
        ustawienia_metod = {
            "adam": {
                "krok_uczenia": a.select_slider(
                    "Adam: krok uczenia", [0.0003, 0.001, 0.003, 0.01, 0.03],
                    value=startowe["adam"],
                )
            },
            "ga": {
                "sila_mutacji": c.select_slider(
                    "Algorytm genetyczny: siła mutacji", [0.003, 0.01, 0.03, 0.1, 0.3],
                    value=startowe["ga"],
                    help="Przy większych sieciach lepiej działa słabsza mutacja.",
                )
            },
        }
        krok_sgd = b.select_slider(
            "SGD: krok uczenia", [0.03, 0.1, 0.3, 1.0, 3.0], value=startowe["sgd"],
            help="SGD zwykle potrzebuje większego kroku niż Adam.",
        )
        krok_es = d.select_slider(
            "Strategia ewolucyjna: krok uczenia", [0.003, 0.01, 0.03, 0.1, 0.3],
            value=startowe["es"],
        )
        if "sgd" in metody:
            ustawienia_metod["sgd"] = {"krok_uczenia": krok_sgd}
        if "es" in metody:
            ustawienia_metod["es"] = {"krok_uczenia": krok_es}
        if aktywacja == "skok":
            ustawienia_metod["adam_zastepczy"] = ustawienia_metod["adam"]
    tempo = st.radio("Tempo animacji", list(TEMPO), index=1, horizontal=True)
    start = st.button("Start", type="primary", disabled=not metody)
    miejsce_na_zapisane = st.empty()
    miejsce = st.empty()
    miejsce_na_nowe = st.empty()  # znika na czas uczenia
    # Przycisk pod mapami prosi o naukę od nowa, z dodatkowymi punktami.
    powtorka = st.session_state.pop("powtorka", None)
    if start or powtorka:
        if powtorka:
            siec, dane, metody, budzet, ziarno, zadanie, ustawienia_metod, przed = powtorka
        else:
            dane, przed = ZADANIA[zadanie](ziarno), {}
        st.session_state.pop("wczytane", None)
        historia = []
        for ewaluacje, stan in ucz_na_zywo(
            siec, dane, metody, budzet, ziarno, ustawienia_metod
        ):
            for metoda, s in stan.items():
                historia.append((STYL[metoda][0], ewaluacje, s["test"], s["blad"]))
            nauka = {
                "zadanie": zadanie, "siec": siec, "dane": dane, "budzet": budzet,
                "ziarno": ziarno, "ustawienia": ustawienia_metod, "ewaluacje": ewaluacje,
                "stan": stan, "historia": historia, "przed": przed,
            }
            with miejsce.container():
                pokaz_stan(nauka)
            st.session_state["ostatni"] = nauka  # zostaje też po zatrzymaniu
            time.sleep(TEMPO[tempo])
        zapisz(nauka)
    else:
        if "ostatni" not in st.session_state:
            for plik in zapisane():  # po otwarciu strony: ostatnio uczone
                if wczytaj_na_strone(plik):
                    break
        if "ostatni" in st.session_state:
            with miejsce.container():
                pokaz_stan(st.session_state["ostatni"])
    with miejsce_na_zapisane.container():
        pokaz_zapisane()
    if "ostatni" in st.session_state:
        nauka = st.session_state["ostatni"]
        siec, dane, budzet, stan = (nauka[k] for k in ("siec", "dane", "budzet", "stan"))
        with miejsce_na_nowe.container():
            if dane.WEJSCIA == 2:
                pokaz_nowe_dane(siec, dane, budzet, stan)
            elif hasattr(dane, "OBRAZEK"):
                pokaz_rysowanie(siec, dane, stan)
                pokaz_wybrany_obrazek(siec, dane, stan)
            elif nauka["zadanie"] == "parzystosc":
                pokaz_wlasny_uklad(siec, dane, stan)
            else:
                pokaz_wlasny_przyklad(siec, dane, stan)
    st.caption(
        "To pokaz jednego uruchomienia. Nauka na żywo trwa zawsze do końca budżetu. "
        "Wyniki do pracy pochodzą z wielu powtórzeń (zakładka Wyniki)."
    )


def pokaz_zapisane():
    """Lista zapisanych sieci. Wybranie jednej od razu pokazuje ją na stronie."""
    pliki = zapisane()
    if pliki:
        st.selectbox(
            "Zapisane sieci", pliki, index=None, format_func=opisz_plik, key="wybor_zapisu",
            placeholder="Wybierz, żeby wczytać bez uczenia", on_change=wczytaj_wybrane,
        )
    if "wczytane" in st.session_state:
        st.info(
            f"Wczytano sieci nauczone {st.session_state['wczytane']}. "
            "Start uczy nowe, według ustawień powyżej."
        )
    if "blad_wczytania" in st.session_state:
        st.warning(st.session_state.pop("blad_wczytania"))


def wczytaj_wybrane():
    plik = st.session_state["wybor_zapisu"]
    st.session_state["wybor_zapisu"] = None  # żeby dało się wybrać to samo drugi raz
    if plik:
        wczytaj_na_strone(plik)


def wczytaj_na_strone(plik):
    """Zwraca, czy się udało."""
    try:
        st.session_state["ostatni"] = wczytaj(plik)
        st.session_state["wczytane"] = data_pliku(plik)
    except Exception:  # np. uszkodzony plik: strona ma działać dalej
        st.session_state["blad_wczytania"] = f"Nie udało się wczytać pliku {plik.name}."
        return False
    return True


def data_pliku(plik):
    return datetime.fromtimestamp(plik.stat().st_mtime).strftime("%d.%m.%Y o %H:%M")


def opisz_plik(plik):
    czesci = re.fullmatch(r"(\w+)_(\d+)wag_(\d+)ewaluacji_ziarno(\d+)_\w+", plik.stem)
    if not czesci:  # np. plik, któremu ktoś zmienił nazwę
        return f"{plik.stem} ({data_pliku(plik)})"
    zadanie, wagi, ewaluacje, ziarno = czesci.groups()
    return (
        f"{NAZWY_ZADAN.get(zadanie, zadanie)}, {liczba(int(wagi))} wag, "
        f"budżet {liczba(int(ewaluacje))}, ziarno {ziarno} ({data_pliku(plik)})"
    )


def pokaz_stan(nauka):
    siec, zadanie, stan = nauka["siec"], nauka["dane"], nauka["stan"]
    budzet, ewaluacje = nauka["budzet"], nauka["ewaluacje"]
    historia, przed = nauka["historia"], nauka["przed"]
    st.progress(
        ewaluacje / budzet,
        f"{NAZWY_ZADAN[nauka['zadanie']]}, neurony: {NEURONY[siec.aktywacja]}, "
        f"{siec.liczba_wag} wag, ziarno {nauka['ziarno']}, "
        f"przykładów do nauki: {len(zadanie.x)}: "
        f"{liczba(ewaluacje)} z {liczba(budzet)} ewaluacji",
    )
    # XOR i parzystość: sieć widzi wszystkie przykłady i nie ma czego nazwać nowym.
    sa_nowe = zadanie.x_test is not zadanie.x
    nazwa_trafnosci = "Trafność na nowych" if sa_nowe else "Trafność"
    if sa_nowe:
        opis = f"Na danych, których sieć nie widziała. Liczba przykładów: {len(zadanie.x_test)}."
    else:
        opis = "To zadanie nie ma osobnych danych testowych: sieć widzi wszystkie przykłady."
    for kolumna, (metoda, s) in zip(st.columns(max(2, len(stan))), stan.items()):
        kolumna.markdown(f"**{STYL[metoda][0]}**")
        a, b = kolumna.columns(2)
        zmiana = None
        if metoda in przed:
            zmiana = f"{(s['test'] - przed[metoda]) * 100:+.1f} pkt proc.".replace(".", ",", 1)
        a.metric(
            nazwa_trafnosci, procent(s["test"]), zmiana, help=opis,
        )
        b.metric("Trafność na uczących", procent(s["ucz"]))
        rysunek = Figure(figsize=(4.2, 3.4), dpi=110, layout="constrained")
        if zadanie.WEJSCIA == 2:
            wielkosc = 160 if len(zadanie.x) < 20 else 22
            rysuj_podzial(rysunek.subplots(), siec, s["wagi"], zadanie, wielkosc)
        elif hasattr(zadanie, "OBRAZEK"):
            rysuj_obrazki(rysunek, siec, s["wagi"], zadanie)
        elif nauka["zadanie"] == "parzystosc":
            rysuj_parzystosc(rysunek.subplots(), siec, s["wagi"], zadanie)
        else:
            rysuj_pomylki(rysunek.subplots(), siec, s["wagi"], zadanie)
        kolumna.pyplot(rysunek)
    if hasattr(zadanie, "OBRAZEK"):
        st.caption("Nad obrazkiem jest odpowiedź sieci. Czerwony krzyżyk to pomyłka.")
    elif nauka["zadanie"] == "parzystosc":
        st.caption(
            "Wszystkie 32 układy. Zielone tło: sieć mówi, że liczba jedynek jest parzysta, "
            "fioletowe: że nieparzysta. Czerwona kreska to pomyłka."
        )
    elif zadanie.WEJSCIA > 2:
        st.caption(
            "Kolorowe znaki to dane testowe, a czerwone kółko to pomyłka sieci. Sieć widzi "
            f"wszystkie {zadanie.WEJSCIA} cechy, na rysunku mieszczą się tylko dwie."
        )

    tabela = pd.DataFrame(historia, columns=["Metoda", "Ewaluacje", "Trafność", "Błąd"])
    lewa, prawa = st.columns(2)
    lewa.altair_chart(
        wykres_na_zywo(
            tabela, "Trafność", nazwa_trafnosci + (" danych" if sa_nowe else ""), budzet
        )
    )
    prawa.altair_chart(wykres_na_zywo(tabela, "Błąd", "Błąd na danych uczących", budzet))


def przygotuj_powtorke(siec, zadanie, budzet, stan, nowe):
    """Dokłada nowe punkty do danych uczących i prosi o naukę od nowa."""
    nauka = st.session_state["ostatni"]
    przed = {metoda: s["test"] for metoda, s in stan.items()}
    wieksze = zadanie.z_dodatkowymi(*nowe)
    st.session_state["powtorka"] = (
        siec, wieksze, list(stan), budzet, nauka["ziarno"], nauka["zadanie"],
        nauka["ustawienia"], przed,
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
    # Wczytana sieć mogła już uczyć się na tych punktach. Wtedy losujemy dalej.
    while nowe is not None and (nowe[0][:, None] == zadanie.x[None]).all(dim=2).any():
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


def pokaz_wlasny_uklad(siec, zadanie, stan):
    """Użytkownik ustawia zera i jedynki, a sieci mówią, czy jedynek jest nieparzyście."""
    st.divider()
    st.subheader("Ustaw własny układ")
    st.write("Włącz kilka jedynek i zobacz, co odpowiedzą sieci. Teraz już się nie uczą.")
    kolumny = st.columns(zadanie.WEJSCIA)
    uklad = [k.toggle(f"Liczba {nr}", nr == 1) for nr, k in enumerate(kolumny, 1)]
    st.write(
        f"Jedynek: **{sum(uklad)}**, czyli dobra odpowiedź to "
        f"**{('parzysta', 'nieparzysta')[sum(uklad) % 2]}**."
    )
    x = torch.tensor([uklad], dtype=torch.float32)
    for kolumna, (metoda, s) in zip(st.columns(max(2, len(stan))), stan.items()):
        szansa = torch.sigmoid(siec.policz(s["wagi"], x)).item()
        odpowiedz = ("parzysta", "nieparzysta")[int(szansa > 0.5)]
        kolumna.markdown(
            f"**{STYL[metoda][0]}**: **{odpowiedz}**, "
            f"pewność {procent(max(szansa, 1 - szansa))}"
        )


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
    pokaz_szanse(siec, zadanie, stan, x)


@st.fragment  # po każdej kresce odświeża się tylko ta część strony
def pokaz_rysowanie(siec, zadanie, stan):
    """Użytkownik rysuje myszką, a nauczone sieci mówią, co widzą."""
    st.divider()
    st.subheader("Narysuj to samodzielnie")
    st.write(f"{zadanie.RYSUJ} Sieci odpowiadają po każdej kresce.")
    bok = zadanie.OBRAZEK[0]
    lewa, prawa = st.columns([1, 1.3])
    with lewa:
        kreski = pole_do_rysowania(f"plotno{bok}", pedzel=16 if bok == 8 else 9)
    if not kreski:
        prawa.info("Tutaj zobaczysz, jak Twój rysunek widzi sieć.")
        return
    obrazek = na_obrazek(kreski, zadanie)
    x = zadanie.standaryzuj(obrazek[None])
    prawa.pyplot(narysuj_obrazek(zadanie, x[0]), width=240)
    prawa.caption(f"Tak widzi to sieć: tylko {bok} na {bok} punktów.")
    pokaz_szanse(siec, zadanie, stan, x)
    st.caption(zadanie.UWAGA)


def narysuj_obrazek(zadanie, x):
    rysunek = Figure(figsize=(2, 2), dpi=110, layout="constrained")
    pole = rysunek.subplots()
    pole.imshow(x.reshape(zadanie.OBRAZEK).numpy(), cmap="Greys", vmin=0, vmax=1)
    pole.set(xticks=[], yticks=[])
    return rysunek


def pokaz_wybrany_obrazek(siec, zadanie, stan):
    """Użytkownik wybiera obrazek testowy, a nauczone sieci mówią, co widzą."""
    st.divider()
    st.subheader("Pokaż sieciom wybrany obrazek")
    st.write("Tych obrazków sieci nie widziały podczas nauki. Teraz już się nie uczą.")
    lewa, prawa = st.columns([1, 2])
    ile = len(zadanie.x_test)
    numer = lewa.number_input(f"Numer obrazka (0-{ile - 1})", 0, ile - 1, 0)
    lewa.write(f"Prawdziwa odpowiedź: **{zadanie.KLASY[zadanie.y_test[numer]]}**")
    prawa.pyplot(narysuj_obrazek(zadanie, zadanie.x_test[numer]), width=220)
    pokaz_szanse(siec, zadanie, stan, zadanie.x_test[numer][None])


def pokaz_szanse(siec, zadanie, stan, x):
    """Odpowiedź każdej sieci i jej pewność, najwyżej trzy najbardziej prawdopodobne."""
    for kolumna, (metoda, s) in zip(st.columns(max(2, len(stan))), stan.items()):
        szanse = torch.softmax(siec.policz(s["wagi"], x)[0, 0], dim=0)
        najlepsze = szanse.argsort(descending=True).tolist()
        kolumna.markdown(f"**{STYL[metoda][0]}**: to **{zadanie.KLASY[najlepsze[0]]}**")
        pokazane = najlepsze[:3] if len(najlepsze) > 3 else sorted(najlepsze)
        for klasa in pokazane:
            szansa = min(1.0, szanse[klasa].item())
            kolumna.progress(szansa, f"{zadanie.KLASY[klasa]}: {procent(szansa)}")


def wykres_na_zywo(tabela, kolumna, tytul, budzet):
    if kolumna == "Trafność":
        # Zwykle od 40%, ale słabsze wyniki też mają być widoczne.
        dol = min(0.4, math.floor(tabela["Trafność"].min() * 10) / 10)
        skala, os = alt.Scale(domain=[dol, 1]), alt.Axis(format="%", title=None)
    else:
        potegi = [10.0**-k for k in range(10)]
        # Zera nie da się pokazać na skali logarytmicznej.
        tabela = tabela.assign(**{kolumna: tabela[kolumna].clip(lower=potegi[-1])})
        skala = alt.Scale(type="log")
        os = alt.Axis(
            values=potegi, title=None,
            labelExpr="replace(format(datum.value, '.9~f'), '.', ',')",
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
                # Trzy nazwy nie mieszczą się obok siebie, więc idą jedna pod drugą.
                legend=alt.Legend(
                    orient="bottom", title=None, labelLimit=300,
                    columns=1 if len(obecne) > 2 else 2,
                ),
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
4. SGD albo Adam poprawia wszystkie wagi naraz.

**SGD** zawsze kręci według tej samej prostej zasady. **Adam** pamięta poprzednie kroki
i dobiera wielkość kroku osobno dla każdej wagi.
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
#### Strategia ewolucyjna
Druga odmiana ewolucji. Zamiast 50 różnych uczniów jest jeden i 50 jego lekko zmienionych
kopii. Uczeń przesuwa się w stronę tych kopii, którym poszło najlepiej, i tak w kółko.
Tu też nie ma nauczyciela: liczy się tylko to, która kopia wypadła lepiej od innych.

#### NEAT: sieć, która sama się buduje
Zwykle to człowiek wybiera, ile neuronów ma sieć. NEAT zaczyna od najmniejszej możliwej,
w której wejścia są połączone wprost z odpowiedzią. Mutacja zmienia nie tylko wagi, ale czasem
dokłada nowy neuron albo nowe połączenie. Nowy pomysł na początku zwykle działa gorzej, więc
sieci są dzielone na **gatunki**: każda konkuruje najpierw z podobnymi do siebie i ma czas się
poprawić. Wynik jest w zakładce Wyniki, bo NEAT nie używa tej samej sieci co inne metody.

#### Gdy neurony są włącznikami
Gradient potrzebuje neuronów, które zmieniają się płynnie, jak ściemniacz światła. Włącznik
daje tylko -1 albo 1: mała zmiana wagi zwykle nic nie zmienia, więc nie wiadomo, w którą
stronę kręcić. Zwykły gradient uczy wtedy tylko ostatnią warstwę.

- **Gradient zastępczy** to sztuczka: przy liczeniu gradientu udajemy, że włącznik to ściemniacz.
- **Ewolucji** to nie przeszkadza, bo patrzy tylko na to, która sieć wypadła najlepiej.

#### Gdy nie ma klucza odpowiedzi
Autko na torze dostaje tylko punkty za jazdę. Nikt mu nie mówi, który ruch był zły.

- **Gradient (REINFORCE)** próbuje lekko zmienionych ruchów. Te, po których było więcej punktów
  niż zwykle, sieć robi potem częściej, a te gorsze rzadziej.
- **Ewolucja** działa bez żadnych zmian: patrzy tylko na końcowy wynik każdego autka.
- **Losowanie** to punkt odniesienia: żadnej nauki, tylko nowe losowe sieci i pamiętanie
  najlepszej. Pokazuje, ile daje samo szczęście.

#### Gdy punkty prowadzą w pułapkę
Robot w labiryncie dostaje punkty za to, jak blisko mety skończył. Czasem najbliżej jest
w ślepym zaułku, tuż za ścianą. Żeby naprawdę dojść, trzeba się najpierw oddalić, czyli
stracić punkty.

- **Kto goni za punktami**, wchodzi w zaułek i trudno mu stamtąd wyjść, bo każdy ruch
  z powrotem wygląda na gorszy.
- **Kto szuka nowości**, dostaje punkty za dojście tam, gdzie nikt jeszcze nie był. W zaułku
  po chwili nie ma już nic nowego, więc idzie dalej, aż w końcu trafia na metę.

#### Gdy sieć maluje obraz
Sieć dostaje miejsce na obrazku i ma podać kolor. Ma tylko ok. 1500 wag, a obraz to ponad
12 tysięcy liczb, więc nie może po prostu zapamiętać każdego punktu: musi znaleźć regułę.

- **Gradient** dostaje podpowiedź dla każdej wagi i każdego punktu, więc szybko dopracowuje szczegóły.
- **Ewolucja** dostaje jedną liczbę na cały obraz: jak bardzo jest podobny. Najpierw łapie więc
  duże plamy koloru, a szczegóły przychodzą jej z trudem. Gdy oczy i uśmiech buźki liczą się
  w ocenie 10 razy mocniej, maluje je dużo wyraźniej.

#### Gdy nie ma nawet punktów: hodowla
W zakładce Hodowla obrazy ocenia człowiek. Nie da się napisać wzoru na to, co się komuś podoba,
więc gradient nie ma z czego policzyć podpowiedzi. Ewolucji wystarczy, że ktoś wskaże najlepszych.

Obie metody mogą też współpracować: gradient maluje buźkę, a ewolucja robi z niej odmiany.

#### Słowniczek
- **Ewaluacja**: jedna sieć raz odpowiada na wszystkie przykłady uczące. Obie metody
  mają ich tyle samo.
- **Trafność na nowych**: ile odpowiedzi jest dobrych na danych, których sieć nie
  widziała. W XOR i parzystości sieć widzi wszystkie przykłady, więc nowych danych nie ma.
- **Próbny egzamin (walidacja)**: osobne dane, które podpowiadają, kiedy przestać uczyć.
- **Strojenie**: wybór ustawień, np. wielkości kroku. Każda metoda dostaje tyle samo prób.
- **Przeuczenie**: na danych uczących jest coraz lepiej, a na nowych coraz gorzej.
- **Rdzeń**: część procesora, która liczy samodzielnie. Ewolucja może oceniać różne sieci
  na różnych rdzeniach naraz.
- **Ziarno**: numer losowania. To samo ziarno daje zawsze ten sam wynik.
"""
    )


def main():
    st.set_page_config(page_title="Gradient a ewolucja", layout="wide")
    st.title("Gradient a ewolucja")
    st.caption("Porównanie dwóch sposobów uczenia sieci neuronowych")

    porownania = wczytaj_porownania()
    przeglad, wyniki, na_zywo, autko, labirynt, robot, obraz, hodowla, wyjasnienie = st.tabs(
        [
            "Przegląd", "Wyniki", "Na żywo", "Autko", "Labirynt", "Robot", "Obraz", "Hodowla",
            "Jak to działa",
        ]
    )
    with przeglad:
        pokaz_przeglad(porownania)
    with wyniki:
        pokaz_wyniki(porownania)
    with wyjasnienie:
        pokaz_wyjasnienie()
    with autko:
        pokaz_autko(
            lambda tabela, budzet: wykres_na_zywo(
                tabela, "Trafność", "Przejechana część okrążenia na nowych torach", budzet
            )
        )
    with labirynt:
        pokaz_labirynt()
    with robot:
        pokaz_robota()
    with obraz:
        pokaz_obraz(
            lambda tabela, budzet: wykres_na_zywo(
                tabela, "Trafność", "Podobieństwo na nowych punktach", budzet
            )
        )
    with hodowla:
        pokaz_hodowle()
    with na_zywo:  # na końcu, bo uczenie trwa, a reszta strony ma być już gotowa
        pokaz_na_zywo()


main()
