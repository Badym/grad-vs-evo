"""Zakładka „Autko”: 50 autek uczących się naraz i wyścig na nowym torze."""

import pandas as pd
import streamlit as st
import torch

from src import podglad_jazdy
from src.animacja import pokaz_animacje
from src.podglad_jazdy import SZUM, nauka, przejazdy, ucz_z_podgladem, zarys
from src.wykresy import STYL
from src.zadania.autko import PUNKTY
from src.zadania.tory import Tory

# Krótkie nazwy, żeby zmieściły się nad torami obok siebie.
NAZWY = {
    "reinforce": "Gradient", "ga": "Algorytm genetyczny", "es": "Strategia ewolucyjna",
    "losowanie": "Losowanie",
}
OPISY = {
    "droga": "Autko od razu po każdym ruchu wie, ile drogi przybyło.",
    "koniec": "Autko dopiero po jeździe dowiaduje się, jak daleko dojechało. "
    "Zmienia to tylko gradient: pozostałe metody zawsze patrzą na sam końcowy wynik.",
    "meta": "Kto nie dojedzie, dostaje zero, nawet jeśli zabrakło mu metra.",
}


def _animacja(klucz, numer, tor, pola, wyscig=False):
    pokaz_animacje(klucz, numer, pola, tor=zarys(tor), wyscig=wyscig)


@st.fragment  # kliknięcia tutaj nie odświeżają reszty strony
def pokaz_autko(rysuj_wykres):
    """rysuj_wykres: funkcja (tabela, budżet) -> wykres przebiegu nauki."""
    st.write(
        "Sieć widzi, jak daleko jest do krawędzi w pięciu kierunkach, i swoją prędkość. "
        "Steruje skrętem i gazem. Nikt jej nie mówi, który ruch był dobry: dostaje tylko punkty."
    )
    punkty = st.radio("Punkty", list(PUNKTY), format_func=PUNKTY.get, horizontal=True)
    st.caption(OPISY[punkty])
    lewa, srodek, _ = st.columns(3)
    budzet = lewa.select_slider("Budżet (ewaluacje)", [500, 1000, 2000, 3000], value=3000)
    ziarno = srodek.number_input(
        "Ziarno losowości", 0, 9999, 0, key="ziarno_autka",
        help="Inna liczba to inne tory do nauki i inny start.",
    )
    nauki = {m: nauka(punkty, m, budzet, ziarno) for m in NAZWY}
    stany = {m: podglad_jazdy.wczytaj(n) for m, n in nauki.items()}
    if not all(stany.values()):
        zapowiedz = st.empty()  # znika, gdy zaczyna się nauka
        with zapowiedz.container():
            st.info("Dla tych ustawień autka jeszcze się nie uczyły. Nauka potrwa do minuty.")
            if not st.button("Start", type="primary", key="start_autka"):
                return
        zapowiedz.empty()
        stany = _naucz(nauki, stany)

    _pokaz_nauke(nauki, stany)
    _pokaz_wyscig(nauki, stany)
    _pokaz_przebieg(stany, budzet, rysuj_wykres)


def _naucz(nauki, stany):
    """Uczy tylko te metody, których nie ma na dysku."""
    pasek, watki = st.progress(0.0), torch.get_num_threads()
    torch.set_num_threads(1)  # przy tak małej sieci jeden wątek jest najszybszy
    try:
        for metoda, opis in nauki.items():
            if stany[metoda]:
                continue
            for ewaluacje, stan in ucz_z_podgladem(opis):
                pasek.progress(
                    ewaluacje / opis["budzet"],
                    f"{NAZWY[metoda]}: {ewaluacje} z {opis['budzet']} prób",
                )
            podglad_jazdy.zapisz(opis, stan)
            stany[metoda] = stan
    finally:
        torch.set_num_threads(watki)
    pasek.empty()
    return stany


@st.cache_data(show_spinner="Przygotowuję animację", max_entries=6)
def _pola_nauki(pliki, _nauki, _stany):
    """`pliki` to klucz pamięci podręcznej: te same pliki dają tę samą animację."""
    tor = _tor_do_nauki(next(iter(_nauki.values()))["ziarno"])
    pola = []
    for metoda, opis in _nauki.items():
        szum = SZUM if metoda == "reinforce" else None
        pola.append({
            "tytul": NAZWY[metoda], "kolor": STYL[metoda][1],
            "momenty": [
                {"ewaluacje": e, "autka": przejazdy(opis["warstwy"], wagi, tor, szum)}
                for e, wagi in _stany[metoda]["autka"].items()
            ],
        })
    return pola


def _tor_do_nauki(ziarno):
    return Tory(1, 30_000 + ziarno)  # pierwszy z czterech torów, na których uczą się autka


def _pokaz_nauke(nauki, stany):
    st.subheader("Jak się uczą")
    pliki = [str(podglad_jazdy.plik(n)) for n in nauki.values()]
    numer = "|".join(pliki)
    ziarno = next(iter(nauki.values()))["ziarno"]
    _animacja("nauka", numer, _tor_do_nauki(ziarno), _pola_nauki(pliki, nauki, stany))
    st.caption(
        "50 autek naraz w kolejnych momentach nauki. Szare wypadły z toru albo nie zdążyły. "
        "W ewolucjach każde autko to inna sieć, a w gradiencie to 50 jazd tej samej sieci "
        "z losowo zmienianymi ruchami. Losowanie niczego się nie uczy: za każdym razem to "
        "50 zupełnie nowych sieci, a zapamiętywana jest tylko najlepsza."
    )


def _pokaz_wyscig(nauki, stany):
    st.subheader("Wyścig na nowym torze")
    st.write("Po jednym, najlepszym autku z każdej metody. Tego toru żadne z nich nie widziało.")
    numer_toru = st.session_state.setdefault("tor_wyscigu", 0)
    if st.button("Wylosuj inny tor"):
        numer_toru = st.session_state["tor_wyscigu"] = numer_toru + 1
    tor = Tory(1, 50_000 + numer_toru)
    autka = []
    for metoda, opis in nauki.items():
        (autko,) = przejazdy(opis["warstwy"], stany[metoda]["najlepsza"], tor)
        autka.append(autko | {"kolor": STYL[metoda][1]})
    pliki = [podglad_jazdy.plik(n).name for n in nauki.values()]
    pola = [{"tytul": "", "kolor": "", "momenty": [{"ewaluacje": 0, "autka": autka}]}]
    _animacja("wyscig", f"{numer_toru}|{pliki}", tor, pola, wyscig=True)
    for metoda, autko, kolumna in zip(nauki, autka, st.columns(len(nauki))):
        kwadrat = f'<span style="color:{autko["kolor"]}">&#9632;</span>'
        kolumna.markdown(
            f"{kwadrat} **{NAZWY[metoda]}**: {_opis_jazdy(autko)}", unsafe_allow_html=True
        )


def _opis_jazdy(autko):
    czas = f"{autko['czas']:.1f} s".replace(".", ",")
    if autko["wynik"] >= 1:
        return f"meta po {czas}"
    if autko["czas"] >= 25:
        return f"nie zdążyło, {autko['wynik']:.0%} okrążenia"
    return f"wypadło po {autko['wynik']:.0%} okrążenia"


def _pokaz_przebieg(stany, budzet, rysuj_wykres):
    st.subheader("Egzamin na 100 nowych torach")
    wiersze, historia = [], []
    for metoda, stan in stany.items():
        wiersze.append(
            {
                "Metoda": NAZWY[metoda],
                "Średnio przejechało": f"{stan['egzamin']:.0%} okrążenia",
                "Meta": f"na {stan['do_mety']:.0%} torów",
            }
        )
        historia += [(STYL[metoda][0], e, wynik, blad) for e, wynik, blad in stan["historia"]]
    st.table(pd.DataFrame(wiersze).set_index("Metoda"))
    tabela = pd.DataFrame(historia, columns=["Metoda", "Ewaluacje", "Trafność", "Błąd"])
    st.altair_chart(rysuj_wykres(tabela, budzet))
    st.caption(
        "To jedno uruchomienie. Wynik z 20 powtórzeń jest w zakładce Wyniki, w porównaniu Autko."
    )
