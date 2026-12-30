"""Zakładka „Labirynt”: gdzie kończą roboty i czy pułapka zatrzymuje je na dobre."""

import streamlit as st
import torch

from src import podglad_labiryntu
from src.animacja import pokaz_animacje
from src.podglad_labiryntu import MOMENTY, POROWNANIE, nauka, ucz_z_podgladem, zadanie_nauki
from src.ucieczka import LABIRYNTY
from src.wykresy import STYL
from src.zadania.labirynty import BOK

# Górny rząd dostaje punkty za bliskość mety. W dolnym dwie metody szukają nowych miejsc.
NAZWY = {
    "reinforce": "Gradient", "ga": "Algorytm genetyczny", "es": "Strategia ewolucyjna",
    "reinforce_nowosc": "Gradient za nowość", "ga_nowosc": "Ewolucja za nowość",
    "losowanie": "Losowanie",
}
OPISY = {
    "pulapka": "Kto idzie prosto na metę, trafia w ślepy zaułek. Trzeba się najpierw oddalić.",
    "prosty": "Droga jest tak samo długa, ale każdy jej krok zbliża do mety.",
}
JEDNOSTKA = 100  # pole labiryntu na stronie: liczby całkowite zajmują mniej miejsca


@st.fragment  # kliknięcia tutaj nie odświeżają reszty strony
def pokaz_labirynt():
    st.write(
        "Robot widzi, jak daleko jest do ściany w pięciu kierunkach, i ma kompas, który pokazuje "
        "metę w linii prostej, przez ściany. Punkty dostaje za to, jak blisko niej skończył. "
        "Metody **za nowość** dostają je za coś innego: za dojście tam, gdzie nikt jeszcze nie był."
    )
    if not (POROWNANIE / "strojenie.csv").exists():
        st.info("Najpierw policz porównanie: uv run python run.py e9_labirynt")
        return
    lewa, prawa = st.columns(2)
    rodzaj = lewa.radio(
        "Labirynt", ["pulapka", "prosty"], format_func=LABIRYNTY.get, horizontal=True
    )
    ziarno = prawa.number_input(
        "Numer labiryntu", 0, 9999, 0, key="ziarno_labiryntu",
        help="Inna liczba to inny labirynt i inny start nauki. Od 0 do 2 są już gotowe.",
    )
    st.caption(OPISY[rodzaj])
    nauki = {m: nauka(rodzaj, m, ziarno) for m in NAZWY}
    stany = {m: podglad_labiryntu.wczytaj(n) for m, n in nauki.items()}
    if not all(stany.values()):
        zapowiedz = st.empty()  # znika, gdy zaczyna się nauka
        with zapowiedz.container():
            st.info("W tym labiryncie roboty jeszcze się nie uczyły. Nauka potrwa do 2 minut.")
            if not st.button("Start", type="primary", key="start_labiryntu"):
                return
        zapowiedz.empty()
        stany = _naucz(nauki, stany)

    pliki = [str(podglad_labiryntu.plik(n)) for n in nauki.values()]
    labirynt = zadanie_nauki(nauki["ga"]).labirynt
    st.subheader("Jak szukają drogi")
    pokaz_animacje(
        "labirynt", "|".join(pliki), _pola(pliki, labirynt, stany), labirynt=_mapa(labirynt),
        kolumny=3,
    )
    st.caption(
        "50 ostatnich robotów w kolejnych momentach nauki. Kropki: gdzie kończyły wszystkie "
        "roboty do tej pory. Zielone pole to meta, kółko to start. W ewolucjach i losowaniu każdy "
        "robot to inna sieć, a w gradiencie to spacery jednej sieci z losowo zmienianymi ruchami. "
        "Nauka kończy się, gdy sieć dojdzie do mety sama. Dlatego w gradiencie jakiś robot może "
        "być na mecie, a nauka trwa dalej."
    )
    _pokaz_najlepsze(pliki, labirynt, stany)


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
            podglad_labiryntu.zapisz(opis, stan)
            stany[metoda] = stan
    finally:
        torch.set_num_threads(watki)
    pasek.empty()
    return stany


def _na_strone(polozenia):
    """Środek labiryntu to (0, 0). Wynik to zwykła lista: x, y, x, y..."""
    return ((polozenia - BOK / 2) * JEDNOSTKA).round().int().flatten().tolist()


def _mapa(labirynt):
    pionowe, poziome = labirynt.sciany.unbind(0)
    pionowe = pionowe[:, [0, 1, 0, 2]]  # x, y od, x, y do
    poziome = poziome[:, [1, 0, 2, 0]]  # x od, y, x do, y
    sciany = _na_strone(torch.cat([pionowe, poziome]))
    start, meta = torch.tensor([labirynt.start, labirynt.meta]) + 0.5
    return {
        "bok": BOK * JEDNOSTKA, "sciany": [sciany[i : i + 4] for i in range(0, len(sciany), 4)],
        "start": _na_strone(start), "meta": _na_strone(meta),
    }


def _robot(trasa, labirynt):
    start = torch.tensor([labirynt.start]) + 0.5
    doszedl = bool((trasa[-1].floor() == torch.tensor(labirynt.meta)).all())
    ruszal = (trasa != trasa[-1]).any(dim=1).sum().item()  # potem już tylko stał
    trasa = torch.cat([start, trasa[: ruszal + 1]])
    return {"t": _na_strone(trasa), "wynik": int(doszedl)}


@st.cache_data(show_spinner="Przygotowuję animację", max_entries=6)
def _pola(pliki, _labirynt, _stany):
    """`pliki` to klucz pamięci podręcznej: te same pliki dają tę samą animację."""
    pola = []
    for metoda in NAZWY:
        stan = _stany[metoda]
        momenty = [m for m in stan["momenty"] if m in MOMENTY or m == stan["do_mety"]]
        pola.append({
            "tytul": NAZWY[metoda], "kolor": STYL[metoda][1], "konce": _na_strone(stan["konce"]),
            "momenty": [
                {
                    "ewaluacje": m, "ile_koncow": stan["momenty"][m]["ile_koncow"],
                    "autka": [_robot(t, _labirynt) for t in stan["momenty"][m]["trasy"]],
                }
                for m in momenty
            ],
        })
    return pola


def _pokaz_najlepsze(pliki, labirynt, stany):
    st.subheader("Najlepszy robot każdej metody")
    roboty = [
        _robot(stany[m]["trasa"], labirynt) | {"kolor": STYL[m][1]} for m in NAZWY
    ]
    pole = {"tytul": "", "kolor": "", "momenty": [{"ewaluacje": 0, "autka": roboty}]}
    lewa, prawa = st.columns(2)
    with lewa:
        pokaz_animacje(
            "najlepsi", "|".join(pliki), [pole], labirynt=_mapa(labirynt), wyscig=True
        )
    with prawa:
        for metoda in NAZWY:
            stan = stany[metoda]
            opis = f"meta po {stan['do_mety']} próbach" if stan["do_mety"] else "nie doszedł"
            st.markdown(
                f'<span style="color:{STYL[metoda][1]}">&#9632;</span> '
                f"**{NAZWY[metoda]}**: {opis}", unsafe_allow_html=True,
            )
        st.caption(
            "To jeden labirynt. Wynik z 20 labiryntów jest w zakładce Wyniki, w porównaniu "
            "Labirynt."
        )
