"""Zakładka „Robot”: jak dwunożny robot uczy się chodzić, od pierwszego upadku."""

import streamlit as st

from src import podglad_robota
from src.animacja_robota import pokaz_spacery
from src.podglad_robota import ksztalty, nagraj, teren
from src.wykresy import STYL
from src.zadania.chodzenie import KONIEC, START

NAZWY = {"ppo": "Gradient (PPO)", "es": "Strategia ewolucyjna", "ga": "Algorytm genetyczny"}
PIERWSZA_TRASA = 2000  # inne trasy niż w nauce i na egzaminie


@st.fragment  # kliknięcia tutaj nie odświeżają reszty strony
def pokaz_robota():
    st.write(
        "Robot ma dwie nogi i cztery silniki: w biodrach i w kolanach. Sieć dostaje 24 liczby, "
        "na przykład pochylenie i ułożenie nóg, i 50 razy na sekundę decyduje, jak mocno ruszyć "
        "każdym silnikiem. Nikt jej nie mówi, jak się chodzi. Widzi tylko punkty: za drogę "
        "do przodu, a za upadek minus 100."
    )
    powtorzenia = [z for z in range(20) if all(podglad_robota.plik(m, z).exists() for m in NAZWY)]
    if not powtorzenia:
        st.info(
            "Robot jeszcze się nie uczył. Nauka trwa kilka godzin, więc najlepiej zostawić ją "
            "na noc: uv run python run.py e10_chodzenie"
        )
        return
    lewa, prawa = st.columns(2)
    ziarno = lewa.radio(
        "Powtórzenie", powtorzenia, horizontal=True, key="powtorzenie_robota",
        help="Każde to osobna nauka, od innej losowej sieci.",
    )
    st.session_state.setdefault("trasa_robota", PIERWSZA_TRASA)
    if prawa.button("Wylosuj inną trasę"):
        st.session_state["trasa_robota"] += 1
    trasa = st.session_state["trasa_robota"]

    stany = {m: podglad_robota.wczytaj(m, ziarno) for m in NAZWY}
    pliki = [(str(podglad_robota.plik(m, ziarno)), _zmieniony(m, ziarno)) for m in NAZWY]
    pokaz_spacery(
        "robot", f"{pliki}|{trasa}", _pola(pliki, trasa, stany), _tysieczne(teren(trasa)),
        ksztalty(), START, KONIEC,
    )
    st.caption(
        "Trzy metody na tej samej trasie, której żadna nie widziała w nauce. Najpierw idzie "
        "najlepsza sieć każdej metody. „Graj” po jej spacerze pokazuje całą naukę od początku, "
        "a suwak przenosi do wybranego momentu. Kreski w ziemi są co 10% trasy. Spacer trwa "
        "najwyżej 32 sekundy."
    )
    for metoda, stan in stany.items():
        st.markdown(
            f'<span style="color:{STYL[metoda][1]}">&#9632;</span> **{NAZWY[metoda]}**: '
            f"na 50 trasach egzaminu przechodzi średnio {stan['droga']:.0%} trasy, "
            f"a do samego końca dochodzi w {stan['do_konca']:.0%} prób",
            unsafe_allow_html=True,
        )


def _zmieniony(metoda, ziarno):
    return podglad_robota.plik(metoda, ziarno).stat().st_mtime


def _tysieczne(punkty):
    return [round(1000 * v) for punkt in punkty for v in punkt]


@st.cache_data(show_spinner="Roboty idą", max_entries=6)
def _pola(pliki, trasa, _stany):
    """`pliki` to klucz pamięci podręcznej: te same pliki dają tę samą animację."""
    # Wszystkie metody mają te same momenty, żeby suwak przestawiał je razem.
    wspolne = sorted(set.intersection(*(set(s["momenty"]) for s in _stany.values())))
    pola = []
    for metoda, stan in _stany.items():
        momenty = [(podpis_momentu(m), stan["momenty"][m]) for m in wspolne]
        najlepsza = f"Najlepsza sieć, {podpis_momentu(stan['kroki_najlepszej']).lower()}"
        momenty.append((najlepsza, stan["najlepsza"]))
        spacery = [(podpis, nagraj(stan["warstwy"], wagi, trasa)) for podpis, wagi in momenty]
        pola.append({
            "tytul": NAZWY[metoda], "kolor": STYL[metoda][1],
            "momenty": [
                {
                    "podpis": podpis, "jak": spacer["jak"],
                    "klatki": [[round(1000 * v) for v in k] for k in spacer["klatki"]],
                }
                for podpis, spacer in spacery
            ],
        })
    return pola


def podpis_momentu(kroki):
    if kroki == 0:
        return "Przed nauką"
    return f"Po {kroki / 1e6:g} mln kroków".replace(".", ",")
