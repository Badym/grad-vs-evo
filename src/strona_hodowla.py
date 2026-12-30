"""Zakładka „Hodowla”: klikasz obrazy, które Ci się podobają, a ewolucja miesza je dalej."""

import streamlit as st

from src import hodowla
from src.hodowla import ILE, LOSOWE, SIEC, SILY
from src.obrazy import WLASNE, ostatnie_wlasne
from src.strona_obraz import adres_png, png
from src.wykresy import OBRAZY
from src.zadania.obraz import namaluj

STARTY = {o: OBRAZY[o] for o in ("buzka", "kwiat", "pagoda")} | {
    WLASNE: "Moje zdjęcie", LOSOWE: "Losowe plamy",
}
MALY, DUZY = 192, 768  # sieć umie namalować swój obraz w każdej wielkości

_HTML = """
<div class="hodowla">
  <div class="obrazy"></div>
  <button type="button" class="dalej"></button>
</div>
"""
_CSS = """
.obrazy { display: grid; grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); gap: 12px; }
.obrazy button {
    position: relative; padding: 0; border: 0; background: none; cursor: pointer; border-radius: 8px;
}
.obrazy img { display: block; width: 100%; aspect-ratio: 1; border-radius: 8px; }
.obrazy button[aria-pressed="true"] { outline: 4px solid var(--st-primary-color); outline-offset: 2px; }
.obrazy button[aria-pressed="true"]::after {
    content: "✓"; position: absolute; top: 6px; right: 6px; width: 26px; line-height: 26px;
    border-radius: 50%; color: white; background: var(--st-primary-color); font-weight: bold;
}
.dalej {
    margin-top: 16px; padding: 8px 18px; font: inherit; color: white; cursor: pointer;
    background: var(--st-primary-color); border: 0; border-radius: 8px;
}
.dalej:disabled { color: var(--st-text-color); background: transparent; border: 1px solid #b5b4b0; cursor: default; }
"""
_JS = """
export default function ({ parentElement, data, setTriggerValue }) {
    const okno = parentElement.querySelector(".hodowla");
    if (okno.numer === data.numer) return;  // to samo pokolenie: zostaw zaznaczenie
    okno.numer = data.numer;

    const siatka = okno.querySelector(".obrazy"), dalej = okno.querySelector(".dalej");
    const wybrane = new Set();
    const pokaz = () => {
        dalej.disabled = wybrane.size === 0;
        dalej.textContent = wybrane.size === 0
            ? "Najpierw kliknij obraz, który Ci się podoba"
            : `Następne pokolenie (wybrane: ${wybrane.size})`;
    };
    siatka.replaceChildren(...data.obrazy.map((adres, nr) => {
        const pole = document.createElement("button"), obraz = document.createElement("img");
        pole.type = "button";
        pole.setAttribute("aria-pressed", "false");
        obraz.src = adres;
        obraz.alt = `Obraz ${nr + 1}`;
        pole.append(obraz);
        pole.onclick = () => {
            if (!wybrane.delete(nr)) wybrane.add(nr);
            pole.setAttribute("aria-pressed", String(wybrane.has(nr)));
            pokaz();
        };
        return pole;
    }));
    dalej.onclick = () => {
        dalej.disabled = true;  // drugie kliknięcie nie może przeskoczyć pokolenia
        setTriggerValue("wybrane", [...wybrane]);
    };
    pokaz();
}
"""


@st.fragment  # kliknięcia tutaj nie odświeżają reszty strony
def pokaz_hodowle():
    st.write(
        "Tu nie ma wzoru ani poprawnej odpowiedzi: **oceniasz Ty**. Kliknij obrazy, które Ci się "
        "podobają, a sieci, które je malują, zostaną rodzicami następnego pokolenia. To ten sam "
        "algorytm genetyczny co w porównaniach. Gradient tak nie umie, bo nie ma wzoru na gust."
    )
    starty = [s for s in STARTY if s != WLASNE or ostatnie_wlasne() is not None]
    lewa, prawa = st.columns(2)
    start = lewa.radio(
        "Od czego zacząć", starty, format_func=STARTY.get, horizontal=True, key="start_hodowli",
        help="Buźkę, kwiat i pagodę namalował wcześniej gradient, a ewolucja robi z nich odmiany.",
    )
    prawa.radio(
        "Zmiany w każdym pokoleniu", list(SILY), index=1, horizontal=True, key="sila_hodowli"
    )
    obecna = _obecna(start)
    pokolenia = obecna["pokolenia"]

    st.markdown(f"**Pokolenie {len(pokolenia)}**")
    siatka = st.components.v2.component("hodowla", html=_HTML, css=_CSS, js=_JS)
    siatka(
        key="hodowla",
        data={
            "numer": f"{hodowla.nazwa(start)}-{obecna['licznik']}-{len(pokolenia)}",
            "obrazy": [adres_png(o) for o in namaluj(SIEC, pokolenia[-1]["osobniki"], MALY)],
        },
        on_wybrane_change=_po_wyborze,
    )
    cofnij, od_nowa, _ = st.columns([1, 1, 3])
    cofnij.button(
        "Cofnij", disabled=len(pokolenia) == 1, on_click=_zmien, args=(hodowla.cofnij,),
        key="cofnij_hodowle",
    )
    od_nowa.button(
        "Zacznij od nowa", key="od_nowa_hodowla", on_click=_zmien,
        args=(lambda stara: hodowla.zacznij(start, stara["licznik"] + 1),),
    )
    if len(pokolenia) > 1:
        _pokaz_droge(pokolenia)


def _pokaz_droge(pokolenia):
    """Pierwszy obraz wybrany w każdym pokoleniu, a ostatni z nich także do pobrania."""
    wybrane = [p["osobniki"][p["wybrane"][0]] for p in pokolenia[:-1]]
    st.markdown("**Twoja droga** (pierwszy wybrany obraz z każdego pokolenia)")
    st.image(
        [namaluj(SIEC, w[None], 96)[0].numpy() for w in wybrane],
        caption=[str(nr) for nr in range(1, len(wybrane) + 1)], width=96,
    )
    st.download_button(
        "Pobierz ostatni wybrany obraz", png(namaluj(SIEC, wybrane[-1][None], DUZY)[0]),
        "hodowla.png", "image/png", key="pobierz_hodowle",
    )
    st.caption(
        "Pobrany obraz możesz wgrać w zakładce Obraz jako własne zdjęcie i sprawdzić, czy sieci "
        "umieją namalować go od zera. Wiadomo, że się da: jedna sieć właśnie to zrobiła."
    )


def _obecna(start):
    """Hodowla z tej wizyty, zapisana wcześniej albo zupełnie nowa."""
    hodowle = st.session_state.setdefault("hodowle", {})
    nazwa = hodowla.nazwa(start)
    if nazwa not in hodowle:
        with st.spinner("Przygotowuję pierwsze obrazy"):
            hodowle[nazwa] = hodowla.wczytaj(nazwa) or hodowla.zacznij(start)
    return hodowle[nazwa]


def _zmien(jak):
    """Zmienia obecną hodowlę funkcją `jak` i od razu ją zapisuje."""
    start = st.session_state["start_hodowli"]
    nazwa, nowa = hodowla.nazwa(start), jak(_obecna(start))
    st.session_state["hodowle"][nazwa] = nowa
    hodowla.zapisz(nazwa, nowa)


def _po_wyborze():
    wybrane = [int(nr) for nr in st.session_state["hodowla"].wybrane or [] if 0 <= nr < ILE]
    if wybrane:
        sila = SILY[st.session_state["sila_hodowli"]]
        _zmien(lambda stara: hodowla.nastepne(stara, wybrane, sila))
