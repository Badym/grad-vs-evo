"""Zakładka „Obraz”: ta sama sieć maluje obraz, ucząc się trzema metodami."""

import base64
import io

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src import obrazy
from src.obrazy import WLASNE, nauka, ucz_z_podgladem, zadanie_nauki
from src.siec import Siec
from src.wykresy import OBRAZY, STYL, widziane_punkty
from src.zadania.obraz import BOK, namaluj, ze_zdjecia

SZACHOWNICA = "szachownica"
WYBOR = {o: OBRAZY[o] for o in ("buzka", "kwiat", "pagoda")} | {
    SZACHOWNICA: "Szachownica", WLASNE: "Własne zdjęcie",
}
# Krótkie nazwy, żeby zmieściły się nad obrazkami.
NAZWY = {"adam": "Gradient", "ga": "Algorytm genetyczny", "es": "Strategia ewolucyjna"}

_HTML = """
<div class="malowanie">
  <div class="sterowanie">
    <button type="button">Pauza</button>
    <label>Moment nauki <input type="range" min="0" step="1"></label>
    <span class="ile"></span>
  </div>
  <div class="pola"></div>
</div>
"""
_CSS = """
.malowanie { container-type: inline-size; color: var(--st-text-color); }
.pola { display: grid; grid-template-columns: repeat(2, minmax(0, 260px)); gap: 16px; }
/* W węższym oknie najpierw namalowane obrazy, a pod nimi oryginał. */
.pole:nth-child(-n + 2) { order: 1; }
@container (min-width: 560px) { .pola { grid-template-columns: repeat(3, minmax(0, 260px)); } }
@container (min-width: 900px) {
    .pola { grid-template-columns: repeat(5, 1fr); }
    .pole:nth-child(-n + 2) { order: 0; }
}
.pole { margin: 0; }
.pole b, .pole span { display: block; min-height: 1.5em; font-variant-numeric: tabular-nums; }
.pole img { display: block; width: 100%; aspect-ratio: 1; border-radius: 6px; }
.sterowanie { display: flex; flex-wrap: wrap; gap: 8px 20px; align-items: center; margin-bottom: 12px; }
.sterowanie label { display: flex; gap: 8px; align-items: center; }
.sterowanie .ile { font-variant-numeric: tabular-nums; }
button {
    padding: 6px 14px; font: inherit; color: var(--st-text-color); background: transparent;
    border: 1px solid #b5b4b0; border-radius: 8px; cursor: pointer;
}
"""
_JS = """
const PRZERWA = 450;  // milisekundy między klatkami

export default function ({ parentElement, data }) {
    const okno = parentElement.querySelector(".malowanie");
    // Strona odświeża się po każdym kliknięciu, a film ma wtedy lecieć dalej.
    if (okno.numer === data.numer) return;
    okno.numer = data.numer;
    clearTimeout(okno.zegar);

    const siatka = okno.querySelector(".pola"), przycisk = okno.querySelector("button");
    const suwak = okno.querySelector("input"), ile = okno.querySelector(".ile");
    const ostatni = data.momenty.length - 1;
    suwak.max = ostatni;
    siatka.replaceChildren();
    const pola = data.pola.map((pole) => {
        const ramka = document.createElement("figure"), obraz = document.createElement("img");
        const tytul = document.createElement("b"), podpis = document.createElement("span");
        ramka.className = "pole";
        tytul.textContent = pole.tytul;
        podpis.textContent = pole.podpisy[0];
        obraz.src = pole.obrazy[0];
        obraz.alt = pole.tytul;
        ramka.append(tytul, obraz, podpis);
        siatka.append(ramka);
        return { ...pole, obraz, podpis };
    });

    let moment = 0, leci = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!leci) moment = ostatni;
    const pokaz = () => {
        for (const pole of pola) {
            if (pole.obrazy.length === 1) continue;  // oryginał się nie zmienia
            pole.obraz.src = pole.obrazy[moment];
            pole.podpis.textContent = pole.podpisy[moment];
        }
        suwak.value = moment;
        ile.textContent = `Po ${data.momenty[moment]} próbach`;
        przycisk.textContent = leci ? "Pauza" : "Graj";
    };
    const dalej = () => {
        clearTimeout(okno.zegar);
        if (!leci || !okno.isConnected) return;
        // Inna zakładka albo trzeba przewinąć stronę: film czeka.
        const ramka = okno.getBoundingClientRect();
        const widac = ramka.height > 0 && ramka.bottom > 0 && ramka.top < innerHeight;
        if (widac) moment++;
        if (moment >= ostatni) { moment = ostatni; leci = false; }
        pokaz();
        okno.zegar = setTimeout(dalej, PRZERWA);
    };
    przycisk.onclick = () => {
        leci = !leci;
        if (leci && moment === ostatni) moment = 0;
        pokaz();
        clearTimeout(okno.zegar);
        okno.zegar = setTimeout(dalej, PRZERWA);
    };
    suwak.oninput = () => { moment = Number(suwak.value); leci = false; pokaz(); };
    pokaz();
    okno.zegar = setTimeout(dalej, PRZERWA);
}
"""


@st.fragment  # kliknięcia tutaj nie odświeżają reszty strony
def pokaz_obraz(rysuj_wykres):
    """rysuj_wykres: funkcja (tabela, budżet) -> wykres przebiegu nauki."""
    st.write(
        "Sieć dostaje miejsce na obrazku, a odpowiada kolorem. Po nauce pytamy ją o każdy punkt "
        "po kolei i tak powstaje obraz namalowany z pamięci."
    )
    wybor = st.radio("Obraz", list(WYBOR), format_func=WYBOR.get, horizontal=True)
    kolory = None
    if wybor == WLASNE:
        kolory = _wlasne_zdjecie()
        if kolory is None:
            return
    if wybor == SZACHOWNICA:
        pola = st.select_slider(
            "Ile pól w rzędzie", [2, 4, 8, 16], value=8, key="pola_szachownicy",
            help="Im więcej pól, tym drobniejszy wzór. Zobacz, kiedy która metoda się poddaje.",
        )
        wybor = f"{SZACHOWNICA}_{pola}"
    lewa, srodek, _ = st.columns(3)
    budzet = lewa.select_slider(
        "Budżet (ewaluacje)", [1000, 2000, 5000, 10000, 20000], value=10000, key="budzet_obrazu"
    )
    ziarno = srodek.number_input(
        "Ziarno losowości", 0, 9999, 0, key="ziarno_obrazu",
        help="Inna liczba to inne brakujące punkty i inny start.",
    )
    opis = nauka(wybor, budzet, ziarno, kolory)
    klatki = obrazy.wczytaj(opis)
    if not klatki:
        zapowiedz = st.empty()  # znika, gdy zaczyna się nauka
        with zapowiedz.container():
            st.info(
                "Dla tych ustawień sieci jeszcze się nie uczyły. "
                f"Nauka potrwa ok. {max(5, round(budzet / 330))} sekund."
            )
            if not st.button("Start", type="primary", key="start_obrazu"):
                return
        zapowiedz.empty()
        klatki = _naucz(opis)

    pola = _pola(str(obrazy.plik(opis)), opis, klatki)
    malowanie = st.components.v2.component("malowanie", html=_HTML, css=_CSS, js=_JS)
    malowanie(
        key="malowanie",
        data={
            "numer": str(obrazy.plik(opis)), "pola": pola,
            "momenty": [f"{k['ewaluacje']:,}".replace(",", " ") for k in klatki],
        },
    )
    st.caption(
        "Procent to podobieństwo na punktach, których sieć nie widziała (białe na drugim obrazku). "
        "100% to obraz idealny, a 0% to jednolita plama albo coś gorszego."
    )
    historia = [
        (STYL[metoda][0], klatka["ewaluacje"], s["test"], s["blad"])
        for klatka in klatki for metoda, s in klatka["stan"].items()
    ]
    tabela = pd.DataFrame(historia, columns=["Metoda", "Ewaluacje", "Trafność", "Błąd"])
    st.altair_chart(rysuj_wykres(tabela, budzet))
    st.caption(
        "To jedno uruchomienie. Wyniki z 10 powtórzeń są w zakładce Wyniki, w porównaniach "
        "Obraz i Szczegóły."
    )


def _wlasne_zdjecie():
    """Kolory wgranego zdjęcia, a gdy nic nie wgrano: ostatnio uczonego."""
    wgrane = st.file_uploader(
        "Wgraj zdjęcie", ["png", "jpg", "jpeg", "webp", "bmp"],
        help="Najlepiej jeden wyraźny przedmiot na środku. Program przytnie zdjęcie do kwadratu "
        f"i zmniejszy do {BOK} na {BOK} punktów.",
    )
    st.caption("Zdjęcie zostaje na tym komputerze.")
    if wgrane is None:
        return obrazy.ostatnie_wlasne()
    try:
        return ze_zdjecia(Image.open(wgrane))
    except Exception:  # np. uszkodzony plik: strona ma działać dalej
        st.error("Nie udało się odczytać tego zdjęcia. Spróbuj z innym plikiem.")
        return None


def _naucz(opis):
    """Uczy i pokazuje na bieżąco, co już umie każda sieć."""
    miejsce, siec, watki = st.empty(), Siec(opis["warstwy"]), torch.get_num_threads()
    torch.set_num_threads(1)  # przy tak małej sieci jeden wątek jest najszybszy
    klatki = []
    try:
        for klatka in ucz_z_podgladem(opis):
            klatki.append(klatka)
            with miejsce.container():
                st.progress(
                    klatka["ewaluacje"] / opis["budzet"],
                    f"{klatka['ewaluacje']} z {opis['budzet']} prób",
                )
                for kolumna, (metoda, s) in zip(st.columns(3), klatka["stan"].items()):
                    kolumna.markdown(f"**{NAZWY[metoda]}**")
                    kolumna.image(namaluj(siec, s["wagi"])[0].numpy(), width=260)
    finally:
        torch.set_num_threads(watki)
    miejsce.empty()
    obrazy.zapisz(opis, klatki)
    return klatki


@st.cache_data(show_spinner="Maluję obrazy", max_entries=6)
def _pola(plik, _opis, _klatki):
    """`plik` to klucz pamięci podręcznej: ta sama nauka daje te same obrazy."""
    zadanie, siec = zadanie_nauki(_opis), Siec(_opis["warstwy"])
    ile = len(zadanie.x) / len(zadanie.kolory)
    pola = [
        {
            "tytul": "Oryginał", "podpisy": [f"{BOK} na {BOK} punktów"],
            "obrazy": [adres_png(zadanie.kolory.reshape(BOK, BOK, 3))],
        },
        {
            "tytul": "To widziała sieć", "podpisy": [f"{ile:.0%} punktów"],
            "obrazy": [adres_png(widziane_punkty(zadanie))],
        },
    ]
    for metoda in _klatki[0]["stan"]:
        stany = [klatka["stan"][metoda] for klatka in _klatki]
        namalowane = namaluj(siec, torch.cat([s["wagi"] for s in stany]))
        pola.append({
            "tytul": NAZWY[metoda],
            "podpisy": [f"{s['test']:.1%}".replace(".", ",") for s in stany],
            "obrazy": [adres_png(obraz) for obraz in namalowane],
        })
    return pola


def png(kolory):
    """Obraz (bok, bok, 3) jako zawartość pliku PNG."""
    plik = io.BytesIO()
    Image.fromarray((kolory * 255).round().byte().numpy()).save(plik, "PNG")
    return plik.getvalue()


def adres_png(kolory):
    """Obraz jako tekst, który strona umie od razu wyświetlić."""
    return "data:image/png;base64," + base64.b64encode(png(kolory)).decode()
