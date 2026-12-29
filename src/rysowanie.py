"""Rysowanie myszką i zamiana rysunku na taki obrazek, jakie sieć zna ze zbioru."""

import streamlit as st
import torch

BOK = 32  # rysunek trafia najpierw na siatkę 32 na 32, jak przy tworzeniu zbioru cyfr
MARGINES = 2
SZEROKOSC = 24  # cyfry w zbiorze zajmują całą wysokość, ale nie całą szerokość

_HTML = """
<canvas width="240" height="240"></canvas>
<button type="button">Wyczyść</button>
"""
_CSS = """
canvas {
    display: block; width: 240px; height: 240px; background: white;
    border: 1px solid #b5b4b0; border-radius: 8px; cursor: crosshair; touch-action: none;
}
button {
    margin-top: 8px; padding: 6px 14px; font: inherit; color: var(--st-text-color);
    background: transparent; border: 1px solid #b5b4b0; border-radius: 8px; cursor: pointer;
}
"""
_JS = """
export default function ({ parentElement, data, setStateValue }) {
    const plotno = parentElement.querySelector("canvas");
    const pedzel = plotno.getContext("2d");
    // Strona odświeża się po każdej kresce, więc rysunek pamiętamy przy płótnie.
    plotno.kreski ??= data.kreski ?? [];

    const rysuj = () => {
        pedzel.clearRect(0, 0, plotno.width, plotno.height);
        pedzel.lineWidth = data.pedzel;
        pedzel.lineCap = pedzel.lineJoin = "round";
        for (const kreska of plotno.kreski) {
            pedzel.beginPath();
            pedzel.moveTo(...kreska[0]);
            for (const punkt of kreska) pedzel.lineTo(...punkt);
            pedzel.stroke();
        }
    };
    const miejsce = (e) => {
        const ramka = plotno.getBoundingClientRect();
        return [
            Math.round(((e.clientX - ramka.left) / ramka.width) * plotno.width),
            Math.round(((e.clientY - ramka.top) / ramka.height) * plotno.height),
        ];
    };

    plotno.onpointerdown = (e) => {
        plotno.setPointerCapture(e.pointerId);
        plotno.rysuje = true;
        plotno.kreski.push([miejsce(e)]);
        rysuj();
    };
    plotno.onpointermove = (e) => {
        if (!plotno.rysuje) return;
        plotno.kreski.at(-1).push(miejsce(e));
        rysuj();
    };
    plotno.onpointerup = plotno.onpointercancel = () => {
        if (!plotno.rysuje) return;
        plotno.rysuje = false;
        setStateValue("kreski", structuredClone(plotno.kreski));
    };
    parentElement.querySelector("button").onclick = () => {
        plotno.kreski = [];
        rysuj();
        setStateValue("kreski", []);
    };
    rysuj();
}
"""


def pole_do_rysowania(klucz, pedzel=16):
    """Pokazuje płótno i zwraca kreski: listę list punktów [x, y]."""
    # Rejestrujemy przy każdym odświeżeniu, bo robi to każda nowa sesja strony.
    plotno = st.components.v2.component("plotno", html=_HTML, css=_CSS, js=_JS)
    zapisane = st.session_state.get(klucz) or {}
    wynik = plotno(
        key=klucz, data={"kreski": zapisane.get("kreski"), "pedzel": pedzel}, default={"kreski": []},
        on_kreski_change=lambda: None,
    )
    return wynik.kreski or []


def na_obrazek(kreski, zadanie):
    """Zamienia kreski na obrazek w takim formacie, jaki ma zbiór danych zadania."""
    if zadanie.OBRAZEK == (28, 28):
        return na_bazgrol(kreski)
    return na_cyfre(kreski, zadanie.surowe.sum(dim=1).mean().item())


def na_bazgrol(kreski):
    """Zamienia kreski na 784 liczby od 0 do 255, tak jak zrobiono to w Quick, Draw!

    Przepis autorów zbioru: rysunek jest skalowany tak, żeby dłuższy bok miał 255,
    trafia na środek kwadratu o boku 304 i jest rysowany pędzlem grubości 16.
    Potem całość jest zmniejszana do 28 na 28 punktów.
    """
    punkty = torch.tensor([p for kreska in kreski for p in kreska], dtype=torch.float32)
    od, do = punkty.min(dim=0).values, punkty.max(dim=0).values
    skala = 255 / (do - od).max().clamp(min=1)
    gestosc = 4  # na każdy punkt obrazka przypada 4 na 4 punkty próbne
    os = (torch.arange(28 * gestosc) + 0.5) * 304 / (28 * gestosc)
    odleglosc = _odleglosc_od_kresek(kreski, os, lambda p: (p - (od + do) / 2) * skala + 152)
    zamalowane = (odleglosc <= 8).float().reshape(28, gestosc, 28, gestosc)
    return zamalowane.mean(dim=(1, 3)).flatten() * 255


def _odleglosc_od_kresek(kreski, os, przelicz):
    """Odległość każdego punktu siatki od najbliższej kreski."""
    siatka = torch.stack(torch.meshgrid(os, os, indexing="xy"), dim=-1).reshape(-1, 2)
    odleglosc = torch.full((len(siatka),), float("inf"))
    for kreska in kreski:
        p = przelicz(torch.tensor(kreska, dtype=torch.float32))
        a, b = p, torch.cat([p[1:], p[-1:]])  # odcinki między kolejnymi punktami
        ab = b - a
        do_siatki = siatka[:, None] - a
        t = (do_siatki * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-9)
        najblizszy = a + t.clamp(0, 1)[..., None] * ab
        nowa = (siatka[:, None] - najblizszy).norm(dim=-1).min(dim=1).values
        odleglosc = torch.minimum(odleglosc, nowa)
    return odleglosc


def na_cyfre(kreski, ile_tuszu):
    """Zamienia kreski na 64 liczby od 0 do 16, tak jak są zapisane cyfry w zbiorze.

    1. Przycina rysunek i rozciąga go na całą wysokość, więc miejsce i wielkość
       rysowania nie mają znaczenia. Za szeroki rysunek ściska w poziomie.
    2. Zamalowuje `ile_tuszu` punktów siatki 32 na 32, najbliższych kreskom. Cyfry
       w zbiorze mają podobną ilość tuszu, dlatego nie zależy to od grubości pędzla.
    3. Dzieli siatkę na kwadraty 4 na 4 i liczy w każdym zamalowane punkty.
    """
    punkty = torch.tensor([p for kreska in kreski for p in kreska], dtype=torch.float32)
    od, do = punkty.min(dim=0).values, punkty.max(dim=0).values
    rozmiar = (do - od).clamp(min=1)
    miejsce = torch.tensor([SZEROKOSC, BOK]) - 2 * MARGINES
    skala_x, skala_y = (miejsce / rozmiar).tolist()
    skala_x = min(skala_x, skala_y)
    # Limit, żeby pojedyncza pozioma kreska nie zamieniła się w wysoki zygzak.
    skala = torch.tensor([skala_x, min(skala_y, 3 * skala_x)])

    os = torch.arange(BOK) + 0.5
    odleglosc = _odleglosc_od_kresek(
        kreski, os, lambda p: (p - (od + do) / 2) * skala + BOK / 2
    )
    tusz = torch.zeros(BOK * BOK)
    tusz[odleglosc.argsort()[: round(ile_tuszu)]] = 1
    return tusz.reshape(8, 4, 8, 4).sum(dim=(1, 3)).flatten()
