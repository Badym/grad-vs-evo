"""Animacja na stronie: ten sam spacer w wykonaniu kilku metod, widziany z boku."""

import streamlit as st

_HTML = """
<div class="spacery">
  <div class="sterowanie">
    <button type="button">Pauza</button>
    <label class="moment">Moment nauki <input type="range" min="0" step="1"></label>
    <label>Tempo
      <select>
        <option value="0.5">wolno</option>
        <option value="1" selected>normalnie</option>
        <option value="3">szybko</option>
      </select>
    </label>
  </div>
  <div class="pola"></div>
</div>
"""
_CSS = """
.pola { display: grid; gap: 18px; max-width: 900px; }
.pole { margin: 0; color: var(--st-text-color); }
.podpis {
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 2px 16px;
    margin-bottom: 4px; font-variant-numeric: tabular-nums;
}
canvas { display: block; width: 100%; aspect-ratio: 900 / 230; border-radius: 8px; }
.sterowanie {
    display: flex; flex-wrap: wrap; gap: 8px 20px; align-items: center; margin-bottom: 12px;
}
.sterowanie label { display: flex; gap: 8px; align-items: center; }
button, select {
    padding: 6px 14px; font: inherit; color: var(--st-text-color); background: transparent;
    border: 1px solid #b5b4b0; border-radius: 8px; cursor: pointer;
}
"""
_JS = """
const SZER = 900, WYS = 230, OKNO = 24;  // piksele, piksele, ile jednostek trasy widać
const SKALA = SZER / OKNO, KLATKA = 0.06, PRZERWA = 1.5;  // sekundy
const NAPISY = { meta: "doszedł do końca", upadek: "przewrócił się", czas: "skończył się czas" };

export default function ({ parentElement, data }) {
    const okno = parentElement.querySelector(".spacery");
    // Strona odświeża się po każdym kliknięciu, a animacja ma wtedy lecieć dalej.
    if (okno.numer === data.numer) return;
    okno.numer = data.numer;
    cancelAnimationFrame(okno.klatka);

    const siatka = okno.querySelector(".pola");
    const przycisk = okno.querySelector("button");
    const suwak = okno.querySelector("input");
    const tempo = okno.querySelector("select");
    const momentow = data.pola[0].momenty.length;
    suwak.max = momentow - 1;
    siatka.replaceChildren();

    const pola = data.pola.map((pole) => {
        const ramka = document.createElement("figure");
        ramka.className = "pole";
        const podpis = document.createElement("div"), stan = document.createElement("span");
        const tytul = document.createElement("b"), plotno = document.createElement("canvas");
        podpis.className = "podpis";
        tytul.textContent = pole.tytul;
        podpis.append(tytul, stan);
        plotno.width = 2 * SZER;
        plotno.height = 2 * WYS;  // ostry obraz także na gęstym ekranie
        plotno.setAttribute("role", "img");
        plotno.setAttribute("aria-label", "Animacja spaceru: " + pole.tytul);
        ramka.append(podpis, plotno);
        siatka.append(ramka);
        return { ...pole, stan, g: plotno.getContext("2d") };
    });

    const spokojnie = matchMedia("(prefers-reduced-motion: reduce)").matches;
    // Najpierw najlepsza sieć. „Graj” po jej spacerze pokazuje całą naukę od początku.
    let moment = momentow - 1, czas = 0, idzie = !spokojnie, poprzednio = null;

    const wielokat = (g, punkty) => {
        g.beginPath();
        for (const [x, y] of punkty) g.lineTo(x, y);
        g.closePath();
    };

    const rysuj_pole = (pole) => {
        const spacer = pole.momenty[moment], k = spacer.klatki, n = k.length;
        const gdzie = Math.min(czas / KLATKA, n - 1), i = Math.min(Math.floor(gdzie), n - 2);
        const cz = gdzie - i, koniec = gdzie >= n - 1;
        const u = k[i].map((v, j) => (v + cz * (k[i + 1][j] - v)) / 1000);
        const lewa = Math.max(u[12] - OKNO / 3, 0), g = pole.g;

        g.setTransform(1, 0, 0, 1, 0, 0);
        g.fillStyle = "#eef3f8";
        g.fillRect(0, 0, 2 * SZER, 2 * WYS);
        // Oś y w górę. Dół obrazka to wysokość 1,9, bo ziemia jest zwykle na 3,3.
        g.setTransform(2 * SKALA, 0, 0, -2 * SKALA, -2 * SKALA * lewa, 2 * WYS + 2 * SKALA * 1.9);

        const t = data.teren;
        g.beginPath();
        g.moveTo(t[0] / 1000, 0);
        for (let j = 0; j < t.length; j += 2) g.lineTo(t[j] / 1000, t[j + 1] / 1000);
        g.lineTo(t[t.length - 2] / 1000, 0);
        g.closePath();
        g.fillStyle = "#bcd3b4";
        g.fill();
        g.lineWidth = 0.05;
        g.strokeStyle = "#5f7f57";
        g.stroke();

        // Kreska co 10% trasy, a na końcu flaga.
        const wysokosc = (x) => {
            for (let j = 2; j < t.length; j += 2) {
                if (t[j] >= 1000 * x) {
                    const c = (1000 * x - t[j - 2]) / (t[j] - t[j - 2]);
                    return (t[j - 1] + c * (t[j + 1] - t[j - 1])) / 1000;
                }
            }
            return t[t.length - 1] / 1000;
        };
        g.fillStyle = "#5f7f57";
        for (let c = 1; c < 10; c++) {
            const x = data.start + (c / 10) * (data.koniec - data.start);
            g.fillRect(x, wysokosc(x) - 0.5, 0.06, 0.5);
        }
        const y = wysokosc(data.koniec);
        g.fillStyle = "#191919";
        g.fillRect(data.koniec, y, 0.08, 2.6);
        wielokat(g, [[data.koniec, y + 2.6], [data.koniec + 1.2, y + 2.2], [data.koniec, y + 1.8]]);
        g.fillStyle = "#dc3c3d";
        g.fill();

        // Dalsza noga, tułów i bliższa noga na wierzchu.
        for (const czesc of [0, 1, 4, 2, 3]) {
            g.save();
            g.translate(u[3 * czesc], u[3 * czesc + 1]);
            g.rotate(u[3 * czesc + 2]);
            wielokat(g, data.ksztalty[czesc]);
            g.fillStyle = "white";
            g.fill();
            g.globalAlpha = czesc < 2 ? 0.45 : 1;
            g.fillStyle = pole.kolor;
            g.fill();
            g.globalAlpha = 1;
            g.lineWidth = 0.05;
            g.strokeStyle = "#191919";
            g.stroke();
            g.restore();
        }
        const cala = data.koniec - data.start;
        const cz_drogi = Math.min(Math.max((u[12] - data.start) / cala, 0), 1);
        pole.stan.textContent = `${spacer.podpis}: ${Math.round(100 * cz_drogi)}% trasy`
            + (koniec ? ", " + NAPISY[spacer.jak] : "");
        return koniec;
    };

    const rysuj = () => {
        const skonczyli = pola.map(rysuj_pole);
        suwak.value = moment;
        przycisk.textContent = idzie ? "Pauza" : "Graj";
        return skonczyli.every(Boolean);
    };

    let po_spacerze = 0;
    const klatka = (teraz) => {
        okno.klatka = requestAnimationFrame(klatka);
        const minelo = Math.min((teraz - (poprzednio ?? teraz)) / 1000, 0.1) * tempo.value;
        poprzednio = teraz;
        const ramka = okno.getBoundingClientRect();
        const widac = ramka.height > 0 && ramka.bottom > 0 && ramka.top < innerHeight;
        if (!idzie || !widac) return;  // pauza, inna zakładka albo trzeba przewinąć stronę
        czas += minelo;
        if (!rysuj()) { po_spacerze = 0; return; }
        po_spacerze += minelo;
        if (po_spacerze < PRZERWA) return;
        po_spacerze = 0;
        if (moment < momentow - 1) { moment++; czas = 0; }
        else { idzie = false; rysuj(); }  // koniec filmu: zostaje ostatni obraz
    };
    przycisk.onclick = () => {
        idzie = !idzie;
        // „Graj” po zakończeniu zaczyna od nowa.
        if (idzie && rysuj()) {
            czas = po_spacerze = 0;
            if (moment === momentow - 1) moment = 0;
        }
        rysuj();
    };
    suwak.oninput = () => {
        moment = Number(suwak.value);
        czas = po_spacerze = 0;
        idzie = true;
        rysuj();
    };
    rysuj();
    okno.klatka = requestAnimationFrame(klatka);
}
"""


def pokaz_spacery(klucz, numer, pola, teren, ksztalty, start, koniec):
    """Każde pole to osobny obrazek: {tytul, kolor, momenty: [{podpis, klatki, jak}]}.

    numer: ta sama liczba albo napis to ta sama animacja, więc leci dalej po odświeżeniu.
    Położenia w klatkach i w terenie są w tysięcznych, bo liczby całkowite są krótsze.
    """
    animacja = st.components.v2.component("spacery", html=_HTML, css=_CSS, js=_JS)
    animacja(key=klucz, data={
        "numer": numer, "pola": pola, "teren": teren, "ksztalty": ksztalty, "start": start,
        "koniec": koniec,
    })
