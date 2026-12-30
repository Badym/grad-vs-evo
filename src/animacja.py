"""Animacja na stronie: wiele autek na torze albo robotów w labiryncie, moment po momencie."""

import streamlit as st

_HTML = """
<div class="animacja">
  <div class="sterowanie">
    <button type="button">Pauza</button>
    <label class="moment">Moment nauki <input type="range" min="0" step="1"></label>
    <label>Tempo
      <select>
        <option value="1.5">wolno</option>
        <option value="4" selected>normalnie</option>
        <option value="10">szybko</option>
      </select>
    </label>
  </div>
  <div class="pola"></div>
</div>
"""
_CSS = """
.animacja { container-type: inline-size; }
.pola { display: grid; grid-template-columns: repeat(2, minmax(0, 320px)); gap: 16px; }
@container (min-width: 900px) { .pola { grid-template-columns: repeat(var(--kolumny), 1fr); } }
.pole { margin: 0; color: var(--st-text-color); }
.pole b { display: block; }
.pole span { display: block; min-height: 1.5em; font-variant-numeric: tabular-nums; }
.pola.jedno { grid-template-columns: minmax(0, 460px); }
canvas { display: block; width: 100%; aspect-ratio: 1; }
.sterowanie { display: flex; flex-wrap: wrap; gap: 8px 20px; align-items: center; margin-bottom: 12px; }
.sterowanie label { display: flex; gap: 8px; align-items: center; }
button, select {
    padding: 6px 14px; font: inherit; color: var(--st-text-color); background: transparent;
    border: 1px solid #b5b4b0; border-radius: 8px; cursor: pointer;
}
"""
_JS = """
const BOK = 640, CO_ILE = 0.2, PRZERWA = 4;  // piksele, sekundy, sekundy ruchu

export default function ({ parentElement, data }) {
    const okno = parentElement.querySelector(".animacja");
    // Strona odświeża się po każdym kliknięciu, a animacja ma wtedy lecieć dalej.
    if (okno.numer === data.numer) return;
    okno.numer = data.numer;
    cancelAnimationFrame(okno.klatka);

    const siatka = okno.querySelector(".pola");
    const przycisk = okno.querySelector("button");
    const suwak = okno.querySelector("input");
    const tempo = okno.querySelector("select");
    const ile_momentow = Math.max(...data.pola.map((pole) => pole.momenty.length));
    // Kto skończył naukę wcześniej, ma mniej momentów i zostaje na swoim ostatnim.
    const teraz_w = (pole) => pole.momenty[Math.min(moment, pole.momenty.length - 1)];
    siatka.replaceChildren();
    siatka.classList.toggle("jedno", data.pola.length === 1);
    siatka.style.setProperty("--kolumny", data.kolumny);
    okno.querySelector(".moment").style.display = ile_momentow > 1 ? "" : "none";
    suwak.max = ile_momentow - 1;

    // Skala taka, żeby wszystko zmieściło się na obrazku. Środek układu jest na środku.
    const najdalej = data.tor
        ? Math.max(...data.tor.map(Math.abs)) + 80 : data.labirynt.bok / 2 + 6;
    const skala = BOK / (2 * najdalej);
    const pola = data.pola.map((pole) => {
        const ramka = document.createElement("figure");
        ramka.className = "pole";
        const tytul = document.createElement("b"), licznik = document.createElement("span");
        const plotno = document.createElement("canvas");
        tytul.textContent = pole.tytul;
        plotno.width = plotno.height = BOK;
        plotno.setAttribute("role", "img");
        plotno.setAttribute("aria-label", "Animacja: " + (pole.tytul || "najlepsze z każdej metody"));
        ramka.append(tytul, licznik, plotno);
        siatka.append(ramka);
        const tlo = document.createElement("canvas");
        tlo.width = tlo.height = BOK;
        return { ...pole, licznik, g: plotno.getContext("2d"), tlo, tlo_momentu: null };
    });

    const spokojnie = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let moment = 0, czas = 0, jedzie = !spokojnie, poprzednio = null;

    const wyczysc = (g) => {
        g.setTransform(1, 0, 0, 1, 0, 0);
        g.clearRect(0, 0, BOK, BOK);
        g.setTransform(skala, 0, 0, -skala, BOK / 2, BOK / 2);  // oś y w górę
    };

    const rysuj_tor = (g) => {
        g.beginPath();
        for (let i = 0; i < data.tor.length; i += 2) g.lineTo(data.tor[i], data.tor[i + 1]);
        g.closePath();
        g.lineJoin = "round";
        g.lineWidth = 100;  // jezdnia ma 10 metrów
        g.strokeStyle = "#dcdcda";
        g.stroke();
        const [x, y, x2, y2] = data.tor, dl = Math.hypot(x2 - x, y2 - y);
        const wx = (-(y2 - y) / dl) * 50, wy = ((x2 - x) / dl) * 50;
        g.beginPath();
        g.moveTo(x - wx, y - wy);
        g.lineTo(x + wx, y + wy);
        g.lineWidth = 12;
        g.strokeStyle = "#191919";
        g.stroke();
    };

    const rysuj_labirynt = (g, pole) => {
        const { sciany, meta, start } = data.labirynt;
        g.fillStyle = "#d3f0de";
        g.fillRect(meta[0] - 50, meta[1] - 50, 100, 100);
        g.beginPath();
        g.arc(start[0], start[1], 26, 0, 7);
        g.lineWidth = 5;
        g.strokeStyle = "#8a8a8a";
        g.stroke();
        // Kropki: gdzie kończyły wszystkie roboty do tego momentu nauki.
        const konce = pole.konce || [], ile = 2 * (teraz_w(pole).ile_koncow || 0);
        g.fillStyle = pole.kolor;
        g.globalAlpha = 0.3;
        for (let i = 0; i < ile; i += 2) g.fillRect(konce[i] - 4, konce[i + 1] - 4, 8, 8);
        g.globalAlpha = 1;
        g.beginPath();
        for (const [x, y, x2, y2] of sciany) { g.moveTo(x, y); g.lineTo(x2, y2); }
        g.lineWidth = 8;
        g.lineCap = "round";
        g.strokeStyle = "#191919";
        g.stroke();
    };

    // Tło rysujemy raz na moment nauki, a potem tylko kopiujemy, bo kropek są tysiące.
    const rysuj_tlo = (pole) => {
        if (pole.tlo_momentu !== moment) {
            const g = pole.tlo.getContext("2d");
            wyczysc(g);
            if (data.tor) rysuj_tor(g); else rysuj_labirynt(g, pole);
            pole.tlo_momentu = moment;
        }
        wyczysc(pole.g);
        pole.g.save();
        pole.g.setTransform(1, 0, 0, 1, 0, 0);
        pole.g.drawImage(pole.tlo, 0, 0);
        pole.g.restore();
    };

    const rysuj_robota = (g, wypadl, duze, kolor) => {
        g.beginPath();
        g.arc(0, 0, duze ? 20 : 15, 0, 7);
        g.globalAlpha = duze ? 1 : 0.75;
        g.fillStyle = kolor;
        g.fill();
        g.lineWidth = 4;
        g.strokeStyle = "white";
        g.stroke();
    };

    const rysuj_autko = (g, wypadlo, duze, kolor) => {
        const d = duze ? 34 : 24;
        g.globalAlpha = wypadlo && !duze ? 0.35 : 1;
        g.fillStyle = wypadlo && !duze ? "#666666" : kolor;
        g.fillRect(-d, -d / 2, 2 * d, d);
        g.fillStyle = "white";
        g.fillRect(d / 4, -d / 3, d / 3, (2 * d) / 3);  // przednia szyba
        if (wypadlo && duze) {
            g.beginPath();
            for (const z of [1, -1]) { g.moveTo(-34, -34 * z); g.lineTo(34, 34 * z); }
            g.lineWidth = 14;
            g.strokeStyle = "#dc3c3d";
            g.stroke();
        }
    };

    // „autko” to też robot: oba mają trasę t i końcowy wynik.
    const rysuj_ruch = (g, autko, kolor, duze) => {
        const t = autko.t, ostatni = t.length / 2 - 1;
        const gdzie = Math.min(czas / CO_ILE, ostatni), i = Math.min(Math.floor(gdzie), ostatni - 1);
        const cz = gdzie - i, koniec = gdzie >= ostatni;
        const dx = t[2 * i + 2] - t[2 * i], dy = t[2 * i + 3] - t[2 * i + 1];
        const x = t[2 * i] + cz * dx, y = t[2 * i + 1] + cz * dy;
        if (duze) {
            g.beginPath();
            for (let k = 0; k <= i; k++) g.lineTo(t[2 * k], t[2 * k + 1]);
            g.lineTo(x, y);
            g.lineWidth = 7;
            g.globalAlpha = 0.6;
            g.strokeStyle = kolor;
            g.stroke();
        }
        g.save();
        g.translate(x, y);
        g.rotate(Math.atan2(dy, dx));
        const wypadlo = koniec && autko.wynik < 1;
        (data.tor ? rysuj_autko : rysuj_robota)(g, wypadlo, duze, kolor);
        g.restore();
        return koniec ? (wypadlo ? "stop" : "meta") : "jedzie";
    };

    const rysuj = () => {
        let ktos_jedzie = false;
        for (const pole of pola) {
            const autka = teraz_w(pole).autka, stan = { jedzie: 0, meta: 0, stop: 0 };
            rysuj_tlo(pole);
            for (const autko of autka) {
                stan[rysuj_ruch(pole.g, autko, autko.kolor || pole.kolor, data.wyscig)]++;
            }
            pole.g.globalAlpha = 1;
            ktos_jedzie ||= stan.jedzie > 0;
            // Autka nie jeżdżą dłużej niż 25 s.
            const zegar = "Czas: " + Math.min(czas, 25).toFixed(1).replace(".", ",") + " s";
            pole.licznik.textContent = data.wyscig ? (data.tor ? zegar : "")
                : `Po ${teraz_w(pole).ewaluacje} próbach. Na mecie: ${stan.meta} z ${autka.length}`;
        }
        suwak.value = moment;
        przycisk.textContent = jedzie ? "Pauza" : "Graj";
        return ktos_jedzie;
    };

    let po_jezdzie = 0;
    const klatka = (teraz) => {
        okno.klatka = requestAnimationFrame(klatka);
        const minelo = Math.min((teraz - (poprzednio ?? teraz)) / 1000, 0.1) * tempo.value;
        poprzednio = teraz;
        const ramka = okno.getBoundingClientRect();
        const widac = ramka.height > 0 && ramka.bottom > 0 && ramka.top < innerHeight;
        if (!jedzie || !widac) return;  // pauza, inna zakładka albo trzeba przewinąć stronę
        czas += minelo;
        if (rysuj()) { po_jezdzie = 0; return; }
        po_jezdzie += minelo;
        if (po_jezdzie < PRZERWA) return;
        po_jezdzie = 0;
        if (moment < ile_momentow - 1) { moment++; czas = 0; }
        else { jedzie = false; rysuj(); }  // koniec filmu: zostaje ostatni obraz
    };
    przycisk.onclick = () => {
        jedzie = !jedzie;
        // „Graj” po zakończeniu zaczyna od nowa.
        if (jedzie && !rysuj()) {
            czas = po_jezdzie = 0;
            if (moment === ile_momentow - 1) moment = 0;
        }
        rysuj();
    };
    suwak.oninput = () => {
        moment = Number(suwak.value);
        czas = po_jezdzie = 0;
        jedzie = true;
        rysuj();
    };
    rysuj();
    okno.klatka = requestAnimationFrame(klatka);
}
"""


def pokaz_animacje(klucz, numer, pola, tor=None, labirynt=None, wyscig=False, kolumny=4):
    """Każde pole to osobny obrazek: {tytul, kolor, momenty: [{ewaluacje, autka}]}.

    numer: ta sama liczba albo napis to ta sama animacja, więc leci dalej po odświeżeniu.
    tor: kolejne punkty środka jezdni. labirynt: {bok, sciany, meta, start}.
    wyscig: jedno pole, a każde autko ma swój kolor i rysuje swoją trasę.
    """
    # Rejestrujemy przy każdym odświeżeniu, bo robi to każda nowa sesja strony.
    animacja = st.components.v2.component("animacja", html=_HTML, css=_CSS, js=_JS)
    dane = {"numer": numer, "pola": pola, "tor": tor, "labirynt": labirynt}
    animacja(key=klucz, data=dane | {"wyscig": wyscig, "kolumny": kolumny})
