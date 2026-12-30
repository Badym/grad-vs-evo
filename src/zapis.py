"""Zapisywanie nauczonych sieci, żeby po ponownym otwarciu strony nie uczyć ich od nowa."""

import hashlib
import json
from pathlib import Path

import torch

from src.siec import Siec
from src.wykresy import STYL
from src.zadania import ZADANIA

FOLDER = Path(__file__).parent.parent / "checkpoints"


def zapisz(nauka):
    """Zapisuje zakończoną naukę. Te same ustawienia dają ten sam plik i ten sam wynik."""
    dane, siec = nauka["dane"], nauka["siec"]
    # Dane da się odtworzyć z ziarna, więc zapisujemy tylko punkty dołożone na stronie.
    ile = len(ZADANIA[nauka["zadanie"]](nauka["ziarno"]).x)
    dodatkowe = (dane.x[ile:].clone(), dane.y[ile:].clone()) if len(dane.x) > ile else None
    tresc = {k: v for k, v in nauka.items() if k not in ("dane", "siec")}
    tresc |= {
        "warstwy": list(siec.warstwy), "aktywacja": siec.aktywacja, "dodatkowe": dodatkowe,
    }

    znacznik = json.dumps(
        [tresc["warstwy"], nauka["ustawienia"], sorted(nauka["stan"])],
        sort_keys=True,
    )
    skrot = hashlib.sha256(znacznik.encode())
    if siec.aktywacja != "tanh":
        skrot.update(siec.aktywacja.encode())
    if dodatkowe:  # inne dołożone punkty to inna nauka, więc i inny plik
        skrot.update(dodatkowe[0].numpy().tobytes())
    nazwa = (
        f"{nauka['zadanie']}_{siec.liczba_wag}wag_{nauka['budzet']}ewaluacji_"
        f"ziarno{nauka['ziarno']}_{skrot.hexdigest()[:8]}.pt"
    )
    zapisz_bezpiecznie(FOLDER / nazwa, tresc)


def zapisz_bezpiecznie(plik, tresc):
    """Najpierw plik tymczasowy: przerwany zapis nie zepsuje poprzedniej wersji."""
    plik.parent.mkdir(parents=True, exist_ok=True)
    tymczasowy = plik.with_name(plik.name + ".tmp")
    torch.save(tresc, tymczasowy)
    tymczasowy.replace(plik)


def zapisz_z_porownania(config, wyniki, wagi_koncowe):
    """Sieci z pierwszego powtórzenia porównania, żeby od razu były na stronie."""
    siec = Siec(config["siec"], config.get("aktywacja", "tanh"))
    dane, stan, historia = ZADANIA[config["zadanie"]](0), {}, []
    for metoda in config["metody"]:
        wagi = wagi_koncowe[metoda, 0]
        ucz, test = dane.trafnosc(siec, wagi)
        blad = dane.blad(siec.policz(wagi, dane.x))[0].item()
        stan[metoda] = {"blad": blad, "ucz": ucz, "test": test, "wagi": wagi}
        przebieg = wyniki[(wyniki["metoda"] == metoda) & (wyniki["ziarno"] == 0)]
        for ewaluacje, test, blad in przebieg[["ewaluacje", "trafnosc", "blad"]].values:
            historia.append((STYL[metoda][0], int(ewaluacje), float(test), float(blad)))
    zapisz({
        "zadanie": config["zadanie"], "siec": siec, "dane": dane, "budzet": config["budzet"],
        "ziarno": 0, "ustawienia": config["metody"], "ewaluacje": config["budzet"],
        "stan": stan, "historia": historia, "przed": {},
    })


def zapisane():
    """Pliki z nauczonymi sieciami, od najnowszego."""
    return sorted(FOLDER.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


def wczytaj(plik):
    """Odtwarza naukę zapisaną przez `zapisz`."""
    nauka = torch.load(plik, weights_only=True)  # tylko liczby i napisy, żadnego kodu
    nauka["siec"] = Siec(nauka.pop("warstwy"), nauka.pop("aktywacja", "tanh"))
    dane = ZADANIA[nauka["zadanie"]](nauka["ziarno"])
    dodatkowe = nauka.pop("dodatkowe")
    nauka["dane"] = dane.z_dodatkowymi(*dodatkowe) if dodatkowe else dane
    return nauka
