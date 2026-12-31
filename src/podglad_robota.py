"""Spacery robota dla strony i wykresu: położenie każdej części ciała, klatka po klatce."""

from pathlib import Path

import torch

from src.siec import Siec
from src.zadania.chodzenie import KONIEC, START, Robot, ruchy, symulator
from src.zapis import zapisz_bezpiecznie

FOLDER = Path(__file__).parent.parent / "checkpoints" / "robot"
CO_ILE = 3  # co który krok symulatora zapamiętać klatkę
MOMENTY = (1, 2, 4, 8, 16, 24, 32, 40)  # które próbne egzaminy pokazać na stronie


def nagraj(warstwy, wagi, trasa):
    """Idzie po jednej trasie według zwykłych zasad. Zwraca klatki i to, jak się skończyło.

    Klatka to 5 części ciała po trzy liczby: x, y i kąt. Kolejno: udo i łydka dalszej nogi,
    udo i łydka bliższej, tułów.
    """
    siec, robot = Siec(warstwy), Robot(trasa)
    klatki = [_ulozenie(robot)]
    while not robot.koniec:
        widok = torch.from_numpy(robot.widok)[None]
        robot.rusz(ruchy(siec, wagi, widok)[0, 0].numpy())
        if robot.kroki % CO_ILE == 0 or robot.koniec:
            klatki.append(_ulozenie(robot))
    jak = "meta" if robot.doszedl else "upadek" if robot.upadl else "czas"
    return {"klatki": klatki, "droga": robot.droga, "punkty": robot.punkty, "jak": jak}


def _ulozenie(robot):
    czesci = [*robot.swiat.legs, robot.swiat.hull]
    return [liczba for c in czesci for liczba in (c.position.x, c.position.y, c.angle)]


def ksztalty():
    """Narożniki udo, łydka i tułów względem środka każdej części."""
    s = symulator()
    udo, lydka = s.LEG_W / 2, 0.8 * s.LEG_W / 2
    noga = [
        [(-w, s.LEG_H / 2), (w, s.LEG_H / 2), (w, -s.LEG_H / 2), (-w, -s.LEG_H / 2)]
        for w in (udo, lydka)
    ]
    tulow = [(x / s.SCALE, y / s.SCALE) for x, y in s.HULL_POLY]
    return [*noga, *noga, tulow]


def teren(trasa):
    """Linia ziemi: [(x, y), ...] od startu do końca trasy."""
    swiat = Robot(trasa).swiat
    return list(zip(swiat.terrain_x, swiat.terrain_y))


# --- Zapis dla strony ---


def plik(metoda, ziarno):
    return FOLDER / f"{metoda}_{ziarno}.pt"


def przygotuj_strone(nauki):
    """Z każdej nauki zostawia sieci z kilku momentów i najlepszą."""
    for nauka, zapis in nauki:
        co = nauka["egzamin_co"]
        momenty = {0: zapis["start"]} | {
            nr * co: zapis["wagi"][nr - 1] for nr in MOMENTY if nr <= len(zapis["wagi"])
        }
        zapisz_bezpiecznie(plik(nauka["metoda"], nauka["ziarno"]), {
            "warstwy": nauka["warstwy"], "momenty": momenty,
            "najlepsza": zapis["wagi"][zapis["najlepszy"]],
            "kroki_najlepszej": (zapis["najlepszy"] + 1) * co,
            "droga": zapis["egzamin"]["droga"].mean().item(),
            "do_konca": zapis["egzamin"]["doszedl"].mean().item(),
        })


def wczytaj(metoda, ziarno):
    try:
        return torch.load(plik(metoda, ziarno), weights_only=True)
    except Exception:  # nie ma pliku albo jest uszkodzony: strona ma działać dalej
        return None


def na_trasie(x):
    """Miejsce na trasie jako część całej drogi, od 0 do 1."""
    return min(max((x - START) / (KONIEC - START), 0.0), 1.0)
