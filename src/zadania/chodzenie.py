"""Chodzenie: dwunożny robot ma przejść całą trasę i się nie przewrócić.

Symulator to BipedalWalker z biblioteki Gymnasium. Robot widzi 24 liczby: pochylenie,
prędkość, ułożenie stawów, czy stopy dotykają ziemi i jak daleko jest teren przed nim.
Steruje czterema silnikami: w dwóch biodrach i dwóch kolanach.

Punkty też są z symulatora: za drogę do przodu (cała trasa to ok. 300), minus zużyta
energia, a za upadek -100.
"""

import importlib.util
from functools import cache
from pathlib import Path
from typing import NamedTuple

import gymnasium
import numpy as np
import torch

WEJSCIA, WYJSCIA = 24, 4
LIMIT = 1600  # najwyżej tyle kroków trwa spacer, czyli 32 sekundy
START, KONIEC = 14 / 3, 266 / 3  # gdzie robot stoi na początku i gdzie kończy się trasa
UPADEK = -100
# Zasada na czas nauki: kto przez 3 sekundy nie ruszy do przodu, ten kończy jak po upadku.
POSTOJ, KAWALEK = 150, 0.25  # kroki i odległość, którą trzeba w tym czasie zrobić

# Numery tras. Każda metoda uczy się na innych trasach, niż potem zdaje egzamin.
PROBNY_EGZAMIN = range(0, 10)
EGZAMIN = range(1000, 1050)
TRASY_NAUKI = 1_000_000


class Spacery(NamedTuple):
    """Jak poszło każdemu robotowi. Każde pole ma kształt (liczba robotów,)."""

    punkty: torch.Tensor
    droga: torch.Tensor  # przebyta część trasy, od 0 do 1
    doszedl: torch.Tensor
    kroki: torch.Tensor


@cache
def symulator():
    """Sam plik z robotem. Cały pakiet wymaga jeszcze biblioteki do rysowania okienka."""
    plik = Path(gymnasium.__file__).parent / "envs" / "box2d" / "bipedal_walker.py"
    opis = importlib.util.spec_from_file_location("bipedal_walker", plik)
    modul = importlib.util.module_from_spec(opis)
    opis.loader.exec_module(modul)
    return modul


class Robot:
    """Jeden robot na jednej trasie.

    Na każdy spacer trzeba nowego robota: symulator użyty drugi raz daje trochę inny wynik.
    """

    def __init__(self, trasa, bez_postojow=False):
        self.swiat = symulator().BipedalWalker()
        self.widok, _ = self.swiat.reset(seed=int(trasa))
        self.bez_postojow = bez_postojow
        self.punkty, self.kroki = 0.0, 0
        self.koniec = self.doszedl = self.upadl = False
        self._granica, self._do_kiedy = START + KAWALEK, POSTOJ

    def rusz(self, akcja):
        """Jeden krok symulacji (0,02 s). Zwraca punkty za ten krok."""
        self.widok, punkty, koniec, _, _ = self.swiat.step(akcja)
        self.kroki += 1
        self.upadl = koniec and punkty == UPADEK
        self.doszedl = koniec and not self.upadl
        if self.bez_postojow and not koniec:
            if self.gdzie >= self._granica:
                self._granica, self._do_kiedy = self.gdzie + KAWALEK, self.kroki + POSTOJ
            elif self.kroki >= self._do_kiedy:
                punkty, koniec, self.upadl = UPADEK, True, True
        self.punkty += float(punkty)
        self.koniec = koniec or self.kroki == LIMIT
        return float(punkty)

    @property
    def gdzie(self):
        return self.swiat.hull.position.x

    @property
    def droga(self):
        return min(max((self.gdzie - START) / (KONIEC - START), 0.0), 1.0)


def ruchy(siec, wagi, widok):
    """Siła każdego silnika od -1 do 1. Tak samo dla każdej metody."""
    return torch.tanh(siec.policz(wagi, widok))


def przejdz(siec, wagi, trasy, bez_postojow=False):
    """Każda sieć steruje jednym robotem na swojej trasie. Wszystkie idą naraz."""
    roboty = [Robot(trasa, bez_postojow) for trasa in trasy]
    ida, sieci = list(roboty), wagi
    while ida:
        widok = torch.from_numpy(np.stack([robot.widok for robot in ida]))[:, None]
        for robot, akcja in zip(ida, ruchy(siec, sieci, widok)[:, 0].numpy()):
            robot.rusz(akcja)
        if any(robot.koniec for robot in ida):
            zostaja = [nr for nr, robot in enumerate(ida) if not robot.koniec]
            ida, sieci = [ida[nr] for nr in zostaja], sieci[zostaja]
    return Spacery(*(
        torch.tensor([float(getattr(robot, pole)) for robot in roboty])
        for pole in Spacery._fields
    ))


class Chodzenie:
    """Zadanie do nauki: daje coraz to nowe trasy i liczy zużyte kroki symulatora."""

    def __init__(self, ziarno=0, bez_postojow=False):
        self.ziarno, self.bez_postojow = ziarno, bez_postojow
        self.kroki = self.numer = 0

    def nowa_trasa(self):
        self.numer += 1
        return TRASY_NAUKI * (self.ziarno + 1) + self.numer

    def nowy_robot(self):
        return Robot(self.nowa_trasa(), self.bez_postojow)

    def ocen(self, siec, osobniki):
        """Jedno pokolenie idzie po tej samej trasie, a następne po nowej."""
        trasa = self.nowa_trasa()
        spacery = przejdz(siec, osobniki, [trasa] * len(osobniki), self.bez_postojow)
        self.kroki += int(spacery.kroki.sum())
        return -spacery.punkty


def egzamin(siec, wagi, trasy):
    """Jedna sieć na wielu trasach, zawsze według zwykłych zasad symulatora."""
    return przejdz(siec, wagi.expand(len(trasy), -1), trasy)
