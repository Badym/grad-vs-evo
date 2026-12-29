"""Sprawdza zamianę rysunku na obrazek, jaki sieć zna ze zbioru cyfr."""

import math

import pytest
import torch

from src.metody import METODY
from src.rysowanie import na_obrazek
from src.siec import Siec
from src.zadania import ZADANIA


def luk(x, y, rx, ry, od, do):
    """Punkty na elipsie, kąty w stopniach: 0 to prawo, 90 to dół."""
    katy = [math.radians(od + (do - od) * k / 30) for k in range(31)]
    return [[x + rx * math.cos(k), y + ry * math.sin(k)] for k in katy]


RYSUNKI = {
    0: [luk(120, 120, 60, 90, 0, 360)],
    1: [[[90, 70], [125, 30], [125, 210]]],
    2: [luk(120, 80, 55, 50, 190, 390) + [[65, 210], [185, 210]]],
    3: [luk(115, 75, 50, 45, 200, 450) + luk(115, 165, 55, 45, 270, 510)],
    4: [[[110, 30], [55, 140], [185, 140]], [[145, 90], [145, 210]]],
    5: [[[175, 30], [80, 30], [75, 105]] + luk(115, 150, 60, 58, 230, 510)],
    6: [[[150, 30], [90, 90], [65, 150]] + luk(120, 160, 55, 50, 180, 540)],
    7: [[[60, 35], [180, 35], [105, 210]], [[85, 120], [165, 120]]],
    8: [luk(120, 75, 45, 45, 90, 450) + luk(120, 165, 55, 45, 270, 630)],
    9: [luk(120, 80, 50, 50, 0, 360) + [[170, 80], [160, 150], [130, 210]]],
}


@pytest.mark.parametrize("cyfra", RYSUNKI)
def test_obrazek_ma_taki_format_jak_zbior(cyfra):
    obrazek = na_obrazek(RYSUNKI[cyfra], 311)
    assert obrazek.shape == (64,)
    assert obrazek.min() >= 0 and obrazek.max() <= 16
    assert obrazek.sum() == 311
    assert (obrazek.reshape(8, 8).sum(dim=1) > 0).all()  # zajmuje całą wysokość


def test_miejsce_i_wielkosc_rysunku_nie_maja_znaczenia():
    maly = [[[x / 2 + 100, y / 2 + 7] for x, y in kreska] for kreska in RYSUNKI[4]]
    roznica = na_obrazek(RYSUNKI[4], 311) - na_obrazek(maly, 311)
    assert roznica.abs().max() <= 1


def test_szeroki_rysunek_tez_zajmuje_cala_wysokosc():
    szeroki = [[[x * 2, y] for x, y in kreska] for kreska in RYSUNKI[4]]
    obrazek = na_obrazek(szeroki, 311).reshape(8, 8)
    assert (obrazek.sum(dim=1) > 5).all()
    assert (obrazek[:, 0] < 8).all()  # i nadal mieści się w szerokości


def test_kropka_nie_powoduje_bledu():
    assert na_obrazek([[[50, 50]]], 311).sum() == 311


def test_siec_rozpoznaje_wiekszosc_rysunkow():
    siec, zadanie = Siec([64, 32, 10]), ZADANIA["cyfry"]()
    generator = torch.Generator().manual_seed(0)
    *_, (_, _, wagi) = METODY["adam"](siec, zadanie, 1000, generator)
    obrazki = torch.stack([na_obrazek(r, 311) for r in RYSUNKI.values()])
    odpowiedzi = zadanie.odpowiedzi(siec, wagi, zadanie.standaryzuj(obrazki))
    print(odpowiedzi.tolist())
    assert (odpowiedzi == torch.arange(10)).sum() >= 8
