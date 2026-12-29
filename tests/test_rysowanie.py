"""Sprawdza zamianę rysunku na obrazek, jaki sieć zna ze zbioru cyfr."""

import math

import pytest
import torch

from src.metody import METODY
from src.rysowanie import na_bazgrol, na_cyfre
from src.siec import Siec
from src.zadania import ZADANIA
from src.zadania.rysunki import NA_KLASE, RZECZY, wczytaj_rysunki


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


# Prawdziwe kreski jednego roweru z Quick, Draw! (Google, CC BY 4.0) i jego numer w pliku.
NUMER_ROWERU = 71
ROWER = [
    [[63, 52], [33, 59], [8, 74], [0, 96], [1, 105], [8, 119], [27, 130], [61, 139], [75,
     140], [89, 128], [93, 119], [94, 107], [86, 78], [74, 58], [58, 46]],
    [[251, 53], [227, 46], [195, 57], [180, 71], [177, 92], [186, 110], [208, 126], [221,
     127], [239, 118], [255, 61], [254, 54], [249, 47]],
    [[49, 80], [102, 78], [139, 71]],
    [[49, 79], [55, 31], [51, 10], [12, 0]],
]


def test_bazgrol_wyglada_tak_samo_jak_w_zbiorze():
    ze_zbioru = wczytaj_rysunki()[list(RZECZY).index("rower") * NA_KLASE + NUMER_ROWERU]
    ze_zbioru = torch.tensor(ze_zbioru, dtype=torch.float32)
    moj = na_bazgrol(ROWER)
    assert moj.shape == (784,) and moj.min() >= 0 and moj.max() <= 255
    assert (moj - ze_zbioru).abs().mean() < 0.1 * ze_zbioru.mean()


def test_kropka_nie_psuje_bazgrola():
    assert na_bazgrol([[[50, 50]]]).sum() > 0


@pytest.mark.parametrize("cyfra", RYSUNKI)
def test_obrazek_ma_taki_format_jak_zbior(cyfra):
    obrazek = na_cyfre(RYSUNKI[cyfra], 311)
    assert obrazek.shape == (64,)
    assert obrazek.min() >= 0 and obrazek.max() <= 16
    assert obrazek.sum() == 311
    assert (obrazek.reshape(8, 8).sum(dim=1) > 0).all()  # zajmuje całą wysokość


def test_miejsce_i_wielkosc_rysunku_nie_maja_znaczenia():
    maly = [[[x / 2 + 100, y / 2 + 7] for x, y in kreska] for kreska in RYSUNKI[4]]
    roznica = na_cyfre(RYSUNKI[4], 311) - na_cyfre(maly, 311)
    assert roznica.abs().max() <= 1


def test_szeroki_rysunek_tez_zajmuje_cala_wysokosc():
    szeroki = [[[x * 2, y] for x, y in kreska] for kreska in RYSUNKI[4]]
    obrazek = na_cyfre(szeroki, 311).reshape(8, 8)
    assert (obrazek.sum(dim=1) > 5).all()
    assert (obrazek[:, 0] < 8).all()  # i nadal mieści się w szerokości


def test_kropka_nie_powoduje_bledu():
    assert na_cyfre([[[50, 50]]], 311).sum() == 311


def test_siec_rozpoznaje_wiekszosc_rysunkow():
    siec, zadanie = Siec([64, 32, 10]), ZADANIA["cyfry"]()
    generator = torch.Generator().manual_seed(0)
    *_, (_, _, wagi) = METODY["adam"](siec, zadanie, 1000, generator)
    obrazki = torch.stack([na_cyfre(r, 311) for r in RYSUNKI.values()])
    odpowiedzi = zadanie.odpowiedzi(siec, wagi, zadanie.standaryzuj(obrazki))
    print(odpowiedzi.tolist())
    assert (odpowiedzi == torch.arange(10)).sum() >= 8
