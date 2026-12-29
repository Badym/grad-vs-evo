"""Sprawdza, czy sieć liczy dobrze i czy obie metody rozwiązują XOR."""

import pytest
import torch

from src.metody import METODY
from src.siec import Siec
from src.zadania.xor import Xor


def generator(ziarno=0):
    return torch.Generator().manual_seed(ziarno)


def test_liczba_wag():
    assert Siec([2, 4, 1]).liczba_wag == 17


def test_siec_liczy_tak_samo_jak_pytorch():
    siec = Siec([2, 4, 1])
    wagi = siec.losowe_wagi(3, generator())
    x = Xor().x
    for nr in range(3):
        w = wagi[nr]
        wzor = torch.nn.Sequential(
            torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)
        )
        with torch.no_grad():
            wzor[0].weight.copy_(w[:8].reshape(2, 4).T)
            wzor[0].bias.copy_(w[8:12])
            wzor[2].weight.copy_(w[12:16].reshape(4, 1).T)
            wzor[2].bias.copy_(w[16:17])
            assert torch.allclose(siec.policz(wagi, x)[nr], wzor(x), atol=1e-6)


def test_ocena_xor():
    dobre = torch.tensor([[[-9.0], [9.0], [9.0], [-9.0]]])
    assert Xor().trafnosc(dobre).item() == 1
    assert Xor().trafnosc(-dobre).item() == 0
    assert Xor().blad(dobre).item() < 0.001 < Xor().blad(-dobre).item()


@pytest.mark.parametrize("metoda", METODY)
def test_metoda_rozwiazuje_xor_w_budzecie(metoda):
    przebieg = list(METODY[metoda](Siec([2, 4, 1]), Xor(), 5000, generator()))
    ewaluacje, blad, wyjscia = przebieg[-1]
    assert ewaluacje == 5000
    assert Xor().trafnosc(wyjscia).item() == 1
    assert blad < przebieg[0][1]


@pytest.mark.parametrize("metoda", METODY)
def test_to_samo_ziarno_daje_ten_sam_wynik(metoda):
    def ucz():
        przebieg = METODY[metoda](Siec([2, 4, 1]), Xor(), 500, generator(7))
        return [(ewaluacje, blad.item()) for ewaluacje, blad, _ in przebieg]

    assert ucz() == ucz()


def test_bledy_najlepszego_w_ewolucji_nie_rosna():
    przebieg = METODY["ga"](Siec([2, 4, 1]), Xor(), 2000, generator())
    bledy = [blad.item() for _, blad, _ in przebieg]
    assert all(b <= a + 1e-6 for a, b in zip(bledy, bledy[1:]))
