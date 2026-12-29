"""Sprawdza, czy sieć liczy dobrze i czy obie metody rozwiązują proste zadania."""

import pytest
import torch

from src.metody import METODY
from src.siec import Siec
from src.zadania import ZADANIA
from src.zadania.ksiezyce import Ksiezyce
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


def test_blad_jest_maly_dla_dobrych_odpowiedzi():
    dobre = torch.tensor([[[-9.0], [9.0], [9.0], [-9.0]]])
    assert Xor().blad(dobre).item() < 0.001 < Xor().blad(-dobre).item()


def test_trafnosc_liczy_poprawne_odpowiedzi():
    # Same zera: sieć zawsze odpowiada "0", czyli dobrze w połowie przypadków.
    siec = Siec([2, 4, 1])
    zera = torch.zeros(1, siec.liczba_wag)
    assert Xor().trafnosc(siec, zera) == (0.5, 0.5)
    assert Ksiezyce().trafnosc(siec, zera) == (0.5, 0.5)


def test_ksiezyce_maja_osobne_dane_testowe():
    zadanie = Ksiezyce()
    wspolne = (zadanie.x[:, None] == zadanie.x_test[None]).all(dim=2)
    assert not wspolne.any()
    assert torch.equal(zadanie.x, Ksiezyce().x)
    assert not torch.equal(zadanie.x, Ksiezyce(1).x)


@pytest.mark.parametrize("metoda", METODY)
@pytest.mark.parametrize(
    "nazwa, warstwy, prog", [("xor", [2, 4, 1], 1.0), ("ksiezyce", [2, 8, 1], 0.9)]
)
def test_metoda_rozwiazuje_zadanie_w_budzecie(metoda, nazwa, warstwy, prog):
    siec, zadanie = Siec(warstwy), ZADANIA[nazwa]()
    przebieg = list(METODY[metoda](siec, zadanie, 5000, generator()))
    ewaluacje, blad, wagi = przebieg[-1]
    assert ewaluacje == 5000
    assert blad < przebieg[0][1]
    assert torch.isclose(zadanie.blad(siec.policz(wagi, zadanie.x))[0], blad)
    assert zadanie.trafnosc(siec, wagi)[1] >= prog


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
