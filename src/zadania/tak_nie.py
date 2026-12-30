"""Wspólna część zadań z odpowiedzią tak/nie (1/0)."""

import copy

import torch
import torch.nn.functional as F


class ZadanieTakNie:
    """Sieć uczy się na danych uczących, a trafność mierzymy na danych testowych.

    Walidacja to próbny egzamin: podpowiada, która sieć z całej nauki jest najlepsza.
    XOR i parzystość mają tak mało przykładów, że sieć widzi wszystkie. Wtedy te same
    przykłady służą do nauki, próbnego egzaminu i testu.
    """

    WEJSCIA, WYJSCIA = 2, 1

    def __init__(self, nauka, walidacja=None, test=None):
        """Każda część danych to para (x, y)."""
        self.x, self.y = nauka
        self.x_wal, self.y_wal = walidacja or nauka
        self.x_test, self.y_test = test or nauka

    def nowe_punkty(self, ile, ziarno):
        """Zupełnie nowe dane (x, y) albo None, gdy zadanie ich nie ma, jak XOR."""
        return None

    def z_dodatkowymi(self, x, y):
        """To samo zadanie z większą liczbą danych uczących. Dane testowe bez zmian."""
        nowe = copy.copy(self)
        nowe.x, nowe.y = torch.cat([self.x, x]), torch.cat([self.y, y])
        return nowe

    def ocen(self, siec, wagi):
        """Jedna liczba na sieć: jej błąd. Ewolucja nie potrzebuje niczego więcej."""
        return self.blad(siec.policz(wagi, self.x))

    def blad(self, wyjscia):
        """Średni błąd (entropia krzyżowa) każdej sieci na danych uczących."""
        return _entropia(wyjscia, self.y)

    def blad_walidacji(self, siec, wagi):
        return _entropia(siec.policz(wagi, self.x_wal), self.y_wal).item()

    def trafnosc(self, siec, wagi):
        """Jaka część odpowiedzi jest poprawna (0-1): na danych uczących i testowych."""
        ucz = (siec.policz(wagi, self.x) > 0) == (self.y > 0)
        test = (siec.policz(wagi, self.x_test) > 0) == (self.y_test > 0)
        # double, bo we float 27/30 wychodzi odrobinę mniej niż 0,9.
        return ucz.double().mean().item(), test.double().mean().item()


def _entropia(wyjscia, y):
    straty = F.binary_cross_entropy_with_logits(
        wyjscia, y.expand_as(wyjscia), reduction="none"
    )
    return straty.mean(dim=(1, 2))
