"""Wspólna część zadań z odpowiedzią tak/nie (1/0)."""

import copy

import torch
import torch.nn.functional as F


class ZadanieTakNie:
    """Sieć uczy się na danych uczących, a trafność mierzymy na danych testowych."""

    WEJSCIA, WYJSCIA = 2, 1

    def __init__(self, x, y, x_test, y_test):
        self.x, self.y = x, y
        self.x_test, self.y_test = x_test, y_test

    def nowe_punkty(self, ile, ziarno):
        """Zupełnie nowe dane (x, y) albo None, gdy zadanie ich nie ma, jak XOR."""
        return None

    def z_dodatkowymi(self, x, y):
        """To samo zadanie z większą liczbą danych uczących. Dane testowe bez zmian."""
        nowe = copy.copy(self)
        nowe.x, nowe.y = torch.cat([self.x, x]), torch.cat([self.y, y])
        return nowe

    def blad(self, wyjscia):
        """Średni błąd (entropia krzyżowa) każdej sieci na danych uczących."""
        cele = self.y.expand_as(wyjscia)
        straty = F.binary_cross_entropy_with_logits(wyjscia, cele, reduction="none")
        return straty.mean(dim=(1, 2))

    def blad_walidacji(self, siec, wagi):
        """Te zadania nie mają próbnego egzaminu."""
        return float("nan")

    def trafnosc(self, siec, wagi):
        """Jaka część odpowiedzi jest poprawna (0-1): na danych uczących i testowych."""
        ucz = (siec.policz(wagi, self.x) > 0) == (self.y > 0)
        test = (siec.policz(wagi, self.x_test) > 0) == (self.y_test > 0)
        # double, bo we float 27/30 wychodzi odrobinę mniej niż 0,9.
        return ucz.double().mean().item(), test.double().mean().item()
