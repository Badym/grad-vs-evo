"""Wspólna część zadań z odpowiedzią tak/nie (1/0)."""

import torch.nn.functional as F


class ZadanieTakNie:
    """Sieć uczy się na danych uczących, a trafność mierzymy na danych testowych."""

    def __init__(self, x, y, x_test, y_test):
        self.x, self.y = x, y
        self.x_test, self.y_test = x_test, y_test

    def blad(self, wyjscia):
        """Średni błąd (entropia krzyżowa) każdej sieci na danych uczących."""
        cele = self.y.expand_as(wyjscia)
        straty = F.binary_cross_entropy_with_logits(wyjscia, cele, reduction="none")
        return straty.mean(dim=(1, 2))

    def trafnosc(self, siec, wagi):
        """Jaka część odpowiedzi jest poprawna (0-1): na danych uczących i testowych."""
        ucz = (siec.policz(wagi, self.x) > 0) == (self.y > 0)
        test = (siec.policz(wagi, self.x_test) > 0) == (self.y_test > 0)
        return ucz.float().mean().item(), test.float().mean().item()
