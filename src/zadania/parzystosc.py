"""Parzystość: czy wśród zer i jedynek jest nieparzysta liczba jedynek? XOR to wersja z dwiema."""

import itertools

import torch

from src.zadania.tak_nie import ZadanieTakNie

ILE_LICZB = 5


class Parzystosc(ZadanieTakNie):
    WEJSCIA = ILE_LICZB

    def __init__(self, ziarno=0):
        # Wszystkie możliwe układy pięciu zer i jedynek, razem 32.
        x = torch.tensor(list(itertools.product([0.0, 1.0], repeat=ILE_LICZB)))
        super().__init__((x, x.sum(dim=1, keepdim=True) % 2))
