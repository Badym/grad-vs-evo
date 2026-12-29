"""Wine: rozpoznawanie odmiany winogron po 13 pomiarach chemicznych wina."""

import torch
from sklearn.datasets import load_wine

from src.zadania.klasy import ZadanieKlasy


class Wine(ZadanieKlasy):
    WEJSCIA, WYJSCIA = 13, 3
    KLASY = ["odmiana 1", "odmiana 2", "odmiana 3"]
    CECHY = [
        "Alkohol", "Kwas jabłkowy", "Popiół", "Zasadowość popiołu", "Magnez",
        "Fenole", "Flawonoidy", "Fenole nieflawonoidowe", "Proantocyjanidyny",
        "Intensywność koloru", "Odcień", "OD280/OD315", "Prolina",
    ]
    NA_RYSUNKU = (6, 9)
    NA_SUWAKACH = (0, 6, 9, 12)

    def __init__(self, ziarno=0):
        dane = load_wine()
        x = torch.tensor(dane.data, dtype=torch.float32)
        super().__init__(x, torch.tensor(dane.target, dtype=torch.long), ziarno)
