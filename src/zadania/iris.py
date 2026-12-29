"""Iris: rozpoznawanie gatunku irysa po czterech wymiarach kwiatu."""

import torch
from sklearn.datasets import load_iris

from src.zadania.klasy import ZadanieKlasy


class Iris(ZadanieKlasy):
    WEJSCIA, WYJSCIA = 4, 3
    KLASY = ["setosa", "versicolor", "virginica"]
    CECHY = [
        "Długość działki (cm)", "Szerokość działki (cm)",
        "Długość płatka (cm)", "Szerokość płatka (cm)",
    ]
    NA_RYSUNKU = (2, 3)  # wymiary płatka najlepiej rozdzielają gatunki
    NA_SUWAKACH = (0, 1, 2, 3)

    def __init__(self, ziarno=0):
        dane = load_iris()
        x = torch.tensor(dane.data, dtype=torch.float32)
        super().__init__(x, torch.tensor(dane.target, dtype=torch.long), ziarno)
