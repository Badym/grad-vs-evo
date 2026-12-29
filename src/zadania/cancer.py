"""Breast Cancer: guz złośliwy czy łagodny, na podstawie 30 pomiarów komórek."""

import torch
from sklearn.datasets import load_breast_cancer

from src.zadania.klasy import ZadanieKlasy

POMIARY = [
    "promień", "tekstura", "obwód", "pole", "gładkość", "zwartość", "wklęsłość",
    "punkty wklęsłe", "symetria", "wymiar fraktalny",
]


class Cancer(ZadanieKlasy):
    WEJSCIA, WYJSCIA = 30, 2
    KLASY = ["złośliwy", "łagodny"]
    # Każdy pomiar jest w trzech wersjach: średnia, błąd i najgorsza wartość.
    CECHY = [f"{p} ({w})" for w in ("średnia", "błąd", "najgorsza") for p in POMIARY]
    NA_RYSUNKU = (20, 27)
    NA_SUWAKACH = (1, 20, 24, 27)

    def __init__(self, ziarno=0):
        dane = load_breast_cancer()
        x = torch.tensor(dane.data, dtype=torch.float32)
        super().__init__(x, torch.tensor(dane.target, dtype=torch.long), ziarno)
