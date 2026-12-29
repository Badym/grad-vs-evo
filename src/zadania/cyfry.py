"""Cyfry: rozpoznawanie odręcznych cyfr 0-9 na obrazkach 8 na 8 punktów."""

import torch
from sklearn.datasets import load_digits

from src.zadania.klasy import ZadanieKlasy


class Cyfry(ZadanieKlasy):
    WEJSCIA, WYJSCIA = 64, 10
    KLASY = [str(cyfra) for cyfra in range(10)]
    CECHY = [f"punkt {w + 1},{k + 1}" for w in range(8) for k in range(8)]
    OBRAZEK = (8, 8)
    RYSUJ = "Rysuj myszką jedną cyfrę, od 0 do 9."
    UWAGA = (
        "Sieci uczyły się na cyfrach pisanych długopisem na papierze, więc na rysunkach "
        "myszką mogą się mylić częściej niż na danych testowych."
    )
    SKALA = 16  # jasność punktu ma wartości 0-16, zamieniamy ją na 0-1

    def __init__(self, ziarno=0):
        dane = load_digits()
        x = torch.tensor(dane.data, dtype=torch.float32)
        super().__init__(x, torch.tensor(dane.target, dtype=torch.long), ziarno)
