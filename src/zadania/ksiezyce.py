"""Dwa księżyce: dwie grupy punktów w kształcie półksiężyców do rozdzielenia."""

import math

import torch

from src.zadania.tak_nie import ZadanieTakNie

ILE_UCZACYCH = 200
ILE_TESTOWYCH = 1000
ILE_WALIDACYJNYCH = 200
SZUM = 0.2


class Ksiezyce(ZadanieTakNie):
    def __init__(self, ziarno=0):
        # Osobny generator: obie metody dostają dokładnie te same punkty.
        generator = torch.Generator().manual_seed(10_000 + ziarno)
        nauka = _wylosuj(ILE_UCZACYCH, generator)
        test = _wylosuj(ILE_TESTOWYCH, generator)
        super().__init__(nauka, _wylosuj(ILE_WALIDACYJNYCH, generator), test)

    def nowe_punkty(self, ile, ziarno):
        # Ziarna od miliona w górę nie są używane przy uczeniu ani w teście.
        return _wylosuj(ile, torch.Generator().manual_seed(1_000_000 + ziarno))


def _wylosuj(ile, generator):
    kat = torch.rand(ile, generator=generator) * math.pi
    y = (torch.arange(ile) % 2).float()  # po równo punktów w obu grupach
    gorny = torch.stack([torch.cos(kat), torch.sin(kat)], dim=1)
    dolny = torch.stack([1 - torch.cos(kat), 0.5 - torch.sin(kat)], dim=1)
    x = torch.where(y[:, None] == 0, gorny, dolny)
    x = x + torch.randn(ile, 2, generator=generator) * SZUM
    return x, y[:, None]
