"""Punkt odniesienia, bez żadnego uczenia: losuj nowe sieci i pamiętaj najlepszą.

Metoda, która naprawdę się uczy, powinna wypaść lepiej niż to.
"""

import torch


def ucz_losowaniem(siec, zadanie, budzet, generator, populacja=50, rozrzut=1.0):
    najmniejszy = torch.tensor(float("inf"))
    for grupa in range(1, budzet // populacja + 1):
        sieci = torch.randn(populacja, siec.liczba_wag, generator=generator) * rozrzut
        bledy = zadanie.ocen(siec, sieci)
        if bledy.min() < najmniejszy:
            najmniejszy, nr = bledy.min(dim=0)
            najlepsza = sieci[nr : nr + 1]
        yield grupa * populacja, najmniejszy, najlepsza
