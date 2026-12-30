"""Nagroda za nowość zamiast za wynik (novelty search: Lehman, Stanley 2011).

Metody uczą się tak samo jak zwykle, tylko punkty są za co innego: nie za to, jak blisko
mety robot doszedł, ale za to, że doszedł tam, gdzie wcześniej nikt nie był. O mecie nic
nie wiedzą. Najlepszą dotąd sieć zapamiętujemy obok, według zwykłego błędu.
"""

import numpy as np
import torch

from src.metody.genetyczny import ucz_genetycznie
from src.metody.reinforce import ucz_reinforce

KWADRACIKI = 2  # gradient liczy odwiedziny w kwadracikach o boku pół pola labiryntu


def ucz_genetycznie_za_nowosc(siec, zadanie, budzet, generator, sasiedzi=15, **ustawienia):
    """Nowość to średnia odległość do najbliższych miejsc, w których roboty już kończyły."""
    nagroda = NowoscKonca(zadanie, sasiedzi)
    for ewaluacje, *_ in ucz_genetycznie(siec, nagroda, budzet, generator, **ustawienia):
        yield ewaluacje, nagroda.blad, nagroda.najlepsza


def ucz_reinforce_za_nowosc(siec, zadanie, budzet, generator, **ustawienia):
    """Ruch na kwadracik odwiedzony wcześniej w n spacerach jest wart 1 / pierwiastek(n + 1)."""
    nagroda = NowoscDrogi(zadanie)
    yield from ucz_reinforce(siec, nagroda, budzet, generator, **ustawienia)


class NowoscKonca:
    """Zadanie, w którym „błąd” jest tym mniejszy, im bardziej nowe miejsce."""

    def __init__(self, zadanie, sasiedzi):
        self._zadanie, self._sasiedzi = zadanie, sasiedzi
        self.konce = torch.empty(0, 2)  # wszystkie miejsca, w których ktoś już skończył
        self.blad, self.najlepsza = torch.tensor(float("inf")), None

    def ocen(self, siec, wagi):
        spacer = self._zadanie.przejedz(siec, wagi)
        bledy = self._zadanie.blad(spacer)
        if bledy.min() < self.blad:
            self.blad, nr = bledy.min(dim=0)
            self.najlepsza = wagi[nr : nr + 1].clone()
        nowe = spacer.trasa[-1, :, 0]
        self.konce = torch.cat([self.konce, nowe])
        # Najbliższym sąsiadem jest zawsze sam robot, stąd o jednego więcej.
        ilu = min(self._sasiedzi + 1, len(self.konce))
        return -torch.cdist(nowe, self.konce).topk(ilu, largest=False).values.sum(1) / (ilu - 1)


class NowoscDrogi:
    """To samo zadanie, tylko punkty są za wchodzenie w rzadko odwiedzane miejsca."""

    def __init__(self, zadanie):
        self._zadanie = zadanie
        self._odwiedziny = {}

    def __getattr__(self, nazwa):  # wszystko poza punktami jest bez zmian
        return getattr(self._zadanie, nazwa)

    def punkty(self, spacer):
        punkty = torch.zeros_like(spacer.postep)
        kwadraciki = (spacer.trasa[:, :-1, 0] * KWADRACIKI).long()  # ostatni jest bez szumu
        numery = (kwadraciki[..., 0] * 1000 + kwadraciki[..., 1]).numpy()
        pierwsze = [np.unique(robot, return_index=True) for robot in numery.T]
        for nr, (miejsca, chwile) in enumerate(pierwsze):  # w jednym spacerze liczy się raz
            for miejsce, chwila in zip(miejsca.tolist(), chwile.tolist()):
                punkty[chwila, nr] = (self._odwiedziny.get(miejsce, 0) + 1) ** -0.5
        for miejsca, _ in pierwsze:
            for miejsce in miejsca.tolist():
                self._odwiedziny[miejsce] = self._odwiedziny.get(miejsce, 0) + 1
        return punkty
