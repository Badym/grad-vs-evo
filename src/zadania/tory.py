"""Losowe tory: zamknięta pętla o stałej długości i szerokości.

Tor to linia środkowa, a jezdnia to wszystko, co leży od niej bliżej niż połowa
szerokości. Żeby jazda liczyła się szybko, teren jest pocięty na kratki i dla każdej
z góry wiadomo, jak daleko stąd do krawędzi i w którym miejscu okrążenia się jest.
"""

import copy
import math
from functools import lru_cache

import torch

DLUGOSC = 300  # metrów; punkt linii środkowej wypada co metr
POL_SZEROKOSCI = 5.0
NAJOSTRZEJSZY = 9.0  # najmniejszy promień zakrętu, w metrach
KRATKI = 256
ZASIEG_MAPY = 80.0  # mapa ma 160 na 160 metrów, pętla o długości 300 zawsze się zmieści
KRATKA = 2 * ZASIEG_MAPY / KRATKI


class Tory:
    """Kilka torów naraz. Tory o tym samym `ziarno` są zawsze takie same."""

    def __init__(self, ile, ziarno):
        generator = torch.Generator().manual_seed(ziarno)
        # Co drugi tor biegnie w przeciwną stronę, żeby były zakręty w lewo i w prawo.
        petle = [_losowa_petla(generator) for _ in range(ile)]
        self.srodek = torch.stack([p.flip(0) if nr % 2 else p for nr, p in enumerate(petle)])
        self._policz_kratki()

    def razem_z(self, inne):
        """Jedna lista torów z dwóch."""
        razem = copy.copy(self)
        for nazwa in ("srodek", "_do_krawedzi", "_metr"):
            setattr(razem, nazwa, torch.cat([getattr(self, nazwa), getattr(inne, nazwa)]))
        return razem

    def __len__(self):
        return len(self.srodek)

    def _policz_kratki(self):
        os = (torch.arange(KRATKI) + 0.5) * KRATKA - ZASIEG_MAPY
        srodki = torch.cartesian_prod(os, os).flip(1)  # kolumny: x, y
        najblizej = [torch.cdist(srodki, tor).min(dim=1) for tor in self.srodek]
        self._do_krawedzi = POL_SZEROKOSCI - torch.cat([n.values for n in najblizej])
        self._metr = torch.cat([n.indices for n in najblizej]).short()

    def _numer_kratki(self, x, y, tor):
        kolumna = ((x + ZASIEG_MAPY) / KRATKA).long().clamp(0, KRATKI - 1)
        wiersz = ((y + ZASIEG_MAPY) / KRATKA).long().clamp(0, KRATKI - 1)
        return (tor * KRATKI + wiersz) * KRATKI + kolumna

    def mapa(self, tor):
        """Kwadratowa siatka: ile metrów z danego miejsca do krawędzi. Do rysowania."""
        return self._do_krawedzi.reshape(-1, KRATKI, KRATKI)[tor]

    def do_krawedzi(self, x, y, tor):
        """Ile metrów do najbliższej krawędzi jezdni. Poza jezdnią: liczba ujemna."""
        return self._do_krawedzi[self._numer_kratki(x, y, tor)]

    def metr(self, x, y, tor):
        """W którym miejscu okrążenia (0-299) jest ten punkt."""
        return self._metr[self._numer_kratki(x, y, tor)].float()


@lru_cache(maxsize=1)
def tory_egzaminacyjne(probne, egzamin):
    """Najpierw tory na próbny egzamin, potem na egzamin.

    Są te same dla wszystkich metod i powtórzeń, więc wystarczy policzyć je raz.
    """
    return Tory(probne, ziarno=1).razem_z(Tory(egzamin, ziarno=2))


def _losowa_petla(generator):
    """Okrąg z losowymi falami. Losuje do skutku, aż żaden zakręt nie jest za ostry."""
    kat = torch.arange(3000) * 2 * math.pi / 3000
    while True:
        promien = torch.ones(3000)
        for fala in range(2, 7):
            sila, przesuniecie = torch.rand(2, generator=generator).tolist()
            promien += 0.22 * sila * torch.sin(fala * kat + 2 * math.pi * przesuniecie)
        petla = torch.stack([promien * kat.cos(), promien * kat.sin()], dim=1)
        petla = _co_metr(petla)
        if promien.min() > 0.25 and _najmniejszy_promien(petla) > NAJOSTRZEJSZY:
            # Start w losowym miejscu, środek toru w punkcie (0, 0).
            petla = petla.roll(int(torch.randint(DLUGOSC, (1,), generator=generator)), 0)
            return petla - (petla.max(dim=0).values + petla.min(dim=0).values) / 2


def _co_metr(petla):
    """Skaluje pętlę do stałej długości i zostawia punkty dokładnie co metr."""
    odcinki = (petla.roll(-1, 0) - petla).norm(dim=1)
    droga = torch.cat([torch.zeros(1), odcinki.cumsum(0)])
    petla, droga = petla * DLUGOSC / droga[-1], droga * DLUGOSC / droga[-1]
    metry = torch.arange(DLUGOSC, dtype=torch.float32)
    nr = (torch.searchsorted(droga, metry, right=True) - 1).clamp(0, len(petla) - 1)
    czesc = ((metry - droga[nr]) / (droga[nr + 1] - droga[nr]))[:, None]
    return petla[nr] * (1 - czesc) + petla.roll(-1, 0)[nr] * czesc


def _najmniejszy_promien(petla):
    """Promień okręgu przez trzy punkty odległe o 3 metry, w najostrzejszym miejscu."""
    a, b = petla - petla.roll(3, 0), petla.roll(-3, 0) - petla
    skret = torch.atan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(dim=1)).abs()
    return (3 / skret.max()).item()
