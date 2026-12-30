"""Robot w labiryncie: ma dojść do mety, a wie tylko, w którą stronę ona jest.

W każdym kroku sieć dostaje 7 liczb: z pięciu czujników, jak daleko jest do ściany,
i dwie z kompasu, który pokazuje kierunek do mety w linii prostej. Odpowiada dwiema:
skręt i prędkość. Punkty są za to, o ile robot zbliżył się do mety, też w linii prostej.
"""

import math
from dataclasses import dataclass

import torch

from src.zadania.labirynty import losuj_labirynt

KROKI = 150
CZUJNIKI = torch.tensor([-90.0, -45.0, 0.0, 45.0, 90.0]) * math.pi / 180
CZUJNIKI_COS, CZUJNIKI_SIN = CZUJNIKI.cos(), CZUJNIKI.sin()
ZASIEG = 3.0  # wszystkie długości są w polach labiryntu
PROMIEN = 0.15  # robota
PREDKOSC = 0.2  # największa, w polach na krok
SKRET = 0.5  # największy, w radianach na krok


class Labirynt:
    """W każdym powtórzeniu inny losowy labirynt. Nauka i egzamin są w tym samym."""

    WEJSCIA, WYJSCIA = 7, 2
    PULAPKA = False
    STARTY = 100  # w sprawdzianie, czy robot radzi sobie z trochę innym startem

    def __init__(self, ziarno=0):
        self.labirynt = losuj_labirynt(60_000 + ziarno, self.PULAPKA)
        self.start = _start(self.labirynt)
        self._ostatni = None

    def przejedz(self, siec, wagi, szum=None, generator=None):
        return przejdz(siec, wagi, self.labirynt, self.start, szum, generator)

    def ocen(self, siec, wagi):
        return self.blad(self.przejedz(siec, wagi))

    def blad(self, spacer):
        """Jak daleko od mety robot skończył. 1 to tyle co na starcie, 0 to meta."""
        return spacer.daleko.mean(dim=1)

    def punkty(self, spacer):
        """Punkty za każdy ruch, dla gradientu: o ile bliżej mety. Razem dają 1 - błąd."""
        return spacer.postep

    def az_do_mety(self, przebieg, budzet):
        """Pamięta najlepszą dotąd sieć i kończy naukę, gdy robot dojdzie do mety.

        Lepiej już być nie może, więc resztę budżetu tylko dopisuje, bez liczenia.
        """
        najmniejszy = float("inf")
        for ewaluacje, blad, wagi in przebieg:
            if blad < najmniejszy:
                najmniejszy, najlepsza = blad, wagi.clone()
            yield ewaluacje, najmniejszy, najlepsza
            if najmniejszy == 0:
                break
        for ewaluacje in range(ewaluacje + 1, budzet + 1):
            yield ewaluacje, najmniejszy, najlepsza

    def blad_walidacji(self, siec, wagi):
        return self.blad(self._spacer(siec, wagi)).item()

    def trafnosc(self, siec, wagi):
        """Jaką część prawdziwej drogi do mety robot ma za sobą. Metody tego nie widzą.

        Dwa razy to samo, bo nauka i egzamin są w tym samym labiryncie.
        """
        x, y = self._spacer(siec, wagi).trasa[-1, 0, 0].long().tolist()
        droga = self.labirynt.droga
        czesc = 1 - (droga[x, y] / droga[self.labirynt.start]).item()
        return max(czesc, 0.0), max(czesc, 0.0)

    def _spacer(self, siec, wagi):
        """Ta sama sieć pytana drugi raz nie idzie od nowa."""
        if self._ostatni is None or not torch.equal(self._ostatni[0], wagi):
            self._ostatni = wagi.clone(), self.przejedz(siec, wagi)
        return self._ostatni[1]

    def inne_starty(self, siec, wagi):
        """Jak często robot dochodzi do mety, gdy rusza z trochę innego miejsca."""
        generator = torch.Generator().manual_seed(0)
        x, y, kierunek = self.start
        w_bok, w_gore, obrot = (torch.rand(3, 1, self.STARTY, generator=generator) - 0.5) * 2
        start = x + 0.2 * w_bok, y + 0.2 * w_gore, kierunek + 0.3 * obrot
        spacer = przejdz(siec, wagi, self.labirynt, start)
        return (spacer.daleko == 0).double().mean().item()


class LabiryntPulapka(Labirynt):
    PULAPKA = True


def _start(labirynt):
    """Środek pola, przodem do mety."""
    (x, y), (mx, my) = labirynt.start, labirynt.meta
    return tuple(torch.tensor([[v]]) for v in (x + 0.5, y + 0.5, math.atan2(my - y, mx - x)))


@dataclass
class Spacer:
    """Zapis ruchów. Kolejne osie: chwila, sieć, start."""

    daleko: torch.Tensor  # (sieć, start): odległość do mety na końcu, na starcie 1
    trasa: torch.Tensor  # (chwila, sieć, start, 2): położenie; po dojściu bez zmian
    trwa: torch.Tensor  # (chwila, sieć, start): czy robot jeszcze idzie
    postep: torch.Tensor  # (chwila, sieć, start): o ile zbliżył się do mety
    obserwacje: torch.Tensor  # (chwila, sieć, start, 7)
    akcje: torch.Tensor  # (chwila, sieć, start, 2)


def przejdz(siec, wagi, labirynt, start, szum=None, generator=None):
    """Każda sieć prowadzi robota z każdego startu. Wszystkie idą naraz i się nie widzą.

    szum: jak bardzo losowo zmieniać ruchy, patrz `src/zadania/autko.py`.
    """
    ksztalt = (len(wagi), start[0].shape[1])
    x, y, kierunek = (s.expand(ksztalt) for s in start)
    miejsce = torch.stack([x, y], dim=-1)
    pole_mety = torch.tensor(labirynt.meta, dtype=torch.float32)
    przod = torch.stack([kierunek.cos(), kierunek.sin()], dim=-1)  # strzałka, w którą patrzy
    do_mety = pole_mety + 0.5 - miejsce
    prosto = na_starcie = do_mety.norm(dim=-1)
    daleko = torch.ones(ksztalt)
    trwa = torch.ones(ksztalt, dtype=torch.bool)
    zapis = []

    for _ in range(KROKI):
        # Kompas: sinus i cosinus kąta między kierunkiem robota a kierunkiem do mety.
        w_lewo = przod[..., 0] * do_mety[..., 1] - przod[..., 1] * do_mety[..., 0]
        na_wprost = (przod * do_mety).sum(-1)
        kompas = torch.stack([w_lewo, na_wprost], dim=-1) / prosto[..., None]
        widok = _do_sciany(miejsce, przod, labirynt.sciany) / ZASIEG
        obserwacja = torch.cat([widok, kompas], dim=-1)
        akcja = siec.policz(wagi, obserwacja)
        if szum is not None:
            akcja = akcja + szum * torch.randn(akcja.shape, generator=generator)
        skret, gaz = akcja.clamp(-1, 1).unbind(-1)

        kierunek = kierunek + skret * SKRET * trwa
        przod = torch.stack([kierunek.cos(), kierunek.sin()], dim=-1)
        nowe = miejsce + przod * ((gaz + 1) / 2 * PREDKOSC * trwa)[..., None]
        # Kto wszedłby w ścianę, stoi w miejscu. Może się za to dalej obracać.
        miejsce = torch.where(_wolne(nowe, labirynt.sciany)[..., None], nowe, miejsce)

        do_mety = pole_mety + 0.5 - miejsce
        prosto = do_mety.norm(dim=-1).clamp(min=1e-6)
        doszedl = (miejsce.floor() == pole_mety).all(-1)
        teraz = (prosto / na_starcie).masked_fill(doszedl, 0.0)
        zapis.append((miejsce, trwa, daleko - teraz, obserwacja, akcja))
        daleko, trwa = teraz, trwa & ~doszedl
        if not trwa.any():
            break

    return Spacer(daleko, *map(torch.stack, zip(*zapis)))


def _do_sciany(miejsce, przod, sciany):
    """Odległość do najbliższej ściany w kierunku każdego czujnika."""
    cos, sin = przod[..., :1], przod[..., 1:]
    strzalki = torch.stack(
        [cos * CZUJNIKI_COS - sin * CZUJNIKI_SIN, sin * CZUJNIKI_COS + cos * CZUJNIKI_SIN], dim=-1
    )[..., None]
    miejsce = miejsce[..., None, :, None]
    # Po jakiej drodze promień mija linię ściany i czy trafia wtedy w samą ścianę.
    daleko = (sciany[..., 0] - miejsce) / strzalki
    tam = miejsce.flip(-2) + daleko * strzalki.flip(-2)
    trafia = (daleko > 0) & (tam >= sciany[..., 1]) & (tam <= sciany[..., 2])
    return torch.where(trafia, daleko, ZASIEG).amin((-2, -1)).clamp(max=ZASIEG)


def _wolne(miejsce, sciany):
    """Czy robot mieści się w tym miejscu, czyli czy żadna ściana nie jest za blisko."""
    miejsce = miejsce[..., None]
    wzdluz = miejsce.flip(-2)
    obok = (sciany[..., 1] - wzdluz).clamp(min=0) + (wzdluz - sciany[..., 2]).clamp(min=0)
    odleglosc = (miejsce - sciany[..., 0]) ** 2 + obok**2
    return (odleglosc >= PROMIEN**2).all(-1).all(-1)
