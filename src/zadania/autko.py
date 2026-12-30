"""Autko na torze: sieć prowadzi, a nikt jej nie mówi, który ruch był dobry.

Co 0,1 s sieć dostaje 6 liczb: z pięciu czujników, jak daleko jest do krawędzi w danym
kierunku, i swoją prędkość. Odpowiada dwiema: skręt i gaz. Jazda kończy się na mecie,
po wypadnięciu z toru albo po 25 sekundach. Wynik to przejechana część okrążenia.
"""

import math
from dataclasses import dataclass

import torch

from src.zadania.tory import DLUGOSC, POL_SZEROKOSCI, Tory, tory_egzaminacyjne

PUNKTY = {
    "droga": "za każdy kawałek drogi",
    "koniec": "za drogę, ale na końcu jazdy",
    "meta": "tylko za dojechanie do mety",
}
KROK_CZASU = 0.1  # sekundy
KROKI = 250
CZUJNIKI = torch.tensor([-90.0, -40.0, 0.0, 40.0, 90.0]) * math.pi / 180
ZASIEG = 40.0  # metrów
PREDKOSC_MIN, PREDKOSC_MAX = 5.0, 25.0  # metrów na sekundę
PRZYSPIESZENIE = 10.0  # tak samo szybko przyspiesza i hamuje
SKRET = 1.3  # najszybszy obrót, w radianach na sekundę


class Autko:
    """Nauka na 4 torach, próbny egzamin na 20 innych, egzamin na 100 jeszcze innych.

    Są trzy sposoby dawania punktów:
    - "droga": za każdy przejechany kawałek, od razu,
    - "koniec": też za przejechaną drogę, ale dopiero po zakończeniu jazdy,
    - "meta": tylko za dojechanie do mety.
    Ewolucja patrzy na sumę punktów, więc dwa pierwsze to dla niej to samo.
    """

    WEJSCIA, WYJSCIA = 6, 2
    PUNKTY = "droga"
    NAUKA, PROBNE, EGZAMIN = 4, 20, 100

    def __init__(self, ziarno=0):
        self.tory = Tory(self.NAUKA, 30_000 + ziarno)
        self.wszystkie = self.tory.razem_z(tory_egzaminacyjne(self.PROBNE, self.EGZAMIN))
        self._sprawdzone = None

    def przejedz(self, siec, wagi, szum=None, generator=None):
        return przejedz(siec, wagi, self.tory, szum, generator)

    def ocen(self, siec, wagi):
        """Jedna liczba na sieć: jej błąd. Ewolucja nie potrzebuje niczego więcej."""
        return self.blad(self.przejedz(siec, wagi))

    def blad(self, jazda):
        """1 minus średni wynik na wszystkich torach."""
        return 1 - self._wynik(jazda).mean(dim=1)

    def _wynik(self, jazda):
        return (jazda.wynik >= 1).float() if self.PUNKTY == "meta" else jazda.wynik

    def punkty(self, jazda):
        """Punkty za każdy ruch, dla gradientu. Razem dają wynik jazdy."""
        if self.PUNKTY == "droga":
            return jazda.postep
        punkty = torch.zeros_like(jazda.postep)
        punkty[-1] = self._wynik(jazda)
        return punkty

    def blad_walidacji(self, siec, wagi):
        """Próbny egzamin jest oceniany tak samo jak nauka."""
        probny = self._sprawdz(siec, wagi)[self.NAUKA : -self.EGZAMIN]
        if self.PUNKTY == "meta":
            probny = (probny >= 1).double()
        return 1 - probny.mean().item()

    def trafnosc(self, siec, wagi):
        """Średnia przejechana część okrążenia: na torach do nauki i na egzaminie.

        Egzamin jest zawsze taki sam, bez względu na sposób dawania punktów.
        """
        wynik = self._sprawdz(siec, wagi)
        return wynik[: self.NAUKA].mean().item(), wynik[-self.EGZAMIN :].mean().item()

    def do_mety(self, siec, wagi):
        """Na jakiej części torów z egzaminu autko dojechało do mety."""
        return (self._sprawdz(siec, wagi)[-self.EGZAMIN :] >= 1).double().mean().item()

    def _sprawdz(self, siec, wagi):
        """Wynik na każdym torze. Ta sama sieć pytana drugi raz nie jedzie od nowa."""
        if self._sprawdzone is None or not torch.equal(self._sprawdzone[0], wagi):
            wynik = przejedz(siec, wagi, self.wszystkie).wynik[0].double()
            self._sprawdzone = wagi.clone(), wynik
        return self._sprawdzone[1]


class AutkoKoniec(Autko):
    PUNKTY = "koniec"


class AutkoMeta(Autko):
    PUNKTY = "meta"


@dataclass
class Jazda:
    """Zapis jazd. Kolejne osie: chwila, sieć, tor."""

    wynik: torch.Tensor  # (sieć, tor): przejechana część okrążenia, od 0 do 1
    trasa: torch.Tensor  # (chwila, sieć, tor, 2): położenie; po końcu jazdy bez zmian
    trwa: torch.Tensor  # (chwila, sieć, tor): czy autko jeszcze jedzie
    postep: torch.Tensor  # (chwila, sieć, tor): ile okrążenia przybyło w tym ruchu
    obserwacje: torch.Tensor  # (chwila, sieć, tor, 6): co sieć widziała
    akcje: torch.Tensor  # (chwila, sieć, tor, 2): co zrobiła


def przejedz(siec, wagi, tory, szum=None, generator=None):
    """Każda sieć jedzie po każdym torze. Wszystkie autka jadą naraz.

    szum: jak bardzo losowo zmieniać ruchy (potrzebuje tego tylko gradient);
          jedna liczba albo tensor z osobną dla każdej sieci.
    """
    ksztalt = (len(wagi), len(tory))
    tor = torch.arange(len(tory)).expand(ksztalt)
    x, y = (tory.srodek[:, 0, os].expand(ksztalt) for os in (0, 1))
    do_przodu = tory.srodek[:, 2] - tory.srodek[:, 0]
    kierunek = torch.atan2(do_przodu[:, 1], do_przodu[:, 0]).expand(ksztalt)
    predkosc = torch.full(ksztalt, PREDKOSC_MIN)
    metr, przejechane = tory.metr(x, y, tor), torch.zeros(ksztalt)
    trwa = torch.ones(ksztalt, dtype=torch.bool)
    zapis = []

    for _ in range(KROKI):
        widok = _rozejrzyj_sie(x, y, kierunek, tory, tor) / ZASIEG
        obserwacja = torch.cat([widok, predkosc[..., None] / PREDKOSC_MAX], dim=-1)
        akcja = siec.policz(wagi, obserwacja)
        if szum is not None:
            akcja = akcja + szum * torch.randn(akcja.shape, generator=generator)
        skret, gaz = akcja.clamp(-1, 1).unbind(-1)

        # Kto skończył jazdę, stoi w miejscu.
        predkosc = (predkosc + gaz * PRZYSPIESZENIE * KROK_CZASU).clamp(
            PREDKOSC_MIN, PREDKOSC_MAX
        )
        kierunek = kierunek + skret * SKRET * KROK_CZASU
        droga = predkosc * KROK_CZASU * trwa
        x, y = x + droga * kierunek.cos(), y + droga * kierunek.sin()

        nowy_metr = tory.metr(x, y, tor)
        # Różnica najkrótszą stroną pętli: z metra 299 na 0 to jeden metr do przodu.
        przybylo = (nowy_metr - metr + DLUGOSC / 2) % DLUGOSC - DLUGOSC / 2
        metr, przejechane = nowy_metr, przejechane + przybylo
        zapis.append((torch.stack([x, y], -1), trwa, przybylo / DLUGOSC, obserwacja, akcja))
        trwa = trwa & (tory.do_krawedzi(x, y, tor) > 0) & (przejechane < DLUGOSC)
        if not trwa.any():
            break

    trasa, trwaly, postep, obserwacje, akcje = map(torch.stack, zip(*zapis))
    wynik = (przejechane / DLUGOSC).clamp(0, 1)
    return Jazda(wynik, trasa, trwaly, postep, obserwacje, akcje)


def _rozejrzyj_sie(x, y, kierunek, tory, tor):
    """Odległość do krawędzi w kierunku każdego czujnika."""
    katy = kierunek[..., None] + CZUJNIKI
    dx, dy, tor = katy.cos(), katy.sin(), tor[..., None].expand(katy.shape)
    daleko = torch.zeros(katy.shape)
    for _ in range(9):
        # Do najbliższej krawędzi na pewno nic nie zasłania, więc można od razu
        # przeskoczyć o tę odległość i sprawdzić ponownie.
        wolne = tory.do_krawedzi(x[..., None] + daleko * dx, y[..., None] + daleko * dy, tor)
        daleko = (daleko + wolne.clamp(min=0)).clamp(max=ZASIEG)
    return daleko
