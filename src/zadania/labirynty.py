"""Losowe labirynty: zawsze ta sama długość drogi do mety, z pułapką albo bez niej.

Labirynt to kwadratowa kratka. Między każdymi dwoma polami jest dokładnie jedna droga.
Pułapkę sprawdzamy tak: robot idzie zawsze na to sąsiednie pole, z którego jest bliżej
do mety (w linii prostej, przez ściany). Bez pułapki dojdzie w ten sposób do mety.
Z pułapką utknie i żeby dojść, musi się najpierw od mety oddalić.
"""

import random
from dataclasses import dataclass

import torch

BOK = 8  # ile pól ma bok labiryntu
DROGA = 12  # ile kroków po polach jest od startu do mety
# W labiryncie z pułapką:
COFNIECIE = 1.5  # o co najmniej tyle pól trzeba się po drodze oddalić od mety
W_PROSTEJ = 4.0  # co najmniej tyle pól jest ze startu do mety w linii prostej
ZAKLADKA = 0.001


@dataclass
class Labirynt:
    start: tuple
    meta: tuple
    droga: torch.Tensor  # (x, y): ile kroków jest z tego pola do mety
    sciany: torch.Tensor  # (0: pionowe, 1: poziome; numer; trzy liczby)
    # Trzy liczby to dla pionowej: x, y od, y do, a dla poziomej: y, x od, x do.


def losuj_labirynt(ziarno, pulapka):
    los = random.Random(ziarno)
    while True:
        droga = _losowa_droga(los, zawsze_blizej=not pulapka)
        if droga is None or (pulapka and not _ma_pulapke(droga)):
            continue
        przejscia = _dobuduj_reszte(droga, los)
        konce = _idz_blizej(droga[0], droga[-1], przejscia)
        # Pułapka ma być po drodze, a nie na samym starcie.
        if konce.isdisjoint(droga[:2]) if pulapka else konce == {droga[-1]}:
            return Labirynt(
                droga[0], droga[-1], _kroki_do(droga[-1], przejscia), _sciany(przejscia)
            )


def _sasiedzi(pole):
    x, y = pole
    for obok in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
        if 0 <= obok[0] < BOK and 0 <= obok[1] < BOK:
            yield obok


def odleglosc(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _losowa_droga(los, zawsze_blizej):
    """Losowy spacer, który nie wchodzi drugi raz na to samo pole.

    zawsze_blizej: czy każdy krok ma oddalać od startu (wtedy każdy zbliża do mety).
    """
    droga = [(los.randrange(BOK), los.randrange(BOK))]
    strona = los.choice((-1, 1)), los.choice((-1, 1))
    while len(droga) <= DROGA:
        x, y = droga[-1]
        wolne = [p for p in _sasiedzi((x, y)) if p not in droga]
        if zawsze_blizej:
            wolne = [p for p in wolne if p in ((x + strona[0], y), (x, y + strona[1]))]
        if not wolne:
            return None
        droga.append(los.choice(wolne))
    return droga


def _ma_pulapke(droga):
    if odleglosc(droga[0], droga[-1]) < W_PROSTEJ:
        return False
    najblizej, cofniecie = float("inf"), 0.0
    for pole in droga:
        daleko = odleglosc(pole, droga[-1])
        najblizej = min(najblizej, daleko)
        cofniecie = max(cofniecie, daleko - najblizej)
    return cofniecie >= COFNIECIE


def _dobuduj_reszte(droga, los):
    """Dokłada ślepe odnogi, aż każde pole będzie dostępne. Wynik: {pole: sąsiednie pola}."""
    przejscia = {pole: set() for pole in droga}
    for a, b in zip(droga, droga[1:]):
        przejscia[a].add(b)
        przejscia[b].add(a)
    while len(przejscia) < BOK * BOK:
        skad = los.choice(sorted(przejscia))
        nowe = [p for p in _sasiedzi(skad) if p not in przejscia]
        if nowe:
            dokad = los.choice(nowe)
            przejscia[skad].add(dokad)
            przejscia[dokad] = {skad}
    return przejscia


def _idz_blizej(pole, meta, przejscia):
    """Gdzie może skończyć robot, który zawsze idzie tam, skąd jest najbliżej do mety.

    Dwa pola mogą być tak samo blisko, więc takich miejsc bywa kilka.
    """
    najblizej = min(odleglosc(p, meta) for p in przejscia[pole])
    if najblizej >= odleglosc(pole, meta):
        return {pole}
    dalej = [p for p in przejscia[pole] if odleglosc(p, meta) == najblizej]
    return set().union(*(_idz_blizej(p, meta, przejscia) for p in dalej))


def _kroki_do(meta, przejscia):
    kroki, kolejka = {meta: 0}, [meta]
    for pole in kolejka:  # lista rośnie w trakcie: przeszukiwanie wszerz
        for obok in przejscia[pole] - kroki.keys():
            kroki[obok] = kroki[pole] + 1
            kolejka.append(obok)
    return torch.tensor([[kroki[x, y] for y in range(BOK)] for x in range(BOK)])


def _sciany(przejscia):
    pionowe = [(x, y, y + 1) for x in (0, BOK) for y in range(BOK)]
    poziome = [(y, x, x + 1) for y in (0, BOK) for x in range(BOK)]
    for x, y in przejscia:
        if x + 1 < BOK and (x + 1, y) not in przejscia[x, y]:
            pionowe.append((x + 1, y, y + 1))
        if y + 1 < BOK and (x, y + 1) not in przejscia[x, y]:
            poziome.append((y + 1, x, x + 1))
    pionowe, poziome = _polacz(pionowe), _polacz(poziome)
    # Powtórzona ściana niczego nie zmienia, a obie listy muszą być tak samo długie.
    ile = max(len(pionowe), len(poziome))
    sciany = torch.tensor(
        [lista + lista[-1:] * (ile - len(lista)) for lista in (pionowe, poziome)],
        dtype=torch.float32,
    )
    # Ściany w rogach zachodzą na siebie, żeby promień czujnika nie przeszedł między nimi.
    return sciany + torch.tensor([0, -ZAKLADKA, ZAKLADKA])


def _polacz(sciany):
    """Skleja ściany leżące jedna za drugą, bo mniej ścian to szybsze liczenie."""
    polaczone = []
    for gdzie, od, do in sorted(sciany):
        if polaczone and polaczone[-1][0] == gdzie and polaczone[-1][2] == od:
            polaczone[-1][2] = do
        else:
            polaczone.append([gdzie, od, do])
    return polaczone
