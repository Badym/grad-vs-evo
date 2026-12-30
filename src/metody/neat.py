"""NEAT: ewolucja, która zmienia nie tylko wagi, ale też budowę sieci.

Napisane od zera według pracy: Stanley, Miikkulainen, „Evolving Neural Networks through
Augmenting Topologies” (2002). Liczby poniżej też są z tej pracy. Trzy główne pomysły:
1. start od najmniejszej sieci, a neurony i połączenia dochodzą po drodze,
2. to samo połączenie ma u wszystkich ten sam znacznik, więc sieci o różnej budowie
   da się krzyżować (tutaj znacznikiem jest para „skąd, dokąd”),
3. gatunki: nowa budowa konkuruje najpierw z podobnymi do siebie, a nie ze wszystkimi.

Uproszczenia: sieci nie krzyżują się między gatunkami (w pracy: raz na tysiąc dzieci).
"""

import math
import random
from dataclasses import dataclass, field

import torch

from src.siec import Siec

MUTACJA_WAG = 0.8        # jaka część dzieci ma zmieniane wagi
NOWA_WAGA = 0.1          # jaka część tych wag jest losowana od nowa
NOWY_NEURON = 0.03
NOWE_POLACZENIE = 0.05
BEZ_KRZYZOWANIA = 0.25   # jaka część dzieci ma jednego rodzica
ZOSTAJE_WYLACZONE = 0.75
PROG_GATUNKU = 3.0       # sieci dalsze od siebie niż tyle to różne gatunki
WAZNOSC_WAG = 0.4        # jak bardzo różnica wag liczy się w tej odległości
CIERPLIWOSC = 15         # po tylu pokoleniach bez poprawy gatunek ginie
RODZICE = 0.2            # jaka część gatunku może mieć dzieci


@dataclass
class Gatunek:
    wzor: dict           # przedstawiciel, z którym porównujemy nowe sieci
    numery: list = field(default_factory=list)
    rekord: float = -1.0
    bez_poprawy: int = 0


def ucz_neatem(siec, zadanie, budzet, generator, populacja=50, sila_mutacji=0.3):
    """`siec` to SiecNeat, bo każdy osobnik ma inną budowę."""
    los = random.Random(torch.randint(2**31, (1,), generator=generator).item())
    genomy = _najmniejsze_sieci(siec, populacja, generator)
    gatunki, podzialy = [], {}

    for pokolenie in range(1, budzet // populacja + 1):
        # 1. Ocena: każda sieć rozwiązuje zadanie.
        bledy = zadanie.ocen(siec, siec.koduj(genomy))
        najlepszy = bledy.argmin().item()
        yield pokolenie * populacja, bledy[najlepszy], siec.koduj([genomy[najlepszy]])

        # Ocena od 0 do 1: jak bardzo sieć ufa poprawnym odpowiedziom.
        oceny = torch.exp(-bledy).tolist()

        # 2. Podział na gatunki, czyli grupy sieci o podobnej budowie i wagach.
        gatunki = _podziel_na_gatunki(genomy, oceny, gatunki, los)
        dopuszczone = [
            g for g in gatunki if g.bez_poprawy < CIERPLIWOSC or najlepszy in g.numery
        ]

        # 3. Miejsca w następnym pokoleniu: gatunek dostaje ich tyle, ile wynosi jego
        #    średnia ocena. Dzięki temu duży gatunek nie wypiera małych.
        srednie = [sum(oceny[n] for n in g.numery) / len(g.numery) for g in dopuszczone]
        nowe = [genomy[najlepszy]]  # najlepsza sieć zawsze przechodzi dalej
        for gatunek, miejsca in zip(dopuszczone, _rozdziel(srednie, populacja - 1)):
            kolejka = sorted(gatunek.numery, key=lambda n: -oceny[n])
            if len(kolejka) > 5 and miejsca and kolejka[0] != najlepszy:
                nowe.append(genomy[kolejka[0]])  # mistrz większego gatunku też
                miejsca -= 1
            rodzice = kolejka[: math.ceil(len(kolejka) * RODZICE)]
            for _ in range(miejsca):
                # 4. Krzyżowanie i mutacja, w obrębie gatunku.
                mama, tata = sorted(los.choices(rodzice, k=2), key=lambda n: -oceny[n])
                dziecko = dict(genomy[mama])
                if los.random() >= BEZ_KRZYZOWANIA:
                    dziecko = skrzyzuj(genomy[mama], genomy[tata], los)
                nowe.append(_zmutuj(dziecko, siec, sila_mutacji, podzialy, los))
        genomy = nowe


def _najmniejsze_sieci(siec, ile, generator):
    """Wejścia połączone wprost z wyjściami. Wagi losowane tak jak we wspólnej sieci."""
    wzor = Siec([siec.wejscia, siec.wyjscia]).losowe_wagi(ile, generator)
    klucze = [
        (skad, dokad) for skad in range(siec.stala + 1) for dokad in siec.numery_wyjsc
    ]
    return [{k: (waga, True) for k, waga in zip(klucze, wagi)} for wagi in wzor.tolist()]


def skrzyzuj(lepszy, gorszy, los):
    """Dziecko ma budowę lepszego rodzica, a wspólne połączenia losowo od obojga."""
    dziecko = {}
    for klucz, gen in lepszy.items():
        waga, wlaczone = gen
        if klucz in gorszy:
            waga = los.choice((gen, gorszy[klucz]))[0]
            if not (wlaczone and gorszy[klucz][1]):
                wlaczone = los.random() >= ZOSTAJE_WYLACZONE
        dziecko[klucz] = (waga, wlaczone)
    return dziecko


def _zmutuj(genom, siec, sila, podzialy, los):
    if los.random() < MUTACJA_WAG:
        genom = {
            klucz: (los.gauss(0, 1) if los.random() < NOWA_WAGA
                    else waga + los.gauss(0, sila), wlaczone)
            for klucz, (waga, wlaczone) in genom.items()
        }
    if los.random() < NOWY_NEURON:
        dodaj_neuron(genom, siec, podzialy, los)
    if los.random() < NOWE_POLACZENIE:
        dodaj_polaczenie(genom, siec, los)
    return genom


def dodaj_neuron(genom, siec, podzialy, los):
    """Neuron staje w środku istniejącego połączenia, które zostaje wyłączone."""
    wlaczone = [klucz for klucz, gen in genom.items() if gen[1]]
    if not wlaczone:
        return
    skad, dokad = los.choice(wlaczone)
    zajete = {numer for klucz in genom for numer in klucz}
    # Podział tego samego połączenia daje u wszystkich neuron o tym samym numerze.
    numery = podzialy.setdefault((skad, dokad), [])
    numer = next((n for n in numery if n not in zajete), None)
    if numer is None:
        numer = siec.numery_wyjsc.stop + sum(map(len, podzialy.values()))
        numery.append(numer)
    waga, _ = genom[skad, dokad]
    genom[skad, dokad] = (waga, False)
    genom[skad, numer] = (1.0, True)
    genom[numer, dokad] = (waga, True)


def dodaj_polaczenie(genom, siec, los):
    ukryte = sorted({n for klucz in genom for n in klucz if n >= siec.numery_wyjsc.stop})
    for _ in range(20):  # po kilku nieudanych losowaniach rezygnujemy
        skad = los.choice([*range(siec.stala + 1), *ukryte])
        dokad = los.choice([*siec.numery_wyjsc, *ukryte])
        if (skad, dokad) not in genom and not _jest_droga(genom, dokad, skad):
            genom[skad, dokad] = (los.gauss(0, 1), True)
            return


def _jest_droga(genom, start, cel):
    """Czy ze `start` da się dojść do `cel`? Wtedy nowe połączenie zrobiłoby pętlę."""
    do_sprawdzenia, widziane = [start], set()
    while do_sprawdzenia:
        numer = do_sprawdzenia.pop()
        if numer == cel:
            return True
        if numer not in widziane:
            widziane.add(numer)
            do_sprawdzenia += [dokad for skad, dokad in genom if skad == numer]
    return False


def odleglosc(a, b):
    """Jak różne są dwie sieci: inne połączenia i średnia różnica wspólnych wag."""
    wspolne = a.keys() & b.keys()
    inne = len(a) + len(b) - 2 * len(wspolne)
    wieksza = max(len(a), len(b))
    if wieksza < 20:  # w małych sieciach każde inne połączenie liczy się w całości
        wieksza = 1
    wagi = sum(abs(a[k][0] - b[k][0]) for k in wspolne) / max(len(wspolne), 1)
    return inne / wieksza + WAZNOSC_WAG * wagi


def _podziel_na_gatunki(genomy, oceny, gatunki, los):
    for gatunek in gatunki:
        gatunek.numery = []
    for numer, genom in enumerate(genomy):
        for gatunek in gatunki:
            if odleglosc(genom, gatunek.wzor) < PROG_GATUNKU:
                gatunek.numery.append(numer)
                break
        else:
            gatunki.append(Gatunek(genom, [numer]))
    gatunki = [g for g in gatunki if g.numery]
    for gatunek in gatunki:
        rekord = max(oceny[n] for n in gatunek.numery)
        gatunek.bez_poprawy = 0 if rekord > gatunek.rekord else gatunek.bez_poprawy + 1
        gatunek.rekord = max(rekord, gatunek.rekord)
        gatunek.wzor = genomy[los.choice(gatunek.numery)]
    return gatunki


def _rozdziel(udzialy, miejsca):
    """Dzieli miejsca proporcjonalnie do udziałów, bez gubienia reszty z zaokrągleń."""
    suma = sum(udzialy)
    dokladnie = [miejsca * u / suma for u in udzialy]
    calkowite = [int(d) for d in dokladnie]
    najwieksze_reszty = sorted(
        range(len(udzialy)), key=lambda i: calkowite[i] - dokladnie[i]
    )
    for i in najwieksze_reszty[: miejsca - sum(calkowite)]:
        calkowite[i] += 1
    return calkowite
