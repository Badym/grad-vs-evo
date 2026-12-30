"""Uczenie ewolucją: algorytm genetyczny na wagach sieci."""

import torch


def ucz_genetycznie(
    siec,
    zadanie,
    budzet,
    generator,
    populacja=50,
    elita=2,
    turniej=3,
    sila_mutacji=0.3,
):
    osobniki = siec.losowe_wagi(populacja, generator)

    for pokolenie in range(1, budzet // populacja + 1):
        # 1. Ocena: każda sieć rozwiązuje zadanie.
        bledy = zadanie.ocen(siec, osobniki)
        kolejnosc = bledy.argsort()
        najlepszy = kolejnosc[0]
        yield pokolenie * populacja, bledy[najlepszy], osobniki[najlepszy : najlepszy + 1]

        # 2. Selekcja: rodzicem zostaje najlepszy z kilku wylosowanych.
        ile_dzieci = populacja - elita
        mama = _turniej(bledy, ile_dzieci, turniej, generator)
        tata = _turniej(bledy, ile_dzieci, turniej, generator)

        # 3. Krzyżowanie i 4. mutacja: z każdej pary rodziców powstaje jedno dziecko.
        dzieci = potomstwo(osobniki[mama], osobniki[tata], sila_mutacji, generator)

        # 5. Elita: najlepsze sieci przechodzą dalej bez zmian.
        osobniki = torch.cat([osobniki[kolejnosc[:elita]], dzieci])


def potomstwo(mamy, ojcowie, sila_mutacji, generator):
    """Po jednym dziecku z każdej pary. Tej samej funkcji używa hodowla obrazów na stronie."""
    # Krzyżowanie: każda waga pochodzi losowo od jednego z rodziców.
    maska = torch.rand(mamy.shape, generator=generator) < 0.5
    dzieci = torch.where(maska, mamy, ojcowie)
    # Mutacja: mała losowa zmiana każdej wagi.
    return dzieci + torch.randn(dzieci.shape, generator=generator) * sila_mutacji


def _turniej(bledy, ile, rozmiar, generator):
    kandydaci = torch.randint(len(bledy), (ile, rozmiar), generator=generator)
    zwyciezcy = bledy[kandydaci].argmin(dim=1)
    return kandydaci[torch.arange(ile), zwyciezcy]
