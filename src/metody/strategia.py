"""Uczenie ewolucją: strategia ewolucyjna (jak w pracy Salimans i in., 2017).

Zamiast wielu różnych sieci jest jedna, środkowa. W każdym pokoleniu powstają jej
lekko zmienione kopie, a środek przesuwa się w stronę tych, którym poszło najlepiej.
"""

import torch


def ucz_strategia(
    siec, zadanie, budzet, generator, populacja=50, szum=0.05, krok_uczenia=0.1
):
    srodek = siec.losowe_wagi(1, generator)
    # Adam wygładza tu tylko kolejne przesunięcia. Nie dostaje żadnego gradientu sieci.
    adam = torch.optim.Adam([srodek], lr=krok_uczenia)

    for pokolenie in range(1, budzet // populacja + 1):
        przesun_srodek(siec, zadanie, srodek, adam, generator, populacja, szum)

        # Błąd środka służy tylko do wykresu, metoda z niego nie korzysta.
        blad = zadanie.ocen(siec, srodek)[0]
        yield pokolenie * populacja, blad, srodek.clone()


def przesun_srodek(siec, zadanie, srodek, adam, generator, populacja, szum):
    """Jedno pokolenie. Tej samej funkcji używa nocna nauka robota."""
    # 1. Kopie powstają parami: jedna zmieniona w losową stronę, druga w przeciwną.
    zmiany = torch.randn(populacja // 2, siec.liczba_wag, generator=generator)
    zmiany = torch.cat([zmiany, -zmiany])

    # 2. Ocena: każda kopia rozwiązuje zadanie.
    bledy = zadanie.ocen(siec, srodek + szum * zmiany)

    # 3. Liczy się tylko miejsce w rankingu: od -0,5 (najlepsza) do 0,5 (najgorsza).
    miejsca = bledy.argsort().argsort() / (len(bledy) - 1) - 0.5

    # 4. Średnia zmian ważona miejscami pokazuje, gdzie błąd rośnie. Idziemy odwrotnie.
    srodek.grad = (miejsca @ zmiany)[None] / (len(bledy) * szum)
    adam.step()
