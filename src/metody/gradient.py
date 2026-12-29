"""Uczenie gradientem: propagacja wsteczna i optymalizator Adam."""

import torch


def ucz_adamem(siec, zadanie, budzet, generator, krok_uczenia=0.01, zastepczy=False):
    wagi = siec.losowe_wagi(1, generator).requires_grad_()
    adam = torch.optim.Adam([wagi], lr=krok_uczenia)

    for ewaluacje in range(1, budzet + 1):
        wyjscia = siec.policz(wagi, zadanie.x, zastepczy)  # przejście w przód
        blad = zadanie.blad(wyjscia)[0]
        yield ewaluacje, blad.detach(), wagi.detach().clone()

        adam.zero_grad()
        blad.backward()  # propagacja wsteczna: w którą stronę zmienić każdą wagę
        adam.step()  # poprawienie wszystkich wag naraz


def ucz_gradientem_zastepczym(siec, zadanie, budzet, generator, krok_uczenia=0.01):
    """To samo, ale dla sieci z włącznikami: gradient udaje, że włącznik to tanh."""
    yield from ucz_adamem(siec, zadanie, budzet, generator, krok_uczenia, zastepczy=True)
