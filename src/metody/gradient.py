"""Uczenie gradientem: propagacja wsteczna i dwa sposoby poprawiania wag, SGD i Adam."""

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


def ucz_sgd(siec, zadanie, budzet, generator, krok_uczenia=0.3):
    """Najprostszy sposób: krok prosto w dół, zawsze według tej samej zasady.

    Liczy błąd na wszystkich danych do nauki naraz, tak jak pozostałe metody.
    """
    wagi = siec.losowe_wagi(1, generator).requires_grad_()

    for ewaluacje in range(1, budzet + 1):
        blad = zadanie.blad(siec.policz(wagi, zadanie.x))[0]  # przejście w przód
        yield ewaluacje, blad.detach(), wagi.detach().clone()

        (gradient,) = torch.autograd.grad(blad, wagi)  # propagacja wsteczna
        with torch.no_grad():
            wagi -= krok_uczenia * gradient


def ucz_gradientem_zastepczym(siec, zadanie, budzet, generator, krok_uczenia=0.01):
    """To samo, ale dla sieci z włącznikami: gradient udaje, że włącznik to tanh."""
    yield from ucz_adamem(siec, zadanie, budzet, generator, krok_uczenia, zastepczy=True)
