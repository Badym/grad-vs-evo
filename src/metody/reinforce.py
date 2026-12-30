"""Uczenie gradientem, gdy nie ma klucza odpowiedzi: metoda REINFORCE (Williams, 1992).

Sieć jedzie, a jej ruchy są trochę losowo zmieniane. Potem ruchy, po których było więcej
punktów niż zwykle, stają się bardziej prawdopodobne, a te gorsze mniej.
"""

import torch


def ucz_reinforce(
    siec, zadanie, budzet, generator, partia=10, szum=0.5, patrz_naprzod=1.0, krok_uczenia=0.03
):
    """partia: ile razy sieć przejeżdża wszystkie tory przed każdą poprawką wag.

    patrz_naprzod: ile warte są przyszłe punkty. 1 to tyle samo co obecne,
    a 0,98 oznacza, że punkty za sekundę są warte ok. 80%.
    """
    wagi = siec.losowe_wagi(1, generator).requires_grad_()
    adam = torch.optim.Adam([wagi], lr=krok_uczenia)
    szumy = torch.full((partia + 1, 1, 1), szum)
    szumy[-1] = 0

    for ewaluacje in range(partia, budzet + 1, partia):
        stare = wagi.detach().clone()
        # 1. Jazdy próbne z losowo zmienianymi ruchami. Ostatnie autko jedzie bez zmian:
        # służy tylko do wykresu i metoda z niego nie korzysta.
        jazda = zadanie.przejedz(siec, stare.expand(partia + 1, -1), szumy, generator)
        yield ewaluacje, zadanie.blad(jazda)[-1], stare

        # 2. Ile punktów było po każdym ruchu, aż do końca jazdy.
        punkty = zadanie.punkty(jazda)[:, :partia]
        potem = torch.zeros_like(punkty)
        suma = torch.zeros_like(punkty[0])
        for chwila in reversed(range(len(punkty))):
            suma = punkty[chwila] + patrz_naprzod * suma
            potem[chwila] = suma

        # 3. O ile to więcej niż średnio u autek, które w tej samej chwili jeszcze jechały.
        trwa = jazda.trwa[:, :partia]
        zwykle = (potem * trwa).sum(dim=(1, 2)) / trwa.sum(dim=(1, 2)).clamp(min=1)
        przewaga = (potem - zwykle[:, None, None])[trwa]
        przewaga = przewaga / (przewaga.std() + 1e-8)

        # 4. Propagacja wsteczna: przybliż sieć do ruchów lepszych niż zwykle.
        ruchy_sieci = siec.policz(wagi, jazda.obserwacje[:, :partia][trwa])[0]
        szansa = -((jazda.akcje[:, :partia][trwa] - ruchy_sieci) ** 2).sum(dim=1) / (2 * szum**2)
        adam.zero_grad()
        (-(szansa * przewaga).mean()).backward()
        adam.step()
