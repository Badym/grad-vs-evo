"""Wspólna sieć neuronowa.

Wszystkie wagi sieci to jeden długi wektor liczb. Dzięki temu gradient i ewolucja
pracują na dokładnie tej samej sieci, a całą populację można policzyć naraz.
"""

import torch


class Siec:
    """Sieć w pełni połączona, np. Siec([2, 4, 1]). Warstwy ukryte mają funkcję tanh."""

    def __init__(self, warstwy):
        self.warstwy = list(warstwy)
        self.pary = list(zip(self.warstwy[:-1], self.warstwy[1:]))
        self.liczba_wag = sum(wej * wyj + wyj for wej, wyj in self.pary)

    def losowe_wagi(self, ile, generator):
        """Losuje `ile` sieci. Wynik ma kształt (ile, liczba_wag)."""
        kawalki = []
        for wej, wyj in self.pary:
            # Inicjalizacja Xaviera; biasy zaczynają od zera.
            skala = (2 / (wej + wyj)) ** 0.5
            kawalki.append(torch.randn(ile, wej * wyj, generator=generator) * skala)
            kawalki.append(torch.zeros(ile, wyj))
        return torch.cat(kawalki, dim=1)

    def policz(self, wagi, x):
        """Przepuszcza dane przez wiele sieci naraz.

        wagi: (liczba sieci, liczba_wag), x: (liczba przykładów, liczba wejść)
        wynik: (liczba sieci, liczba przykładów, liczba wyjść)
        """
        ile = wagi.shape[0]
        sygnal = x.expand(ile, *x.shape)
        start = 0
        for nr, (wej, wyj) in enumerate(self.pary):
            macierz = wagi[:, start : start + wej * wyj].reshape(ile, wej, wyj)
            start += wej * wyj
            bias = wagi[:, start : start + wyj].reshape(ile, 1, wyj)
            start += wyj
            sygnal = torch.bmm(sygnal, macierz) + bias
            if nr < len(self.pary) - 1:
                sygnal = torch.tanh(sygnal)
        return sygnal
