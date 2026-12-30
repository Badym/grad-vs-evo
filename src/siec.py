"""Wspólna sieć neuronowa.

Wszystkie wagi sieci to jeden długi wektor liczb. Dzięki temu gradient i ewolucja
pracują na dokładnie tej samej sieci, a całą populację można policzyć naraz.
"""

import torch


class Siec:
    """Sieć w pełni połączona, np. Siec([2, 4, 1]).

    Neurony ukryte działają na jeden z dwóch sposobów:
    - "tanh": płynnie, od -1 do 1 (jak ściemniacz światła),
    - "skok": tylko -1 albo 1 (jak włącznik światła).
    """

    def __init__(self, warstwy, aktywacja="tanh"):
        if aktywacja not in ("tanh", "skok"):
            raise ValueError(f"nieznana aktywacja: {aktywacja}")
        self.warstwy = list(warstwy)
        self.aktywacja = aktywacja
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

    def policz(self, wagi, x, zastepczy=False):
        """Przepuszcza dane przez wiele sieci naraz.

        wagi: (liczba sieci, liczba_wag)
        x: (liczba przykładów, liczba wejść), wspólne dla wszystkich sieci,
           albo (liczba sieci, liczba przykładów, liczba wejść), każda sieć ma swoje
        wynik: (liczba sieci, liczba przykładów, liczba wyjść)
        zastepczy: czy przy liczeniu gradientu udawać, że włącznik to tanh
                   (samych odpowiedzi sieci to nie zmienia)
        """
        ile = wagi.shape[0]
        sygnal = x if x.dim() == 3 else x.expand(ile, *x.shape)
        start = 0
        for nr, (wej, wyj) in enumerate(self.pary):
            macierz = wagi[:, start : start + wej * wyj].reshape(ile, wej, wyj)
            start += wej * wyj
            bias = wagi[:, start : start + wyj].reshape(ile, 1, wyj)
            start += wyj
            sygnal = torch.bmm(sygnal, macierz) + bias
            if nr < len(self.pary) - 1:
                sygnal = self._aktywuj(sygnal, zastepczy)
        return sygnal

    def _aktywuj(self, sygnal, zastepczy):
        if self.aktywacja == "tanh":
            return torch.tanh(sygnal)
        # Włącznik jest płaski, więc jego prawdziwy gradient to zero: PyTorch nie
        # przekaże przez niego żadnej informacji do wcześniejszych warstw.
        skok = torch.where(sygnal >= 0, 1.0, -1.0)
        if zastepczy:
            # Ta różnica to zawsze zero, ale jej gradient jest taki jak dla tanh.
            plynny = torch.tanh(sygnal)
            skok = skok + (plynny - plynny.detach())
        return skok
