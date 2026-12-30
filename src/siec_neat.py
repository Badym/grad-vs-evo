"""Sieć o dowolnym kształcie, budowana przez NEAT.

Zwykła `Siec` ma warstwy ustalone z góry. Tutaj każda sieć w populacji może mieć inne
neurony i inne połączenia. Żeby mimo to policzyć całą populację naraz, każdą sieć
zapisujemy jako tabelę „skąd -> dokąd”, a brak połączenia to zero.

Numery neuronów: najpierw wejścia, potem stała 1 (bias), wyjścia, a na końcu ukryte.
"""

import torch


class SiecNeat:
    """Liczy to samo co `Siec`: ukryte neurony mają tanh, wyjścia są bez zmian."""

    liczba_wag = None  # każda sieć ma swoją, patrz `ile_wag`

    def __init__(self, warstwy):
        """Z listy warstw, np. [4, 8, 3], bierze tylko liczbę wejść i wyjść."""
        self.wejscia, self.wyjscia = warstwy[0], warstwy[-1]
        self.stala = self.wejscia  # numer neuronu, który zawsze daje 1
        self.numery_wyjsc = range(self.stala + 1, self.stala + 1 + self.wyjscia)

    def koduj(self, genomy):
        """Zamienia genomy na wspólny zapis. Wynik: (liczba sieci, długość zapisu).

        Genom to słownik {(skąd, dokąd): (waga, czy włączone)}.
        """
        uklady = [self._uklad(genom) for genom in genomy]
        zrodla, ukryte = self.stala + 1, max(map(len, uklady))
        tabele = torch.zeros(len(genomy), zrodla + ukryte, ukryte + self.wyjscia)
        for tabela, genom, uklad in zip(tabele, genomy, uklady):
            wiersz = {numer: numer for numer in range(zrodla)}
            wiersz |= {numer: zrodla + nr for nr, numer in enumerate(uklad)}
            kolumna = {numer: nr for nr, numer in enumerate(uklad)}
            kolumna |= {numer: ukryte + nr for nr, numer in enumerate(self.numery_wyjsc)}
            miejsca, wagi = [], []
            for (skad, dokad), (waga, wlaczone) in genom.items():
                if wlaczone and skad in wiersz and dokad in kolumna:
                    miejsca.append((wiersz[skad], kolumna[dokad]))
                    wagi.append(waga)
            if miejsca:
                tabela[tuple(torch.tensor(miejsca).T)] = torch.tensor(wagi)
        return tabele.flatten(1)

    def _uklad(self, genom):
        """Ukryte neurony, które na coś wpływają, w kolejności liczenia."""
        doplyw = {}
        for (skad, dokad), (_, wlaczone) in genom.items():
            if wlaczone:
                doplyw.setdefault(dokad, []).append(skad)
        kolejnosc, zywy = [], {}

        def odwiedz(numer):
            if numer <= self.stala:
                return True
            if numer not in zywy:
                # Lista, a nie samo any(...): trzeba odwiedzić wszystkie źródła.
                zywy[numer] = any([odwiedz(skad) for skad in doplyw.get(numer, [])])
                if zywy[numer]:
                    kolejnosc.append(numer)
            return zywy[numer]

        for wyjscie in self.numery_wyjsc:
            odwiedz(wyjscie)
        return [numer for numer in kolejnosc if numer not in self.numery_wyjsc]

    def ile_ukrytych(self, wagi):
        """Miejsca na ukryte neurony wynikają z długości zapisu."""
        ukryte = 0
        while (self.stala + 1 + ukryte) * (ukryte + self.wyjscia) < wagi.shape[1]:
            ukryte += 1
        return ukryte

    def ile_wag(self, wagi):
        """Ile połączeń (razem z biasami) naprawdę ma każda sieć."""
        return (wagi != 0).sum(dim=1)

    def tabela(self, wagi):
        """Połączenia jako (liczba sieci, skąd, dokąd). Ukryte są ostatnie w „skąd”
        i pierwsze w „dokąd”."""
        ukryte = self.ile_ukrytych(wagi)
        return wagi.reshape(len(wagi), self.stala + 1 + ukryte, ukryte + self.wyjscia)

    def policz(self, wagi, x):
        """Jak `Siec.policz`: wynik ma kształt (sieci, przykłady, wyjścia)."""
        tabela, zrodla = self.tabela(wagi), self.stala + 1
        ukryte = tabela.shape[1] - zrodla
        sygnal = torch.zeros(len(wagi), len(x), zrodla + ukryte)
        sygnal[:, :, : self.wejscia] = x
        sygnal[:, :, self.stala] = 1
        for nr in range(ukryte):  # neuron korzysta tylko z tych policzonych przed nim
            gotowe = zrodla + nr
            suma = torch.bmm(sygnal[:, :, :gotowe], tabela[:, :gotowe, nr : nr + 1])
            sygnal[:, :, gotowe] = torch.tanh(suma[:, :, 0])
        return torch.bmm(sygnal, tabela[:, :, ukryte:])
