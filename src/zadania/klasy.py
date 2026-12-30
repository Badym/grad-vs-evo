"""Wspólna część zadań z tabelką danych i kilkoma klasami do wyboru, jak Iris."""

import torch
import torch.nn.functional as F


class ZadanieKlasy:
    """Dzieli dane na trzy części: naukę (60%), walidację (20%) i test (20%).

    - na danych do nauki metody poprawiają wagi,
    - walidacja to próbny egzamin: podpowiada, kiedy przestać uczyć,
    - test to prawdziwy egzamin i nie wpływa na żadną decyzję.
    """

    SKALA = None  # np. 16 dla obrazków: wtedy cechy są tylko dzielone przez tę liczbę

    def __init__(self, x, y, ziarno):
        generator = torch.Generator().manual_seed(20_000 + ziarno)
        numery = {"nauka": [], "walidacja": [], "test": []}
        for klasa in y.unique():  # każda klasa jest dzielona osobno, po równo
            swoje = (y == klasa).nonzero()[:, 0]
            swoje = swoje[torch.randperm(len(swoje), generator=generator)]
            piata_czesc = round(len(swoje) / 5)
            numery["test"].append(swoje[:piata_czesc])
            numery["walidacja"].append(swoje[piata_czesc : 2 * piata_czesc])
            numery["nauka"].append(swoje[2 * piata_czesc :])
        self.numery = {czesc: torch.cat(n) for czesc, n in numery.items()}

        # Każda cecha ma średnią 0 i rozrzut 1. Liczone tylko z danych do nauki,
        # żeby nic nie "wyciekło" z walidacji i testu.
        self.surowe = x
        self.srednia = x[self.numery["nauka"]].mean(dim=0)
        self.rozrzut = x[self.numery["nauka"]].std(dim=0)
        if self.SKALA:
            self.srednia = torch.zeros(x.shape[1])
            self.rozrzut = torch.full((x.shape[1],), float(self.SKALA))
        x = self.standaryzuj(x)
        self.x, self.y = x[self.numery["nauka"]], y[self.numery["nauka"]]
        self.x_wal, self.y_wal = x[self.numery["walidacja"]], y[self.numery["walidacja"]]
        self.x_test, self.y_test = x[self.numery["test"]], y[self.numery["test"]]

    def standaryzuj(self, x):
        return (x - self.srednia) / self.rozrzut

    def ocen(self, siec, wagi):
        """Jedna liczba na sieć: jej błąd. Ewolucja nie potrzebuje niczego więcej."""
        return self.blad(siec.policz(wagi, self.x))

    def blad(self, wyjscia):
        """Średni błąd (entropia krzyżowa) każdej sieci na danych do nauki."""
        return _entropia(wyjscia, self.y)

    def blad_walidacji(self, siec, wagi):
        return _entropia(siec.policz(wagi, self.x_wal), self.y_wal).item()

    def odpowiedzi(self, siec, wagi, x):
        """Numer klasy, na którą sieć stawia najmocniej."""
        return siec.policz(wagi, x)[0].argmax(dim=1)

    def trafnosc(self, siec, wagi):
        """Jaka część odpowiedzi jest poprawna (0-1): na danych uczących i testowych."""
        ucz = self.odpowiedzi(siec, wagi, self.x) == self.y
        test = self.odpowiedzi(siec, wagi, self.x_test) == self.y_test
        # double, bo we float 27/30 wychodzi odrobinę mniej niż 0,9.
        return ucz.double().mean().item(), test.double().mean().item()

    def nowe_punkty(self, ile, ziarno):
        """Prawdziwych danych nie da się dolosować."""
        return None


def _entropia(wyjscia, y):
    ile_sieci, ile_przykladow, klasy = wyjscia.shape
    straty = F.cross_entropy(
        wyjscia.reshape(-1, klasy), y.repeat(ile_sieci), reduction="none"
    )
    return straty.reshape(ile_sieci, ile_przykladow).mean(dim=1)
