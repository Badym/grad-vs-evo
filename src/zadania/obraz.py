"""Obraz: sieć dostaje miejsce na obrazku i ma powiedzieć, jaki jest tam kolor.

Po nauce wystarczy zapytać ją o każdy punkt po kolei, a namaluje cały obraz z pamięci.
Do nauki idzie tylko 60% punktów. Reszty sieć nie widzi, więc musi zgadnąć, co tam jest.

Zdjęcia: flower.jpg (Flickr, vultilion) i china.jpg (Flickr, danielbuechele), licencja
CC BY 2.0, z biblioteki scikit-learn. Są przycięte do kwadratu i zmniejszone.
"""

import math
from functools import cache

import torch
from PIL import Image, ImageOps
from sklearn.datasets import load_sample_image

BOK = 64  # obraz ma 64 na 64 punkty
FALE = 2


class Obraz:
    WEJSCIA, WYJSCIA = 2 + 4 * FALE, 3

    def __init__(self, ziarno=0, kolory=None):
        """kolory: (4096, 3), od 0 do 1; domyślnie obraz danego zadania."""
        self.kolory = self.obraz() if kolory is None else kolory
        generator = torch.Generator().manual_seed(40_000 + ziarno)
        numery = torch.randperm(BOK * BOK, generator=generator)
        piata_czesc = round(BOK * BOK / 5)
        self.numery = {
            "test": numery[:piata_czesc],
            "walidacja": numery[piata_czesc : 2 * piata_czesc],
            "nauka": numery[2 * piata_czesc :],
        }
        x = miejsca(BOK)
        self.x, self.y = x[self.numery["nauka"]], self.kolory[self.numery["nauka"]]
        self.x_wal, self.y_wal = x[self.numery["walidacja"]], self.kolory[self.numery["walidacja"]]
        self.x_test, self.y_test = x[self.numery["test"]], self.kolory[self.numery["test"]]

    def ocen(self, siec, wagi):
        """Jedna liczba na sieć: jej błąd. Ewolucja nie potrzebuje niczego więcej."""
        return self.blad(siec.policz(wagi, self.x))

    def blad(self, wyjscia):
        """Średni kwadrat różnicy kolorów na punktach do nauki."""
        return _roznica(wyjscia, self.y)

    def blad_walidacji(self, siec, wagi):
        return _roznica(siec.policz(wagi, self.x_wal), self.y_wal).item()

    def trafnosc(self, siec, wagi):
        """Podobieństwo (0-1): na punktach do nauki i na tych, których sieć nie widziała.

        1 to obraz idealny, a 0 to jednolita plama w średnim kolorze albo coś gorszego.
        W statystyce ta miara nazywa się R².
        """
        return self._podobienstwa(siec, wagi, self.x, self.y, self.x_test, self.y_test)

    @staticmethod
    def _podobienstwa(siec, wagi, x_ucz, y_ucz, x_test, y_test):
        sredni = y_ucz.mean(dim=0)
        wyniki = []
        for x, y in ((x_ucz, y_ucz), (x_test, y_test)):
            plama = ((y - sredni) ** 2).mean().clamp(min=1e-9)  # obraz może być jednolity
            podobne = 1 - _roznica(siec.policz(wagi, x), y) / plama
            wyniki.append(podobne.clamp(min=0).item())
        return tuple(wyniki)


class Buzka(Obraz):
    @staticmethod
    @cache
    def obraz():
        """Żółta buźka na niebieskim tle: prosty rysunek o ostrych krawędziach."""
        gestosc = 8  # każdy punkt to średnia z 8 na 8 mniejszych, więc krawędzie są gładkie
        x, y = _siatka(BOK * gestosc)
        kolory = torch.tensor([0.36, 0.65, 0.93]).repeat(len(x), 1)
        promien = (x**2 + y**2).sqrt()
        kolory[promien < 0.8] = torch.tensor([1.0, 0.82, 0.2])
        ciemny = torch.tensor([0.17, 0.12, 0.1])
        for oko in (-0.3, 0.3):
            kolory[((x - oko) / 0.1) ** 2 + ((y + 0.22) / 0.17) ** 2 < 1] = ciemny
        kolory[((promien - 0.48).abs() < 0.055) & (y > 0.12)] = ciemny
        return kolory.reshape(BOK, gestosc, BOK, gestosc, 3).mean(dim=(1, 3)).reshape(-1, 3)


class Kwiat(Obraz):
    @staticmethod
    @cache
    def obraz():
        return ze_zdjecia(Image.fromarray(load_sample_image("flower.jpg")))


class Pagoda(Obraz):
    @staticmethod
    @cache
    def obraz():
        return ze_zdjecia(Image.fromarray(load_sample_image("china.jpg")))


class Szachownica(Obraz):
    """Wzór, którego drobność można ustawić. Każda szachownica ma tyle samo obu kolorów."""

    POLA = 8

    @classmethod
    @cache
    def obraz(cls):
        x, y = _siatka(BOK)
        jasne = sum(((os + 1) / 2 * cls.POLA).floor() for os in (x, y)) % 2 == 0
        return torch.where(
            jasne[:, None], torch.tensor([0.9, 0.84, 0.7]), torch.tensor([0.1, 0.2, 0.38])
        )


class Szachownica2(Szachownica):
    POLA = 2


class Szachownica4(Szachownica):
    POLA = 4


class Szachownica16(Szachownica):
    POLA = 16


class Twarz(Buzka):
    """Ta sama buźka i ta sama nauka, ale na egzaminie liczy się tylko wnętrze twarzy.

    0% to żółta plama bez oczu i uśmiechu.
    """

    def __init__(self, ziarno=0):
        super().__init__(ziarno)
        x, y = _siatka(BOK)
        self.wnetrze = x**2 + y**2 < 0.7**2
        self.szczegoly = self.wnetrze & (self.kolory[:, 0] < 0.6)  # ciemne punkty na żółtym
        self.x_test, self.y_test = self._z_wnetrza("test")

    def trafnosc(self, siec, wagi):
        return self._podobienstwa(
            siec, wagi, *self._z_wnetrza("nauka"), self.x_test, self.y_test
        )

    def wyrazistosc(self, siec, wagi):
        """Jak mocno oczy i uśmiech odcinają się od żółtego: 1 to tyle co w oryginale, 0 wcale.

        Liczy się tylko różnica jasności, a nie to, czy reszta twarzy jest równo żółta.
        """
        ciemne = self.szczegoly[self._numery("test")]

        def kontrast(kolory):
            jasnosc = kolory.mean(dim=1)
            return jasnosc[~ciemne].mean() - jasnosc[ciemne].mean()

        namalowane = torch.sigmoid(siec.policz(wagi, self.x_test))[0]
        return (kontrast(namalowane) / kontrast(self.y_test)).item()

    def _numery(self, czesc):
        return self.numery[czesc][self.wnetrze[self.numery[czesc]]]

    def _z_wnetrza(self, czesc):
        numery = self._numery(czesc)
        return miejsca(BOK)[numery], self.kolory[numery]


class TwarzWazna(Twarz):
    """Oczy i uśmiech liczą się w ocenie 10 razy mocniej niż reszta obrazu."""

    RAZY = 10

    def __init__(self, ziarno=0):
        super().__init__(ziarno)
        self.waznosc = torch.where(self.szczegoly, float(self.RAZY), 1.0)

    def blad(self, wyjscia):
        return _roznica(wyjscia, self.y, self.waznosc[self.numery["nauka"]])

    def blad_walidacji(self, siec, wagi):
        wyjscia = siec.policz(wagi, self.x_wal)
        return _roznica(wyjscia, self.y_wal, self.waznosc[self.numery["walidacja"]]).item()


def ze_zdjecia(zdjecie):
    """Przycina zdjęcie do kwadratu, zmniejsza i zamienia na kolory od 0 do 1."""
    zdjecie = ImageOps.exif_transpose(zdjecie)  # zdjęcia z telefonu bywają zapisane bokiem
    if "transparency" in zdjecie.info or zdjecie.mode in ("RGBA", "LA", "PA"):
        zdjecie = zdjecie.convert("RGBA")  # przezroczyste miejsca będą białe
        zdjecie = Image.alpha_composite(Image.new("RGBA", zdjecie.size, "white"), zdjecie)
    zdjecie = ImageOps.fit(zdjecie.convert("RGB"), (BOK, BOK), Image.Resampling.LANCZOS)
    return torch.frombuffer(bytearray(zdjecie.tobytes()), dtype=torch.uint8).reshape(-1, 3) / 255


def miejsca(bok):
    """Co sieć wie o każdym punkcie: jego położenie, też zapisane za pomocą fal.

    Z samych dwóch liczb (poziomo, pionowo) sieć maluje tylko rozmyte plamy. Sinusy
    i cosinusy położenia pomagają jej w szczegółach (Tancik i in., 2020).
    """
    polozenie = torch.stack(_siatka(bok), dim=1)
    fale = [polozenie * math.pi * 2**numer for numer in range(FALE)]
    return torch.cat([polozenie] + [f(fala) for fala in fale for f in (torch.sin, torch.cos)], 1)


def namaluj(siec, wagi, bok=BOK):
    """Pyta sieć o każdy punkt. Wynik: (liczba sieci, bok, bok, 3), kolory od 0 do 1."""
    return torch.sigmoid(siec.policz(wagi, miejsca(bok))).reshape(-1, bok, bok, 3)


def _siatka(bok):
    os = (torch.arange(bok) + 0.5) / bok * 2 - 1
    y, x = torch.meshgrid(os, os, indexing="ij")
    return x.flatten(), y.flatten()


def _roznica(wyjscia, kolory, waznosc=None):
    roznice = (torch.sigmoid(wyjscia) - kolory) ** 2
    if waznosc is not None:
        roznice = roznice * (waznosc / waznosc.mean())[:, None]
    return roznice.mean(dim=(1, 2))
