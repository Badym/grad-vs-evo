"""Rysunki: rozpoznawanie bazgrołów z gry Quick, Draw! na obrazkach 28 na 28 punktów.

Dane: Quick, Draw! Dataset, Google, licencja CC BY 4.0
(https://github.com/googlecreativelab/quickdraw-dataset). Przy pierwszym użyciu
program sam pobiera z niej po 1000 rysunków każdej rzeczy, razem ok. 8 MB.
"""

import hashlib
import io
import os
import urllib.request
from functools import cache
from pathlib import Path

import numpy as np
import torch

from src.zadania.klasy import ZadanieKlasy

ADRES = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
PLIK = Path(__file__).parent.parent.parent / "data" / "quickdraw.npy"
NA_KLASE = 1000
PUNKTY = 28 * 28
# Nazwa po polsku i nazwa pliku w bazie.
RZECZY = {
    "kot": "cat", "pies": "dog", "ryba": "fish", "motyl": "butterfly", "rower": "bicycle",
    "samolot": "airplane", "auto": "car", "dom": "house", "drzewo": "tree",
    "gitara": "guitar",
}
# Skrót pobranych danych: pilnuje, żeby każdy liczył na dokładnie tych samych rysunkach.
SKROT = "cb6a13357a6ad57aac1afe36bc578578804ca98fbffc123d9a7fdecaff55949f"


class Rysunki(ZadanieKlasy):
    WEJSCIA, WYJSCIA = PUNKTY, len(RZECZY)
    KLASY = list(RZECZY)
    CECHY = [f"punkt {w + 1},{k + 1}" for w in range(28) for k in range(28)]
    OBRAZEK = (28, 28)
    RYSUJ = f"Narysuj myszką jedną z tych rzeczy: {', '.join(RZECZY)}."
    UWAGA = (
        "Sieci uczyły się na bazgrołach graczy Quick, Draw!, którzy mieli 20 sekund na rysunek. "
        "Rysuj więc prosto i szybko. Dane: Google, licencja CC BY 4.0."
    )
    SKALA = 255  # jasność punktu ma wartości 0-255, zamieniamy ją na 0-1

    def __init__(self, ziarno=0):
        x = torch.tensor(wczytaj_rysunki(), dtype=torch.float32)
        super().__init__(x, torch.arange(len(RZECZY)).repeat_interleave(NA_KLASE), ziarno)


@cache  # w jednym uruchomieniu wystarczy wczytać plik raz
def wczytaj_rysunki():
    """Zwraca tablicę (10 000 rysunków, 784 punkty), ułożoną po kolei rzeczami."""
    if not PLIK.exists():
        pobierz()
    rysunki = np.load(PLIK, allow_pickle=False)
    if hashlib.sha256(rysunki.tobytes()).hexdigest() != SKROT:
        raise ValueError(f"Plik {PLIK} jest uszkodzony. Usuń go, a pobierze się od nowa.")
    return rysunki


def pobierz():
    print("Pobieram rysunki Quick, Draw! (ok. 8 MB)...")
    rysunki = np.concatenate([_poczatek_pliku(nazwa) for nazwa in RZECZY.values()])
    PLIK.parent.mkdir(exist_ok=True)
    # Najpierw plik tymczasowy: przerwane pobieranie nie zostawi połowy danych.
    tymczasowy = PLIK.with_name(f"{PLIK.stem}.{os.getpid()}.tmp.npy")
    np.save(tymczasowy, rysunki)
    tymczasowy.replace(PLIK)


def _poczatek_pliku(nazwa):
    """Cały plik ma ok. 100 MB, więc prosimy serwer tylko o jego początek."""
    ile_bajtow = NA_KLASE * PUNKTY + 1000  # z zapasem na nagłówek
    prosba = urllib.request.Request(
        ADRES.format(nazwa), headers={"Range": f"bytes=0-{ile_bajtow - 1}"}
    )
    with urllib.request.urlopen(prosba, timeout=60) as odpowiedz:
        tresc = io.BytesIO(odpowiedz.read(ile_bajtow))
    np.lib.format.read_magic(tresc)
    ksztalt, _, typ = np.lib.format.read_array_header_1_0(tresc)
    if ksztalt[1:] != (PUNKTY,) or typ != np.uint8:
        raise ValueError(f"nieznany format pliku {nazwa}")
    rysunki = np.frombuffer(tresc.read(NA_KLASE * PUNKTY), dtype=np.uint8)
    return rysunki.reshape(NA_KLASE, PUNKTY)
