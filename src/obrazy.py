"""Porównanie E8: sieć maluje obraz z pamięci. Tu jest też nauka z podglądem dla strony."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.na_zywo import ucz_na_zywo
from src.siec import Siec
from src.skalowalnosc import uruchom_strojone
from src.statystyka import porownaj_metody
from src.zadania import ZADANIA
from src.zadania.obraz import Obraz
from src.zapis import zapisz_bezpiecznie

GLOWNY = Path(__file__).parent.parent
FOLDER = GLOWNY / "checkpoints" / "obraz"
POROWNANIE = GLOWNY / "porownania" / "e8_obraz"
SZCZEGOLY = GLOWNY / "porownania" / "e8_szczegoly"
METODY_OBRAZU = ("adam", "ga", "es")
WLASNE = "wlasne"  # zdjęcie wgrane na stronie
# Po ilu ewaluacjach zapamiętać obraz. Na początku częściej, bo wtedy zmienia się najwięcej.
MOMENTY = [
    50, 100, 150, 200, 300, 400, 500, 650, 800, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500,
    4000, 5000, 6000, 7000, 8000, 9000, 10000, 12000, 14000, 16000, 18000, 20000,
]


def uruchom_obrazy(config):
    """Zwraca przebiegi, strojenie, podsumowanie, testy i końcowe wagi."""
    zebrane, wagi = ([], [], [], []), {}
    for obraz in config["obrazy"]:
        print(f" obraz: {obraz}")
        zadanie = ZADANIA[f"obraz_{obraz}"]()
        wyniki, strojenie, tabela, koncowe = uruchom_strojone(
            config | {"zadanie": f"obraz_{obraz}"}
        )
        testy = porownaj_metody(wyniki, len(zadanie.x), len(zadanie.x_test))
        for lista, nowa in zip(zebrane, (wyniki, strojenie, tabela, testy)):
            nowa.insert(0, "obraz", obraz)
            lista.append(nowa)
        wagi |= {(obraz, *klucz): w for klucz, w in koncowe.items()}
    return *(pd.concat(lista, ignore_index=True) for lista in zebrane), wagi


def porownaj_twarze(wyniki, wagi, config):
    """Czy ta sama metoda lepiej maluje oczy i uśmiech, gdy więcej za nie dostaje?

    Zwraca tabelę średnich i testy, dla każdej metody i każdej z dwóch miar.
    """
    siec, twarze = Siec(config["siec"]), [o for o in config["obrazy"] if o.startswith("twarz")]
    zadanie = ZADANIA["obraz_twarz"]()
    wybrane = wyniki.loc[wyniki.groupby(["obraz", "metoda", "ziarno"])["blad_wal"].idxmin()]
    wybrane = wybrane[wybrane["obraz"].isin(twarze)].rename(columns={"trafnosc": "podobienstwo"})
    wybrane["wyrazistosc"] = [
        ZADANIA["obraz_twarz"](p.ziarno).wyrazistosc(siec, wagi[p.obraz, p.metoda, p.ziarno])
        for p in wybrane.itertuples()
    ]
    miary = ["wyrazistosc", "podobienstwo"]
    srednie = wybrane.groupby(["metoda", "obraz"], as_index=False)[miary].mean()
    testy = []
    for metoda in config["strojenie"]["metody"]:
        for miara in miary:
            dane = wybrane[wybrane["metoda"] == metoda]
            # Porównujemy dwie oceny tej samej metody, a nie dwie metody.
            dane = dane.assign(metoda=dane["obraz"], trafnosc=dane[miara])
            test = porownaj_metody(dane, len(zadanie.x), len(zadanie.x_test))
            test = test.rename(columns={"metoda_a": "ocena_a", "metoda_b": "ocena_b"})
            test.insert(0, "metoda", metoda)
            test.insert(1, "miara", miara)
            testy.append(test)
    return srednie, pd.concat(testy, ignore_index=True)


# --- Nauka z podglądem ---


def nauka(obraz, budzet, ziarno, kolory=None):
    """Opis jednej nauki, z ustawieniami dobranymi w porównaniach e8_obraz i e8_szczegoly.

    Dla własnego zdjęcia nic nie było strojone, więc dostaje ustawienia od kwiatu.
    """
    config = yaml.safe_load((POROWNANIE / "config.yaml").read_text(encoding="utf-8"))
    folder = SZCZEGOLY if obraz.startswith("szachownica") else POROWNANIE
    strojenie = pd.read_csv(folder / "strojenie.csv")
    wzor = "kwiat" if obraz == WLASNE else obraz
    wybrane = strojenie[strojenie["wybrane"] & (strojenie["obraz"] == wzor)]
    ustawienia = {
        linia.metoda: {linia.ustawienie: float(linia.wartosc)} for linia in wybrane.itertuples()
    }
    return {
        "obraz": obraz, "kolory": kolory, "warstwy": config["siec"], "budzet": budzet,
        "ziarno": ziarno, "ustawienia": {m: ustawienia[m] for m in METODY_OBRAZU},
    }


def zadanie_nauki(nauka):
    if nauka["obraz"] == WLASNE:
        return Obraz(nauka["ziarno"], nauka["kolory"])
    return ZADANIA[f"obraz_{nauka['obraz']}"](nauka["ziarno"])


def ucz_z_podgladem(nauka):
    """Uczy wszystkie metody naraz i co pewien czas zwraca (yield) ich wspólną klatkę."""
    momenty = [m for m in MOMENTY if m <= nauka["budzet"]]
    przebieg = ucz_na_zywo(
        Siec(nauka["warstwy"]), zadanie_nauki(nauka), METODY_OBRAZU, nauka["budzet"],
        nauka["ziarno"], nauka["ustawienia"], momenty,
    )
    for ewaluacje, stan in przebieg:
        yield {"ewaluacje": ewaluacje, "stan": stan}


def plik(nauka):
    """Te same ustawienia i ten sam obraz to zawsze ten sam plik."""
    opis = json.dumps({k: v for k, v in nauka.items() if k != "kolory"}, sort_keys=True)
    skrot = hashlib.sha256(opis.encode())
    skrot.update(zadanie_nauki(nauka).kolory.numpy().tobytes())
    return FOLDER / f"{nauka['obraz']}_ziarno{nauka['ziarno']}_{skrot.hexdigest()[:10]}.pt"


def zapisz(nauka, klatki):
    zapisz_bezpiecznie(plik(nauka), {"klatki": klatki, "kolory": nauka["kolory"]})


def wczytaj(nauka):
    """Klatki zapisanej nauki albo None, gdy trzeba ją dopiero przeprowadzić."""
    tresc = _otworz(plik(nauka))
    return tresc and tresc["klatki"]


def ostatnie_wlasne():
    """Kolory zdjęcia, które było uczone ostatnio, albo None."""
    pliki = sorted(FOLDER.glob(f"{WLASNE}_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return next((tresc["kolory"] for tresc in map(_otworz, pliki) if tresc), None)


def _otworz(sciezka):
    try:
        return torch.load(sciezka, weights_only=True)  # tylko liczby, żadnego kodu
    except Exception:  # nie ma pliku albo jest uszkodzony: strona ma działać dalej
        return None


def przygotuj_strone(config):
    """Uczy pierwsze powtórzenie porównania z podglądem, żeby było od razu na stronie."""
    wybrane = config.get("na_strone", config["obrazy"])
    nauki = [nauka(obraz, config["budzet"], 0) for obraz in wybrane]
    with ProcessPoolExecutor(3) as pula:
        return dict(zip(wybrane, pula.map(ucz_i_zapisz, nauki)))


def ucz_i_zapisz(nauka):
    torch.set_num_threads(1)
    zapisz(nauka, list(ucz_z_podgladem(nauka)))
    return plik(nauka)
