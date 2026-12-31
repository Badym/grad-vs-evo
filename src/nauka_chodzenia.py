"""Porównanie E10: kto nauczy dwunożnego robota chodzić?

Nauka trwa wiele godzin, więc każda co minutę zapisuje się na dysku. Po przerwaniu ta sama
komenda liczy dalej od ostatniego zapisu. Jedna nauka zajmuje jeden rdzeń procesora.
"""

import hashlib
import json
import math
import multiprocessing
import signal
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime

import pandas as pd
import torch

from src.komputer import bez_zasypiania, ustap_innym
from src.metody.genetyczny import nastepne_pokolenie
from src.metody.ppo import PPO
from src.metody.strategia import przesun_srodek
from src.siec import Siec
from src.zadania.chodzenie import EGZAMIN, PROBNY_EGZAMIN, Chodzenie, egzamin
from src.zapis import zapisz_bezpiecznie

ZAPIS_CO = 60  # sekund
_przerwij = None  # wspólny sygnał „kończymy”, ustawiany w każdym procesie


# --- Metody, które potrafią zapisać swój stan ---


class Genetyczny:
    """Ten sam algorytm genetyczny co w pozostałych porównaniach."""

    def __init__(self, siec, generator, populacja=50, **ustawienia):
        self.siec, self.generator, self.ustawienia = siec, generator, ustawienia
        self.osobniki = siec.losowe_wagi(populacja, generator)

    def krok(self, zadanie):
        bledy = zadanie.ocen(self.siec, self.osobniki)
        najlepszy = self.osobniki[bledy.argmin()][None].clone()
        self.osobniki = nastepne_pokolenie(
            self.osobniki, bledy, self.generator, **self.ustawienia
        )
        return najlepszy

    def pierwsza(self):
        return self.osobniki[:1].clone()

    def stan(self):
        return {"osobniki": self.osobniki}

    def wczytaj(self, stan):
        self.osobniki = stan["osobniki"]


class Strategia:
    """Ta sama strategia ewolucyjna co w pozostałych porównaniach."""

    def __init__(self, siec, generator, populacja=50, szum=0.05, krok_uczenia=0.03):
        self.siec, self.generator, self.populacja, self.szum = siec, generator, populacja, szum
        self.srodek = siec.losowe_wagi(1, generator)
        self.adam = torch.optim.Adam([self.srodek], lr=krok_uczenia)

    def krok(self, zadanie):
        przesun_srodek(
            self.siec, zadanie, self.srodek, self.adam, self.generator, self.populacja, self.szum
        )
        return self.srodek.clone()

    def pierwsza(self):
        return self.srodek.clone()

    def stan(self):
        return {"srodek": self.srodek, "adam": self.adam.state_dict()}

    def wczytaj(self, stan):
        self.srodek.copy_(stan["srodek"])
        self.adam.load_state_dict(stan["adam"])


METODY_CHODZENIA = {"ppo": PPO, "es": Strategia, "ga": Genetyczny}


# --- Jedna nauka ---


def plik_nauki(folder, nauka):
    """Te same ustawienia to zawsze ten sam plik, a inne ustawienia to inny plik."""
    skrot = hashlib.sha256(json.dumps(nauka, sort_keys=True).encode()).hexdigest()[:10]
    return folder / f"{nauka['etap']}_{nauka['metoda']}_ziarno{nauka['ziarno']}_{skrot}.pt"


def wczytaj_nauke(folder, nauka):
    """Ostatni zapis nauki albo None, gdy trzeba zacząć od początku."""
    try:
        return torch.load(plik_nauki(folder, nauka), weights_only=True)
    except Exception:  # nie ma pliku albo jest uszkodzony
        return None


def ucz(nauka, folder, przerwij=lambda: False):
    """Uczy do końca budżetu. Zwraca zapis nauki; `gotowe` mówi, czy doszła do końca."""
    zapis = wczytaj_nauke(folder, nauka)
    if zapis and zapis["gotowe"]:
        return zapis
    siec = Siec(nauka["warstwy"])
    generator = torch.Generator().manual_seed(nauka["ziarno"])
    metoda = METODY_CHODZENIA[nauka["metoda"]](siec, generator, **nauka["ustawienia"])
    zadanie = Chodzenie(nauka["ziarno"], nauka["bez_postojow"])
    if zapis:
        metoda.wczytaj(zapis["metoda"])
        generator.set_state(zapis["los"])
        zadanie.kroki, zadanie.numer = zapis["kroki"], zapis["numer"]
    else:
        zapis = {
            "historia": [], "wagi": [], "czas_s": 0.0, "gotowe": False,
            "start": metoda.pierwsza(),
        }

    def zapisz():
        zapis.update(
            metoda=metoda.stan(), los=generator.get_state(), kroki=zadanie.kroki,
            numer=zadanie.numer,
        )
        zapisz_bezpiecznie(plik_nauki(folder, nauka), zapis)

    ostatni_zapis = time.monotonic()
    while zadanie.kroki < nauka["budzet"]:
        start = time.perf_counter()
        wagi = metoda.krok(zadanie)
        zapis["czas_s"] += time.perf_counter() - start  # bez egzaminów i zapisywania
        if not torch.isfinite(wagi).all():
            raise FloatingPointError(f"wagi uciekły do nieskończoności: {nauka}")
        if zadanie.kroki // nauka["egzamin_co"] > len(zapis["historia"]):
            _probny_egzamin(siec, wagi, zapis, zadanie.kroki)
        if przerwij():
            zapisz()
            return zapis
        if time.monotonic() - ostatni_zapis > ZAPIS_CO:
            zapisz()
            ostatni_zapis = time.monotonic()

    najlepszy = max(range(len(zapis["wagi"])), key=lambda nr: zapis["historia"][nr]["punkty"])
    wynik = egzamin(siec, zapis["wagi"][najlepszy], nauka["trasy_egzaminu"] or EGZAMIN)
    zapis["egzamin"] = {pole: wartosci for pole, wartosci in wynik._asdict().items()}
    zapis |= {"najlepszy": najlepszy, "gotowe": True}
    zapisz()
    return zapis


def _probny_egzamin(siec, wagi, zapis, kroki):
    wynik = egzamin(siec, wagi, PROBNY_EGZAMIN)
    srednie = {pole: wartosci.mean().item() for pole, wartosci in wynik._asdict().items()}
    zapis["historia"].append(
        srednie | {"kroki_nauki": kroki, "czas_s": zapis["czas_s"]}
    )
    zapis["wagi"].append(wagi.clone())


# --- Całe porównanie ---


def opis_nauki(config, etap, metoda, ziarno, ustawienia):
    strojenie = etap == "strojenie"
    return {
        "etap": etap, "metoda": metoda, "ziarno": ziarno, "ustawienia": ustawienia,
        "warstwy": config["siec"], "bez_postojow": config["bez_postojow"],
        "budzet": config["strojenie"]["budzet"] if strojenie else config["budzet"],
        "egzamin_co": config["strojenie" if strojenie else "zawody"]["egzamin_co"],
        # W strojeniu liczy się tylko próbny egzamin, więc prawdziwego nie ma.
        "trasy_egzaminu": [0] if strojenie else None,
    }


def nauki_strojenia(config):
    """[(metoda, ustawienie, wartość, ziarno, opis nauki)]"""
    if "ustawienia" in config:  # podane z góry, więc nie ma czego stroić
        return []
    stale, lista = config["strojenie"].get("stale", {}), []
    for ziarno in config["strojenie"]["ziarna"]:
        for metoda, siatka in config["strojenie"]["metody"].items():
            ((nazwa, wartosci),) = siatka.items()
            for wartosc in wartosci:
                ustawienia = stale.get(metoda, {}) | {nazwa: wartosc}
                opis = opis_nauki(config, "strojenie", metoda, ziarno, ustawienia)
                lista.append((metoda, nazwa, wartosc, ziarno, opis))
    return lista


def wybierz_ustawienia(config, zapisy):
    """Dla każdej metody wygrywa wartość z najlepszym średnim próbnym egzaminem."""
    if "ustawienia" in config:
        return None, config["ustawienia"]
    linie = [
        {
            "metoda": metoda, "ustawienie": nazwa, "wartosc": wartosc,
            "punkty": max(e["punkty"] for e in zapis["historia"]),
            "droga": max(e["droga"] for e in zapis["historia"]),
        }
        for (metoda, nazwa, wartosc, _, _), zapis in zip(nauki_strojenia(config), zapisy)
    ]
    tabela = pd.DataFrame(linie).groupby(
        ["metoda", "ustawienie", "wartosc"], sort=False, as_index=False
    ).mean()
    tabela["wybrane"] = tabela["punkty"] == tabela.groupby("metoda")["punkty"].transform("max")
    stale = config["strojenie"].get("stale", {})
    wybrane = {
        w.metoda: stale.get(w.metoda, {}) | {w.ustawienie: w.wartosc}
        for w in tabela[tabela["wybrane"]].itertuples()
    }
    return tabela, wybrane


def nauki_zawodow(config, wybrane):
    """Najpierw po jednym powtórzeniu każdej metody, żeby po przerwaniu było co porównać."""
    return [
        opis_nauki(config, "zawody", metoda, ziarno, wybrane[metoda])
        for ziarno in range(config["powtorzenia"]) for metoda in wybrane
    ]


class Przerwane(Exception):
    """Ktoś nacisnął Ctrl+C. Wszystko jest zapisane."""


def policz(config, folder):
    """Strojenie, a potem zawody. Zwraca tabelę strojenia i [(opis nauki, zapis)].

    Gdy config ma pole `ustawienia`, strojenia nie ma, a zamiast jego tabeli jest None.
    """
    folder.mkdir(parents=True, exist_ok=True)
    strojenie = [opis for *_, opis in nauki_strojenia(config)]
    metody = config.get("ustawienia") or config["strojenie"]["metody"]
    ile_zawodow = config["powtorzenia"] * len(metody)
    razem = sum(n["budzet"] for n in strojenie) + ile_zawodow * config["budzet"]
    przerwij = multiprocessing.Event()
    with bez_zasypiania(), ProcessPoolExecutor(
        config["rdzenie"], initializer=_przygotuj_proces, initargs=(przerwij,)
    ) as pula:
        postep = Postep(folder, razem)
        try:
            zapisy = _policz_wszystkie(pula, strojenie, folder, postep)
            tabela, wybrane = wybierz_ustawienia(config, zapisy)
            postep.napisz(f"wybrane ustawienia: {wybrane}")
            zawody = nauki_zawodow(config, wybrane)
            zapisy = _policz_wszystkie(pula, zawody, folder, postep)
        except KeyboardInterrupt:
            print("Kończę i zapisuję, to potrwa do pół minuty...", flush=True)
            przerwij.set()
            pula.shutdown(wait=True, cancel_futures=True)
            raise Przerwane from None
    return tabela, list(zip(zawody, zapisy))


def _przygotuj_proces(przerwij):
    global _przerwij
    _przerwij = przerwij
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C obsługuje tylko główny program
    torch.set_num_threads(1)
    ustap_innym()


def _ucz_w_procesie(nauka, folder):
    # Wynik zostaje na dysku. Przesyłanie całego zapisu między procesami jest zbędne.
    ucz(nauka, folder, _przerwij.is_set)


def _policz_wszystkie(pula, nauki, folder, postep):
    czekaja = {pula.submit(_ucz_w_procesie, nauka, folder): nauka for nauka in nauki}
    bledy = []
    while czekaja:
        # Krótko, bo Windows zauważa Ctrl+C dopiero między kolejnymi czekaniami.
        gotowe, _ = wait(czekaja, timeout=3, return_when=FIRST_COMPLETED)
        for zadanie in gotowe:
            nauka = czekaja.pop(zadanie)
            nazwa = f"{nauka['etap']} {nauka['metoda']} {nauka['ustawienia']} {nauka['ziarno']}"
            if zadanie.exception():  # jedna zepsuta nauka nie zatrzymuje pozostałych
                bledy.append(f"{nazwa}: {zadanie.exception()!r}")
                postep.napisz(f"BŁĄD {bledy[-1]}")
            else:
                postep.napisz(f"gotowe: {nazwa}")
        postep.pokaz()
    if bledy:
        raise RuntimeError("Nie wszystkie nauki się udały:\n" + "\n".join(bledy))
    return [wczytaj_nauke(folder, nauka) for nauka in nauki]


class Postep:
    """Co kilka minut pisze, ile już policzono i ile zostało, na ekranie i do pliku."""

    CO_ILE = 300

    def __init__(self, folder, razem):
        self.folder, self.razem = folder, razem
        self.start, self.na_starcie = time.monotonic(), self._policzone()
        self.ostatnio = -math.inf

    def _policzone(self):
        kroki = 0
        for plik in self.folder.glob("*.pt"):
            try:
                kroki += torch.load(plik, weights_only=True, mmap=False)["kroki"]
            except Exception:  # plik właśnie się zapisuje
                continue
        return kroki

    def pokaz(self):
        if time.monotonic() - self.ostatnio < self.CO_ILE:
            return
        self.ostatnio = time.monotonic()
        kroki, minelo = self._policzone(), time.monotonic() - self.start
        szybkosc = (kroki - self.na_starcie) / max(minelo, 1)
        opis = f"policzone {min(kroki / self.razem, 1):.0%}"
        if szybkosc > 0 and minelo > 120:
            zostalo = max(self.razem - kroki, 0) / szybkosc / 3600
            opis += f", {szybkosc:.0f} kroków na sekundę, zostało ok. {zostalo:.1f} h"
        self.napisz(opis)

    def napisz(self, tekst):
        linia = f"{datetime.now():%H:%M}  {tekst}"
        print(linia, flush=True)
        with open(self.folder / "postep.txt", "a", encoding="utf-8") as plik:
            plik.write(linia + "\n")


# --- Wyniki ---


def tabela_przebiegu(nauki):
    """Każdy próbny egzamin każdej nauki."""
    linie = []
    for nauka, zapis in nauki:
        for nr, wynik in enumerate(zapis["historia"], start=1):
            linie.append({
                "metoda": nauka["metoda"], "ziarno": nauka["ziarno"],
                "ewaluacje": nr * nauka["egzamin_co"], "blad_wal": -wynik["punkty"],
                "trafnosc": wynik["droga"], **wynik,
            })
    return pd.DataFrame(linie)


def tabela_egzaminow(nauki):
    """Jedna linia na naukę: jak najlepsza sieć poradziła sobie na nowych trasach."""
    return pd.DataFrame([
        {
            "metoda": nauka["metoda"], "ziarno": nauka["ziarno"],
            "trafnosc": zapis["egzamin"]["droga"].mean().item(),
            "do_konca": zapis["egzamin"]["doszedl"].mean().item(),
            "punkty": zapis["egzamin"]["punkty"].mean().item(),
            "kroki_wybrane": (zapis["najlepszy"] + 1) * nauka["egzamin_co"],
            "blad_wal": 0.0, "czas_s": zapis["czas_s"],
        }
        for nauka, zapis in nauki
    ])


def podsumuj(przebieg, egzaminy, prog):
    """Jedna linia na metodę. `prog`: na jakiej części tras robot musi dojść do końca."""
    prog -= 1e-6  # 45 tras z 50 to w pamięci 0,8999999, a ma się liczyć jako 90%
    linie = []
    for metoda, dane in egzaminy.groupby("metoda", sort=False):
        swoje = przebieg[przebieg["metoda"] == metoda]
        momenty = swoje[swoje["doszedl"] >= prog].groupby("ziarno")["ewaluacje"].min()
        momenty = momenty.reindex(dane["ziarno"]).fillna(math.inf)
        linie.append({
            "metoda": metoda,
            "rozwiazane": f"{(dane['do_konca'] >= prog).sum()}/{len(dane)}",
            "ewaluacje_do_rozwiazania": (
                momenty.median() if momenty.median() < math.inf else math.nan
            ),
            "trafnosc": dane["trafnosc"].median(), "trafnosc_min": dane["trafnosc"].min(),
            "trafnosc_srednia": dane["trafnosc"].mean(), "do_konca": dane["do_konca"].mean(),
            "srednie_punkty": dane["punkty"].mean(), "czas_s": dane["czas_s"].median(),
        })
    return pd.DataFrame(linie)
