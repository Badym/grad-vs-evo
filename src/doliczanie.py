"""Doliczanie: nowa metoda w gotowym porównaniu, bez liczenia starych od nowa.

To samo ziarno daje zawsze ten sam wynik, więc starych metod nie trzeba powtarzać.
Warunek: ani ustawienia porównania, ani kod starych metod się nie zmieniły.
"""

import json

import pandas as pd
import torch

from src.skalowalnosc import zmierz_czasy

# Te pola nie zmieniają wyników, tylko opis i wykresy.
BEZ_ZNACZENIA = ("tytul", "rodzaj", "mapa", "strojenie")
KOLEJNOSC = ["ukryte", "metoda", "wartosc"]  # w tabeli strojenia


def uruchom_brakujace(licz, config, folder, surowe):
    """Zwraca to samo co `licz(config)`, ale liczy tylko metody, których jeszcze nie ma."""
    metody = config["strojenie"]["metody"]
    gotowe, tabele, wagi = _wczytaj_gotowe(config, folder, surowe)
    brakuje = {m: siatka for m, siatka in metody.items() if m not in gotowe}
    print(f"  gotowe: {', '.join(gotowe) or 'nic'}; do policzenia: {', '.join(brakuje) or 'nic'}")
    if brakuje:
        nowe = licz(config | {"strojenie": config["strojenie"] | {"metody": brakuje}})
        tabele = [pd.concat([a, b])[list(b.columns)] for a, b in zip(tabele, nowe)]
        wagi |= nowe[-1]
    wyniki, strojenie, podsumowanie = (_uloz(tabela, list(metody)) for tabela in tabele)
    strojenie = strojenie.sort_values([k for k in KOLEJNOSC if k in strojenie])
    # Czasy zmierzone innego dnia nie nadają się do porównania, więc mierzymy wszystkie razem.
    podsumowanie["czas_s"] = zmierz_czasy(config, strojenie, podsumowanie)
    return wyniki, strojenie.reset_index(drop=True), podsumowanie, wagi


def _wczytaj_gotowe(config, folder, surowe):
    """Nazwy metod policzonych z tymi samymi ustawieniami, ich tabele i końcowe wagi."""
    stary = json.loads((surowe / "opis.json").read_text(encoding="utf-8"))["config"]
    if _istotne(stary) != _istotne(config):
        raise ValueError("ustawienia porównania się zmieniły, więc trzeba policzyć je od nowa")
    pliki = (surowe / "przebieg.csv", folder / "strojenie.csv", folder / "podsumowanie.csv")
    tabele = [pd.read_csv(plik) for plik in pliki]
    stare = stary["strojenie"]["metody"]
    gotowe = [
        metoda
        for metoda, siatka in config["strojenie"]["metody"].items()
        if stare.get(metoda) == siatka and all((t["metoda"] == metoda).any() for t in tabele)
    ]
    plik = surowe / "wagi.pt"
    wagi = torch.load(plik, weights_only=True) if plik.exists() else {}
    wagi = {klucz: w for klucz, w in wagi.items() if klucz[0] in gotowe}
    return gotowe, [t[t["metoda"].isin(gotowe)] for t in tabele], wagi


def _istotne(config):
    strojenie = {k: v for k, v in config["strojenie"].items() if k != "metody"}
    return {k: v for k, v in config.items() if k not in BEZ_ZNACZENIA}, strojenie


def _uloz(tabela, metody):
    """Kolejność jak przy liczeniu od zera: wielkości sieci, a w nich metody z config.yaml."""
    numer = tabela["metoda"].map(metody.index)
    klucze = [tabela["ukryte"], numer] if "ukryte" in tabela else [numer]
    kolejnosc = pd.concat(klucze, axis=1, keys=range(len(klucze))).reset_index(drop=True)
    kolejnosc = kolejnosc.sort_values(list(kolejnosc.columns), kind="stable").index
    return tabela.iloc[kolejnosc].reset_index(drop=True)
