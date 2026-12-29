"""Uruchamia porównanie, np.: uv run python run.py e1_xor"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.eksperyment import ma_walidacje, opis_uruchomienia, podsumuj, uruchom
from src.skalowalnosc import uruchom_skalowalnosc, uruchom_strojone
from src.statystyka import porownaj_metody
from src.wykresy import (
    mapa_podzialu,
    wykres_bledu,
    wykres_czasu,
    wykres_krzywych,
    wykres_obrazkow,
    wykres_pomylek,
    wykres_skalowalnosci,
    wykres_trafnosci,
    wykres_walidacji,
)
from src.zadania import ZADANIA
from src.zapis import zapisz_z_porownania

GLOWNY = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description="Uruchamia jedno porównanie.")
    parser.add_argument("porownanie", help="nazwa folderu w porownania/, np. e1_xor")
    nazwa = parser.parse_args().porownanie

    folder = GLOWNY / "porownania" / nazwa
    if not (folder / "config.yaml").exists():
        parser.error(f"brak pliku {folder / 'config.yaml'}")
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))

    surowe = GLOWNY / "results" / nazwa
    surowe.mkdir(parents=True, exist_ok=True)
    (surowe / "opis.json").write_text(opis_uruchomienia(config), encoding="utf-8")

    print(f"Porównanie: {config['tytul']}")
    if config.get("rodzaj") == "skalowalnosc":
        skalowalnosc(config, folder, surowe)
    elif config.get("rodzaj") == "strojone":
        strojone_porownanie(config, folder, surowe)
    else:
        zwykle_porownanie(config, folder, surowe)
    print(f"Wykresy: {folder}")


def skalowalnosc(config, folder, surowe):
    wyniki, strojenie, tabela = uruchom_skalowalnosc(config)
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    strojenie.to_csv(folder / "strojenie.csv", index=False)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)

    tytul = config["tytul"]
    wykres_skalowalnosci(wyniki, tabela, tytul, folder / "skalowalnosc.png")
    wykres_krzywych(wyniki, tabela, tytul, folder / "krzywe.png")
    wykres_czasu(tabela, tytul, folder / "czas.png")

    zadanie = ZADANIA[config["zadanie"]]()
    testy = []
    for ukryte, dane in wyniki.groupby("ukryte"):
        test = porownaj_metody(dane, len(zadanie.x), len(zadanie.x_test))
        test.insert(0, "ukryte", ukryte)
        testy.append(test)
    pd.concat(testy).to_csv(folder / "statystyka.csv", index=False)
    print(strojenie[strojenie["wybrane"]].to_string(index=False))
    print(tabela.to_string(index=False))
    print(pd.concat(testy).to_string(index=False))


def strojone_porownanie(config, folder, surowe):
    wyniki, strojenie, tabela, metody, wagi_koncowe = uruchom_strojone(config)
    strojenie.to_csv(folder / "strojenie.csv", index=False)
    print(strojenie[strojenie["wybrane"]].to_string(index=False))
    config = config | {"metody": metody}
    zapisz_wyniki(config, folder, surowe, wyniki, tabela, wagi_koncowe)
    zapisz_z_porownania(config, wyniki, wagi_koncowe)


def zwykle_porownanie(config, folder, surowe):
    wyniki, wagi_do_mapy, wagi_koncowe = uruchom(config)
    tabela = podsumuj(wyniki, config.get("prog", 1.0))
    zapisz_wyniki(config, folder, surowe, wyniki, tabela, wagi_koncowe)
    if wagi_do_mapy:
        mapa_podzialu(wagi_do_mapy, config, folder / "mapa.png")


def zapisz_wyniki(config, folder, surowe, wyniki, tabela, wagi_koncowe):
    torch.save(wagi_koncowe, surowe / "wagi.pt")
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    wykres_bledu(wyniki, tabela, config["tytul"], folder / "blad.png")
    if not wyniki["trafnosc"].equals(wyniki["trafnosc_ucz"]):  # są osobne dane testowe
        wykres_trafnosci(wyniki, config["tytul"], folder / "trafnosc.png")
    if ma_walidacje(wyniki):
        wykres_walidacji(wyniki, config["tytul"], folder / "walidacja.png")
        wykres_pomylek(wagi_koncowe, config, folder / "pomylki.png")
        zadanie = ZADANIA[config["zadanie"]]()
        testy = porownaj_metody(wyniki, len(zadanie.x), len(zadanie.x_test))
        testy.to_csv(folder / "statystyka.csv", index=False)
        print(testy.to_string(index=False))
        if hasattr(zadanie, "OBRAZEK"):
            wykres_obrazkow(wagi_koncowe, config, folder / "przyklady.png")

    print(tabela.to_string(index=False))


if __name__ == "__main__":
    main()
