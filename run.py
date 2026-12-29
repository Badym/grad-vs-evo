"""Uruchamia porównanie, np.: uv run python run.py e1_xor"""

import argparse
from pathlib import Path

import yaml

from src.eksperyment import ma_walidacje, opis_uruchomienia, podsumuj, uruchom
from src.statystyka import porownaj_metody
from src.wykresy import (
    mapa_podzialu,
    wykres_bledu,
    wykres_pomylek,
    wykres_trafnosci,
    wykres_walidacji,
)
from src.zadania import ZADANIA

GLOWNY = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description="Uruchamia jedno porównanie.")
    parser.add_argument("porownanie", help="nazwa folderu w porownania/, np. e1_xor")
    nazwa = parser.parse_args().porownanie

    folder = GLOWNY / "porownania" / nazwa
    if not (folder / "config.yaml").exists():
        parser.error(f"brak pliku {folder / 'config.yaml'}")
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))

    print(f"Porównanie: {config['tytul']}")
    wyniki, wagi_do_mapy, wagi_koncowe = uruchom(config)
    tabela = podsumuj(wyniki, config.get("prog", 1.0))

    surowe = GLOWNY / "results" / nazwa
    surowe.mkdir(parents=True, exist_ok=True)
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    (surowe / "opis.json").write_text(opis_uruchomienia(config), encoding="utf-8")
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
    if wagi_do_mapy:
        mapa_podzialu(wagi_do_mapy, config, folder / "mapa.png")

    print(tabela.to_string(index=False))
    print(f"Wykresy: {folder}")


if __name__ == "__main__":
    main()
