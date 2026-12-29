"""Uruchamia porównanie, np.: uv run python run.py e1_xor"""

import argparse
from pathlib import Path

import yaml

from src.eksperyment import opis_uruchomienia, podsumuj, uruchom
from src.wykresy import wykres_bledu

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
    wyniki = uruchom(config)
    tabela = podsumuj(wyniki)

    surowe = GLOWNY / "results" / nazwa
    surowe.mkdir(parents=True, exist_ok=True)
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    (surowe / "opis.json").write_text(opis_uruchomienia(config), encoding="utf-8")
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    wykres_bledu(wyniki, tabela, config["tytul"], folder / "wykres.png")

    print(tabela.to_string(index=False))
    print(f"Wykres: {folder / 'wykres.png'}")


if __name__ == "__main__":
    main()
