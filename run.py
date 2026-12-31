"""Uruchamia porównanie, np.: uv run python run.py e1_xor"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.doliczanie import uruchom_brakujace
from src.eksperyment import opis_uruchomienia, uruchom
from src.jazda import uruchom_jazde
from src.nauka_chodzenia import (
    Przerwane,
    podsumuj,
    policz,
    tabela_egzaminow,
    tabela_przebiegu,
)
from src.obrazy import porownaj_twarze, uruchom_obrazy
from src.obrazy import przygotuj_strone as przygotuj_obrazy
from src.podglad_jazdy import przygotuj_strone
from src.podglad_labiryntu import przygotuj_strone as przygotuj_labirynty
from src.podglad_robota import ksztalty, nagraj, teren
from src.podglad_robota import przygotuj_strone as przygotuj_roboty
from src.porownanie_neat import uruchom_neat, wczytaj_ustawienia
from src.rdzenie import uruchom_rdzenie
from src.skalowalnosc import uruchom_skalowalnosc, uruchom_strojone, wybrane_ustawienia
from src.statystyka import porownaj_metody, porownaj_osobne_nauki
from src.ucieczka import LABIRYNTY, uruchom_labirynty
from src.wykresy import (
    OBRAZY,
    mapa_podzialu,
    wykres_bledu,
    wykres_chodu,
    wykres_czasu,
    wykres_dochodzenia,
    wykres_dojsc,
    wykres_jazdy,
    wykres_krzywych,
    wykres_krzywych_grup,
    wykres_krzywych_jazdy,
    wykres_labiryntow,
    wykres_malowania,
    wykres_miejsc,
    wykres_nauki_robota,
    wykres_obrazkow,
    wykres_obrazow,
    wykres_pomylek,
    wykres_powtorzen,
    wykres_przyspieszenia,
    wykres_rozmiarow,
    wykres_sieci,
    wykres_skalowalnosci,
    wykres_trafnosci,
    wykres_trafnosci_zadan,
    wykres_tras,
    wykres_walidacji,
)
from src.zadania import NAZWY_ZADAN, ZADANIA
from src.zadania.chodzenie import EGZAMIN
from src.zapis import zapisz_z_porownania
from src.zbiorcze import uruchom_zbiorcze

GLOWNY = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description="Uruchamia jedno porównanie.")
    parser.add_argument("porownanie", help="nazwa folderu w porownania/, np. e1_xor")
    parser.add_argument(
        "--dolicz", action="store_true",
        help="policz tylko metody, których jeszcze nie ma (E1-E5), i narysuj wykresy",
    )
    argumenty = parser.parse_args()
    nazwa = argumenty.porownanie

    folder = GLOWNY / "porownania" / nazwa
    if not (folder / "config.yaml").exists():
        parser.error(f"brak pliku {folder / 'config.yaml'}")
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))

    surowe = GLOWNY / "results" / nazwa
    surowe.mkdir(parents=True, exist_ok=True)
    opis = opis_uruchomienia(config)

    print(f"Porównanie: {config['tytul']}")
    rodzaj = config.get("rodzaj", "jedna_siec")
    if argumenty.dolicz and rodzaj not in DO_DOLICZANIA:
        parser.error("tego porównania nie da się doliczyć, uruchom je bez --dolicz")
    if argumenty.dolicz:
        RODZAJE[rodzaj](config, folder, surowe, uruchom_brakujace)
    else:
        RODZAJE[rodzaj](config, folder, surowe)
    # Dopiero na końcu: przerwane liczenie nie może udawać skończonego.
    (surowe / "opis.json").write_text(opis, encoding="utf-8")
    print(f"Wykresy: {folder}")


def wszystko_od_nowa(licz, config, folder, surowe):
    return licz(config)


def zapomnij_opis(surowe):
    """Przed zapisem nowych tabel: po awarii stary opis nie może udawać, że do nich pasuje."""
    (surowe / "opis.json").unlink(missing_ok=True)


def porownanie_skalowalnosci(config, folder, surowe, policz=wszystko_od_nowa):
    wyniki, strojenie, tabela, _ = policz(uruchom_skalowalnosc, config, folder, surowe)
    zapomnij_opis(surowe)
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


def porownanie_jednej_sieci(config, folder, surowe, policz=wszystko_od_nowa):
    wyniki, strojenie, tabela, wagi = policz(uruchom_strojone, config, folder, surowe)
    zapomnij_opis(surowe)
    torch.save(wagi, surowe / "wagi.pt")
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    strojenie.to_csv(folder / "strojenie.csv", index=False)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    print(strojenie[strojenie["wybrane"]].to_string(index=False))
    print(tabela.to_string(index=False))

    ustawienia = wybrane_ustawienia(strojenie)
    config = config | {"metody": {m: ustawienia[m] for m in config["strojenie"]["metody"]}}
    zadanie, tytul = ZADANIA[config["zadanie"]](), config["tytul"]
    wykres_bledu(wyniki, tabela, tytul, folder / "blad.png")
    if zadanie.x_test is not zadanie.x:  # są dane, których sieć nie widziała
        wykres_trafnosci(wyniki, tytul, folder / "trafnosc.png")
        wykres_walidacji(wyniki, tytul, folder / "walidacja.png")
        testy = porownaj_metody(wyniki, len(zadanie.x), len(zadanie.x_test))
        if zadanie.nowe_punkty(1, 0) is not None:
            # Każde powtórzenie losuje nowe dane, więc poprawka na wspólne dane jest zbędna.
            testy = testy.drop(columns="p_z_poprawka")
        testy.to_csv(folder / "statystyka.csv", index=False)
        print(testy.to_string(index=False))
    if hasattr(zadanie, "KLASY"):
        wykres_pomylek(wagi, config, folder / "pomylki.png")
    if hasattr(zadanie, "OBRAZEK"):
        wykres_obrazkow(wagi, config, folder / "przyklady.png")
    if "mapa" in config:  # pierwsze powtórzenie jeszcze raz, z zapisem po drodze
        _, wagi_do_mapy, _ = uruchom(config, ziarna=[0])
        mapa_podzialu(wagi_do_mapy, config, folder / "mapa.png")
    zapisz_z_porownania(config, wyniki, wagi)


def porownanie_jazdy(config, folder, surowe):
    wyniki, strojenie, tabela, testy, _, wagi = uruchom_jazde(config)
    torch.save(wagi, surowe / "wagi.pt")
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    strojenie.to_csv(folder / "strojenie.csv", index=False)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    testy.to_csv(folder / "statystyka.csv", index=False)
    print(strojenie[strojenie["wybrane"]].to_string(index=False))
    print(tabela.to_string(index=False))
    print(testy.to_string(index=False))
    wykres_tras(wagi, config, folder / "trasy.png")
    wykres_jazdy(wyniki, config["tytul"], folder / "wyniki.png")
    wykres_krzywych_jazdy(wyniki, config["tytul"], folder / "krzywe.png")
    przygotuj_strone(config)


def porownanie_labiryntow(config, folder, surowe):
    wyniki, strojenie, tabela, testy, wagi = uruchom_labirynty(config)
    torch.save(wagi, surowe / "wagi.pt")
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    strojenie.to_csv(folder / "strojenie.csv", index=False)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    testy.to_csv(folder / "statystyka.csv", index=False)
    for t in (strojenie[strojenie["wybrane"]], tabela, testy):
        print(t.to_string(index=False))

    tytul, podpisy = config["tytul"], {r: LABIRYNTY[r] for r in config["labirynty"]}
    wykres_dojsc(tabela, podpisy, config["powtorzenia"], tytul, folder / "wyniki.png")
    wykres_dochodzenia(wyniki, podpisy, tytul, folder / "krzywe.png")
    labirynty = {r: ZADANIA[f"labirynt_{r}"](0).labirynt for r in podpisy}  # pierwsze powtórzenie
    stany = przygotuj_labirynty(config, ziarna=range(3))
    stany = {(r, m): stan for (r, m, ziarno), stan in stany.items() if ziarno == 0}
    wykres_labiryntow(stany, labirynty, podpisy, config["budzet"], folder / "trasy.png")


def porownanie_obrazow(config, folder, surowe):
    wyniki, strojenie, tabela, testy, wagi = uruchom_obrazy(config)
    torch.save(wagi, surowe / "wagi.pt")
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    strojenie.to_csv(folder / "strojenie.csv", index=False)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    testy.to_csv(folder / "statystyka.csv", index=False)
    for t in (strojenie[strojenie["wybrane"]], tabela, testy):
        print(t.to_string(index=False))

    twarze = [o for o in config["obrazy"] if o.startswith("twarz")]
    pozostale = [o for o in config["obrazy"] if o not in twarze]
    if twarze:
        srednie, testy = porownaj_twarze(wyniki, wagi, config)
        srednie.to_csv(folder / "twarz.csv", index=False)
        testy.to_csv(folder / "statystyka_twarz.csv", index=False)
        print(srednie.to_string(index=False), testy.to_string(index=False), sep="\n")
        wykres_obrazow(wagi, config | {"obrazy": twarze}, folder / "twarz.png", "wyrazistość")
    wykres_obrazow(wagi, config | {"obrazy": pozostale}, folder / "obrazy.png")
    wyniki = wyniki[wyniki["obraz"].isin(pozostale)]
    grupy, os_y = {o: OBRAZY[o] for o in pozostale}, "Podobieństwo na nowych punktach"
    for rysuj, plik in ((wykres_powtorzen, "wyniki.png"), (wykres_krzywych_grup, "krzywe.png")):
        rysuj(wyniki, "obraz", grupy, os_y, config["tytul"], folder / plik)
    pliki = przygotuj_obrazy(config)
    obraz = "kwiat" if "kwiat" in pliki else "szachownica_4"
    klatki = torch.load(pliki[obraz], weights_only=True)["klatki"]
    zadanie = ZADANIA[f"obraz_{obraz}"](0)
    wykres_malowania(klatki, zadanie, config["siec"], folder / "malowanie.png")


def porownanie_neat(config, folder, surowe):
    porownania = folder.parent
    wyniki, strojenie, tabela, rozmiary, testy, wagi = uruchom_neat(
        config, porownania, surowe.parent
    )
    torch.save(wagi, surowe / "wagi.pt")
    wyniki.to_csv(surowe / "przebieg.csv", index=False)
    pliki = {
        "strojenie": strojenie, "podsumowanie": tabela, "rozmiary": rozmiary,
        "statystyka": testy,
    }
    for nazwa, t in pliki.items():
        t.to_csv(folder / f"{nazwa}.csv", index=False)
    for t in (strojenie[strojenie["wybrane"]], tabela, testy):
        print(t.to_string(index=False))

    ustawienia = {n: wczytaj_ustawienia(porownania, n) for n in config["porownania"]}
    nazwy = {n: NAZWY_ZADAN[c["zadanie"]] for n, c in ustawienia.items()}
    wykres_rozmiarow(rozmiary, tabela, nazwy, config["tytul"], folder / "rozmiar.png")
    trafnosci = {}
    for nazwa in nazwy:
        inne = pd.read_csv(porownania / nazwa / "podsumowanie.csv").set_index("metoda")
        trafnosci[nazwa] = inne["trafnosc_srednia"]
    trafnosci = pd.DataFrame(trafnosci).T
    trafnosci["neat"] = tabela.set_index("zadanie")["trafnosc_srednia"]
    wykres_trafnosci_zadan(trafnosci, nazwy, config["tytul"], folder / "trafnosc.png")
    sieci = [
        (nazwy[n], ZADANIA[ustawienia[n]["zadanie"]](0), wagi[n, 0])
        for n in ("e1_xor", "e1_ksiezyce", "e2_iris") if n in nazwy
    ]
    wykres_sieci(sieci, folder / "sieci.png")


def porownanie_rdzeni(config, folder, surowe):
    pomiary, tabela = uruchom_rdzenie(config)
    pomiary.to_csv(surowe / "pomiary.csv", index=False)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    print(tabela.to_string(index=False))
    wykres_przyspieszenia(tabela, config["tytul"], folder / "przyspieszenie.png")


def porownanie_chodzenia(config, folder, surowe):
    """Trwa wiele godzin. Po przerwaniu ta sama komenda liczy dalej."""
    try:
        strojenie, nauki = policz(config, surowe / "nauki")
    except Przerwane:
        raise SystemExit("Przerwane i zapisane. Ta sama komenda policzy resztę.") from None
    przebieg, egzaminy = tabela_przebiegu(nauki), tabela_egzaminow(nauki)
    tabela = podsumuj(przebieg, egzaminy, config["prog"])
    przebieg.to_csv(surowe / "przebieg.csv", index=False)
    egzaminy.to_csv(folder / "powtorzenia.csv", index=False)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    testy = pd.concat([porownaj_osobne_nauki(egzaminy, m) for m in ("trafnosc", "do_konca")])
    testy.to_csv(folder / "statystyka.csv", index=False)
    if strojenie is not None:
        strojenie.to_csv(folder / "strojenie.csv", index=False)
        print(strojenie.to_string(index=False))
    for t in (egzaminy, tabela, testy):
        print(t.to_string(index=False))

    tytul = config["tytul"]
    miary = {
        "trafnosc": "Jaką część trasy przechodzi (średnio)",
        "do_konca": "Na ilu trasach dochodzi do końca",
    }
    dane = pd.concat([
        egzaminy.assign(miara=miara, trafnosc=egzaminy[miara]) for miara in miary
    ])
    os_y = "Wynik na 50 nowych trasach"
    wykres_powtorzen(dane, "miara", miary, os_y, tytul, folder / "wyniki.png")
    wykres_nauki_robota(przebieg, tytul, folder / "krzywe.png")
    najlepsze = {}  # po jednym powtórzeniu każdej metody: to, które poszło najlepiej
    for nauka, zapis in nauki:
        ile = zapis["egzamin"]["punkty"].mean().item()
        if ile > najlepsze.get(nauka["metoda"], (-float("inf"),))[0]:
            najlepsze[nauka["metoda"]] = ile, zapis["wagi"][zapis["najlepszy"]]
    spacery = {m: nagraj(config["siec"], wagi, EGZAMIN[0]) for m, (_, wagi) in najlepsze.items()}
    wykres_chodu(spacery, teren(EGZAMIN[0]), ksztalty(), folder / "chod.png")
    if config.get("na_stronie", True):
        przygotuj_roboty(nauki)


def zbiorczy_wynik(config, folder, surowe):
    tabela, testy = uruchom_zbiorcze(config, folder.parent)
    tabela.to_csv(folder / "podsumowanie.csv", index=False)
    testy.to_csv(folder / "statystyka.csv", index=False)
    print(tabela.pivot(index="zbior", columns="metoda", values="trafnosc_srednia").to_string())
    print(testy.to_string(index=False))
    wykres_miejsc(tabela, testy["roznica_krytyczna"][0], config["tytul"], folder / "miejsca.png")


# Pole "rodzaj" w config.yaml. Gdy go nie ma, to zwykłe porównanie na jednej sieci.
RODZAJE = {
    "jedna_siec": porownanie_jednej_sieci,
    "skalowalnosc": porownanie_skalowalnosci,
    "jazda": porownanie_jazdy,
    "labirynt": porownanie_labiryntow,
    "obrazy": porownanie_obrazow,
    "neat": porownanie_neat,
    "rdzenie": porownanie_rdzeni,
    "chodzenie": porownanie_chodzenia,
    "zbiorcze": zbiorczy_wynik,
}
DO_DOLICZANIA = ("jedna_siec", "skalowalnosc")


if __name__ == "__main__":
    main()
