"""Sprawdza, czy interfejs się otwiera i czy uczenie na żywo działa."""

from pathlib import Path

import pytest
import torch
import yaml
from streamlit.testing.v1 import AppTest

from src import hodowla, obrazy, podglad_jazdy, podglad_labiryntu, zapis
from src.eksperyment import uruchom
from src.metody import METODY, WSPOLNA_SIEC
from src.na_zywo import ucz_na_zywo
from src.siec import Siec
from src.zadania import NAZWY_ZADAN, ZADANIA
from src.zadania.ksiezyce import Ksiezyce

GLOWNY = Path(__file__).parent.parent
DOMYSLNE = ["adam", "ga"]  # metody dla sieci z płynnymi neuronami


@pytest.fixture(autouse=True)
def osobny_folder_na_zapis(tmp_path, monkeypatch):
    """Testy nie mogą ruszać sieci zapisanych przez użytkownika."""
    monkeypatch.setattr(zapis, "FOLDER", tmp_path / "checkpoints")
    monkeypatch.setattr(podglad_jazdy, "FOLDER", tmp_path / "autko")
    monkeypatch.setattr(hodowla, "FOLDER", tmp_path / "hodowla")
    monkeypatch.setattr(obrazy, "FOLDER", tmp_path / "obraz")
    monkeypatch.setattr(podglad_labiryntu, "FOLDER", tmp_path / "labirynt")


@pytest.fixture
def strona():
    return AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()


def tempo(strona):
    return next(r for r in strona.radio if r.label == "Tempo animacji")


def test_strona_pokazuje_wszystkie_porownania(strona):
    assert not strona.exception
    foldery = {p.parent.name for p in GLOWNY.glob("porownania/*/podsumowanie.csv")}
    wybor = strona.selectbox[0]
    assert len(wybor.options) == len(foldery)
    # Po kolei, z E10 po E9, a nie zaraz po E1.
    numery = {}
    for folder in foldery:
        config = yaml.safe_load((GLOWNY / "porownania" / folder / "config.yaml").read_text("utf-8"))
        numer = folder.split("_")[0][1:]
        numery[config["tytul"].split(":")[0]] = int(numer) if numer.isdigit() else 99
    assert len(numery) == len(foldery)  # każde porównanie ma inną nazwę
    kolejnosc = [numery[nazwa] for nazwa in wybor.options]
    assert kolejnosc == sorted(kolejnosc)
    for folder in foldery:
        wybor.select(folder).run()
        assert not strona.exception


# Autko, obraz i labirynt mają osobne zakładki i osobne testy.
@pytest.mark.parametrize("zadanie", NAZWY_ZADAN)
def test_start_uczy_i_wynik_zostaje_na_ekranie(strona, zadanie):
    strona.selectbox[1].select(zadanie)
    strona.select_slider[0].set_value(1000)
    tempo(strona).set_value("Szybko")
    strona.button[0].click().run()
    assert not strona.exception
    nazwy = [m.label for m in strona.metric]
    bez_nowych = zadanie in ("xor", "parzystosc")  # sieć widzi wszystkie przykłady
    nazwa = "Trafność" if bez_nowych else "Trafność na nowych"
    ile_metod = 3 if zadanie == "rysunki" else len(DOMYSLNE)
    assert nazwy.count(nazwa) == ile_metod
    napis = ": to **" if ZADANIA[zadanie].WEJSCIA > 2 else "Twój punkt"
    if zadanie == "parzystosc":
        napis = ", pewność "
    odpowiedzi = [m.value for m in strona.markdown if napis in m.value]
    assert len(odpowiedzi) == ile_metod
    strona.slider[0].set_value(4).run()  # zmiana ustawień nie kasuje wyniku
    assert [m.label for m in strona.metric] == nazwy


def test_wszystkie_cztery_metody_naraz_z_wybranymi_ustawieniami(strona):
    strona.multiselect[0].set_value(["adam", "sgd", "ga", "es"]).run()
    strona.select_slider[0].set_value(1000)
    next(s for s in strona.select_slider if s.label.startswith("SGD")).set_value(1.0)
    tempo(strona).set_value("Szybko")
    strona.button[0].click().run()
    assert not strona.exception
    nauka = strona.session_state["ostatni"]
    assert list(nauka["stan"]) == ["adam", "sgd", "ga", "es"]
    generator = torch.Generator().manual_seed(0)
    przebieg = METODY["sgd"](nauka["siec"], Ksiezyce(0), 1000, generator, krok_uczenia=1.0)
    *_, (_, _, wagi) = przebieg
    assert torch.equal(nauka["stan"]["sgd"]["wagi"], wagi)


def test_na_zywo_daje_to_samo_co_zwykle_uczenie():
    siec, zadanie = Siec([2, 8, 1]), Ksiezyce(3)
    metody = WSPOLNA_SIEC
    *_, (ewaluacje, stan) = ucz_na_zywo(siec, zadanie, metody, 2000, 3)
    assert ewaluacje == 2000
    for metoda in metody:
        generator = torch.Generator().manual_seed(3)
        *_, (_, _, wagi) = METODY[metoda](siec, zadanie, 2000, generator)
        assert torch.equal(stan[metoda]["wagi"], wagi)


def test_nauka_z_nowymi_punktami_powieksza_dane(strona):
    strona.selectbox[1].select("ksiezyce")
    strona.select_slider[0].set_value(1000)
    tempo(strona).set_value("Szybko")
    strona.button[0].click().run()
    wagi_przed = strona.session_state["ostatni"]["stan"]["adam"]["wagi"]
    for przyklady in (300, 400):
        next(b for b in strona.button if b.label.startswith("Naucz")).click().run()
        assert not strona.exception
        zadanie = strona.session_state["ostatni"]["dane"]
        assert len(zadanie.x) == len(zadanie.y) == przyklady
        # Punkty do sprawdzania są znowu nieznane sieci.
        x, _ = zadanie.nowe_punkty(100, strona.session_state["losowanie"])
        assert not (x[:, None] == zadanie.x[None]).all(dim=2).any()
    wagi_po = strona.session_state["ostatni"]["stan"]["adam"]["wagi"]
    assert not torch.equal(wagi_przed, wagi_po)


def test_rysunek_dostaje_odpowiedzi_obu_sieci(strona, monkeypatch):
    kreski = [[[90, 70], [125, 30], [125, 210]]]
    monkeypatch.setattr("src.rysowanie.pole_do_rysowania", lambda klucz, pedzel: kreski)
    strona.selectbox[1].select("cyfry")
    strona.select_slider[0].set_value(1000)
    tempo(strona).set_value("Szybko")
    strona.button[0].click().run()
    assert not strona.exception
    # Dwie odpowiedzi na rysunek i dwie na wybrany obrazek ze zbioru.
    assert len([m for m in strona.markdown if ": to **" in m.value]) == 4


def test_sieci_z_porownania_sa_na_stronie_i_rozpoznaja_rysunek(monkeypatch):
    config = {
        "zadanie": "rysunki", "siec": [784, 8, 6, 10], "budzet": 100, "zapis_co": 50,
        "powtorzenia": 1, "metody": {"adam": {"krok_uczenia": 0.003}, "es": {}},
    }
    wyniki, _, wagi = uruchom(config)
    zapis.zapisz_z_porownania(config, wyniki, wagi)
    kreski = [[[20, 20], [200, 30], [180, 200], [20, 20]]]
    monkeypatch.setattr("src.rysowanie.pole_do_rysowania", lambda klucz, pedzel: kreski)
    strona = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()
    assert not strona.exception
    nauka = strona.session_state["ostatni"]
    assert nauka["siec"].warstwy == [784, 8, 6, 10]
    assert torch.equal(nauka["stan"]["es"]["wagi"], wagi["es", 0])
    assert len([m for m in strona.markdown if ": to **" in m.value]) == 4


def test_nauczone_sieci_wracaja_po_ponownym_otwarciu(strona):
    strona.selectbox[1].select("ksiezyce")
    strona.select_slider[0].set_value(1000)
    tempo(strona).set_value("Szybko")
    strona.button[0].click().run()
    next(b for b in strona.button if b.label.startswith("Naucz")).click().run()
    przed = strona.session_state["ostatni"]
    assert len(zapis.zapisane()) == 2  # pierwsza nauka i nauka z nowymi punktami

    nowa = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()
    assert not nowa.exception
    po = nowa.session_state["ostatni"]
    assert len(po["dane"].x) == 300
    assert torch.equal(przed["dane"].x, po["dane"].x)
    for metoda in DOMYSLNE:
        assert torch.equal(przed["stan"][metoda]["wagi"], po["stan"][metoda]["wagi"])
    assert [m.value for m in nowa.metric] == [m.value for m in strona.metric]

    # Punkty do sprawdzania nie mogą być tymi, na których sieć się uczyła.
    x, _ = po["dane"].nowe_punkty(100, nowa.session_state["losowanie"])
    assert not (x[:, None] == po["dane"].x[None]).all(dim=2).any()

    # Starszą naukę można wybrać z listy.
    lista = next(s for s in nowa.selectbox if s.label == "Zapisane sieci")
    lista.select_index(1).run()
    assert not nowa.exception
    assert len(nowa.session_state["ostatni"]["dane"].x) == 200


def test_start_z_wlacznikami_uczy_trzy_metody_i_zapisuje(strona):
    strona.selectbox[1].select("ksiezyce")
    next(r for r in strona.radio if r.label == "Rodzaj neuronów").set_value("skok").run()
    strona.select_slider[0].set_value(1000)
    tempo(strona).set_value("Szybko")
    strona.button[0].click().run()
    assert not strona.exception
    przed = strona.session_state["ostatni"]
    assert list(przed["stan"]) == ["adam", "adam_zastepczy", "ga"]

    nowa = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()
    assert not nowa.exception
    assert nowa.session_state["ostatni"]["siec"].aktywacja == "skok"
    assert [m.value for m in nowa.metric][1:] == [m.value for m in strona.metric][1:]


def przykladowa_nauka(dane):
    siec = Siec([2, 4, 1])
    *_, (ewaluacje, stan) = ucz_na_zywo(siec, dane, ["adam"], 1000, 0)
    return {
        "zadanie": "ksiezyce", "siec": siec, "dane": dane, "budzet": 1000, "ziarno": 0,
        "ustawienia": {}, "ewaluacje": ewaluacje, "stan": stan, "przed": {},
        "historia": [("Gradient (Adam)", 1000, 0.05, 0.0)],
    }


def test_inne_dolozone_punkty_to_osobny_zapis():
    dane = Ksiezyce(0)
    for losowanie in (0, 1, 1):
        nowe = dane.nowe_punkty(50, losowanie)
        zapis.zapisz(przykladowa_nauka(dane.z_dodatkowymi(*nowe)))
    assert len(zapis.zapisane()) == 2


def test_uszkodzony_plik_i_wlasna_nazwa_nie_psuja_strony():
    zapis.zapisz(przykladowa_nauka(Ksiezyce(0)))
    zapis.zapisane()[0].rename(zapis.FOLDER / "moja_siec.pt")
    (zapis.FOLDER / "cyfry_2410wag_5000ewaluacji_ziarno0_abc.pt").write_bytes(b"zepsute")
    strona = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()
    assert not strona.exception
    assert "Nie udało się wczytać" in strona.warning[0].value
    assert strona.session_state["ostatni"]["zadanie"] == "ksiezyce"  # starszy, dobry plik
    lista = next(s for s in strona.selectbox if s.label == "Zapisane sieci")
    assert any("moja_siec" in opcja for opcja in lista.options)
