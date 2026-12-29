"""Sprawdza, czy interfejs się otwiera i czy uczenie na żywo działa."""

from pathlib import Path

import pytest
import torch
from streamlit.testing.v1 import AppTest

from src import zapis
from src.metody import METODY
from src.na_zywo import ucz_na_zywo
from src.siec import Siec
from src.zadania import ZADANIA
from src.zadania.ksiezyce import Ksiezyce

GLOWNY = Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def osobny_folder_na_zapis(tmp_path, monkeypatch):
    """Testy nie mogą ruszać sieci zapisanych przez użytkownika."""
    monkeypatch.setattr(zapis, "FOLDER", tmp_path / "checkpoints")


@pytest.fixture
def strona():
    return AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=60).run()


def test_strona_pokazuje_wszystkie_porownania(strona):
    assert not strona.exception
    foldery = {p.parent.name for p in GLOWNY.glob("porownania/*/podsumowanie.csv")}
    wybor = strona.selectbox[0]
    assert len(wybor.options) == len(foldery)
    for folder in foldery:
        wybor.select(folder).run()
        assert not strona.exception


@pytest.mark.parametrize("zadanie", list(ZADANIA))
def test_start_uczy_i_wynik_zostaje_na_ekranie(strona, zadanie):
    strona.selectbox[1].select(zadanie)
    strona.select_slider[0].set_value(1000)
    strona.radio[0].set_value("Szybko")
    strona.button[0].click().run()
    assert not strona.exception
    nazwy = [m.label for m in strona.metric]
    nazwa = "Trafność" if zadanie == "xor" else "Trafność na nowych"
    assert nazwy.count(nazwa) == len(METODY)
    napis = ": to **" if ZADANIA[zadanie].WEJSCIA > 2 else "Twój punkt"
    odpowiedzi = [m.value for m in strona.markdown if napis in m.value]
    assert len(odpowiedzi) == len(METODY)
    strona.slider[0].set_value(4).run()  # zmiana ustawień nie kasuje wyniku
    assert [m.label for m in strona.metric] == nazwy


def test_na_zywo_daje_to_samo_co_zwykle_uczenie():
    siec, zadanie = Siec([2, 8, 1]), Ksiezyce(3)
    *_, (ewaluacje, stan) = ucz_na_zywo(siec, zadanie, list(METODY), 2000, 3)
    assert ewaluacje == 2000
    for metoda, ucz in METODY.items():
        generator = torch.Generator().manual_seed(3)
        *_, (_, _, wagi) = ucz(siec, zadanie, 2000, generator)
        assert torch.equal(stan[metoda]["wagi"], wagi)


def test_nauka_z_nowymi_punktami_powieksza_dane(strona):
    strona.selectbox[1].select("ksiezyce")
    strona.select_slider[0].set_value(1000)
    strona.radio[0].set_value("Szybko")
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
    monkeypatch.setattr("src.rysowanie.pole_do_rysowania", lambda klucz: kreski)
    strona.selectbox[1].select("cyfry")
    strona.select_slider[0].set_value(1000)
    strona.radio[0].set_value("Szybko")
    strona.button[0].click().run()
    assert not strona.exception
    # Dwie odpowiedzi na rysunek i dwie na wybrany obrazek ze zbioru.
    assert len([m for m in strona.markdown if ": to **" in m.value]) == 4


def test_nauczone_sieci_wracaja_po_ponownym_otwarciu(strona):
    strona.selectbox[1].select("ksiezyce")
    strona.select_slider[0].set_value(1000)
    strona.radio[0].set_value("Szybko")
    strona.button[0].click().run()
    next(b for b in strona.button if b.label.startswith("Naucz")).click().run()
    przed = strona.session_state["ostatni"]
    assert len(zapis.zapisane()) == 2  # pierwsza nauka i nauka z nowymi punktami

    nowa = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=60).run()
    assert not nowa.exception
    po = nowa.session_state["ostatni"]
    assert len(po["dane"].x) == 300
    assert torch.equal(przed["dane"].x, po["dane"].x)
    for metoda in METODY:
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
    strona = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=60).run()
    assert not strona.exception
    assert "Nie udało się wczytać" in strona.warning[0].value
    assert strona.session_state["ostatni"]["zadanie"] == "ksiezyce"  # starszy, dobry plik
    lista = next(s for s in strona.selectbox if s.label == "Zapisane sieci")
    assert any("moja_siec" in opcja for opcja in lista.options)
