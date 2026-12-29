"""Sprawdza, czy interfejs się otwiera i czy uczenie na żywo działa."""

from pathlib import Path

import pytest
import torch
from streamlit.testing.v1 import AppTest

from src.metody import METODY
from src.na_zywo import ucz_na_zywo
from src.siec import Siec
from src.zadania import ZADANIA
from src.zadania.ksiezyce import Ksiezyce

GLOWNY = Path(__file__).parent.parent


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
    assert nazwy.count("Trafność na nowych") == len(METODY)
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
    wagi_przed = strona.session_state["ostatni"][4]["adam"]["wagi"]
    for przyklady in (300, 400):
        next(b for b in strona.button if b.label.startswith("Naucz")).click().run()
        assert not strona.exception
        siec, zadanie, *_ = strona.session_state["ostatni"]
        assert len(zadanie.x) == len(zadanie.y) == przyklady
        # Punkty do sprawdzania są znowu nieznane sieci.
        x, _ = zadanie.nowe_punkty(100, strona.session_state["losowanie"])
        assert not (x[:, None] == zadanie.x[None]).all(dim=2).any()
    wagi_po = strona.session_state["ostatni"][4]["adam"]["wagi"]
    assert not torch.equal(wagi_przed, wagi_po)
