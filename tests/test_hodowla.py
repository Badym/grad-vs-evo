"""Sprawdza hodowlę obrazów: kolejne pokolenia, zapis i zakładkę na stronie."""

from pathlib import Path

import pytest
import streamlit as st
import torch
from streamlit.testing.v1 import AppTest

from src import hodowla, obrazy, podglad_jazdy, strona_hodowla, zapis
from src.hodowla import ILE, LOSOWE, NAJWYZEJ_BEZ_ZMIAN, SIEC
from src.zadania import ZADANIA
from src.zadania.obraz import BOK

GLOWNY = Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def osobne_foldery(tmp_path, monkeypatch):
    """Testy nie mogą ruszać tego, co zapisał użytkownik."""
    monkeypatch.setattr(zapis, "FOLDER", tmp_path / "sieci")
    monkeypatch.setattr(podglad_jazdy, "FOLDER", tmp_path / "autko")
    monkeypatch.setattr(obrazy, "FOLDER", tmp_path / "obraz")
    monkeypatch.setattr(hodowla, "FOLDER", tmp_path / "hodowla")


def ostatnie(stan):
    return stan["pokolenia"][-1]["osobniki"]


def test_wybrane_przechodza_dalej_a_reszta_to_ich_dzieci():
    pierwsza = hodowla.zacznij(LOSOWE)
    druga = hodowla.nastepne(pierwsza, [4, 1], 0.1)
    assert ostatnie(druga).shape == (ILE, SIEC.liczba_wag)
    rodzice = ostatnie(pierwsza)[[4, 1]]
    assert torch.equal(ostatnie(druga)[:2], rodzice)
    # Bez mutacji każda waga dziecka pochodzi od jednego z rodziców.
    dzieci = ostatnie(hodowla.nastepne(pierwsza, [4, 1], 0.0))[2:]
    assert ((dzieci == rodzice[0]) | (dzieci == rodzice[1])).all()
    assert druga["pokolenia"][0]["wybrane"] == [4, 1]
    assert pierwsza["pokolenia"][0]["wybrane"] == []  # poprzedni stan się nie zmienia


def test_mutacja_ma_zadana_sile_i_zawsze_zostaje_miejsce_na_dzieci():
    pierwsza = hodowla.zacznij(LOSOWE)
    zmiany = ostatnie(hodowla.nastepne(pierwsza, [0], 0.2))[1:] - ostatnie(pierwsza)[0]
    assert zmiany.std().item() == pytest.approx(0.2, rel=0.05)
    wszystkie = ostatnie(hodowla.nastepne(pierwsza, list(range(ILE)), 0.1))
    assert torch.equal(wszystkie[:NAJWYZEJ_BEZ_ZMIAN], ostatnie(pierwsza)[:NAJWYZEJ_BEZ_ZMIAN])
    assert not torch.equal(wszystkie[NAJWYZEJ_BEZ_ZMIAN:], ostatnie(pierwsza)[NAJWYZEJ_BEZ_ZMIAN:])
    with pytest.raises(ValueError):
        hodowla.nastepne(pierwsza, [], 0.1)


def test_cofniecie_wraca_do_poprzednich_obrazow_a_dzieci_sa_potem_inne():
    pierwsza = hodowla.zacznij(LOSOWE)
    druga = hodowla.nastepne(pierwsza, [3], 0.1)
    cofnieta = hodowla.cofnij(druga)
    assert len(cofnieta["pokolenia"]) == 1 and torch.equal(ostatnie(cofnieta), ostatnie(pierwsza))
    assert not torch.equal(ostatnie(hodowla.nastepne(cofnieta, [3], 0.1)), ostatnie(druga))


def test_hodowla_z_buzki_zaczyna_od_obrazu_gradientu():
    pierwszy = ostatnie(hodowla.zacznij("buzka"))[:1]
    assert ZADANIA["obraz_buzka"](0).trafnosc(SIEC, pierwszy)[1] > 0.9


def test_hodowla_zapisuje_sie_i_wraca():
    assert hodowla.wczytaj(LOSOWE) is None
    stan = hodowla.nastepne(hodowla.zacznij(LOSOWE), [2, 5], 0.1)
    hodowla.zapisz(LOSOWE, stan)
    wczytana = hodowla.wczytaj(LOSOWE)
    assert torch.equal(ostatnie(wczytana), ostatnie(stan))
    assert wczytana["pokolenia"][0]["wybrane"] == [2, 5]
    (hodowla.FOLDER / f"{LOSOWE}.pt").write_bytes(b"zepsute")
    assert hodowla.wczytaj(LOSOWE) is None


def test_nowe_zdjecie_zaczyna_nowa_hodowle_a_stara_zostaje(monkeypatch):
    czarne = torch.zeros(BOK * BOK, 3)
    zdjecia = {"pierwsze": czarne, "drugie": czarne + 1}
    wagi = SIEC.losowe_wagi(1, torch.Generator())
    obecne = ["pierwsze"]
    monkeypatch.setattr(obrazy, "ostatnie_wlasne", lambda: zdjecia[obecne[0]])
    monkeypatch.setattr(hodowla, "_szybko_naucz", lambda zadanie: wagi)
    monkeypatch.setattr(st, "session_state", {"start_hodowli": obrazy.WLASNE})
    strona_hodowla._zmien(lambda stara: hodowla.nastepne(stara, [0], 0.1))
    obecne[0] = "drugie"
    assert len(strona_hodowla._obecna(obrazy.WLASNE)["pokolenia"]) == 1
    obecne[0] = "pierwsze"
    st.session_state["hodowle"].clear()  # jak po ponownym otwarciu strony
    assert len(strona_hodowla._obecna(obrazy.WLASNE)["pokolenia"]) == 2


def test_zakladka_pokazuje_droge_cofa_i_zaczyna_od_nowa():
    hodowla.zapisz(LOSOWE, hodowla.nastepne(hodowla.zacznij(LOSOWE), [2], 0.1))
    strona = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()

    def napis(tekst):
        return any(m.value == tekst for m in strona.markdown)

    def przycisk(klucz):
        return next(b for b in strona.button if b.key == klucz)

    next(r for r in strona.radio if r.key == "start_hodowli").set_value(LOSOWE).run()
    assert not strona.exception and napis("**Pokolenie 2**")
    przycisk("cofnij_hodowle").click().run()
    assert not strona.exception and napis("**Pokolenie 1**")
    assert przycisk("cofnij_hodowle").disabled
    przed = ostatnie(hodowla.wczytaj(LOSOWE))
    przycisk("od_nowa_hodowla").click().run()
    assert not strona.exception and napis("**Pokolenie 1**")
    assert not torch.equal(ostatnie(hodowla.wczytaj(LOSOWE)), przed)


def test_klikniecie_na_stronie_tworzy_nastepne_pokolenie(monkeypatch):
    class Wynik:
        wybrane = [1, 99]  # drugiego numeru nie ma na stronie

    stan = {
        "start_hodowli": LOSOWE, "sila_hodowli": "Małe", "hodowla": Wynik,
        "hodowle": {LOSOWE: hodowla.zacznij(LOSOWE)},
    }
    monkeypatch.setattr(st, "session_state", stan)
    strona_hodowla._po_wyborze()
    assert stan["hodowle"][LOSOWE]["pokolenia"][0]["wybrane"] == [1]
    assert len(hodowla.wczytaj(LOSOWE)["pokolenia"]) == 2
