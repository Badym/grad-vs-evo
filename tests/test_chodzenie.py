"""Chodzący robot: zasady symulatora, metody, wznawianie nauki i zakładka na stronie."""

import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from streamlit.testing.v1 import AppTest

from run import porownanie_chodzenia
from src import nauka_chodzenia, podglad_robota
from src.metody.ppo import PPO
from src.nauka_chodzenia import METODY_CHODZENIA, plik_nauki, podsumuj, ucz, wybierz_ustawienia
from src.siec import Siec
from src.statystyka import porownaj_osobne_nauki
from src.zadania.chodzenie import (
    EGZAMIN,
    LIMIT,
    POSTOJ,
    PROBNY_EGZAMIN,
    START,
    TRASY_NAUKI,
    UPADEK,
    Chodzenie,
    Robot,
    przejdz,
)

SIEC = Siec([24, 6, 4])
PROGRAM = sys.modules["__main__"]


@pytest.fixture(autouse=True)
def prawdziwy_program(monkeypatch):
    """Test strony podmienia główny program, a osobne procesy startują właśnie od niego."""
    monkeypatch.setitem(sys.modules, "__main__", PROGRAM)


def _wagi(ile, ziarno=0):
    return SIEC.losowe_wagi(ile, torch.Generator().manual_seed(ziarno))


def _nauka(metoda, **inne):
    ustawienia = {"kroki": 32, "roboty": 4, "paczka": 32} if metoda == "ppo" else {"populacja": 6}
    return {
        "etap": "proba", "metoda": metoda, "ziarno": 3, "ustawienia": ustawienia,
        "warstwy": SIEC.warstwy, "bez_postojow": True, "budzet": 3000, "egzamin_co": 1000,
        "trasy_egzaminu": [0, 1],
    } | inne


# --- Symulator ---


def test_ten_sam_spacer_wychodzi_zawsze_tak_samo():
    a, b = (przejdz(SIEC, _wagi(5), [7] * 5) for _ in range(2))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert (a.droga >= 0).all() and (a.droga <= 1).all() and (a.kroki <= LIMIT).all()


def test_kazda_trasa_jest_inna_a_ta_sama_powtarza_sie():
    assert podglad_robota.teren(5) == podglad_robota.teren(5)
    assert podglad_robota.teren(5) != podglad_robota.teren(6)


def test_nauka_i_egzaminy_maja_rozne_trasy():
    trasy = {Chodzenie(z).nowa_trasa() for z in range(10)}
    assert len(trasy) == 10 and min(trasy) > TRASY_NAUKI
    assert not set(PROBNY_EGZAMIN) & set(EGZAMIN) and max(EGZAMIN) < TRASY_NAUKI


def _stojacy(bez_postojow):
    """Robot, który stoi w miejscu i się nie przewraca."""
    robot = Robot(0, bez_postojow)
    miejsce = SimpleNamespace(position=SimpleNamespace(x=START))
    robot.swiat = SimpleNamespace(
        hull=miejsce, step=lambda akcja: (robot.widok, 0.0, False, False, {})
    )
    while not robot.koniec:
        robot.rusz(None)
    return robot


def test_stanie_konczy_sie_jak_upadek_tylko_w_nauce():
    w_nauce, na_egzaminie = _stojacy(True), _stojacy(False)
    assert (w_nauce.kroki, w_nauce.punkty, w_nauce.upadl) == (POSTOJ, UPADEK, True)
    assert (na_egzaminie.kroki, na_egzaminie.punkty, na_egzaminie.upadl) == (LIMIT, 0, False)


def test_zadanie_liczy_zuzyte_kroki():
    zadanie = Chodzenie(1, bez_postojow=True)
    bledy = zadanie.ocen(SIEC, _wagi(4))
    spacery = przejdz(SIEC, _wagi(4), [TRASY_NAUKI * 2 + 1] * 4, True)
    assert torch.equal(bledy, -spacery.punkty) and zadanie.kroki == spacery.kroki.sum()


# --- Metody ---


def test_ppo_uczy_sie_najlepszego_ruchu():
    """Udawane zadanie: punkty są tym większe, im bliżej 0,5 jest siła każdego silnika."""

    class Udawany:
        def __init__(self):
            self.widok, self.kroki = torch.ones(24).numpy(), 0
            self.upadl = self.doszedl = self.koniec = False

        def rusz(self, akcja):
            self.kroki += 1
            self.koniec = self.doszedl = self.kroki == 20
            return -20 * float(((akcja - 0.5) ** 2).sum())

    zadanie = SimpleNamespace(nowy_robot=Udawany, kroki=0)
    ppo = PPO(SIEC, torch.Generator().manual_seed(0), krok_uczenia=0.003, roboty=4, kroki=128)
    for _ in range(40):
        wagi = ppo.krok(zadanie)
    ruch = torch.tanh(SIEC.policz(wagi, torch.ones(1, 24)))
    assert torch.allclose(ruch, torch.full((1, 1, 4), 0.5), atol=0.15)
    assert zadanie.kroki == 40 * 4 * 128


@pytest.mark.parametrize("metoda", METODY_CHODZENIA)
def test_po_przerwaniu_nauka_rusza_od_zapisu(metoda, tmp_path):
    nauka = _nauka(metoda)
    bez_przerwy = ucz(nauka, tmp_path / "a")
    licznik = iter(range(1000))
    przerwana = ucz(nauka, tmp_path / "b", przerwij=lambda: next(licznik) == 1)
    assert not przerwana["gotowe"] and 0 < przerwana["kroki"] < nauka["budzet"]
    wznowiona = ucz(nauka, tmp_path / "b")
    assert wznowiona["gotowe"] and wznowiona["kroki"] >= nauka["budzet"]
    assert len(wznowiona["historia"]) == 3
    if metoda != "ppo":  # tam roboty po przerwie zaczynają nowe spacery
        assert all(map(torch.equal, wznowiona["wagi"], bez_przerwy["wagi"]))
        assert torch.equal(wznowiona["egzamin"]["punkty"], bez_przerwy["egzamin"]["punkty"])


def test_gotowej_nauki_nie_liczy_drugi_raz_a_inne_ustawienia_to_inny_plik(tmp_path):
    nauka = _nauka("es", budzet=1000)
    ucz(nauka, tmp_path)
    plik = plik_nauki(tmp_path, nauka)
    kiedy = plik.stat().st_mtime_ns
    ucz(nauka, tmp_path)
    assert plik.stat().st_mtime_ns == kiedy
    assert plik_nauki(tmp_path, nauka | {"budzet": 2000}) != plik


def test_uszkodzony_zapis_nie_zatrzymuje_nauki(tmp_path):
    nauka = _nauka("ga", budzet=1000)
    plik_nauki(tmp_path, nauka).write_bytes(b"zepsute")
    assert ucz(nauka, tmp_path)["gotowe"]


# --- Porównanie ---


CONFIG = {
    "tytul": "Robot: próba", "siec": [24, 4, 4], "budzet": 1500, "powtorzenia": 2, "prog": 0.9,
    "rdzenie": 2, "bez_postojow": True, "zawody": {"egzamin_co": 500},
    "strojenie": {
        "budzet": 500, "egzamin_co": 500, "ziarna": [100],
        "metody": {
            "ppo": {"krok_uczenia": [0.001]}, "es": {"krok_uczenia": [0.03, 0.1]},
            "ga": {"sila_mutacji": [0.1]},
        },
        "stale": {
            "ppo": {"kroki": 32, "roboty": 4}, "es": {"populacja": 4}, "ga": {"populacja": 4},
        },
    },
}


def test_wygrywa_wartosc_z_najlepszym_srednim_egzaminem():
    zapisy = [{"historia": [{"punkty": p, "droga": 0.0}]} for p in (1.0, 5.0, 9.0, 2.0)]
    tabela, wybrane = wybierz_ustawienia(CONFIG, zapisy)
    assert wybrane["es"] == {"populacja": 4, "krok_uczenia": 0.1}
    assert list(tabela["wybrane"]) == [True, False, True, True]


def test_podsumowanie_liczy_od_kiedy_robot_dochodzi_do_konca():
    przebieg = pd.DataFrame({
        "metoda": "es", "ziarno": [0, 0, 1, 1], "ewaluacje": [1, 2, 1, 2],
        "doszedl": [0.0, 0.9, 1.0, 0.2],
    })
    egzaminy = pd.DataFrame({
        "metoda": "es", "ziarno": [0, 1], "trafnosc": [1.0, 0.8], "do_konca": [1.0, 0.5],
        "punkty": [300.0, 200.0], "czas_s": [1.0, 3.0],
    })
    (linia,) = podsumuj(przebieg, egzaminy, 0.9).to_dict("records")
    assert linia["rozwiazane"] == "1/2" and linia["ewaluacje_do_rozwiazania"] == 1.5
    assert linia["trafnosc_srednia"] == pytest.approx(0.9)


def test_rowno_dziewiecdziesiat_procent_tras_to_juz_chodzenie():
    ile = (torch.arange(50) < 45).float().mean().item()  # tak liczy się wynik egzaminu
    assert ile < 0.9
    przebieg = pd.DataFrame({"metoda": ["ga"], "ziarno": [0], "ewaluacje": [5], "doszedl": [ile]})
    egzaminy = pd.DataFrame({
        "metoda": ["ga"], "ziarno": [0], "trafnosc": [1.0], "do_konca": [ile],
        "punkty": [300.0], "czas_s": [1.0],
    })
    (linia,) = podsumuj(przebieg, egzaminy, 0.9).to_dict("records")
    assert linia["rozwiazane"] == "1/1" and linia["ewaluacje_do_rozwiazania"] == 5


def test_piec_nauk_wystarcza_zeby_potwierdzic_wyrazna_roznice():
    wyniki = pd.DataFrame({
        "metoda": ["ppo"] * 5 + ["es"] * 5 + ["ga"] * 5,
        "droga": [0.91, 0.92, 0.93, 0.94, 0.95, 0.5, 0.51, 0.52, 0.53, 0.54]
        + [0.505, 0.515, 0.525, 0.535, 0.545],
    })
    testy = porownaj_osobne_nauki(wyniki, "droga").set_index(["metoda_a", "metoda_b"])
    assert testy.loc[("ppo", "es"), "p"] < 0.05 and testy.loc[("ppo", "es"), "a_lepsza"] == 1
    assert testy.loc[("es", "ga"), "p"] > 0.5


def test_cale_porownanie_i_strona(tmp_path, monkeypatch):
    """Od nauki w osobnych procesach po tabele, wykresy i zakładkę."""
    monkeypatch.setattr(podglad_robota, "FOLDER", tmp_path / "robot")
    folder, surowe = tmp_path / "porownanie", tmp_path / "surowe"
    folder.mkdir()
    porownanie_chodzenia(CONFIG, folder, surowe)
    egzaminy = pd.read_csv(folder / "powtorzenia.csv")
    assert egzaminy.groupby("metoda").size().to_dict() == {"es": 2, "ga": 2, "ppo": 2}
    for wykres in ("wyniki.png", "krzywe.png", "chod.png"):
        assert (folder / wykres).exists()

    def strona():
        from src.strona_robot import pokaz_robota
        pokaz_robota()

    widok = AppTest.from_function(strona, default_timeout=60).run()
    assert not widok.exception and not widok.info
    assert len([m for m in widok.markdown if "trasach egzaminu" in m.value]) == 3
    widok.button[0].click().run()
    assert not widok.exception
    assert widok.session_state["trasa_robota"] == 2001


def test_podane_ustawienia_zastepuja_strojenie(tmp_path, monkeypatch):
    monkeypatch.setattr(podglad_robota, "FOLDER", tmp_path / "robot")
    ustawienia = {"ppo": {"krok_uczenia": 0.002}, "ga": {"sila_mutacji": 0.05}}
    config = {k: v for k, v in CONFIG.items() if k != "strojenie"} | {
        "powtorzenia": 1, "budzet": 500, "ustawienia": ustawienia, "na_stronie": False,
    }
    folder, surowe = tmp_path / "porownanie", tmp_path / "surowe"
    folder.mkdir()
    porownanie_chodzenia(config, folder, surowe)
    assert pd.read_csv(folder / "powtorzenia.csv")["metoda"].tolist() == ["ppo", "ga"]
    assert not (folder / "strojenie.csv").exists()
    assert not (tmp_path / "robot").exists()  # strona zostaje przy głównym porównaniu


def test_strona_bez_nauki_mowi_co_zrobic(tmp_path, monkeypatch):
    monkeypatch.setattr(podglad_robota, "FOLDER", tmp_path)

    def strona():
        from src.strona_robot import pokaz_robota
        pokaz_robota()

    widok = AppTest.from_function(strona, default_timeout=60).run()
    assert not widok.exception and "e10_chodzenie" in widok.info[0].value


def test_jedna_zepsuta_nauka_nie_zatrzymuje_pozostalych(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    def czasem_blad(nauka, folder):
        if nauka["metoda"] == "ga":
            raise ValueError("celowo")
        ucz(nauka, folder)

    postep = nauka_chodzenia.Postep(tmp_path, 1)
    nauki = [_nauka(m, budzet=1000) for m in ("ga", "es")]
    stare, nauka_chodzenia._ucz_w_procesie = nauka_chodzenia._ucz_w_procesie, czasem_blad
    try:
        with ThreadPoolExecutor(1) as pula, pytest.raises(RuntimeError, match="celowo"):
            nauka_chodzenia._policz_wszystkie(pula, nauki, tmp_path, postep)
    finally:
        nauka_chodzenia._ucz_w_procesie = stare
    assert plik_nauki(tmp_path, nauki[1]).exists()
