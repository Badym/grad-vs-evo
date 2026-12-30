"""Sprawdza tor, jazdę, naukę autka i jego zakładkę na stronie."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from streamlit.testing.v1 import AppTest

from src import hodowla, podglad_jazdy, zapis
from src.jazda import uruchom_jazde
from src.metody import METODY
from src.siec import Siec
from src.zadania import ZADANIA
from src.zadania.autko import ZASIEG, Autko, przejedz
from src.zadania.tory import DLUGOSC, NAJOSTRZEJSZY, POL_SZEROKOSCI, Tory

GLOWNY = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def tory():
    return Tory(6, 7)


def kierowca(sila_skretu):
    """Sieć bez warstwy ukrytej: skręca tam, gdzie jest więcej miejsca, i jedzie wolno."""
    siec = Siec([6, 2])
    macierz = torch.zeros(6, 2)
    macierz[3, 0], macierz[1, 0] = sila_skretu, -sila_skretu  # czujniki w lewo i w prawo
    macierz[5, 1] = -25.0  # im szybciej, tym mniej gazu
    return siec, torch.cat([macierz.flatten(), torch.tensor([0.0, 12.0])])[None]


def losowe(ile, ziarno=0):
    siec = Siec([6, 8, 2])
    return siec, siec.losowe_wagi(ile, torch.Generator().manual_seed(ziarno))


def test_tor_jest_petla_o_stalej_dlugosci(tory):
    odcinki = (tory.srodek.roll(-1, 1) - tory.srodek).norm(dim=2)
    assert tory.srodek.shape == (6, DLUGOSC, 2)
    assert odcinki.min() > 0.9 and odcinki.max() < 1.05
    assert torch.equal(tory.srodek, Tory(6, 7).srodek)


def test_tory_skrecaja_w_obie_strony_i_nie_za_ostro(tory):
    a = tory.srodek - tory.srodek.roll(3, 1)
    b = tory.srodek.roll(-3, 1) - tory.srodek
    skret = torch.atan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1))
    assert (3 / skret.abs().max()) >= NAJOSTRZEJSZY - 0.1
    obroty = (skret.sum(dim=1) / (3 * 2 * torch.pi)).round().tolist()
    assert obroty == [1, -1, 1, -1, 1, -1]


def test_mapa_zna_krawedzie_i_miejsce_na_okrazeniu(tory):
    tor = torch.arange(6)
    x, y = tory.srodek[:, 100].T
    assert torch.allclose(tory.do_krawedzi(x, y, tor), torch.tensor(POL_SZEROKOSCI), atol=0.6)
    assert (tory.metr(x, y, tor) - 100).abs().max() <= 1
    assert (tory.do_krawedzi(torch.zeros(6), torch.full((6,), 79.0), tor) < 0).all()


def test_czujniki_mierza_odleglosc_do_krawedzi(tory):
    siec, wagi = losowe(1)
    widok = przejedz(siec, wagi, tory).obserwacje[0, 0, :, :5] * ZASIEG
    # Na starcie autko stoi na środku, więc do obu boków ma po ok. 5 metrów.
    assert torch.allclose(widok[:, [0, 4]], torch.tensor(POL_SZEROKOSCI), atol=1.5)
    assert (widok[:, 2] > widok[:, 0]).all()


def test_rozsadny_kierowca_dojezdza_do_mety(tory):
    jazda = przejedz(*kierowca(8.0), tory)
    assert (jazda.wynik == 1).all()
    # Skręcanie w złą stronę kończy się szybko.
    assert przejedz(*kierowca(-8.0), tory).wynik.max() < 0.3


def test_po_wypadnieciu_autko_stoi(tory):
    jazda = przejedz(*losowe(20), tory)
    for siec, tor in (jazda.wynik < 1).nonzero().tolist():
        ruchy = int(jazda.trwa[:, siec, tor].sum())
        assert not jazda.trwa[ruchy:, siec, tor].any()
        trasa = jazda.trasa[ruchy - 1 :, siec, tor]
        assert (trasa == trasa[0]).all()


def test_wynik_nie_zalezy_od_innych_autek(tory):
    siec, wagi = losowe(10)
    razem = przejedz(siec, wagi, tory).wynik
    osobno = torch.cat([przejedz(siec, w[None], tory).wynik for w in wagi])
    assert torch.allclose(razem, osobno, atol=0.02)


@pytest.mark.parametrize("punkty", ["droga", "koniec", "meta"])
def test_suma_punktow_to_wynik_jazdy(punkty):
    zadanie = ZADANIA[f"autko_{punkty}"](3)
    for siec, wagi in (losowe(10), kierowca(8.0)):
        jazda = przejedz(siec, wagi, zadanie.tory)
        razem = zadanie.punkty(jazda).sum(dim=0)
        assert torch.allclose(1 - razem.clamp(0, 1).mean(dim=1), zadanie.blad(jazda), atol=1e-4)
        if punkty != "droga":
            assert (zadanie.punkty(jazda)[:-1] == 0).all()


def test_egzamin_jest_na_innych_torach_niz_nauka():
    a, b = Autko(0), Autko(1)
    ile = a.NAUKA
    assert not torch.equal(a.wszystkie.srodek[:ile], b.wszystkie.srodek[:ile])
    assert torch.equal(a.wszystkie.srodek[ile:], b.wszystkie.srodek[ile:])  # ten sam egzamin
    odleglosci = (a.wszystkie.srodek[:, None] - a.wszystkie.srodek[None]).abs().sum((2, 3))
    assert (odleglosci.fill_diagonal_(1) > 0).all()  # żaden tor się nie powtarza


@pytest.mark.parametrize("metoda", ["reinforce", "ga"])
def test_autko_uczy_sie_jezdzic(metoda):
    siec, zadanie = Siec([6, 8, 2]), Autko(0)
    przebieg = list(METODY[metoda](siec, zadanie, 1000, torch.Generator().manual_seed(0)))
    ewaluacje, _, wagi = przebieg[-1]
    assert ewaluacje == 1000
    assert zadanie.trafnosc(siec, wagi)[1] > 0.6
    assert zadanie.trafnosc(siec, przebieg[0][2])[1] < 0.5


def test_gradient_bez_zadnych_punktow_stoi_w_miejscu():
    siec, zadanie = Siec([6, 8, 2]), ZADANIA["autko_meta"](0)
    przebieg = list(METODY["reinforce"](siec, zadanie, 100, torch.Generator().manual_seed(0)))
    assert przebieg[-1][1] == 1  # nikt nie dojechał
    assert torch.equal(przebieg[0][2], przebieg[-1][2])


def test_losowanie_pamieta_najlepsza_siec():
    siec, zadanie = Siec([6, 8, 2]), Autko(0)
    przebieg = list(METODY["losowanie"](siec, zadanie, 300, torch.Generator().manual_seed(0)))
    bledy = [blad.item() for _, blad, _ in przebieg]
    assert bledy == sorted(bledy, reverse=True)
    assert torch.isclose(zadanie.ocen(siec, przebieg[-1][2])[0], przebieg[-1][1], atol=0.02)


def test_porownanie_przepisuje_ewolucje_do_punktow_na_koncu():
    config = {
        "siec": [6, 4, 2], "budzet": 100, "powtorzenia": 2, "zapis_co": 50, "probka_czasu": 50,
        "prog": 0.9, "punkty": {"droga": ["reinforce", "ga"], "koniec": ["reinforce"]},
        "strojenie": {
            "ziarna": [100],
            "metody": {
                "reinforce": {"krok_uczenia": [0.01, 0.1]}, "ga": {"sila_mutacji": [0.1, 0.3]},
            },
            "stale": {"ga": {"turniej": 2}},
        },
    }
    wyniki, strojenie, tabela, testy, ustawienia, wagi = uruchom_jazde(config)
    assert strojenie["wybrane"].sum() == 3  # po jednym na każdą naukę
    assert len(tabela) == 4 and tabela["do_mety"].between(0, 1).all()
    assert list(testy["punkty"]) == ["droga", "koniec"]
    assert ustawienia["droga", "ga"] == ustawienia["koniec", "ga"]
    assert ustawienia["droga", "ga"]["turniej"] == 2
    ga = wyniki[wyniki["metoda"] == "ga"]
    droga, koniec = (ga[ga["punkty"] == p].drop(columns="punkty") for p in ("droga", "koniec"))
    pd.testing.assert_frame_equal(droga.reset_index(drop=True), koniec.reset_index(drop=True))
    assert torch.equal(wagi["droga", "ga", 1], wagi["koniec", "ga", 1])


def test_kolejnosc_punktow_w_ustawieniach_nie_zmienia_wynikow():
    config = {
        "siec": [6, 4, 2], "budzet": 100, "powtorzenia": 1, "zapis_co": 50, "probka_czasu": 50,
        "prog": 0.9, "punkty": {"meta": ["ga"], "koniec": ["reinforce"], "droga": ["ga"]},
        "strojenie": {
            "ziarna": [100],
            "metody": {"reinforce": {"krok_uczenia": [0.01]}, "ga": {"sila_mutacji": [0.3]}},
        },
    }
    wyniki, *_, wagi = uruchom_jazde(config)
    assert list(wyniki["punkty"].unique()) == ["droga", "koniec", "meta"]
    assert torch.equal(wagi["koniec", "ga", 0], wagi["droga", "ga", 0])
    assert not torch.equal(wagi["koniec", "ga", 0], wagi["meta", "ga", 0])


def test_same_punkty_na_koncu_tez_dzialaja():
    config = {
        "siec": [6, 4, 2], "budzet": 100, "powtorzenia": 1, "zapis_co": 50, "probka_czasu": 50,
        "prog": 0.9, "punkty": {"koniec": ["reinforce"]},
        "strojenie": {"ziarna": [100], "metody": {"reinforce": {"krok_uczenia": [0.01]}}},
    }
    wyniki, *_ = uruchom_jazde(config)
    assert list(wyniki["metoda"].unique()) == ["reinforce"]


# --- Strona ---


@pytest.fixture
def osobne_foldery(tmp_path, monkeypatch):
    """Testy nie mogą ruszać tego, co zapisał użytkownik."""
    monkeypatch.setattr(zapis, "FOLDER", tmp_path / "sieci")
    monkeypatch.setattr(podglad_jazdy, "FOLDER", tmp_path / "autko")
    monkeypatch.setattr(hodowla, "FOLDER", tmp_path / "hodowla")


def test_podglad_uczy_tak_samo_jak_porownanie_i_daje_sie_wczytac(osobne_foldery):
    opis = podglad_jazdy.nauka("droga", "es", 200, 5)
    *_, (ewaluacje, stan) = podglad_jazdy.ucz_z_podgladem(opis)
    siec, zadanie = Siec(opis["warstwy"]), Autko(5)
    zwykle = METODY["es"](
        siec, zadanie, 200, torch.Generator().manual_seed(5), **opis["ustawienia"]
    )
    najlepsza = min(zwykle, key=lambda krok: zadanie.blad_walidacji(siec, krok[2]))[2]
    assert ewaluacje == 200 and torch.equal(stan["najlepsza"], najlepsza)
    assert {len(wagi) for wagi in stan["autka"].values()} == {50}

    assert podglad_jazdy.wczytaj(opis) is None
    podglad_jazdy.zapisz(opis, stan)
    assert podglad_jazdy.wczytaj(opis)["historia"] == stan["historia"]
    podglad_jazdy.plik(opis).write_bytes(b"to nie jest siec")
    assert podglad_jazdy.wczytaj(opis) is None


def test_dla_ewolucji_punkty_na_koncu_to_ta_sama_nauka():
    nauka = podglad_jazdy.nauka
    assert nauka("koniec", "ga", 500, 0) == nauka("droga", "ga", 500, 0)
    assert nauka("koniec", "reinforce", 500, 0) != nauka("droga", "reinforce", 500, 0)


def test_trasa_konczy_sie_tam_gdzie_jazda(tory):
    jeden = Tory(1, 7)
    siec, wagi = kierowca(8.0)
    (autko,) = podglad_jazdy.przejazdy(siec.warstwy, wagi, jeden)
    jazda = przejedz(siec, wagi, jeden)
    assert autko["wynik"] == 1
    assert autko["t"][-2:] == (jazda.trasa[-1, 0, 0] * 10).round().int().tolist()
    assert autko["czas"] == pytest.approx(len(jazda.trasa) / 10)


def test_zakladka_uczy_autka_i_pamieta_je(osobne_foldery):
    def otworz():
        return AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()

    def przycisk(strona, klucz):
        return next(b for b in strona.button if b.key == klucz or b.label == klucz)

    def budzet(strona):
        return next(s for s in strona.select_slider if 500 in s.options or "500" in s.options)

    def metody_w_tabeli(strona):
        return next(len(t.value) for t in strona.table if "Meta" in t.value)

    strona = otworz()
    budzet(strona).set_value(500).run()
    przycisk(strona, "start_autka").click().run()
    assert not strona.exception
    assert metody_w_tabeli(strona) == 4
    assert len(list(podglad_jazdy.FOLDER.glob("*.pt"))) == 4

    strona = otworz()  # po ponownym otwarciu nie trzeba uczyć
    budzet(strona).set_value(500).run()
    assert metody_w_tabeli(strona) == 4
    przycisk(strona, "Wylosuj inny tor").click().run()
    assert not strona.exception
    assert strona.session_state["tor_wyscigu"] == 1
