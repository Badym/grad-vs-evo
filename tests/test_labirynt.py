"""Labirynt: czy świat robota jest uczciwy i czy nagroda za nowość robi to, co ma robić."""

from types import SimpleNamespace

import pytest
import torch

from src import podglad_labiryntu
from src.metody import METODY
from src.metody.nowosc import NowoscDrogi, NowoscKonca
from src.siec import Siec
from src.strona_labirynt import NAZWY, _mapa, _pola, _robot
from src.zadania import ZADANIA, labirynty
from src.zadania.labirynt import PROMIEN, ZASIEG, _do_sciany, _wolne
from src.zadania.labirynty import BOK, DROGA, losuj_labirynt

SIEC = Siec([7, 8, 2])


def _wagi(ile, ziarno=0):
    return SIEC.losowe_wagi(ile, torch.Generator().manual_seed(ziarno))


def _idz_za_kompasem(labirynt):
    """Gdzie można skończyć, idąc zawsze na pole, z którego jest najbliżej do mety."""
    pionowe, poziome = ({tuple(s) for s in lista} for lista in labirynt.sciany.round().tolist())

    def przejscie(a, b):
        (x, y), (x2, y2) = min(a, b), max(a, b)
        sciany, gdzie, wzdluz = (pionowe, x2, y) if x != x2 else (poziome, y2, x)
        return not any(g == gdzie and od <= wzdluz < do for g, od, do in sciany)

    def do_mety(pole):
        return labirynty.odleglosc(pole, labirynt.meta)

    konce, sprawdz = set(), [labirynt.start]
    while sprawdz:
        pole = sprawdz.pop()
        obok = [p for p in labirynty._sasiedzi(pole) if przejscie(pole, p)]
        najblizej = min(map(do_mety, obok))
        if najblizej < do_mety(pole):
            sprawdz += [p for p in obok if do_mety(p) == najblizej]  # bywa remis
        else:
            konce.add(pole)
    return konce


@pytest.mark.parametrize("pulapka", [False, True])
def test_labirynty_roznia_sie_tylko_pulapka(pulapka):
    for ziarno in range(30):
        labirynt = losuj_labirynt(ziarno, pulapka)
        assert labirynt.droga[labirynt.start] == DROGA
        assert labirynt.droga[labirynt.meta] == 0
        konce = _idz_za_kompasem(labirynt)
        assert labirynt.meta not in konce if pulapka else konce == {labirynt.meta}


def test_to_samo_ziarno_daje_ten_sam_labirynt():
    a, b = losuj_labirynt(5, True), losuj_labirynt(5, True)
    assert torch.equal(a.sciany, b.sciany) and (a.start, a.meta) == (b.start, b.meta)


@pytest.mark.parametrize("nazwa", ["labirynt_prosty", "labirynt_pulapka"])
def test_robot_nie_przechodzi_przez_sciany(nazwa):
    # Krok (0,2) jest krótszy niż szerokość robota (0,3), więc nie da się ściany przeskoczyć.
    zadanie = ZADANIA[nazwa](3)
    spacer = zadanie.przejedz(SIEC, _wagi(200) * 3)
    assert _wolne(spacer.trasa, zadanie.labirynt.sciany).all()
    assert spacer.trasa.min() >= PROMIEN - 1e-5 and spacer.trasa.max() <= BOK - PROMIEN + 1e-5


def test_czujniki_mierza_odleglosc_do_sciany():
    # Pusta sala. Robot stoi 2 pola od dolnej ściany, 1 od lewej i patrzy w prawo.
    sciany = torch.tensor([[[0.0, 0, BOK], [BOK, 0, BOK]]] * 2)
    miejsce, przod = torch.tensor([[[1.0, 2.0]]]), torch.tensor([[[1.0, 0.0]]])
    w_prawo, skos, na_wprost, _, w_lewo = _do_sciany(miejsce, przod, sciany)[0, 0].tolist()
    assert w_prawo == pytest.approx(2)
    assert skos == pytest.approx(2 * 2**0.5)
    assert na_wprost == w_lewo == ZASIEG  # dalej niż widzi


def test_populacja_liczona_naraz_daje_to_samo_co_po_jednym():
    zadanie, wagi = ZADANIA["labirynt_pulapka"](1), _wagi(20)
    osobno = torch.cat([zadanie.ocen(SIEC, wagi[i : i + 1]) for i in range(len(wagi))])
    assert torch.allclose(zadanie.ocen(SIEC, wagi), osobno, atol=1e-3)


def test_punkty_za_ruchy_sumuja_sie_do_wyniku():
    zadanie = ZADANIA["labirynt_pulapka"](0)
    spacer = zadanie.przejedz(SIEC, _wagi(30))
    razem = zadanie.punkty(spacer).sum(dim=0).mean(dim=1)
    assert torch.allclose(razem, 1 - zadanie.blad(spacer), atol=1e-4)


def test_nauka_konczy_sie_na_mecie():
    zadanie = ZADANIA["labirynt_prosty"](0)
    policzone = []

    def przebieg():
        for nr, blad in enumerate((0.8, 0.9, 0.0, 0.5), start=1):
            policzone.append(nr)
            yield nr, torch.tensor(blad), torch.tensor([[float(nr)]])

    wynik = [(e, float(b), w.item()) for e, b, w in zadanie.az_do_mety(przebieg(), 5)]
    assert policzone == [1, 2, 3]
    assert wynik == [
        (1, pytest.approx(0.8), 1), (2, pytest.approx(0.8), 1), (3, 0, 3), (4, 0, 3), (5, 0, 3),
    ]


def _spacer(konce):
    """Udaje spacery, które od razu kończą się w podanych miejscach."""
    trasa = torch.tensor(konce, dtype=torch.float32)[None, :, None]
    return SimpleNamespace(trasa=trasa, postep=torch.zeros(trasa.shape[:-1]))


def test_nowosc_konca_nagradza_samotnika_a_pamieta_najblizszego_mety():
    konce = [[1.0, 1.0]] * 5 + [[6.0, 6.0]]
    zadanie = SimpleNamespace(
        przejedz=lambda siec, wagi: _spacer(konce),
        blad=lambda spacer: torch.tensor([0.2, 0.9, 0.9, 0.9, 0.9, 0.7]),
    )
    nagroda = NowoscKonca(zadanie, sasiedzi=3)
    oceny = nagroda.ocen(None, torch.arange(6.0)[:, None])
    assert oceny.argmin() == 5  # najlepiej oceniony jest ten, który poszedł gdzie indziej
    assert nagroda.najlepsza.item() == 0 and nagroda.blad.item() == pytest.approx(0.2)
    drugi_raz = nagroda.ocen(None, torch.arange(6.0)[:, None])
    assert drugi_raz[5] > oceny[5]  # to miejsce nie jest już takie nowe


def test_nowosc_drogi_maleje_z_kazda_wizyta():
    nagroda = NowoscDrogi(SimpleNamespace())
    spacer = _spacer([[1.1, 1.1], [1.2, 1.2], [4.0, 4.0], [0.0, 0.0]])  # ostatni jest bez szumu
    pierwsze, drugie = nagroda.punkty(spacer)[0, :, 0], nagroda.punkty(spacer)[0, :, 0]
    assert pierwsze.tolist() == [1, 1, 1, 0]
    assert drugie[0] == pytest.approx(3**-0.5) and drugie[2] == pytest.approx(2**-0.5)


@pytest.mark.parametrize("metoda", ["reinforce", "reinforce_nowosc", "ga", "ga_nowosc", "es"])
def test_podglad_uczy_tak_samo_jak_porownanie(metoda):
    ustawienia = {"szum": 0.2, "krok_uczenia": 0.1} if metoda == "es" else {}
    nauka = {
        "labirynt": "pulapka", "metoda": metoda, "ustawienia": ustawienia,
        "warstwy": SIEC.warstwy, "budzet": 150, "ziarno": 4,
    }
    *_, (_, stan) = podglad_labiryntu.ucz_z_podgladem(nauka)
    zadanie = ZADANIA["labirynt_pulapka"](4)
    przebieg = METODY[metoda](SIEC, zadanie, 150, torch.Generator().manual_seed(4), **ustawienia)
    *_, (_, blad, wagi) = zadanie.az_do_mety(przebieg, 150)
    assert torch.equal(stan["najlepsza"], wagi)
    assert stan["blad"] == pytest.approx(float(blad), abs=1e-3)
    assert len(stan["konce"]) == stan["momenty"][100]["ile_koncow"] + 50


def test_strona_rysuje_robota_od_startu_i_ucina_stanie():
    labirynt = losuj_labirynt(0, False)
    meta = torch.tensor(labirynt.meta) + 0.5
    robot = _robot(torch.stack([meta - 0.6, meta, meta, meta]), labirynt)
    assert robot["wynik"] == 1 and len(robot["t"]) == 6  # start, ruch i meta
    assert robot["t"][:2] == _mapa(labirynt)["start"] and robot["t"][-2:] == _mapa(labirynt)["meta"]


def test_strona_konczy_animacje_na_dojsciu_do_mety():
    # Losowanie w tym labiryncie dochodzi do mety od razu, a inne metody nie zdążą.
    nauka = {
        "labirynt": "prosty", "metoda": "losowanie", "ustawienia": {"rozrzut": 3.0},
        "warstwy": SIEC.warstwy, "budzet": 200, "ziarno": 0,
    }
    *_, (_, doszlo) = podglad_labiryntu.ucz_z_podgladem(nauka)
    nauka |= {"metoda": "ga", "ustawienia": {"sila_mutacji": 0.03}}
    *_, (_, w_drodze) = podglad_labiryntu.ucz_z_podgladem(nauka)
    assert doszlo["do_mety"] and not w_drodze["do_mety"]

    labirynt = podglad_labiryntu.zadanie_nauki(nauka).labirynt
    stany = dict.fromkeys(NAZWY, w_drodze) | {"losowanie": doszlo}
    pola = dict(zip(NAZWY, _pola.__wrapped__([], labirynt, stany)))
    assert pola["losowanie"]["momenty"][-1]["ewaluacje"] == doszlo["do_mety"]
    assert any(a["wynik"] for a in pola["losowanie"]["momenty"][-1]["autka"])
    assert [m["ewaluacje"] for m in pola["ga"]["momenty"]] == [50, 100]
    assert len(pola["losowanie"]["konce"]) == 2 * pola["losowanie"]["momenty"][-1]["ile_koncow"]
