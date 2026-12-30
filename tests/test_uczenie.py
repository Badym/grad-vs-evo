"""Sprawdza, czy sieć liczy dobrze i czy obie metody rozwiązują proste zadania."""

import itertools

import numpy as np
import pandas as pd
import pytest
import torch

import run
from src.doliczanie import uruchom_brakujace
from src.eksperyment import opis_uruchomienia, podsumuj, uruchom
from src.metody import METODY, WSPOLNA_SIEC
from src.siec import Siec
from src.skalowalnosc import uruchom_skalowalnosc, uruchom_strojone, wybrane_ustawienia
from src.statystyka import _holm, porownaj_metody, porownaj_na_zbiorach
from src.wykresy import wykres_bledu, wykres_miejsc
from src.zadania import ZADANIA
from src.zadania.iris import Iris
from src.zadania.ksiezyce import Ksiezyce
from src.zadania.parzystosc import Parzystosc
from src.zadania.xor import Xor
from src.zbiorcze import uruchom_zbiorcze


def generator(ziarno=0):
    return torch.Generator().manual_seed(ziarno)


def test_liczba_wag():
    assert Siec([2, 4, 1]).liczba_wag == 17


def test_siec_liczy_tak_samo_jak_pytorch():
    siec = Siec([2, 4, 1])
    wagi = siec.losowe_wagi(3, generator())
    x = Xor().x
    for nr in range(3):
        w = wagi[nr]
        wzor = torch.nn.Sequential(
            torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)
        )
        with torch.no_grad():
            wzor[0].weight.copy_(w[:8].reshape(2, 4).T)
            wzor[0].bias.copy_(w[8:12])
            wzor[2].weight.copy_(w[12:16].reshape(4, 1).T)
            wzor[2].bias.copy_(w[16:17])
            assert torch.allclose(siec.policz(wagi, x)[nr], wzor(x), atol=1e-6)


def wejsciowe(siec):
    """Ile pierwszych wag należy do warstwy przed włącznikami."""
    return siec.warstwy[0] * siec.warstwy[1] + siec.warstwy[1]


def test_wlacznik_daje_tylko_dwie_wartosci():
    siec = Siec([2, 5, 5], "skok")
    wagi = siec.losowe_wagi(1, generator())
    # Warstwa wyjściowa przepisuje neurony ukryte bez zmian.
    wagi[:, wejsciowe(siec) :] = torch.cat([torch.eye(5).flatten(), torch.zeros(5)])
    wyjscia = siec.policz(wagi, Ksiezyce().x)
    assert set(wyjscia.unique().tolist()) == {-1.0, 1.0}
    assert torch.equal(wyjscia, siec.policz(wagi, Ksiezyce().x, zastepczy=True))


@pytest.mark.parametrize("zastepczy", [False, True])
def test_prawdziwy_gradient_nie_przechodzi_przez_wlacznik(zastepczy):
    siec, zadanie = Siec([2, 8, 1], "skok"), Ksiezyce()
    wagi = siec.losowe_wagi(1, generator()).requires_grad_()
    zadanie.blad(siec.policz(wagi, zadanie.x, zastepczy))[0].backward()
    przed, za = wagi.grad[0].split([wejsciowe(siec), siec.liczba_wag - wejsciowe(siec)])
    assert za.abs().sum() > 0
    assert (przed.abs().sum() > 0) == zastepczy


def test_wlasny_wzor_na_gradient_zastepczy():
    # Dla y = a * skok(w * x + b) + c i y > 0: dy/dw = a * (1 - tanh^2(w*x + b)) * x.
    siec, x = Siec([1, 1, 1], "skok"), torch.tensor([[2.0]])
    wagi = torch.tensor([[0.3, 0.1, 1.5, 0.2]], requires_grad=True)
    siec.policz(wagi, x, zastepczy=True).sum().backward()
    pochodna = 1.5 * (1 - torch.tanh(torch.tensor(0.7)) ** 2)
    assert torch.allclose(wagi.grad[0], torch.stack([pochodna * 2, pochodna, *torch.ones(2)]))


def test_przy_plynnych_neuronach_gradient_zastepczy_to_zwykly_gradient():
    wyniki = [
        list(METODY[m](Siec([2, 4, 1]), Xor(), 200, generator()))[-1][2]
        for m in ("adam", "adam_zastepczy")
    ]
    assert torch.equal(*wyniki)


def test_blad_jest_maly_dla_dobrych_odpowiedzi():
    dobre = torch.tensor([[[-9.0], [9.0], [9.0], [-9.0]]])
    assert Xor().blad(dobre).item() < 0.001 < Xor().blad(-dobre).item()


def test_trafnosc_liczy_poprawne_odpowiedzi():
    # Same zera: sieć zawsze odpowiada "0", czyli dobrze w połowie przypadków.
    siec = Siec([2, 4, 1])
    zera = torch.zeros(1, siec.liczba_wag)
    assert Xor().trafnosc(siec, zera) == (0.5, 0.5)
    assert Ksiezyce().trafnosc(siec, zera) == (0.5, 0.5)


def test_ksiezyce_maja_osobne_dane_testowe():
    zadanie = Ksiezyce()
    czesci = [zadanie.x, zadanie.x_wal, zadanie.x_test]
    assert [len(x) for x in czesci] == [200, 200, 1000]
    for a, b in itertools.combinations(czesci, 2):
        assert not (a[:, None] == b[None]).all(dim=2).any()
    assert torch.equal(zadanie.x, Ksiezyce().x)
    assert not torch.equal(zadanie.x, Ksiezyce(1).x)


def test_parzystosc_to_wszystkie_uklady_i_poprawne_odpowiedzi():
    zadanie = Parzystosc()
    assert len(zadanie.x.unique(dim=0)) == 32
    assert zadanie.x.shape == (32, Parzystosc.WEJSCIA)
    for x, y in zip(zadanie.x.tolist(), zadanie.y[:, 0].tolist()):
        assert y == (x.count(1.0) % 2 == 1)


def test_sgd_robi_krok_dokladnie_wedlug_gradientu():
    siec, zadanie = Siec([2, 4, 1]), Xor()
    (_, _, przed), (_, _, po) = itertools.islice(
        METODY["sgd"](siec, zadanie, 10, generator(), krok_uczenia=0.5), 2
    )
    wagi = przed.clone().requires_grad_()
    zadanie.blad(siec.policz(wagi, zadanie.x))[0].backward()
    assert torch.allclose(po, przed - 0.5 * wagi.grad)


def test_rozbiegajaca_sie_nauka_nie_psuje_wyboru_sieci():
    """Przy zbyt dużym kroku błąd ucieka, ale zostaje sieć z najlepszego egzaminu."""
    config = {
        "zadanie": "iris", "siec": [4, 8, 3], "budzet": 300, "powtorzenia": 1,
        "zapis_co": 1, "metody": {"sgd": {"krok_uczenia": 1e38}},
    }
    wyniki, _, wagi = uruchom(config)
    assert not np.isfinite(wyniki["blad_wal"]).all()
    egzamin = Iris(0).blad_walidacji(Siec([4, 8, 3]), wagi["sgd", 0])
    assert egzamin == wyniki["blad_wal"].min()


def test_iris_jest_dzielony_rowno_i_bez_powtorzen():
    zadanie = Iris(5)
    numery = torch.cat(list(zadanie.numery.values()))
    assert sorted(numery.tolist()) == list(range(150))
    for y, ile in ((zadanie.y, 30), (zadanie.y_wal, 10), (zadanie.y_test, 10)):
        assert y.bincount().tolist() == [ile] * 3
    assert torch.allclose(zadanie.x.mean(dim=0), torch.zeros(4), atol=1e-5)
    assert torch.allclose(zadanie.x.std(dim=0), torch.ones(4), atol=1e-5)
    assert not torch.equal(Iris(5).numery["test"], Iris(6).numery["test"])


@pytest.mark.parametrize("nazwa", ["iris", "wine", "cancer", "cyfry"])
def test_opis_zadania_pasuje_do_danych(nazwa):
    zadanie = ZADANIA[nazwa]()
    assert zadanie.surowe.shape[1] == zadanie.WEJSCIA == len(zadanie.CECHY)
    klasy = torch.cat([zadanie.y, zadanie.y_wal, zadanie.y_test]).unique()
    assert len(klasy) == zadanie.WYJSCIA == len(zadanie.KLASY)
    numery = torch.cat(list(zadanie.numery.values()))
    assert sorted(numery.tolist()) == list(range(len(zadanie.surowe)))


def test_cyfry_maja_jasnosc_od_0_do_1():
    zadanie = ZADANIA["cyfry"]()
    assert zadanie.x.min() == 0 and zadanie.x.max() == 1


def test_strojenie_wybiera_najmniejszy_blad_walidacji():
    config = {
        "zadanie": "iris", "ukryte": [2, 4], "budzet": 500, "zapis_co": 50,
        "powtorzenia": 2, "prog": 0.9,
        "strojenie": {
            "ziarna": [100],
            "metody": {
                "adam": {"krok_uczenia": [1e-6, 0.01]}, "ga": {"sila_mutacji": [1e-6, 0.3]},
            },
        },
    }
    wyniki, strojenie, podsumowanie, _ = uruchom_skalowalnosc(config)
    # Ustawienia bliskie zera prawie nie uczą, więc nie mogą wygrać.
    assert set(strojenie[strojenie["wybrane"]]["wartosc"]) == {0.01, 0.3}
    assert strojenie["wybrane"].sum() == 4
    assert len(podsumowanie) == 4
    assert set(wyniki["ziarno"]) == {0, 1}
    assert podsumowanie["wagi"].tolist() == [19, 19, 35, 35]


def test_strojone_porownanie_zwraca_wagi_zgodne_z_wynikami():
    config = {
        "zadanie": "iris", "siec": [4, 6, 5, 3], "budzet": 500, "zapis_co": 50,
        "powtorzenia": 2, "prog": 0.9,
        "strojenie": {
            "ziarna": [100],
            "metody": {
                "adam": {"krok_uczenia": [1e-6, 0.01]}, "es": {"krok_uczenia": [1e-6, 0.1]},
            },
        },
    }
    wyniki, strojenie, podsumowanie, wagi = uruchom_strojone(config)
    assert wybrane_ustawienia(strojenie) == {"adam": {"krok_uczenia": 0.01}, "es": {"krok_uczenia": 0.1}}
    assert podsumowanie["wagi"].tolist() == [83, 83]
    assert len(wagi) == 4
    for (metoda, ziarno), w in wagi.items():
        dane = wyniki[(wyniki["metoda"] == metoda) & (wyniki["ziarno"] == ziarno)]
        wybrany = dane.loc[dane["blad_wal"].idxmin()]
        assert Iris(ziarno).trafnosc(Siec([4, 6, 5, 3]), w)[1] == wybrany["trafnosc"]


@pytest.mark.parametrize(
    "licz, siec",
    [(uruchom_strojone, {"siec": [4, 3, 3]}), (uruchom_skalowalnosc, {"ukryte": [2, 3]})],
)
def test_doliczanie_daje_to_samo_co_liczenie_od_nowa(licz, siec, tmp_path):
    siatki = {
        "adam": {"krok_uczenia": [0.01, 0.1]}, "sgd": {"krok_uczenia": [0.1, 1.0]},
        "ga": {"sila_mutacji": [0.1, 0.3]},
    }
    config = {
        "zadanie": "iris", "budzet": 200, "zapis_co": 50, "powtorzenia": 2, "prog": 0.9,
        "probka_czasu": 50, "strojenie": {"ziarna": [100], "metody": siatki},
    } | siec
    wzor = licz(config)
    # Udajemy, że SGD jeszcze nie było policzone.
    stary = config | {
        "strojenie": {"ziarna": [100], "metody": {m: siatki[m] for m in ("adam", "ga")}}
    }
    tabele = [t[t["metoda"] != "sgd"] for t in wzor[:3]]
    for tabela, nazwa in zip(tabele, ("przebieg", "strojenie", "podsumowanie")):
        tabela.to_csv(tmp_path / f"{nazwa}.csv", index=False)
    torch.save({k: w for k, w in wzor[3].items() if k[0] != "sgd"}, tmp_path / "wagi.pt")
    (tmp_path / "opis.json").write_text(opis_uruchomienia(stary), encoding="utf-8")

    policzone = []

    def licz_i_zapamietaj(mniejszy):
        policzone.extend(mniejszy["strojenie"]["metody"])
        return licz(mniejszy)

    wynik = uruchom_brakujace(licz_i_zapamietaj, config, tmp_path, tmp_path)
    assert policzone == ["sgd"]
    for a, b in zip(wynik[:3], wzor[:3]):
        pd.testing.assert_frame_equal(
            a.drop(columns="czas_s", errors="ignore"),
            b.drop(columns="czas_s", errors="ignore").reset_index(drop=True),
        )
    assert wynik[3].keys() == wzor[3].keys()
    assert all(torch.equal(wynik[3][k], wzor[3][k]) for k in wzor[3])
    with pytest.raises(ValueError):  # inny budżet: stare wyniki do niczego się nie nadają
        uruchom_brakujace(licz, config | {"budzet": 300}, tmp_path, tmp_path)


def test_strategia_ewolucyjna_idzie_w_strone_mniejszego_bledu():
    """Na zwykłej misce (suma kwadratów) musi dojść blisko dna, które jest w punkcie 1."""
    class Miska:
        def ocen(self, siec, wagi):  # błąd zależy wprost od wag
            return ((wagi - 1) ** 2).sum(dim=1)

    siec = Siec([2, 4, 1])
    *_, (ewaluacje, blad, wagi) = METODY["es"](siec, Miska(), 20_000, generator())
    assert ewaluacje == 20_000
    assert blad < 0.05
    assert torch.allclose(wagi, torch.ones_like(wagi), atol=0.15)


def test_rysunki_sa_tymi_samymi_danymi_co_w_pracy():
    zadanie = ZADANIA["rysunki"]()  # przy złym skrócie danych poleci błąd
    assert zadanie.surowe.shape == (10_000, 784)
    assert zadanie.y.bincount().tolist() == [600] * 10
    assert zadanie.x.min() == 0 and zadanie.x.max() == 1


def test_blad_iris_zgadza_sie_z_pytorchem():
    siec, zadanie = Siec([4, 8, 3]), Iris()
    wyjscia = siec.policz(siec.losowe_wagi(3, generator()), zadanie.x)
    wzor = [torch.nn.functional.cross_entropy(w, zadanie.y) for w in wyjscia]
    assert torch.allclose(zadanie.blad(wyjscia), torch.stack(wzor))


def test_prog_zalicza_dokladnie_90_procent():
    # Sieć zawsze odpowiada klasą 0, a 27 z 30 odpowiedzi to właśnie 0.
    siec, zadanie = Siec([4, 8, 3]), Iris()
    zadanie.y_test = torch.tensor([0] * 27 + [1] * 3)
    assert zadanie.trafnosc(siec, torch.zeros(1, siec.liczba_wag))[1] >= 0.9


def test_wykres_powstaje_gdy_nikt_nie_rozwiazal_zadania(tmp_path):
    config = {
        "zadanie": "xor", "siec": [2, 1, 1], "budzet": 100, "powtorzenia": 2,
        "zapis_co": 50, "metody": {"adam": None, "ga": None},
    }
    wyniki, _, _ = uruchom(config)
    podsumowanie = podsumuj(wyniki, prog=1.0)
    assert podsumowanie["ewaluacje_do_rozwiazania"].isna().all()
    wykres_bledu(wyniki, podsumowanie, "test", tmp_path / "blad.png")
    assert (tmp_path / "blad.png").exists()


def test_walidacja_wybiera_najlepszy_probny_egzamin():
    config = {
        "zadanie": "iris", "siec": [4, 8, 3], "budzet": 1000, "powtorzenia": 2,
        "zapis_co": 50, "metody": {"adam": None},
    }
    wyniki, _, wagi = uruchom(config)
    for ziarno, dane in wyniki.groupby("ziarno"):
        wybrany = dane.loc[dane["blad_wal"].idxmin()]
        zadanie, siec = Iris(ziarno), Siec([4, 8, 3])
        assert zadanie.blad_walidacji(siec, wagi["adam", ziarno]) == wybrany["blad_wal"]
        assert zadanie.trafnosc(siec, wagi["adam", ziarno])[1] == wybrany["trafnosc"]


@pytest.mark.parametrize("przewaga, istotna", [(0.0, False), (0.2, True)])
def test_statystyka_odroznia_przewage_od_przypadku(przewaga, istotna):
    szum = torch.randn(30, generator=generator()).mul(0.01).tolist()
    wiersze = [("adam", z, 0.1, 0.7 + przewaga + szum[z]) for z in range(30)]
    wiersze += [("ga", z, 0.1, 0.7 + szum[-z - 1]) for z in range(30)]
    wyniki = pd.DataFrame(wiersze, columns=["metoda", "ziarno", "blad_wal", "trafnosc"])
    test = porownaj_metody(wyniki, 90, 30).iloc[0]
    assert (test["p_wilcoxon"] < 0.05) == istotna
    assert (test["p_z_poprawka"] < 0.05) == istotna


@pytest.mark.parametrize("rodzaj", run.DO_DOLICZANIA)
def test_po_awarii_nie_zostaje_opis_od_starych_tabel(rodzaj, tmp_path):
    """Inaczej --dolicz uznałoby nowe tabele za policzone ze starymi ustawieniami."""
    opis = tmp_path / "opis.json"
    opis.write_text("stary")

    class PelnyDysk:
        def to_csv(self, *_, **__):
            raise OSError("brak miejsca")

    with pytest.raises(OSError):
        run.RODZAJE[rodzaj]({}, tmp_path, tmp_path, lambda *_: (PelnyDysk(),) * 3 + ({},))
    assert not opis.exists()


def test_poprawka_holma():
    # Dla p = 0,01; 0,04; 0,03: 0,01*3 = 0,03; 0,03*2 = 0,06; potem nie mniej niż 0,06.
    poprawione = _holm(pd.Series([0.01, 0.04, 0.03])).sort_index()
    assert poprawione.tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_friedman_i_nemenyi_zgadzaja_sie_z_literatura():
    # Demšar (2006), tabela 6: 4 metody na 14 zbiorach, różnica krytyczna 1,25.
    trafnosci = pd.DataFrame([[0.9, 0.8, 0.7, 0.7]] * 14, columns=list("abcd"))
    miejsca, p, krytyczna = porownaj_na_zbiorach(trafnosci)
    assert miejsca.mean().tolist() == [1, 2, 3.5, 3.5]
    assert p < 0.001
    assert krytyczna == pytest.approx(1.25, abs=0.005)


def test_zbiorczy_wynik_bierze_srednie_z_gotowych_porownan(tmp_path):
    metody = ["adam", "sgd", "ga"]
    zwykle = pd.DataFrame({"metoda": metody, "trafnosc_srednia": [0.9, 0.8, 0.7]})
    wielkosci = pd.concat([
        zwykle.assign(ukryte=8), zwykle.assign(ukryte=32, trafnosc_srednia=[0.5, 0.6, 0.5]),
    ])
    for nazwa, tabela in (("zwykle", zwykle), ("wielkosci", wielkosci)):
        (tmp_path / nazwa).mkdir()
        tabela.to_csv(tmp_path / nazwa / "podsumowanie.csv", index=False)
    zbiory = [
        {"nazwa": "A", "porownanie": "zwykle"},
        {"nazwa": "B", "porownanie": "wielkosci", "ukryte": 32},
    ]
    tabela, pary = uruchom_zbiorcze({"metody": metody, "zbiory": zbiory}, tmp_path)
    miejsca = tabela.set_index(["zbior", "metoda"])["miejsce"]
    assert miejsca["A"].tolist() == [1, 2, 3]
    assert miejsca["B"].tolist() == [2.5, 1, 2.5]
    assert pary[["metoda_a", "metoda_b"]].values.tolist() == [
        ["adam", "sgd"], ["adam", "ga"], ["sgd", "ga"],
    ]
    assert not pary["istotna"].any()  # dwa zbiory to za mało na jakikolwiek wniosek
    wykres_miejsc(tabela, pary["roznica_krytyczna"][0], "test", tmp_path / "miejsca.png")
    assert (tmp_path / "miejsca.png").exists()
    with pytest.raises(ValueError):
        uruchom_zbiorcze({"metody": [*metody, "es"], "zbiory": zbiory}, tmp_path)


@pytest.mark.parametrize(
    "metoda, ustawienia, prog",
    [
        ("adam", {"krok_uczenia": 0.01}, 1), ("sgd", {"krok_uczenia": 1.0}, 1),
        ("es", {"krok_uczenia": 0.3}, 1), ("ga", {"sila_mutacji": 0.1}, 0.8),
    ],
)
def test_metody_radza_sobie_z_parzystoscia(metoda, ustawienia, prog):
    siec, zadanie = Siec([5, 10, 1]), Parzystosc()
    *_, (_, _, wagi) = METODY[metoda](siec, zadanie, 10_000, generator(100), **ustawienia)
    assert zadanie.trafnosc(siec, wagi)[1] >= prog


def test_nowe_punkty_nie_powtarzaja_danych():
    zadanie = Ksiezyce()
    x, y = zadanie.nowe_punkty(100, 0)
    assert len(x) == len(y) == 100
    for znane in (zadanie.x, zadanie.x_test):
        assert not (x[:, None] == znane[None]).all(dim=2).any()
    assert Xor().nowe_punkty(100, 0) is None


@pytest.mark.parametrize("metoda", WSPOLNA_SIEC)
@pytest.mark.parametrize(
    "nazwa, warstwy, prog",
    [
        ("xor", [2, 4, 1], 1.0),
        ("ksiezyce", [2, 8, 1], 0.9),
        ("iris", [4, 8, 3], 0.85),
        ("wine", [13, 8, 3], 0.8),
        ("cancer", [30, 8, 2], 0.85),
    ],
)
def test_metoda_rozwiazuje_zadanie_w_budzecie(metoda, nazwa, warstwy, prog):
    siec, zadanie = Siec(warstwy), ZADANIA[nazwa]()
    przebieg = list(METODY[metoda](siec, zadanie, 5000, generator()))
    ewaluacje, blad, wagi = przebieg[-1]
    assert ewaluacje == 5000
    assert blad < przebieg[0][1]
    assert torch.isclose(zadanie.blad(siec.policz(wagi, zadanie.x))[0], blad)
    assert zadanie.trafnosc(siec, wagi)[1] >= prog


@pytest.mark.parametrize("metoda", WSPOLNA_SIEC)
def test_to_samo_ziarno_daje_ten_sam_wynik(metoda):
    def ucz():
        przebieg = METODY[metoda](Siec([2, 4, 1]), Xor(), 500, generator(7))
        return [(ewaluacje, blad.item()) for ewaluacje, blad, _ in przebieg]

    assert ucz() == ucz()


def test_bledy_najlepszego_w_ewolucji_nie_rosna():
    przebieg = METODY["ga"](Siec([2, 4, 1]), Xor(), 2000, generator())
    bledy = [blad.item() for _, blad, _ in przebieg]
    assert all(b <= a + 1e-6 for a, b in zip(bledy, bledy[1:]))
