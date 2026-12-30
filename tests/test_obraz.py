"""Sprawdza malowanie obrazu: zadanie, porównanie i zakładkę na stronie."""

import io
from pathlib import Path

import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from src import hodowla, obrazy, podglad_jazdy, zapis
from src.metody import METODY
from src.siec import Siec
from src.zadania import ZADANIA
from src.zadania.obraz import (
    BOK,
    Buzka,
    Obraz,
    Twarz,
    TwarzWazna,
    miejsca,
    namaluj,
    ze_zdjecia,
)

GLOWNY = Path(__file__).parent.parent
NAZWY = [nazwa for nazwa in ZADANIA if nazwa.startswith("obraz_")]


@pytest.fixture
def osobne_foldery(tmp_path, monkeypatch):
    """Testy nie mogą ruszać tego, co zapisał użytkownik."""
    monkeypatch.setattr(zapis, "FOLDER", tmp_path / "sieci")
    monkeypatch.setattr(podglad_jazdy, "FOLDER", tmp_path / "autko")
    monkeypatch.setattr(hodowla, "FOLDER", tmp_path / "hodowla")
    monkeypatch.setattr(obrazy, "FOLDER", tmp_path / "obraz")


def mala_siec(ziarno=0):
    siec = Siec([10, 8, 3])
    return siec, siec.losowe_wagi(1, torch.Generator().manual_seed(ziarno))


@pytest.mark.parametrize("nazwa", NAZWY)
def test_obraz_jest_podzielony_na_trzy_osobne_czesci(nazwa):
    zadanie = ZADANIA[nazwa](0)
    assert zadanie.kolory.shape == (BOK * BOK, 3)
    assert zadanie.kolory.min() >= 0 and zadanie.kolory.max() <= 1
    assert [len(zadanie.numery[c]) for c in ("nauka", "walidacja", "test")] == [2458, 819, 819]
    assert torch.equal(zadanie.y_test, zadanie.kolory[zadanie.numery["test"]]) or "twarz" in nazwa
    wszystkie = torch.cat(list(zadanie.numery.values()))
    assert torch.equal(wszystkie.sort().values, torch.arange(BOK * BOK))
    assert not torch.equal(zadanie.numery["test"], ZADANIA[nazwa](1).numery["test"])


def test_siec_widzi_kazdy_punkt_w_innym_miejscu():
    x = miejsca(BOK)
    assert x.shape == (BOK * BOK, Obraz.WEJSCIA)
    assert len(x[:, :2].unique(dim=0)) == BOK * BOK
    assert x[0, 0] < x[1, 0] and x[0, 1] == x[1, 1]  # kolejne punkty idą w prawo
    assert x[0, 1] < x[BOK, 1]  # a kolejne wiersze w dół


def test_podobienstwo_jest_pelne_dla_idealnego_obrazu_i_zerowe_dla_plamy():
    siec, wagi = mala_siec()
    zadanie = Obraz(0, namaluj(siec, wagi).reshape(-1, 3))
    assert zadanie.trafnosc(siec, wagi) == pytest.approx((1, 1), abs=1e-4)
    assert zadanie.blad(siec.policz(wagi, zadanie.x)).item() == pytest.approx(0, abs=1e-6)
    plama = torch.zeros_like(wagi)
    plama[0, -3:] = torch.logit(zadanie.y.mean(dim=0))  # tylko średni kolor
    assert zadanie.trafnosc(siec, plama) == pytest.approx((0, 0), abs=0.01)


@pytest.mark.parametrize("pola", [2, 4, 8, 16])
def test_szachownica_ma_tyle_pol_ile_trzeba(pola):
    obraz = ZADANIA[f"obraz_szachownica_{pola}"].obraz().reshape(BOK, BOK, 3)
    zmiany_w_rzedzie = (obraz[0, 1:] != obraz[0, :-1]).any(dim=1).sum()
    assert zmiany_w_rzedzie == pola - 1
    assert len(obraz.reshape(-1, 3).unique(dim=0)) == 2
    bok_pola = BOK // pola
    assert not torch.equal(obraz[0, 0], obraz[bok_pola, 0])  # wiersze też są na przemian
    assert torch.equal(obraz[0, 0], obraz[bok_pola, bok_pola])


def test_twarz_ocenia_tylko_oczy_usmiech_i_zolte_tlo():
    zadanie = Twarz(0)
    assert 250 < len(zadanie.x_test) < 400  # tyle punktów testowych leży wewnątrz twarzy
    assert (zadanie.x_test[:, :2].norm(dim=1) < 0.7).all()
    niebieskie = (zadanie.y_test[:, 2] > 0.8).any()
    assert not niebieskie
    # Żółta plama w średnim kolorze twarzy nie dostaje nic, choć reszta obrazu się nie liczy.
    siec = Siec([10, 8, 3])
    plama = torch.zeros(1, siec.liczba_wag)
    plama[0, -3:] = torch.logit(zadanie.y_test.mean(dim=0))
    assert zadanie.trafnosc(siec, plama) == pytest.approx((0, 0), abs=0.01)


def test_wyrazistosc_mowi_czy_widac_oczy_i_usmiech():
    zadanie = Twarz(0)

    class Udawana:  # zamiast sieci: gotowe kolory punktów testowych
        def policz(self, kolory, x):
            assert torch.equal(x, zadanie.x_test)
            return torch.logit(kolory.clamp(1e-6, 1 - 1e-6))[None]

    ciemne = zadanie.y_test[:, 0] < 0.6
    assert zadanie.wyrazistosc(Udawana(), zadanie.y_test) == pytest.approx(1, abs=1e-3)
    zolta = zadanie.y_test[~ciemne].mean(dim=0).expand(len(ciemne), 3)
    assert zadanie.wyrazistosc(Udawana(), zolta) == pytest.approx(0, abs=1e-3)
    polowa = (zadanie.y_test + zolta) / 2
    assert zadanie.wyrazistosc(Udawana(), polowa) == pytest.approx(0.5, abs=0.01)


def test_wazna_twarz_zmienia_tylko_ocene_szczegolow():
    zwykla, wazna = Twarz(3), TwarzWazna(3)
    siec, wagi = mala_siec()
    assert torch.equal(zwykla.y, wazna.y)
    assert zwykla.trafnosc(siec, wagi) == wazna.trafnosc(siec, wagi)  # egzamin jest ten sam
    # Ocena to średnia ważona: ciemne punkty twarzy liczą się 10 razy, a reszta raz.
    roznice = (torch.sigmoid(siec.policz(wagi, wazna.x))[0] - wazna.y) ** 2
    ciemne = (wazna.y[:, 0] < 0.6) & (wazna.x[:, :2].norm(dim=1) < 0.7)
    razy = 1 + 9 * ciemne.float()
    oczekiwana = (roznice.mean(dim=1) * razy).sum() / razy.sum()
    assert wazna.ocen(siec, wagi).item() == pytest.approx(oczekiwana.item(), rel=1e-4)
    assert 0.3 < (razy * ciemne).sum() / razy.sum() < 0.5  # szczegóły to ok. 40% oceny


def test_blad_i_ocena_wielu_sieci_naraz():
    zadanie, siec = Buzka(0), Siec([10, 8, 3])
    wagi = siec.losowe_wagi(4, torch.Generator().manual_seed(1))
    osobno = [
        ((namaluj(siec, w[None]).reshape(-1, 3)[zadanie.numery["nauka"]] - zadanie.y) ** 2).mean()
        for w in wagi
    ]
    assert torch.allclose(zadanie.ocen(siec, wagi), torch.stack(osobno), atol=1e-5)


@pytest.mark.parametrize("metoda, budzet, prog", [("adam", 500, 0.9), ("es", 2000, 0.4)])
def test_siec_uczy_sie_malowac(metoda, budzet, prog):
    zadanie, siec = Buzka(0), Siec([10, 32, 32, 3])
    generator = torch.Generator().manual_seed(0)
    *_, (_, _, wagi) = METODY[metoda](siec, zadanie, budzet, generator, krok_uczenia=0.03)
    assert zadanie.trafnosc(siec, wagi)[1] > prog


def test_jednolity_obraz_nie_psuje_nauki():
    zadanie, (siec, wagi) = Obraz(0, torch.full((BOK * BOK, 3), 0.5)), mala_siec()
    assert zadanie.trafnosc(siec, wagi) == (0, 0)
    assert torch.isfinite(zadanie.ocen(siec, wagi)).all()


@pytest.mark.parametrize("tryb", ["RGB", "RGBA", "L", "P", "CMYK", "1"])
def test_kazde_zdjecie_zamienia_sie_na_kwadrat(tryb):
    kolory = ze_zdjecia(Image.new("RGB", (300, 90), (255, 0, 0)).convert(tryb))
    assert kolory.shape == (BOK * BOK, 3)
    assert kolory.min() >= 0 and kolory.max() <= 1


def test_przezroczyste_tlo_jest_biale_a_obrocone_zdjecie_stoi_prosto():
    assert (ze_zdjecia(Image.new("RGBA", (80, 80), (0, 0, 0, 0))) == 1).all()
    zdjecie = Image.new("RGB", (100, 100), "white")
    zdjecie.paste("black", (0, 0, 100, 50))  # góra czarna
    plik, exif = io.BytesIO(), Image.Exif()
    exif[0x0112] = 3  # telefon trzymany do góry nogami
    zdjecie.save(plik, "PNG", exif=exif)
    kolory = ze_zdjecia(Image.open(plik)).reshape(BOK, BOK, 3)
    assert kolory[:20].mean() > 0.9 and kolory[-20:].mean() < 0.1


def test_porownanie_liczy_kazdy_obraz_osobno():
    config = {
        "obrazy": ["buzka", "kwiat"], "siec": [10, 6, 3], "budzet": 100, "powtorzenia": 2,
        "zapis_co": 50, "probka_czasu": 50, "prog": 0.9,
        "strojenie": {"ziarna": [100], "metody": {"adam": {"krok_uczenia": [0.01]}}},
    }
    wyniki, strojenie, tabela, _, wagi = obrazy.uruchom_obrazy(config)
    assert list(tabela["obraz"]) == list(strojenie["obraz"]) == ["buzka", "kwiat"]
    assert set(wagi) == {(o, "adam", z) for o in ("buzka", "kwiat") for z in (0, 1)}
    ostatni = wyniki[(wyniki["obraz"] == "kwiat") & (wyniki["ziarno"] == 1)].iloc[-1]
    podobne = ZADANIA["obraz_kwiat"](1).trafnosc(Siec([10, 6, 3]), wagi["kwiat", "adam", 1])
    assert podobne[1] == pytest.approx(ostatni["trafnosc"])


def test_porownanie_twarzy_zestawia_dwie_oceny_tej_samej_metody():
    config = {
        "obrazy": ["szachownica_2", "twarz", "twarz_wazna"], "siec": [10, 6, 3], "budzet": 100,
        "powtorzenia": 3, "zapis_co": 50, "probka_czasu": 50, "prog": 0.9,
        "strojenie": {"ziarna": [100], "metody": {"adam": {"krok_uczenia": [0.01]}}},
    }
    wyniki, *_, wagi = obrazy.uruchom_obrazy(config)
    srednie, testy = obrazy.porownaj_twarze(wyniki, wagi, config)
    assert list(srednie["obraz"]) == ["twarz", "twarz_wazna"]
    assert list(testy["miara"]) == ["wyrazistosc", "podobienstwo"]
    siec = Siec([10, 6, 3])
    osobno = [Twarz(z).wyrazistosc(siec, wagi["twarz_wazna", "adam", z]) for z in range(3)]
    assert srednie["wyrazistosc"][1] == pytest.approx(sum(osobno) / 3)
    roznica = srednie["wyrazistosc"][0] - srednie["wyrazistosc"][1]
    assert testy["srednia_roznica"][0] == pytest.approx(roznica, abs=1e-6)


# --- Strona ---


def test_podglad_uczy_tak_samo_jak_porownanie_i_daje_sie_wczytac(osobne_foldery):
    opis = obrazy.nauka("buzka", 200, 3)
    klatki = list(obrazy.ucz_z_podgladem(opis))
    assert [k["ewaluacje"] for k in klatki] == [50, 100, 150, 200]
    for metoda in obrazy.METODY_OBRAZU:
        zwykle = METODY[metoda](
            Siec(opis["warstwy"]), Buzka(3), 200, torch.Generator().manual_seed(3),
            **opis["ustawienia"][metoda],
        )
        *_, (_, _, wagi) = zwykle
        assert torch.equal(klatki[-1]["stan"][metoda]["wagi"], wagi)

    assert obrazy.wczytaj(opis) is None
    obrazy.zapisz(opis, klatki)
    assert len(obrazy.wczytaj(opis)) == 4
    assert obrazy.wczytaj(obrazy.nauka("buzka", 200, 4)) is None
    obrazy.plik(opis).write_bytes(b"zepsute")
    assert obrazy.wczytaj(opis) is None


def test_wlasne_zdjecie_ma_osobny_plik_i_wraca(osobne_foldery):
    assert obrazy.ostatnie_wlasne() is None
    jasne, ciemne = torch.full((BOK * BOK, 3), 0.9), torch.full((BOK * BOK, 3), 0.1)
    a, b = (obrazy.nauka(obrazy.WLASNE, 1000, 0, kolory) for kolory in (jasne, ciemne))
    assert obrazy.plik(a) != obrazy.plik(b)
    obrazy.zapisz(a, [])
    assert torch.equal(obrazy.ostatnie_wlasne(), jasne)


def test_zakladka_uczy_malowac_i_pamieta_wlasne_zdjecie(osobne_foldery):
    def otworz():
        strona = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()
        next(r for r in strona.radio if r.label == "Obraz").set_value(obrazy.WLASNE).run()
        assert not strona.exception
        return strona

    def start(strona):
        return [b for b in strona.button if b.key == "start_obrazu"]

    strona = otworz()
    assert not start(strona)  # nic nie wgrano, więc nie ma czego uczyć
    zdjecie = io.BytesIO()
    Image.new("RGB", (120, 90), (200, 40, 40)).save(zdjecie, "PNG")
    pole = next(p for p in strona.file_uploader if p.label == "Wgraj zdjęcie")
    pole.set_value(("czerwone.png", zdjecie.getvalue(), "image/png")).run()
    next(s for s in strona.select_slider if s.key == "budzet_obrazu").set_value(1000).run()
    start(strona)[0].click().run()
    assert not strona.exception and not start(strona)
    assert len(list(obrazy.FOLDER.glob("wlasne_*.pt"))) == 1

    strona = otworz()  # po ponownym otwarciu nie trzeba wgrywać ani uczyć
    next(s for s in strona.select_slider if s.key == "budzet_obrazu").set_value(1000).run()
    assert not strona.exception and not start(strona)


def test_zakladka_pokazuje_gotowe_obrazy(osobne_foldery):
    opis = obrazy.nauka("buzka", 10000, 0)
    krotka = obrazy.nauka("buzka", 100, 0)  # te same ustawienia, tylko szybciej
    obrazy.zapisz(opis, list(obrazy.ucz_z_podgladem(krotka)))
    strona = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()
    assert not strona.exception
    assert not [b for b in strona.button if b.key == "start_obrazu"]


def test_zepsute_zdjecie_nie_psuje_strony(osobne_foldery):
    strona = AppTest.from_file(str(GLOWNY / "app.py"), default_timeout=120).run()
    next(r for r in strona.radio if r.label == "Obraz").set_value(obrazy.WLASNE).run()
    pole = next(p for p in strona.file_uploader if p.label == "Wgraj zdjęcie")
    pole.set_value(("zle.png", b"to nie jest zdjecie", "image/png")).run()
    assert not strona.exception
    assert "Nie udało się odczytać" in strona.error[0].value
