"""Sprawdza NEAT: sieć o dowolnej budowie, mutacje, krzyżowanie i całe porównanie."""

import random

import pytest
import torch
import yaml

from run import porownanie_neat
from src.metody import METODY
from src.metody.neat import dodaj_neuron, dodaj_polaczenie, odleglosc, skrzyzuj
from src.siec import Siec
from src.siec_neat import SiecNeat
from src.zadania.iris import Iris
from src.zadania.xor import Xor


def generator(ziarno=0):
    return torch.Generator().manual_seed(ziarno)


def genom_z_sieci(wagi):
    """Zwykła sieć 2-4-1 przepisana na genom: wejścia 0-1, stała 2, wyjście 3, ukryte 4-7."""
    w = wagi.tolist()
    genom = {(skad, 4 + n): (w[skad * 4 + n], True) for skad in range(2) for n in range(4)}
    genom |= {(2, 4 + n): (w[8 + n], True) for n in range(4)}
    genom |= {(4 + n, 3): (w[12 + n], True) for n in range(4)}
    return genom | {(2, 3): (w[16], True)}


def test_zwykla_siec_zapisana_jako_genom_liczy_to_samo():
    zwykla, neat = Siec([2, 4, 1]), SiecNeat([2, 4, 1])
    wagi = torch.randn(3, 17, generator=generator())
    x = torch.randn(6, 2, generator=generator(1))
    zapis = neat.koduj([genom_z_sieci(w) for w in wagi])
    assert torch.allclose(neat.policz(zapis, x), zwykla.policz(wagi, x), atol=1e-6)
    assert neat.ile_wag(zapis).tolist() == [17] * 3
    assert neat.ile_ukrytych(zapis) == 4


def test_wylaczone_i_martwe_polaczenia_sie_nie_licza():
    neat = SiecNeat([2, 1])
    genom = {
        (0, 3): (1.0, True), (1, 3): (5.0, False),  # drugie wejście jest odłączone
        (0, 4): (1.0, True),                        # neuron 4 do niczego nie prowadzi
        (5, 3): (1.0, True),                        # do neuronu 5 nic nie dochodzi
    }
    zapis = neat.koduj([genom])
    assert neat.ile_wag(zapis).item() == 1 and neat.ile_ukrytych(zapis) == 0
    assert neat.policz(zapis, torch.tensor([[2.0, 7.0]])).item() == 2


def test_nowe_neurony_i_polaczenia_nigdy_nie_robia_petli():
    neat, los = SiecNeat([3, 2]), random.Random(0)
    podzialy, genom = {}, {(s, d): (0.5, True) for s in range(4) for d in (4, 5)}
    for _ in range(60):
        przed = set(genom)
        dodaj_neuron(genom, neat, podzialy, los)
        dodaj_polaczenie(genom, neat, los)
        assert przed < set(genom)
        assert all(skad not in (4, 5) and dokad > 3 for skad, dokad in genom)
    # Pętla zawiesiłaby układanie neuronów albo zgubiła część połączeń.
    ukryte = {n for klucz in genom for n in klucz if n > 5}
    assert neat.ile_ukrytych(neat.koduj([genom])) == len(ukryte) == 60


def test_ten_sam_podzial_daje_ten_sam_neuron():
    neat, podzialy = SiecNeat([1, 1]), {}
    a, b = {(0, 2): (0.5, True)}, {(0, 2): (0.7, True)}
    dodaj_neuron(a, neat, podzialy, random.Random(0))
    dodaj_neuron(b, neat, podzialy, random.Random(1))
    assert a.keys() == b.keys() == {(0, 2), (0, 3), (3, 2)}
    assert a[0, 2] == (0.5, False) and a[0, 3] == (1.0, True) and a[3, 2] == (0.5, True)


def test_dziecko_ma_budowe_lepszego_rodzica():
    lepszy = {(0, 3): (1.0, True), (1, 3): (1.0, True), (0, 4): (1.0, True)}
    gorszy = {(0, 3): (-1.0, True), (1, 3): (-1.0, False), (1, 5): (-1.0, True)}
    dzieci = [skrzyzuj(lepszy, gorszy, random.Random(n)) for n in range(200)]
    assert all(d.keys() == lepszy.keys() and d[0, 4] == (1.0, True) for d in dzieci)
    assert {d[0, 3][0] for d in dzieci} == {1.0, -1.0}
    wylaczone = sum(not d[1, 3][1] for d in dzieci) / len(dzieci)
    assert 0.65 < wylaczone < 0.85  # w pracy o NEAT: 75%


def test_odleglosc_liczy_inne_polaczenia_i_roznice_wag():
    a = {(0, 3): (1.0, True), (1, 3): (1.0, True)}
    b = {(0, 3): (2.0, True), (0, 4): (1.0, True), (4, 3): (1.0, True)}
    assert odleglosc(a, a) == 0
    assert odleglosc(a, b) == pytest.approx(3 + 0.4 * 1.0)


@pytest.mark.parametrize("ziarno", [0, 1])
def test_neat_rozwiazuje_xor_i_da_sie_go_powtorzyc(ziarno):
    neat, zadanie = SiecNeat([2, 1]), Xor()
    przebiegi = [
        list(METODY["neat"](neat, zadanie, 5000, generator(ziarno))) for _ in range(2)
    ]
    assert [e for e, *_ in przebiegi[0]] == list(range(50, 5001, 50))
    bledy = [blad.item() for _, blad, _ in przebiegi[0]]
    assert bledy == sorted(bledy, reverse=True)  # najlepsza sieć nigdy nie ginie
    assert torch.equal(przebiegi[0][-1][2], przebiegi[1][-1][2])
    assert zadanie.trafnosc(neat, przebiegi[0][-1][2])[1] == 1
    assert neat.ile_ukrytych(przebiegi[0][-1][2]) >= 1  # bez ukrytych XOR jest niemożliwy


def test_cale_porownanie_neat(tmp_path):
    """Od gotowego porównania przez NEAT aż do tabel i wykresów."""
    import pandas as pd

    from src.skalowalnosc import uruchom_strojone

    wzor = {
        "tytul": "Iris: próba", "zadanie": "iris", "siec": [4, 3, 3], "budzet": 200,
        "zapis_co": 50, "powtorzenia": 3, "prog": 0.9, "probka_czasu": 50,
        "strojenie": {"ziarna": [100], "metody": {"ga": {"sila_mutacji": [0.1]}}},
    }
    folder, results = tmp_path / "porownania" / "e2_neat", tmp_path / "results"
    for sciezka in (folder, folder.parent / "e2_iris", results / "e2_iris", results / "e2_neat"):
        sciezka.mkdir(parents=True)
    wyniki, _, podsumowanie, _ = uruchom_strojone(wzor)
    wyniki.to_csv(results / "e2_iris" / "przebieg.csv", index=False)
    podsumowanie.to_csv(folder.parent / "e2_iris" / "podsumowanie.csv", index=False)
    (folder.parent / "e2_iris" / "config.yaml").write_text(yaml.safe_dump(wzor))

    config = {"tytul": "NEAT", "porownania": ["e2_iris"], "neat": {"sila_mutacji": [0.1, 0.3]}}
    porownanie_neat(config, folder, results / "e2_neat")
    rozmiary = pd.read_csv(folder / "rozmiary.csv")
    linia = pd.read_csv(folder / "podsumowanie.csv").iloc[0]
    assert linia["wagi"] == rozmiary["wagi"].median() and linia["wagi_recznej_sieci"] == 27
    wagi = torch.load(results / "e2_neat" / "wagi.pt", weights_only=True)["e2_iris", 1]
    przebieg = pd.read_csv(results / "e2_neat" / "przebieg.csv")
    swoje = przebieg[przebieg["ziarno"] == 1]
    wybrany = swoje.loc[swoje["blad_wal"].idxmin()]
    assert Iris(1).trafnosc(SiecNeat([4, 3]), wagi)[1] == pytest.approx(wybrany["trafnosc"])
    testy = pd.read_csv(folder / "statystyka.csv")
    assert set(testy[["metoda_a", "metoda_b"]].iloc[0]) == {"neat", "ga"}
    for wykres in ("rozmiar.png", "trafnosc.png", "sieci.png"):
        assert (folder / wykres).exists()
