"""Sprawdza liczenie na wielu rdzeniach: wynik ma być ten sam, zmienia się tylko czas."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from src.metody import METODY
from src.rdzenie import PodzielonaOcena, uruchom_rdzenie
from src.siec import Siec
from src.wykresy import wykres_przyspieszenia
from src.zadania.iris import Iris


@pytest.mark.parametrize("metoda", ["ga", "es"])
def test_podzial_na_rdzenie_nie_zmienia_wyniku(metoda):
    siec, zadanie, wagi = Siec([4, 8, 3]), Iris(), []
    with ThreadPoolExecutor(3) as pula:
        for z in (zadanie, PodzielonaOcena(zadanie, pula, 3)):
            przebieg = METODY[metoda](siec, z, 1000, torch.Generator().manual_seed(0))
            *_, (_, _, koncowe) = przebieg
            wagi.append(koncowe)
    assert torch.allclose(*wagi, atol=1e-5)


def test_pomiar_daje_tabele_i_wykres(tmp_path):
    config = {
        "rdzenie": [1, 2], "powtorzenia": 2, "metody": ["adam", "ga"],
        "sieci": [{"nazwa": "Iris", "zadanie": "iris", "siec": [4, 8, 3], "probka": 100}],
    }
    przed = torch.get_num_threads()
    pomiary, tabela = uruchom_rdzenie(config)
    assert len(pomiary) == 8 and len(tabela) == 4
    assert (tabela["czas_1000_s"] > 0).all()
    assert (tabela[tabela["rdzenie"] == 1]["przyspieszenie"] == 1).all()
    assert torch.get_num_threads() == przed
    wykres_przyspieszenia(tabela, "test", tmp_path / "przyspieszenie.png")
    assert (tmp_path / "przyspieszenie.png").exists()
