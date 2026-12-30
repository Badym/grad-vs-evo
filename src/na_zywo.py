"""Uczenie krok po kroku, do pokazywania w interfejsie."""

import torch

from src.metody import METODY

KLATKI = 40


def ucz_na_zywo(siec, zadanie, metody, budzet, ziarno, ustawienia=None, momenty=None):
    """Uczy kilka metod równolegle i co chwilę zwraca (yield) ich aktualny stan.

    Wszystkie metody dostają te same dane i są zatrzymywane po tej samej
    liczbie ewaluacji, więc na ekranie widać uczciwy wyścig.
    `ustawienia` to np. {"ga": {"sila_mutacji": 0.03}}, a `momenty` to liczby ewaluacji,
    po których pokazać stan (wielokrotności 50; domyślnie ok. 40 równych odstępów).
    """
    przebiegi = {
        metoda: METODY[metoda](
            siec, zadanie, budzet, torch.Generator().manual_seed(ziarno),
            **(ustawienia or {}).get(metoda, {}),
        )
        for metoda in metody
    }
    co_ile = max(50, round(budzet / KLATKI / 50) * 50)

    for granica in momenty or range(co_ile, budzet + 1, co_ile):
        stan = {}
        for metoda, przebieg in przebiegi.items():
            for ewaluacje, blad, wagi in przebieg:
                if ewaluacje >= granica:
                    break
            ucz, test = zadanie.trafnosc(siec, wagi)
            stan[metoda] = {
                "blad": blad.item(), "ucz": ucz, "test": test, "wagi": wagi.clone(),
            }
        yield granica, stan
