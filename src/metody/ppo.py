"""Uczenie gradientem bez klucza odpowiedzi: PPO (Schulman i in., 2017).

Ulepszona wersja REINFORCE z autka. Dwie najważniejsze różnice:
- druga sieć, krytyk, zgaduje, ile punktów robot jeszcze zdobędzie. Ruch jest dobry,
  gdy wyszło więcej, niż krytyk się spodziewał. Krytyk pomaga tylko w nauce.
- te same spacery służą do wielu małych poprawek, ale żadna nie może za bardzo
  zmienić zachowania robota.
"""

import math

import numpy as np
import torch

from src.siec import Siec

SKALA = 0.05  # krytykowi łatwiej zgadywać małe liczby


class PPO:
    def __init__(
        self, siec, generator, krok_uczenia=3e-4, roboty=16, kroki=512, paczka=256, powtorki=10,
        patrz_naprzod=0.99, wygladzanie=0.95, najwieksza_zmiana=0.2, szum=0.6,
    ):
        """patrz_naprzod: ile warte są przyszłe punkty. 0,99 to po sekundzie ok. 60%."""
        self.siec, self.generator = siec, generator
        self.roboty, self.kroki, self.paczka, self.powtorki = roboty, kroki, paczka, powtorki
        self.patrz_naprzod, self.wygladzanie = patrz_naprzod, wygladzanie
        self.najwieksza_zmiana = najwieksza_zmiana

        self.wagi = siec.losowe_wagi(1, generator)
        # Na początku robot rusza silnikami delikatnie, więc wszystko zależy od prób.
        self.wagi[:, -(siec.warstwy[-1] * (siec.warstwy[-2] + 1)) :] *= 0.01
        self.krytyk = Siec([*siec.warstwy[:-1], 1])
        self.wagi_krytyka = self.krytyk.losowe_wagi(1, generator)
        self.log_szumu = torch.full((siec.warstwy[-1],), math.log(szum))
        self.parametry = [self.wagi, self.wagi_krytyka, self.log_szumu]
        for p in self.parametry:
            p.requires_grad_()
        self.adam = torch.optim.Adam(self.parametry, lr=krok_uczenia, eps=1e-5)
        self.ida = []

    def krok(self, zadanie):
        """Zbiera spacery z losowo zmienianymi ruchami i poprawia obie sieci."""
        self._popraw(*self._zbierz(zadanie))
        return self.wagi.detach().clone()

    def _zbierz(self, zadanie):
        while len(self.ida) < self.roboty:
            self.ida.append(zadanie.nowy_robot())
        kroki, roboty = self.kroki, self.roboty
        widoki = torch.zeros(kroki, roboty, self.siec.warstwy[0])
        akcje = torch.zeros(kroki, roboty, self.siec.warstwy[-1])
        # punkty, koniec spaceru, ocena krytyka teraz i w następnej chwili
        punkty, koniec, teraz, potem = torch.zeros(4, kroki, roboty)
        szum = self.log_szumu.detach().exp()
        with torch.no_grad():
            for t in range(kroki):
                widoki[t] = self._widok()
                losowe = torch.randn(roboty, len(szum), generator=self.generator)
                akcje[t] = torch.tanh(self.siec.policz(self.wagi, widoki[t]))[0] + szum * losowe
                teraz[t] = self._oczekiwane(widoki[t])
                for nr, akcja in enumerate(akcje[t].numpy()):
                    punkty[t, nr] = SKALA * self.ida[nr].rusz(akcja)
                nowe = self._oczekiwane(self._widok())
                for nr, robot in enumerate(self.ida):
                    # Po upadku i na końcu trasy nie ma już czego zdobywać. Gdy tylko skończył
                    # się czas, spacer mógłby trwać dalej, więc ocena krytyka zostaje.
                    potem[t, nr] = 0.0 if robot.upadl or robot.doszedl else nowe[nr]
                    if robot.koniec:
                        koniec[t, nr] = 1.0
                        self.ida[nr] = zadanie.nowy_robot()
        zadanie.kroki += kroki * roboty

        # O ile lepiej poszło, niż krytyk się spodziewał, z wygładzaniem po czasie (GAE).
        przewaga, suma = torch.zeros(kroki, roboty), torch.zeros(roboty)
        roznice = punkty + self.patrz_naprzod * potem - teraz
        for t in reversed(range(kroki)):
            suma = roznice[t] + self.patrz_naprzod * self.wygladzanie * (1 - koniec[t]) * suma
            przewaga[t] = suma
        cel = przewaga + teraz
        return tuple(x.flatten(0, 1) for x in (widoki, akcje, przewaga, cel))

    def _popraw(self, widoki, akcje, przewaga, cel):
        with torch.no_grad():
            stara_szansa = self._szansa(widoki, akcje)
        for _ in range(self.powtorki):
            for paczka in torch.randperm(len(widoki), generator=self.generator).split(self.paczka):
                iloraz = (self._szansa(widoki[paczka], akcje[paczka]) - stara_szansa[paczka]).exp()
                p = przewaga[paczka]
                p = (p - p.mean()) / (p.std() + 1e-8)
                granica = self.najwieksza_zmiana
                # Bierzemy gorszą z dwóch wersji, więc duża zmiana zachowania się nie opłaca.
                zysk = torch.minimum(iloraz * p, iloraz.clamp(1 - granica, 1 + granica) * p)
                pomylka = (self._oczekiwane(widoki[paczka]) - cel[paczka]) ** 2
                self.adam.zero_grad()
                (-zysk.mean() + 0.5 * pomylka.mean()).backward()
                torch.nn.utils.clip_grad_norm_(self.parametry, 0.5)
                self.adam.step()

    def _widok(self):
        return torch.from_numpy(np.stack([robot.widok for robot in self.ida]))

    def _oczekiwane(self, widoki):
        return self.krytyk.policz(self.wagi_krytyka, widoki)[0, :, 0]

    def _szansa(self, widoki, akcje):
        """Logarytm szansy, że robot wybrałby właśnie te ruchy (bez stałej)."""
        srodek = torch.tanh(self.siec.policz(self.wagi, widoki))[0]
        odchylenie = (akcje - srodek) / self.log_szumu.exp()
        return (-0.5 * odchylenie**2 - self.log_szumu).sum(dim=1)

    # --- Zapis i wznawianie ---

    def pierwsza(self):
        return self.wagi.detach().clone()

    def stan(self):
        return {
            "parametry": [p.detach().clone() for p in self.parametry],
            "adam": self.adam.state_dict(),
        }

    def wczytaj(self, stan):
        """Świata symulatora nie da się zapisać, więc roboty zaczynają nowe spacery."""
        with torch.no_grad():
            for parametr, zapisany in zip(self.parametry, stan["parametry"]):
                parametr.copy_(zapisany)
        self.adam.load_state_dict(stan["adam"])
        self.ida = []
