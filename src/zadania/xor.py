"""XOR: odpowiedź 1, gdy wejścia są różne, 0, gdy są takie same."""

import torch
import torch.nn.functional as F


class Xor:
    def __init__(self):
        self.x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        self.y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

    def blad(self, wyjscia):
        """Średni błąd (entropia krzyżowa) każdej sieci. Im mniej, tym lepiej."""
        cele = self.y.expand_as(wyjscia)
        straty = F.binary_cross_entropy_with_logits(wyjscia, cele, reduction="none")
        return straty.mean(dim=(1, 2))

    def trafnosc(self, wyjscia):
        """Jaka część odpowiedzi jest poprawna (0-1) dla każdej sieci."""
        odpowiedzi = (wyjscia > 0).float()
        return (odpowiedzi == self.y).float().mean(dim=(1, 2))
