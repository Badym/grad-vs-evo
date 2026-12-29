"""XOR: odpowiedź 1, gdy wejścia są różne, 0, gdy są takie same."""

import torch

from src.zadania.tak_nie import ZadanieTakNie


class Xor(ZadanieTakNie):
    def __init__(self, ziarno=0):
        # XOR ma tylko 4 przykłady, więc dane testowe są takie same jak uczące.
        x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
        super().__init__(x, y, x, y)
