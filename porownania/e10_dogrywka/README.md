# E10: Chodzący robot, dogrywka

## Pytanie

Czy wynik [głównych zawodów](../e10_chodzenie/README.md) zależy od metody, czy od ustawienia, które wygrało strojenie?

## Skąd dogrywka

W głównych zawodach gradient szybko uczył się chodzić, a potem zapominał. W strojeniu dwa jego ustawienia wypadły prawie tak samo (292,7 i 292,5 punktu), więc o wyborze zdecydował przypadek. Dogrywkę dodano po obejrzeniu pierwszych, jeszcze niepełnych wyników. Żeby było uczciwie, drugą szansę dostała każda metoda, a nie tylko gradient. Główny wynik się przez to nie zmienia.

## Ustawienia

Wszystko jest takie samo jak w głównych zawodach: robot, sieć, budżet 20 milionów kroków, 5 powtórzeń i egzamin na 50 nowych trasach. Zmienia się tylko jedno ustawienie każdej metody:

| Metoda | Ustawienie | Główne zawody | Dogrywka |
|---|---|---|---|
| Gradient (PPO) | krok uczenia | 0,003 | 0,001 |
| Strategia ewolucyjna | krok uczenia | 0,01 | 0,03 |
| Algorytm genetyczny | siła mutacji | 0,01 | 0,03 |

Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Wynik na 50 nowych trasach](wyniki.png)

![Próbne egzaminy w trakcie nauki](krzywe.png)

![Jak chodzi najlepsza sieć](chod.png)

| | Gradient (PPO) | Strategia ewolucyjna | Algorytm genetyczny |
|---|---|---|---|
| Umie chodzić (z 5 nauk) | **4** | 1 | 1 |
| Dochodzi do końca trasy (średnio) | **91%** | 19% | 20% |
| Przebyta część trasy (średnio) | **96%** | 71% | 75% |
| Czas całej nauki | 65 min | 38 min | 38 min |

Gradient zdał pierwszy próbny egzamin po 1 mln kroków w każdej z 5 nauk. Strategia ewolucyjna i algorytm genetyczny zdały go tylko w jednej nauce na 5.

Test statystyczny nie potwierdza tych różnic (najmniejsze p = 0,17), bo powtórzeń jest tylko 5, a w każdej metodzie ewolucyjnej jedna nauka się udała.

## Wniosek

- **Gradient z mniejszym krokiem nie zapomina.** W ostatniej ćwiartce nauki zdaje 72% próbnych egzaminów, a z większym krokiem zdawał 16%.
- **Ewolucja z większym ustawieniem uczy się gorzej.** Algorytm genetyczny spadł z 4 udanych nauk do 1, a strategia ewolucyjna z 3 do 1. Roboty zwykle nie upadają, tylko idą za wolno i brakuje im czasu.
- **Kolejność metod zależy od ustawień.** W głównych zawodach najlepszy był algorytm genetyczny, w dogrywce gradient. Jedno porównanie z jednym ustawieniem mogłoby więc wprowadzić w błąd w każdą stronę.

Jedno zdanie: *w tym zadaniu źle dobrane ustawienie szkodzi bardziej niż wybór między gradientem a ewolucją.*

## Na co uważać

- Dla ewolucji dogrywka to naprawdę drugie w kolejności ustawienie. Dla gradientu okazało się lepsze od pierwszego, bo strojenie trwało 10 razy krócej niż zawody.
- Sprawdzono tylko po dwa ustawienia na metodę, więc nie wiadomo, czy któreś jest najlepsze z możliwych.
- Wyników z obu porównań nie należy łączyć w jedną średnią.
- Reszta zastrzeżeń jest w opisie [głównych zawodów](../e10_chodzenie/README.md).

## Jak powtórzyć

```
uv run python run.py e10_dogrywka
```

Trwa to ok. 3 godziny na 4 rdzeniach. Zakładka „Robot” na stronie pokazuje sieci z głównych zawodów.
