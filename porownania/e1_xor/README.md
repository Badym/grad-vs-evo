# E1: XOR

## Pytanie

Czy gradient i ewolucja potrafią nauczyć tę samą małą sieć zadania XOR?

To sprawdzenie, czy program działa, a nie główny wynik pracy.

## Ustawienia

| | |
|---|---|
| Sieć | 2 wejścia, 4 neurony ukryte (tanh), 1 wyjście = 17 wag |
| Metody | Adam; algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 20, każde z innym losowaniem |

Jedna ewaluacja to jedno przejście jednej sieci w przód przez wszystkie przykłady. Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Błąd względem liczby ewaluacji](blad.png)

| | Gradient (Adam) | Ewolucja (GA) |
|---|---|---|
| Rozwiązane powtórzenia | 20/20 | 20/20 |
| Ewaluacje do rozwiązania (mediana) | do 50 | 725 |
| Ewaluacje do rozwiązania (najgorszy przypadek) | 1950 | 1600 |
| Błąd po całym budżecie (mediana) | 0,00017 | 0,00000006 |
| Czas całego budżetu (mediana) | ok. 1,0 s | ok. 0,01 s |

Wynik jest zapisywany co 50 ewaluacji, więc „do 50” oznacza pierwszy zapis. Moment rozwiązania to pierwszy zapis ze wszystkimi odpowiedziami poprawnymi.

## Wniosek

- Obie metody rozwiązują XOR w każdym powtórzeniu.
- Gradient zwykle potrzebuje dużo mniej ewaluacji, ale w 1 z 20 powtórzeń utknął na dłużej.
- Ewolucja jest szybsza w sekundach, bo liczy 50 sieci naraz, a gradient musi iść krok po kroku.

## Na co uważać

- **Niższy błąd końcowy ewolucji nie znaczy, że jest lepsza.** Po rozwiązaniu zadania obie sieci dają te same poprawne odpowiedzi, a błąd mierzy już tylko ich pewność.
- Ustawienia metod nie były jeszcze strojone, więc z tego porównania nie wynika, która metoda jest ogólnie szybsza.
- Ewaluacja gradientu kosztuje więcej, bo dochodzi przejście wstecz. Budżet liczy tylko przejścia w przód.
- Nie ma zbioru testowego: XOR ma tylko 4 przykłady i sieć widzi wszystkie.

## Jak powtórzyć

```
uv run python run.py e1_xor
```
