# E1: XOR

## Pytanie

Czy gradient i ewolucja potrafią nauczyć tę samą małą sieć zadania XOR?

To sprawdzenie, czy program działa, a nie główny wynik pracy.

## Ustawienia

| | |
|---|---|
| Sieć | 2 wejścia, 4 neurony ukryte (tanh), 1 wyjście = 17 wag |
| Gradient | Adam; SGD, czyli najprostszy krok w dół |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 zmienionych kopii jednej sieci, szum 0,05) |
| Strojenie | po 5 wartości na metodę, 3 osobne ziarna |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 20, każde z innym losowaniem wag |

Jedna ewaluacja to jedno przejście jednej sieci w przód przez wszystkie przykłady. XOR ma tylko 4 przykłady i sieć widzi wszystkie, więc nie ma walidacji ani testu. O wyborze ustawień decyduje błąd na tych samych przykładach. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Błąd względem liczby ewaluacji](blad.png)

| | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| Rozwiązane powtórzenia | 19/20 | 20/20 | 20/20 | 19/20 |
| Ewaluacje do rozwiązania (mediana) | do 50 | do 50 | 400 | 750 |
| Czas całego budżetu | ok. 1,2 s | ok. 0,8 s | ok. 0,01 s | ok. 0,02 s |

Wynik jest zapisywany co 50 ewaluacji, więc „do 50” oznacza pierwszy zapis. Moment rozwiązania to pierwszy zapis ze wszystkimi odpowiedziami poprawnymi.

## Wniosek

- Wszystkie metody umieją rozwiązać XOR, więc program działa.
- Gradient potrzebuje wielokrotnie mniej ewaluacji niż ewolucja.
- Ewolucja jest szybsza w sekundach, bo liczy 50 sieci naraz, a gradient musi iść krok po kroku.
- Adam i strategia ewolucyjna po jednym razie utknęły: sieć do końca myliła się w jednej z 4 odpowiedzi.

## Na co uważać

- **Niższy błąd końcowy nie znaczy, że metoda jest lepsza.** Po rozwiązaniu zadania sieci dają te same poprawne odpowiedzi, a błąd mierzy już tylko ich pewność.
- Strojenie wybrało duży krok Adama (0,1), bo z nim błąd spada najniżej. Duży krok może też być powodem, że raz utknął. W pierwszej wersji porównania, z krokiem 0,01, rozwiązał 20 z 20.
- Trzy metody dostały największą ze sprawdzanych wartości, więc jeszcze większa mogłaby dać mniejszy błąd. Dla rozwiązania zadania nie ma to znaczenia.
- Ewaluacja gradientu kosztuje więcej, bo dochodzi przejście wstecz. Budżet liczy tylko przejścia w przód.

## Jak powtórzyć

```
uv run python run.py e1_xor
```
