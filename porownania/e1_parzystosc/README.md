# E1: Parzystość

## Pytanie

Czy metody radzą sobie z trudniejszą wersją XOR: czy wśród pięciu zer i jedynek jest nieparzysta liczba jedynek?

To trudne zadanie dla sieci, bo zmiana jednej dowolnej liczby zawsze odwraca poprawną odpowiedź.

## Ustawienia

| | |
|---|---|
| Dane | wszystkie 32 możliwe układy pięciu zer i jedynek |
| Sieć | 5 wejść, 10 neuronów ukrytych (tanh), 1 wyjście = 71 wag |
| Gradient | Adam; SGD |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 kopii, szum 0,05) |
| Strojenie | po 5 wartości na metodę, 3 osobne ziarna |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 20, każde z innym losowaniem wag |

Sieć widzi wszystkie układy, więc tak jak w XOR nie ma walidacji ani testu. O wyborze ustawień decyduje błąd na tych samych przykładach. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Błąd względem liczby ewaluacji](blad.png)

| | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| Rozwiązane powtórzenia | **20/20** | **20/20** | 0/20 | 16/20 |
| Ewaluacje do rozwiązania (mediana) | 150 | 450 | nie osiągnięto | 4475 |
| Poprawne odpowiedzi na końcu (średnia) | 100% | 100% | 87,7% | 99,4% |
| Czas całego budżetu | ok. 2,3 s | ok. 1,5 s | ok. 0,04 s | ok. 0,05 s |

## Wniosek

- Obie wersje gradientu rozwiązały zadanie za każdym razem.
- **Rodzaj ewolucji ma ogromne znaczenie.** Strategia ewolucyjna zwykle dochodzi do celu, tylko ok. 10–30 razy wolniej niż gradient. Algorytm genetyczny nie rozwiązał zadania ani razu.
- Już małe zadanie może więc być trudne dla ewolucji. Liczy się nie tylko wielkość sieci, ale też to, jak skomplikowana jest reguła.

## Na co uważać

- Algorytm genetyczny na końcu budżetu nadal się poprawiał, więc z większym mógłby rozwiązać zadanie. W tym budżecie nie zdążył.
- Algorytm genetyczny jest tu wrażliwy na siłę mutacji: przy 0,3 i 1,0 prawie niczego się nie nauczył.
- Adam i SGD dostały największy ze sprawdzanych kroków.
- To sprawdzenie, czy metody umieją znaleźć regułę, a nie czy sieć radzi sobie z nowymi danymi: nowych danych tu nie ma.

## Jak powtórzyć

```
uv run python run.py e1_parzystosc
```
