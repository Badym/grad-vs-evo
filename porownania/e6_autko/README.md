# E6: Autko na torze

## Pytanie

Co się dzieje, gdy nie ma klucza odpowiedzi, a sieć dostaje tylko punkty za jazdę? I co zmienia to, kiedy te punkty przychodzą?

## Ustawienia

| | |
|---|---|
| Zadanie | przejechać okrążenie (300 m) i nie wypaść z toru, w najwyżej 25 sekund |
| Co sieć widzi | odległość do krawędzi w 5 kierunkach i swoją prędkość |
| Co sieć robi | co 0,1 s wybiera skręt i gaz |
| Sieć | 6 wejść, 8 neuronów ukrytych, 2 wyjścia = 74 wagi |
| Tory | 4 do nauki (w każdym powtórzeniu inne), 20 na próbny egzamin, 100 na egzamin |
| Wynik | średnia przejechana część okrążenia na 100 torach, których sieć nie widziała |
| Gradient | REINFORCE: losowo zmienia ruchy i wzmacnia te, po których było więcej punktów |
| Ewolucja | algorytm genetyczny i strategia ewolucyjna, bez żadnych zmian |
| Losowanie | punkt odniesienia bez uczenia: losuje nowe sieci i pamięta najlepszą |
| Budżet | 3000 ewaluacji na metodę (jedna ewaluacja to jedna sieć na wszystkich 4 torach) |
| Strojenie | 5 wartości jednego ustawienia na metodę, na innych ziarnach niż porównanie |
| Powtórzenia | 20 |

Punkty są dawane na trzy sposoby:

1. **za każdy kawałek drogi**, od razu po ruchu,
2. **za drogę, ale na końcu jazdy**: suma ta sama, tylko nie wiadomo, który ruch ją dał,
3. **tylko za dojechanie do mety**: autko, które odpadło tuż przed metą, dostaje tyle samo co to, które odpadło na starcie, czyli zero.

Ewolucja i losowanie widzą zawsze tylko sumę punktów, więc sposoby 1 i 2 to dla nich dokładnie to samo. Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Wyniki na nowych torach](wyniki.png)

![Trasy na nowym torze](trasy.png)

![Wynik w trakcie uczenia](krzywe.png)

Średnia przejechana część okrążenia, a w nawiasie na ilu torach autko dojechało do mety:

| Punkty | Gradient (REINFORCE) | Algorytm genetyczny | Strategia ewolucyjna | Losowanie |
|---|---|---|---|---|
| za każdy kawałek drogi | **99,2%** (97%) | 95,1% (86%) | 95,8% (90%) | 92,5% (79%) |
| za drogę, ale na końcu | 95,7% (91%) | 95,1% (86%) | 95,8% (90%) | 92,5% (79%) |
| tylko za metę | 7,2% (0%) | **95,6%** (89%) | 31,8% (25%) | 91,4% (84%) |

| | Gradient (REINFORCE) | Algorytm genetyczny | Strategia ewolucyjna | Losowanie |
|---|---|---|---|---|
| Ewaluacje do 90%, punkty za drogę (mediana) | 550 | 350 | 625 | 300 |
| Ewaluacje do 90%, punkty za metę (mediana) | nie osiągnięto | 150 | nie osiągnięto | 400 |
| Czas całego budżetu, punkty za drogę | ok. 32 s | ok. 8 s | ok. 8 s | ok. 8 s |

## Wniosek

- **Punkty za drogę: wygrywa gradient.** Był lepszy od algorytmu genetycznego w 15 powtórzeniach z 20 (p = 0,023), a od strategii ewolucyjnej w 17 (p = 0,007).
- **Punkty dopiero na końcu jazdy nie zaszkodziły gradientowi w widoczny sposób** (p = 0,47), ale raz na 20 powtórzeń nauka się nie udała (43% okrążenia).
- **Punkty tylko za metę: gradient nie nauczył się niczego.** Poprawia jedną sieć małymi krokami, a ona nigdy nie dojeżdża do mety, więc wszystkie ruchy są warte zero. Algorytm genetyczny wygrał 20 na 20, bo sprawdza wiele różnych sieci i wystarczy mu jedna, która dojedzie.
- **Nie każda ewolucja to potrafi.** Strategia ewolucyjna też poprawia jedną sieć i nauczyła się jeździć tylko w części powtórzeń.
- **Zwycięstwo ewolucji trzeba czytać ostrożnie.** Zwykłe losowanie wypadło niewiele gorzej od algorytmu genetycznego, a różnica nie jest potwierdzona (p = 0,52 przy punktach za drogę i p = 0,21 za metę). Wygląda więc na to, że pomogło głównie sprawdzanie wielu różnych sieci, a nie stopniowe ulepszanie.

## Na co uważać

- **To łatwe zadanie.** Ręcznie napisana reguła „jedź ok. 14 m/s i skręcaj tam, gdzie jest więcej miejsca” dojeżdża do mety na wszystkich 100 torach. W trudniejszym zadaniu losowanie przestaje wystarczać, patrz [labirynt z pułapką](../e9_labirynt/README.md).
- **REINFORCE to najprostsza metoda tego rodzaju.** Nowsze metody uczenia ze wzmocnieniem mogłyby wypaść lepiej.
- Sprawdzono, czy gradientowi przy punktach za metę nie pomoże inny start: większe wagi początkowe lub mocniej zmieniane ruchy. W 40 próbach po 1500 ewaluacji ani razu nie zaczął się uczyć.
- Losowanie jest dobre tylko z dużymi wagami (rozrzut 10). Wartość dobrano w strojeniu, tak samo jak u innych metod.
- Próbny egzamin, który wybiera najlepszą sieć, jest oceniany tak samo jak nauka. Przy punktach za metę liczy się więc na nim tylko meta.
- 100 torów egzaminacyjnych jest wspólnych dla wszystkich powtórzeń, więc wynik dotyczy właśnie tych torów. Wartości p w tabeli testów mają poprawkę Holma na liczbę par metod.
- To rozszerzenie planu pracy. O tym, czy wejdzie do pracy, decyduje promotor.

## Jak powtórzyć

```
uv run python run.py e6_autko
```

Trwa to około pół godziny.
