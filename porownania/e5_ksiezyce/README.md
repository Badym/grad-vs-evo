# E5: Księżyce bez gradientu

## Pytanie

Czy ewolucja wygrywa, gdy neurony są włącznikami i gradientu nie da się przez nie przepuścić?

## Ustawienia

| | |
|---|---|
| Dane | 200 punktów do nauki, 200 do walidacji i 1000 do testu, w kształcie dwóch półksiężyców |
| Sieć | 2 wejścia, 8 neuronów ukrytych, 1 wyjście = 33 wagi |
| Neurony ukryte | włączniki: dają tylko -1 albo 1 (funkcja skokowa zamiast tanh) |
| Gradient (Adam) | prawdziwy gradient; włącznik go blokuje, więc uczy się tylko warstwa wyjściowa |
| Gradient zastępczy (Adam) | przy liczeniu gradientu udaje, że włącznik to tanh |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 kopii, szum 0,05) |
| Strojenie | po 5 wartości na metodę, 3 osobne ziarna, wybór według walidacji |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 20, każde z innymi punktami i wagami |

Reszta jest taka sama jak w porównaniu z płynnymi neuronami ([e1_ksiezyce](../e1_ksiezyce/README.md)), więc zmieniły się tylko neurony. Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Mapa podziału](mapa.png)

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Gradient zastępczy (Adam) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| Trafność na teście (średnia) | 83,5% | 95,4% | 95,1% | **95,6%** |
| Trafność na teście (najgorsze powtórzenie) | 72,7% | 93,1% | 92,7% | 93,8% |
| Trafność bez walidacji, na końcu budżetu (średnia) | 83,4% | 94,1% | 94,8% | 95,3% |
| Ewaluacje do 90% (mediana) | nie osiągnięto | do 100 | 875 | 775 |
| Ewaluacje do 95% (mediana) | nie osiągnięto | 150 | 2600 | 1675 |
| Czas całego budżetu | ok. 1,0 s | ok. 1,2 s | ok. 0,03 s | ok. 0,04 s |
| Dla porównania: średnia z płynnymi neuronami | 96,3% | – | 96,1% | 96,3% |

Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **Obie ewolucje były lepsze od zwykłego gradientu w 20 z 20 powtórzeń**, średnio o ok. 12 punktów procentowych (test Wilcoxona: p < 0,001).
- Zwykły gradient utknął, bo uczy tylko ostatnią warstwę. Linie, z których składa się granica, zostają takie, jak je wylosowano.
- **Gradient zastępczy usuwa tę przeszkodę.** W trafności nie widać różnicy między nim a ewolucjami (p co najmniej 0,42), ale uczy się dużo szybciej, licząc w ewaluacjach.
- Ewolucji włączniki prawie nie szkodzą: traci ok. 1 punkt w porównaniu z płynnymi neuronami.
- Hipoteza H3 potwierdza się więc wobec zwykłego gradientu, ale nie wobec gradientu zastępczego.

## Na co uważać

- Gradient zastępczy najszybciej się przeucza, więc bez walidacji wypada słabiej od ewolucji.
- Progi włączników startują od zera, a zwykły gradient nie umie ich zmienić. W pierwszej wersji porównania sprawdzono też start, w którym każda linia przechodzi przez losowy punkt z danych: zwykły gradient osiągnął wtedy średnio 88,4% (przy 2000 ewaluacji), czyli nadal mniej niż ewolucja.
- Zwykły gradient dostał najmniejszy, a zastępczy największy ze sprawdzanych kroków.
- To małe zadanie. Większa sieć jest w [e5_cyfry](../e5_cyfry/README.md).

## Jak powtórzyć

```
uv run python run.py e5_ksiezyce
```
