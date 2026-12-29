# E5: Księżyce bez gradientu

## Pytanie

Czy ewolucja wygrywa, gdy neurony są włącznikami i gradientu nie da się przez nie przepuścić?

## Ustawienia

| | |
|---|---|
| Dane | 200 punktów do nauki i 1000 do testu, w kształcie dwóch półksiężyców |
| Sieć | 2 wejścia, 8 neuronów ukrytych, 1 wyjście = 33 wagi |
| Neurony ukryte | włączniki: dają tylko -1 albo 1 (funkcja skokowa zamiast tanh) |
| Gradient (Adam) | prawdziwy gradient; włącznik go blokuje, więc uczy się tylko warstwa wyjściowa |
| Gradient zastępczy (Adam) | przy liczeniu gradientu udaje, że włącznik to tanh |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 20, każde z innymi punktami i wagami |

Reszta jest taka sama jak w porównaniu z płynnymi neuronami ([e1_ksiezyce](../e1_ksiezyce/README.md)), więc zmieniły się tylko neurony. Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Mapa podziału](mapa.png)

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Gradient zastępczy (Adam) | Ewolucja (GA) |
|---|---|---|---|
| Trafność na końcu (średnia) | 83,3% | 94,7% | 93,7% |
| Trafność na końcu (najgorsze powtórzenie) | 72,7% | 91,6% | 85,7% |
| Ewaluacje do 90% (mediana) | nie osiągnięto | 500 | 925 |
| Ewaluacje do 95% (mediana) | nie osiągnięto | 1075 | 4275 |
| Czas całego budżetu (mediana) | ok. 1,6 s | ok. 1,3 s | ok. 0,03 s |
| Dla porównania: średnia z płynnymi neuronami | 95,2% | – | 96,0% |

## Wniosek

- Ewolucja była lepsza od zwykłego gradientu w **20 z 20 powtórzeń**, średnio o 10,5 punktu procentowego (test Wilcoxona: p < 0,001).
- Zwykły gradient utknął, bo uczy tylko ostatnią warstwę. Linie, z których składa się granica, zostają takie, jak je wylosowano.
- Gradient zastępczy usuwa tę przeszkodę. Na końcu nie widać różnicy między nim a ewolucją (p = 0,16), ale uczy się szybciej, licząc w ewaluacjach.
- Hipoteza H3 potwierdza się więc wobec zwykłego gradientu, ale nie wobec gradientu zastępczego.

## Na co uważać

- Ustawienia metod nie były strojone, są takie jak przy płynnych neuronach.
- Progi włączników startują od zera, a zwykły gradient nie umie ich zmienić. Sprawdzono też start, w którym każda linia przechodzi przez losowy punkt z danych: zwykły gradient osiągnął wtedy średnio 88,4% (przy 2000 ewaluacji), czyli nadal mniej niż ewolucja.
- To małe zadanie. Większa sieć jest w [e5_cyfry](../e5_cyfry/README.md).

## Jak powtórzyć

```
uv run python run.py e5_ksiezyce
```
