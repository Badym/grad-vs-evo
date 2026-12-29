# E2: Breast Cancer

## Pytanie

Czy ewolucja dorównuje gradientowi przy 30 cechach i 266 wagach?

## Ustawienia

| | |
|---|---|
| Dane | 569 próbek, 30 pomiarów komórek, 2 klasy: guz złośliwy (212) i łagodny (357) |
| Podział | 343 do nauki, 113 do walidacji, 113 do testu |
| Sieć | 30 wejść, 8 neuronów ukrytych (tanh), 2 wyjścia = 266 wag |
| Metody | Adam; algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 30, każde z innym podziałem danych; w danym powtórzeniu obie metody dostają ten sam podział |

Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Pomyłki](pomylki.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Ewolucja (GA) |
|---|---|---|
| Trafność na teście (średnia) | 97,5% | 96,2% |
| Trafność na teście (najgorsze powtórzenie) | 93,8% | 92,0% |
| Lepsza w tylu powtórzeniach (remis: 3) | 21 | 6 |
| Przeoczone guzy złośliwe | 4,7% | 6,0% |
| Ewaluacje do 90% (mediana) | do 50 | 100 |
| Najlepszy próbny egzamin (mediana ewaluacji) | 50 | 1700 |
| Trafność bez walidacji, na końcu budżetu (średnia) | 96,5% | 96,1% |
| Czas całego budżetu (mediana) | ok. 1,4 s | ok. 0,13 s |

Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- Gradient miał średnio o 1,3 punktu procentowego lepszą trafność i był lepszy w 21 z 30 powtórzeń.
- Nie jest to jeszcze pewne: test Wilcoxona wskazuje różnicę (p = 0,0007), ale ostrożniejszy test t, który uwzględnia wspólne dane, już nie (p = 0,24).
- Gradient najlepiej wypada już przy pierwszym próbnym egzaminie (50 ewaluacji), a potem się przeucza. Bez walidacji jego przewaga prawie znika.

## Na co uważać

- Ustawienia metod nie były strojone. Dla ewolucji ważna może być siła mutacji.
- Próbny egzamin jest co 50 ewaluacji, a gradient bywa najlepszy już przy pierwszym. Możliwe, że jego najlepszy moment wypada jeszcze wcześniej.
- Klasy nie są równe: odpowiadając zawsze „łagodny”, miałoby się ok. 63% trafności.
- Regresja logistyczna, czyli model bez warstwy ukrytej, ma na tych samych podziałach średnio 97,8%. Zadanie nie wymaga więc sieci z warstwą ukrytą.
- To zbiór do porównywania metod, a nie narzędzie do diagnozy.

## Jak powtórzyć

```
uv run python run.py e2_cancer
```
